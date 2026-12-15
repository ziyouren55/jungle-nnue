"""C4 matched continuation, saved batch plans, and gradient diagnostics."""
from collections import defaultdict
import hashlib
import math
import subprocess
import time

import torch
from torch.nn import functional as F

from .c3_rollouts import MODEL_SPEC, bound, read
from .c3_training import (batches, gradient_norm, losses, read_jsonl, rl_rows, starting_weights,
                          supervised_rows, verified_export)
from .c4_audit import legacy_plan, read_parent
from .data.c4_sampling import balanced_plan, candidates, exposure
from .pikafish_transfer.relation_model import RelationNetwork, tensors
from .restart_matches import _binding, _write
from .value_training import weight_hash

ARMS = {'B00': ('legacy', 0.15), 'B01': ('legacy', 0.75), 'B10': ('matched', 0.15),
        'B20': ('low_draw', 0.15), 'B21': ('low_draw', 0.75), 'S-80': ('teacher', 1.0)}
CHECKPOINTS = (0, 64, 128, 256, 512)
GRADIENT_STEPS = (1, 32, 64, 128, 256, 512)


def hash_plan(plan):
    return hashlib.sha256(plan.numpy().tobytes()).hexdigest()


def calibration(probabilities, targets):
    confidence, label = probabilities.max(dim=1)
    observed = targets.gather(1, label.unsqueeze(1)).squeeze(1)
    bins = []
    for i in range(10):
        selected = (confidence >= i / 10) & ((confidence < (i + 1) / 10) if i < 9 else (confidence <= 1))
        if selected.any():
            bins.append({'bin': i, 'rows': int(selected.sum()), 'confidence': float(confidence[selected].mean()),
                         'observed': float(observed[selected].mean())})
    error = sum(item['rows'] * abs(item['confidence'] - item['observed']) for item in bins)
    return {'ece': error / len(targets), 'bins': bins}


def scores(model, data, q, groups=None):
    inputs, targets, _ = data
    with torch.inference_mode():
        logits = torch.cat([model(*(tensor[i:i + 128] for tensor in inputs))
                            for i in range(0, len(targets), 128)])
        logp = F.log_softmax(logits, dim=1)
        probabilities = logp.exp()
        if not torch.isfinite(probabilities).all() or not torch.allclose(probabilities.sum(1), torch.ones(len(targets))):
            raise ValueError('C4 development produced invalid probabilities')
        by_label = -(logp * targets)
        ce = by_label.sum(dim=1)
        report = {'ce': float(ce.mean()), 'brier': float((probabilities - targets).square().sum(1).mean()),
                  'mean_wld': probabilities.mean(0).tolist(), 'actual_wld': targets.mean(0).tolist(),
                  'class_ce': (by_label.sum(0) / targets.sum(0).clamp_min(1e-12)).tolist(),
                  'extreme_confidence': int((probabilities.max(1).values >= 0.99).sum()),
                  'calibration': calibration(probabilities, targets)}
        if groups is not None:
            by_group = defaultdict(list)
            for group, row_ce in zip(groups, ce.tolist()):
                by_group[group].append(row_ce)
            report['component_ce'] = sum(sum(x) / len(x) for x in by_group.values()) / len(by_group)
            report['kl'] = float((ce + torch.xlogy(targets, targets).sum(1)).mean())
        if q is not None:
            utility = probabilities[:, 0] - probabilities[:, 1]
            report['q_mse'] = float(F.mse_loss(utility, q))
    return report


def gradients(components, scales, parameters):
    values = {}
    vectors = {}
    for name, loss in components.items():
        vector = torch.cat([part.detach().reshape(-1)
                            for part in torch.autograd.grad(loss, parameters, retain_graph=True)])
        vectors[name] = vector
        raw = float(torch.linalg.vector_norm(vector))
        values[name] = {'unweighted': raw, 'weighted': raw * scales[name]}
    for i, (a, first) in enumerate(vectors.items()):
        for b in list(vectors)[i + 1:]:
            second = vectors[b]
            divisor = values[a]['unweighted'] * values[b]['unweighted']
            values[f'{a}/{b}_cosine'] = float(torch.dot(first, second)) / divisor if divisor else None
    return values


def save_checkpoint(folder, model, optimizer, step, identity, curve, traces, window, root):
    path = folder / f'step-{step:06d}.pt'
    temporary = path.with_suffix('.part')
    torch.save({'schema': 'jungle-c4-checkpoint-v1', 'step': step, 'binding': identity,
                'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'curve': curve,
                'gradient': traces, 'torch_rng': torch.random.get_rng_state(), 'window': window}, temporary)
    temporary.replace(path)
    return bound(root, path)


def one_arm(root, folder, name, config, identity, start, data, plans, deadline, *, recipe=None,
            checkpoints=CHECKPOINTS, gradient_steps=GRADIENT_STEPS, extra_dev=None, output_gradients=False):
    folder.mkdir(parents=True, exist_ok=True)
    result_path = folder / 'result.json'
    if result_path.exists():
        result = read(result_path)
        if result['binding'] != identity:
            raise ValueError('cached C4 arm differs')
        _binding(root, result['model'])
        for ref in result['checkpoints']:
            _binding(root, ref)
        return result
    strategy, beta = ARMS[name] if recipe is None else recipe
    spec = {**MODEL_SPEC, 'hidden': 512}
    model = RelationNetwork(spec, seed=config['seed'])
    model.load_state_dict(start, strict=True)
    opt = torch.optim.Adam(model.parameters(), lr=config['training']['learning_rate'])
    params = tuple(model.parameters())
    training, q, teacher_inputs, dev, qdev, teacher_dev, teacher_groups, probe = data
    supervised = strategy == 'teacher'
    effective_plan = plans['S-80' if supervised else strategy]
    inputs, labels, _ = teacher_inputs if supervised else training
    teacher_x, teacher_labels, _ = teacher_inputs
    anchor = plans['anchor']
    mix = config['training']['lambda']
    history, trace, window = [], [], []
    previous = sorted(folder.glob('step-*.pt'))
    step = 0
    if previous:
        saved = torch.load(previous[-1], map_location='cpu', weights_only=True)
        if saved['binding'] != identity or saved['schema'] != 'jungle-c4-checkpoint-v1':
            raise ValueError('cached C4 checkpoint differs')
        model.load_state_dict(saved['model'], strict=True)
        opt.load_state_dict(saved['optimizer'])
        torch.random.set_rng_state(saved['torch_rng'])
        step, history, trace, window = saved['step'], saved['curve'], saved['gradient'], saved['window']
    else:
        history.append({'step': 0, 'selfplay_dev': scores(model, dev, qdev),
                        'teacher_dev': scores(model, teacher_dev, None, teacher_groups)})
        if extra_dev is not None:
            history[-1]['extra_dev'] = extra_dev(model)
        save_checkpoint(folder, model, opt, 0, identity, history, trace, window, root)
    for step in range(step + 1, checkpoints[-1] + 1):
        if time.time() >= deadline:
            raise TimeoutError('C4 training time limit reached')
        indices = effective_plan[step - 1]
        opt.zero_grad(set_to_none=True)
        pred = model(*(tensor[indices] for tensor in inputs))
        if supervised:
            ce, _ = losses(pred, labels[indices])
            total = ce
            components, scales = {'teacher_ce': ce}, {'teacher_ce': 1.0}
        else:
            ce, mse = losses(pred, labels[indices], q[indices])
            anchor_ids = anchor[step - 1]
            teacher_ce, _ = losses(model(*(tensor[anchor_ids] for tensor in teacher_x)), teacher_labels[anchor_ids])
            total = (1 - beta) * ((1 - mix) * ce + mix * mse) + beta * teacher_ce
            components = {'terminal_ce': ce, 'search_mse': mse, 'teacher_ce': teacher_ce}
            scales = {'terminal_ce': (1 - beta) * (1 - mix), 'search_mse': (1 - beta) * mix, 'teacher_ce': beta}
        measure_step = step in gradient_steps
        if measure_step:
            measured = gradients(components, scales, params)
            measured_output = gradients(components, scales, tuple(model.fc2.parameters())) if output_gradients else None
            before = tuple(p.detach().clone() for p in params)
        total.backward()
        norm = gradient_norm(params)
        if not math.isfinite(norm) or not math.isfinite(float(total.detach())):
            raise ValueError('nonfinite C4 update')
        opt.step()
        if measure_step:
            update_norm = math.sqrt(sum(float((new.detach() - old).square().sum()) for new, old in zip(params, before)))
            measurement = {'step': step, 'parts': measured, 'gradient_norm': norm, 'parameter_update_norm': update_norm}
            if output_gradients:
                measurement['output_parts'] = measured_output
            trace.append(measurement)
        window.append({'loss': float(total.detach()), 'grad': norm,
                       **{key: float(value.detach()) for key, value in components.items()}})
        if step in checkpoints:
            row = {'step': step, 'selfplay_dev': scores(model, dev, qdev),
                   'teacher_dev': scores(model, teacher_dev, None, teacher_groups),
                   'window': {key: sum(row[key] for row in window) / len(window) for key in window[0]}}
            if extra_dev is not None:
                row['extra_dev'] = extra_dev(model)
            history.append(row)
            window.clear()
            save_checkpoint(folder, model, opt, step, identity, history, trace, window, root)
            print(name, step, 'self-play CE', row['selfplay_dev']['ce'],
                  'teacher CE', row['teacher_dev']['ce'], flush=True)
    checkpoint_refs = [bound(root, folder / f'step-{step:06d}.pt') for step in checkpoints]
    export = folder / 'model.json'
    trained_hash = weight_hash(model)
    result = {'binding': identity, 'curve': history, 'gradients': trace, 'checkpoints': checkpoint_refs,
              'weights_sha256': trained_hash}
    result['portable_max_error'] = verified_export(
        export, model, {**identity, 'weights_sha256': trained_hash, 'steps': checkpoints[-1]}, dev[0], probe)
    result['model'] = bound(root, export)
    _write(result_path, result)
    return result


def prepare_plans(root, out, cfg, parent, audit, rows, teacher, teacher_ids):
    settings = parent['training']
    controls = read(_binding(root, cfg['legacy_run']))
    if controls['supervised_row_ids'] != teacher_ids:
        raise ValueError('C4 control pool differs from the historical anchor')
    legacy = legacy_plan(root, cfg, parent, rows)
    roots = list(read_jsonl(_binding(root, audit['train_index'])))
    kept = candidates(roots, 1)
    plans = {'legacy': legacy}
    stats = {'legacy': exposure(roots, legacy.tolist())}
    for key, share in (('matched', None), ('low_draw', cfg['sampler']['low_draw'])):
        matrix, windows = balanced_plan(roots, kept, legacy.tolist(), seed=parent['seed'],
                                        window_steps=cfg['sampler']['window_steps'],
                                        gap=cfg['sampler']['min_gap_plies'], low_draw=share)
        plans[key] = torch.tensor(matrix, dtype=torch.long)
        stats[key] = {**exposure(roots, matrix), 'windows': windows}
    anchor = batches(teacher, {**settings, 'domain_batch': settings['anchor_batch']}, parent['seed'] + 1, True)
    historical = read(_binding(root, cfg['legacy_arm']))
    if hash_plan(anchor) != historical['binding']['teacher_anchor']['sample_plan_sha256']:
        raise ValueError('C4 anchor indices differ from the original C3A')
    plans['anchor'] = anchor
    plans['S-80'] = batches(teacher, {**settings, 'domain_batch': {'brainking': 60, 'npz_restart': 20}},
                            parent['seed'] + 1, True)
    _write(out / 'sampler.json', {'reports': stats, 'candidate_indices': kept,
                                  'roots': audit['train_index'], 'teacher_ids': [row['id'] for row in teacher],
                                  'hashes': {key: hash_plan(plan) for key, plan in plans.items()},
                                  'indices': {key: plan.tolist() for key, plan in plans.items()}})
    return plans, stats


def train(root, cfg, base, audit, frozen_config):
    out = base / 'training'
    out.mkdir(parents=True, exist_ok=True)
    parent = read_parent(root, cfg)
    torch.set_num_threads(parent['training']['torch_threads'])
    torch.use_deterministic_algorithms(True)
    start, start_sha = starting_weights(root, parent)
    receipt = out / 'run.json'
    run = {'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
           'cfg': bound(root, frozen_config), 'root': parent['model'], 'initial_weights_sha256': start_sha,
           'audit': bound(root, base / 'audit/audit.json'), 'torch': str(torch.__version__)}
    if receipt.exists():
        saved = read(receipt)
        if saved['binding'] != run:
            raise ValueError('C4 run identity changed')
    else:
        saved = {'binding': run, 'deadline': time.time() + cfg['training_seconds']}
        _write(receipt, saved)
    manifest = read(_binding(root, cfg['dataset']))
    rows, dev = (rl_rows(root, manifest['splits'][split]) for split in ('train', 'dev'))
    teacher, teacher_dev, teacher_ids = supervised_rows(root, parent)
    plans, stats = prepare_plans(root, out, cfg, parent, audit, rows, teacher, teacher_ids)
    for name, profile in stats.items():
        print(name, profile['wld'], profile['unique_roots'], profile['games'], flush=True)
    spec = {**MODEL_SPEC, 'hidden': 512}
    inputs = (tensors(rows, spec), torch.tensor([row['root_q'] for row in rows]), tensors(teacher, spec),
              tensors(dev, spec), torch.tensor([row['root_q'] for row in dev]), tensors(teacher_dev, spec),
              [row['group_id'] for row in teacher_dev], dev[:32])
    sampler = bound(root, out / 'sampler.json')
    reports = {}
    for name in ('B01', 'B00', 'B10', 'B20', 'B21', 'S-80'):
        strategy, beta = ARMS[name]
        identity = {**run, 'condition': name, 'sampling': strategy, 'anchor_beta': beta, 'sampler': sampler}
        row = one_arm(root, out / name, name, parent, identity, start, inputs, plans, saved['deadline'])
        reports[name] = {'model': row['model'], 'result': bound(root, out / name / 'result.json'),
                         'weights_sha256': row['weights_sha256'], 'portable_max_error': row['portable_max_error'],
                         'last': row['curve'][-1]}
    original = read(_binding(root, cfg['legacy_arm']))
    source = read(_binding(root, original['model']))
    identical = reports['B00']['weights_sha256'] == source['provenance']['weights_sha256']
    if not identical:
        raise ValueError('C4 B00 final weights differ from the reproduced historical C3A')
    report = {'passed': True, 'h0': parent['model'], 'arms': reports, 'sampler': sampler,
              'reproduced_historical_c3a': identical}
    _write(out / 'result.json', report)
    return report
