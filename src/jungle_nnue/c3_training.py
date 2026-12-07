"""Run the fixed C1/C3 objective contrast and the separate teacher control."""
from collections import defaultdict
import hashlib
import json
import math
import random
import subprocess
import time

import torch
from torch.nn import functional as F

from .c3_rollouts import MODEL_SPEC, RULES, bound, model_identity, read
from .engine.context import observation
from .engine.rules import Position, adjudicate
from .pikafish_transfer.relation_model import RelationCPU, RelationNetwork, export_model, tensors
from .restart_matches import _binding, _path, _write
from .value_training import RELATION_CHECKPOINT, weight_hash

CONDITIONS = ('S', 'C1', 'C3')
SEARCH_CONDITIONS = ('C3', 'C3A', 'C3Late')


def starting_weights(root, cfg):
    width = cfg.get('default_model_width', MODEL_SPEC['hidden'])
    spec = {**MODEL_SPEC, 'hidden': width}
    model_identity(root, {**cfg, 'model_key': f'terra-h{width}'})
    portable = RelationCPU.load(_binding(root, cfg['model']), cfg['model']['sha256'])
    checkpoint = torch.load(_binding(root, cfg['checkpoint']), map_location='cpu', weights_only=True)
    chosen = checkpoint['development_selection']['best']
    if (checkpoint['schema'] != RELATION_CHECKPOINT or checkpoint['binding']['relation_spec'] != spec
            or checkpoint['steps'] != cfg['terminal_steps'] or chosen['step'] != cfg['selected_steps']):
        raise ValueError('unexpected supervisor checkpoint or portable selection')
    model = RelationNetwork(spec, seed=cfg['seed'])
    model.load_state_dict(chosen['model'], strict=True)
    if (weight_hash(model) != portable.document['provenance']['weights_sha256']
            or not all(torch.equal(value, torch.as_tensor(portable.weights[key], dtype=value.dtype))
                       for key, value in model.state_dict().items())):
        raise ValueError('development-selected parameters differ from portable M0')
    return chosen['model'], weight_hash(model)


def read_jsonl(path):
    with path.open(encoding='utf-8') as stream:
        yield from map(json.loads, stream)


def verify_observation(row):
    position = Position.from_dict(row['position'])
    context = observation(position, check_terminal=False)
    if position.rules.to_dict() != RULES or adjudicate(position) is not None:
        raise ValueError('source position lacks eligible C3 rules')
    if any(row[key] != value for key, value in context.items()):
        raise ValueError('source position and observation differ')


def rl_rows(root, entry):
    rows = list(read_jsonl(_binding(root, entry)))
    if len(rows) != entry['rows']:
        raise ValueError('self-play dataset row count differs')
    for row in rows:
        verify_observation(row)
        if row['target_wld'] not in ([1, 0, 0], [0, 1, 0], [0, 0, 1]) or not -1 <= row['root_q'] <= 1:
            raise ValueError('C3 terminal target or root utility differs')
    return rows


def supervised_rows(root, cfg):
    path = _binding(root, cfg['supervised_manifest'])
    manifest = read(path)
    if manifest['target_source'] != 'teacher_wld':
        raise ValueError('supervision control requires frozen teacher WLD')
    cap = cfg['training']['control_rows_per_domain']
    domains = cfg['training']['domain_batch']
    rng = random.Random(cfg['seed'])
    offsets = {name: sorted(rng.sample(range(manifest['domains'][name]), cap)) for name in domains}
    wanted = {name: set(indices) for name, indices in offsets.items()}
    train, dev = [], []
    for split, target in (('train', train), ('dev', dev)):
        ref = manifest['splits'][split]
        source = _binding(root, {'path': (path.parent / ref['path']).relative_to(root).as_posix(),
                                 'sha256': ref['sha256']})
        counts = defaultdict(int)
        for row in read_jsonl(source):
            if split == 'train':
                name = row['training_domain']
                index = counts[name]
                counts[name] += 1
                if index not in wanted[name]:
                    continue
            verify_observation(row)
            target.append({**row, 'weight': 1.0})
        expected = ref['rows'] if split == 'dev' else cap * len(domains)
        if len(target) != expected or (split == 'train' and dict(counts) != manifest['domains']):
            raise ValueError('supervised control inventory differs')
    return train, dev, {name: [row['id'] for row in train if row['training_domain'] == name] for name in domains}


def group_sampler(rows):
    components = defaultdict(lambda: defaultdict(list))
    for index, row in enumerate(rows):
        game = row.get('game_id', row.get('episode_id'))
        components[row['group_id']][game].append(index)
    return [list(games.values()) for games in components.values()]


def select_positions(rng, pool, count):
    return [rng.choice(rng.choice(rng.choice(pool))) for _ in range(count)]


def batches(rows, config, seed, supervised):
    rng = random.Random(seed)
    if supervised:
        pools = {}
        for domain in config['domain_batch']:
            selected = [index for index, row in enumerate(rows) if row['training_domain'] == domain]
            pools[domain] = (selected, group_sampler([rows[index] for index in selected]))
        plan = [[selected[index] for domain, quota in config['domain_batch'].items()
                 for selected, pool in [pools[domain]] for index in select_positions(rng, pool, quota)]
                for _ in range(config['steps'])]
    else:
        pool = group_sampler(rows)
        plan = [select_positions(rng, pool, config['batch_size']) for _ in range(config['steps'])]
    return torch.tensor(plan, dtype=torch.long)


def losses(logits, wld, root_q=None):
    values = F.log_softmax(logits, dim=1)
    ce = -(wld * values).sum(dim=1).mean()
    if root_q is None:
        return ce, None
    probabilities = values.exp()
    return ce, F.mse_loss(probabilities[:, 0] - probabilities[:, 1], root_q)


def gradient_norm(parameters, gradients=None):
    if gradients is None:
        gradients = [parameter.grad for parameter in parameters]
    return math.sqrt(sum(float(gradient.detach().square().sum()) for gradient in gradients
                         if gradient is not None))


def diagnostics(model, data, root_q):
    inputs, targets, _ = data
    with torch.inference_mode():
        logits = torch.cat([model(*(value[index:index + 128] for value in inputs))
                            for index in range(0, len(targets), 128)])
        ce, mse = losses(logits, targets, root_q)
        probabilities = logits.softmax(1)
        return {'cross_entropy': float(ce), 'search_mse': None if mse is None else float(mse),
                'brier': float((probabilities - targets).square().sum(dim=1).mean()),
                'mean_wld': probabilities.mean(dim=0).tolist()}


def verified_export(path, model, provenance, inputs, rows):
    if not path.exists():
        temporary = path.with_suffix('.json.part')
        if temporary.exists():
            temporary.unlink()
        export_model(temporary, model, provenance)
        temporary.replace(path)
    portable = RelationCPU.load(path)
    if portable.document['provenance'] != provenance:
        raise ValueError('existing export binding changed')
    with torch.inference_mode():
        expected = model(*(value[:len(rows)] for value in inputs)).softmax(1).tolist()
    error = max(abs(a - b) for target, row in zip(expected, rows)
                for a, b in zip(target, portable.predict(row)))
    if error > 1e-5:
        raise ValueError('C3 portable export differs from trained network')
    return error


def train_arm(root, base, condition, model_state, rounds, teacher_dev, selfplay_dev, probe_rows, cfg, binding,
              start_hash, deadline, anchor=None):
    folder = base / condition
    folder.mkdir(exist_ok=True)
    result_path = folder / 'result.json'
    if result_path.exists():
        result = read(result_path)
        if result['binding'] != binding or result['start_weights_sha256'] != start_hash:
            raise ValueError('existing C3 arm belongs to another experiment')
        _binding(root, result['model'])
        _binding(root, result['checkpoint'])
        return result
    batch_plan, data, root_q = rounds
    inputs, targets, _ = data
    spec = {**MODEL_SPEC, 'hidden': cfg.get('default_model_width', MODEL_SPEC['hidden'])}
    model = RelationNetwork(spec, seed=cfg['seed'])
    model.load_state_dict(model_state, strict=True)
    settings = cfg['training']
    optimizer = torch.optim.Adam(model.parameters(), lr=settings['learning_rate'])
    parameters = tuple(model.parameters())
    curve = []
    recent = []
    anchor_recent = []
    checkpoints = sorted(folder.glob('step-*.pt'))
    start = 0
    if checkpoints:
        saved = torch.load(checkpoints[-1], weights_only=True, map_location='cpu')
        if saved['schema'] != 'jungle-c3-checkpoint-v1' or saved['binding'] != binding:
            raise ValueError('C3 checkpoint binding changed')
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        start, curve = saved['step'], saved['curve']
    else:
        curve.append({'step': 0, 'selfplay_dev': diagnostics(model, *selfplay_dev),
                      'teacher_dev': diagnostics(model, teacher_dev, None)})
    started = time.perf_counter()
    for step in range(start + 1, settings['steps'] + 1):
        if time.time() >= deadline:
            raise TimeoutError('C3 training wall-time limit reached')
        indices = batch_plan[step - 1]
        optimizer.zero_grad(set_to_none=True)
        q = None if root_q is None else root_q[indices]
        ce, mse = losses(model(*(values[indices] for values in inputs)), targets[indices], q)
        uses_search = condition in SEARCH_CONDITIONS
        mix = settings['lambda'] if uses_search else 0.0
        loss = (1 - mix) * ce + mix * mse if uses_search else ce
        if step == 1 and uses_search:
            first_gradient = {
                name: gradient_norm(parameters, torch.autograd.grad(part, parameters, retain_graph=True))
                for name, part in (('terminal_ce', ce), ('search_mse', mse))
            }
        if anchor is not None:
            anchor_plan, (anchor_inputs, anchor_targets, _) = anchor
            anchor_indices = anchor_plan[step - 1]
            teacher_ce, _ = losses(model(*(values[anchor_indices] for values in anchor_inputs)),
                                   anchor_targets[anchor_indices])
            fraction = settings['anchor_fraction']
            loss = (1 - fraction) * loss + fraction * teacher_ce
            anchor_recent.append(float(teacher_ce.detach()))
        loss.backward()
        norm = gradient_norm(parameters)
        if not math.isfinite(norm) or not math.isfinite(float(loss.detach())):
            raise ValueError('nonfinite C3 update')
        optimizer.step()
        recent.append((float(ce.detach()), None if mse is None else float(mse.detach()), norm))
        if step % settings['checkpoint_every'] == 0:
            row = {'step': step, 'selfplay_dev': diagnostics(model, *selfplay_dev),
                   'teacher_dev': diagnostics(model, teacher_dev, None),
                   'mean_train_ce': sum(item[0] for item in recent) / len(recent),
                   'mean_train_search_mse': (None if mse is None else
                                             sum(item[1] for item in recent) / len(recent)),
                   'mean_gradient_norm': sum(item[2] for item in recent) / len(recent)}
            if step == settings['checkpoint_every'] and uses_search:
                row['first_step_unweighted_gradient_norms'] = first_gradient
            if anchor_recent:
                row['mean_anchor_ce'] = sum(anchor_recent) / len(anchor_recent)
                anchor_recent.clear()
            curve.append(row)
            path = folder / f'step-{step:06d}.pt'
            temporary = path.with_suffix('.part')
            torch.save({'schema': 'jungle-c3-checkpoint-v1', 'step': step, 'binding': binding,
                        'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'curve': curve}, temporary)
            temporary.replace(path)
            recent.clear()
            print(condition, step, json.dumps(row['selfplay_dev']), flush=True)
    path = folder / f"step-{settings['steps']:06d}.pt"
    export = folder / 'model.json'
    provenance = {**binding, 'weights_sha256': weight_hash(model), 'steps': settings['steps']}
    error = verified_export(export, model, provenance, selfplay_dev[0][0], probe_rows)
    result = {'binding': binding, 'start_weights_sha256': start_hash, 'steps': settings['steps'],
              'model': bound(root, export), 'checkpoint': bound(root, path),
              'portable_max_error': error, 'curve': curve,
              'positions_seen': settings['steps'] * settings['batch_size'],
              'rows_seen': batch_plan.unique().numel(), 'seconds_this_attempt': time.perf_counter() - started}
    if anchor is not None:
        result['anchor_positions_seen'] = anchor[0].numel()
        result['anchor_rows_seen'] = anchor[0].unique().numel()
    _write(result_path, result)
    return result


def train(root, cfg, config_sha):
    base = _path(root, cfg['output'])
    dataset_path = base / 'production/dataset.json'
    manifest = read(dataset_path)
    if manifest['schema'] != 'jungle-c3-terminal-and-search-v1' or not manifest['passed']:
        raise ValueError('verified self-play pool did not pass gates')
    _binding(root, manifest['rollouts'])
    settings = cfg['training']
    expansion = cfg['schema'] == 'jungle-c3-width-expansion-v1'
    spec = {**MODEL_SPEC, 'hidden': cfg.get('default_model_width', MODEL_SPEC['hidden'])}
    torch.set_num_threads(settings['torch_threads'])
    torch.use_deterministic_algorithms(True)
    start_state, start_sha = starting_weights(root, cfg)
    dataset = {split: rl_rows(root, ref) for split, ref in manifest['splits'].items()}
    control, teacher_dev, control_ids = supervised_rows(root, cfg)
    torch_dev = tensors(dataset['dev'], spec)
    selfplay_dev = (torch_dev, torch.tensor([row['root_q'] for row in dataset['dev']]))
    teacher_dev = tensors(teacher_dev, spec)
    selfplay_data = tensors(dataset['train'], spec)
    q = torch.tensor([row['root_q'] for row in dataset['train']])
    control_data = tensors(control, spec)
    total_steps = settings['late_steps'] if expansion else settings['steps']
    shared = batches(dataset['train'], {**settings, 'steps': total_steps}, cfg['seed'], False)
    s_batches = batches(control, settings, cfg['seed'], True)
    anchor_plan = (batches(control, {**settings, 'domain_batch': settings['anchor_batch']}, cfg['seed'] + 1, True)
                   if expansion else None)
    output = base / 'training'
    output.mkdir(exist_ok=True)
    receipt = output / 'run.json'
    identity = {'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
                'config_sha256': config_sha, 'frozen_start': cfg['model'], 'torch': str(torch.__version__),
                'settings': settings, 'positions': bound(root, dataset_path)}
    if receipt.exists():
        state = read(receipt)
        if state['identity'] != identity or state['supervised_row_ids'] != control_ids:
            raise ValueError('frozen training run changed')
    else:
        state = {'identity': identity, 'supervised_row_ids': control_ids,
                 'deadline': time.time() + settings['seconds']}
        _write(receipt, state)
    arms = {}
    conditions = CONDITIONS + ('C3A', 'C3Late') if expansion else CONDITIONS
    for condition in conditions:
        is_control = condition == 'S'
        steps = total_steps if condition == 'C3Late' else settings['steps']
        plan = s_batches if is_control else shared[:steps]
        binding = {**identity, 'condition': condition,
                   'learning_source': cfg['supervised_manifest'] if is_control else manifest['splits']['train'],
                   'objective': 'terminal-ce+root-mse' if condition in SEARCH_CONDITIONS else
                                'teacher-wld-ce' if is_control else 'terminal-ce',
                   'sample_plan_sha256': hashlib.sha256(plan.numpy().tobytes()).hexdigest()}
        anchor = None
        if condition == 'C3A':
            binding['teacher_anchor'] = {'fraction': settings['anchor_fraction'], 'source': cfg['supervised_manifest'],
                                         'sample_plan_sha256': hashlib.sha256(anchor_plan.numpy().tobytes()).hexdigest()}
            anchor = anchor_plan, control_data
        rounds = (plan, control_data, None) if is_control else (plan, selfplay_data, q)
        arm_cfg = {**cfg, 'training': {**settings, 'steps': steps}}
        arms[condition] = train_arm(root, output, condition, start_state, rounds, teacher_dev, selfplay_dev,
                                    dataset['dev'][:32], arm_cfg, binding, start_sha, state['deadline'], anchor)
    if arms['C1']['binding']['sample_plan_sha256'] != arms['C3']['binding']['sample_plan_sha256']:
        raise ValueError('C1/C3 sample plans differ')
    report = {'passed': True, 'initial_model': cfg['model'], 'initial_weights_sha256': start_sha,
              'arms': {name: {'result': bound(root, output / name / 'result.json'),
                             'model': arm['model'], 'portable_max_error': arm['portable_max_error'],
                             'last': arm['curve'][-1]} for name, arm in arms.items()}}
    if expansion:
        if arms['C3A']['binding']['sample_plan_sha256'] != arms['C3']['binding']['sample_plan_sha256']:
            raise ValueError('H512 anchor arm uses a different self-play sample plan')
        early = torch.load(_binding(root, arms['C3']['checkpoint']), weights_only=True, map_location='cpu')
        early_in_late = torch.load(output / 'C3Late' / f"step-{settings['steps']:06d}.pt",
                                   weights_only=True, map_location='cpu')
        if (early['step'] != early_in_late['step']
                or not all(torch.equal(value, early_in_late['model'][name])
                           for name, value in early['model'].items())):
            raise ValueError('H512 C3 early/late replay diverged before the early checkpoint')
        report['baseline'] = cfg['model']
        report['early_and_late_trace_equal_at_512'] = True
        report['historical_early'] = historical_early(root, output, cfg, dataset['dev'][:32])
    _write(output / 'result.json', report)
    return report


def historical_early(root, output, cfg, rows):
    historical = cfg['historical_h128']
    path = _binding(root, historical['early_checkpoint'])
    # The previous local run serialized the version string as a TorchVersion.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        ckpt = torch.load(path, weights_only=True, map_location='cpu')
    prior = read(_binding(root, historical['run']))
    _binding(root, historical['late'])
    if (ckpt['schema'] != 'jungle-c3-checkpoint-v1' or ckpt['step'] != 512
            or ckpt['binding'] != prior['binding'] or prior['model'] != historical['late']
            or ckpt['binding']['frozen_start'] != historical['baseline']):
        raise ValueError('the historical H128 early checkpoint differs from the original run')
    model = RelationNetwork(MODEL_SPEC, seed=cfg['seed'])
    model.load_state_dict(ckpt['model'], strict=True)
    path = output / 'r128-c3-step-000512.json'
    provenance = {**ckpt['binding'], 'source_checkpoint': historical['early_checkpoint'],
                  'weights_sha256': weight_hash(model), 'steps': ckpt['step']}
    verified_export(path, model, provenance, tensors(rows, MODEL_SPEC)[0], rows)
    return bound(root, path)
