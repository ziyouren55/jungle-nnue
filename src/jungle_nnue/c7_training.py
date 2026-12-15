"""Matched father/child value training and a same-forward supervision control."""
from collections import Counter, defaultdict
import csv
import math
import random
from statistics import median
import subprocess
import time

import torch
from torch.nn import functional as F

from .c3_rollouts import MODEL_SPEC, bound, read
from .c3_training import batches, gradient_norm, losses, read_jsonl, starting_weights, supervised_rows, verified_export
from .c4_training import gradients, hash_plan, save_checkpoint, scores
from .engine.context import observation
from .engine.rules import Position
from .pikafish_transfer.relation_model import RelationNetwork, batch, tensors
from .restart_matches import _binding, _write
from .value_training import weight_hash

CHECKPOINTS = (0, 32, 64, 128, 256)
CONTRASTS = ('R0', 'A1', 'A2', 'A3')
SUPERVISOR = 'S-forward'


def root_tensors(rows, spec):
    records = [{**observation(Position.from_dict(row['state'])), 'target_wld': row['z'], 'weight': 1.}
               for row in rows]
    return tensors(records, spec), records


class CandidateData:
    def __init__(self, rows, spec):
        self.groups_and_phases = [(row['group_id'], min(row['state']['ply'] // 50, 3)) for row in rows]
        size = (len(rows), 4)
        self.ids = torch.full(size, -1, dtype=torch.long)
        self.constants = torch.zeros(size)
        self.present = torch.zeros(size, dtype=torch.bool)
        self.targets = {budget: torch.zeros(size) for budget in ('768', '6144')}
        self.order = torch.zeros((len(rows), 4, 4), dtype=torch.bool)
        states = []
        for index, row in enumerate(rows):
            for child_index, child in enumerate(row['children']):
                address = index, child_index
                self.present[address] = True
                for budget, truth in self.targets.items():
                    truth[address] = child['search'][budget]['q']
                if child['terminal'] is not None:
                    self.constants[address] = self.targets['6144'][address]
                else:
                    self.ids[address] = len(states)
                    states.append(observation(Position.from_dict(child['state'])))
            for pair in row['pairs']:
                if pair['use']:
                    self.order[index, pair['better'], pair['worse']] = True
        self.inputs = batch(states, spec)

    def predict(self, model, roots):
        child_ids = self.ids[roots]
        live = child_ids >= 0
        utility_rows = self.constants[roots].clone()
        if live.any():
            logits = model(*(tensor[child_ids[live]] for tensor in self.inputs))
            probabilities = logits.softmax(dim=1)
            utility_rows[live] = probabilities[:, 1] - probabilities[:, 0]
        return utility_rows, live

    def terms(self, model, roots, budget, tau, ranked):
        utility_rows, live = self.predict(model, roots)
        squared = (utility_rows - self.targets[budget][roots]).square().masked_fill(~live, 0)
        value = (squared.sum(dim=1) / live.sum(dim=1).clamp_min(1)).mean()
        components = {'value': value}
        if ranked:
            mask = self.order[roots]
            margins = utility_rows[:, :, None] - utility_rows[:, None, :]
            penalties = F.softplus(-margins / tau).masked_fill(~mask, 0)
            components['ranking'] = (penalties.sum((1, 2)) / mask.sum((1, 2)).clamp_min(1)).mean()
        return components

    @torch.inference_mode()
    def validation(self, model, delta):
        count = len(self.groups_and_phases)
        utility = torch.cat([self.predict(model, torch.arange(i, min(i + 32, count)))[0]
                             for i in range(0, count, 32)])
        live = self.ids >= 0
        prediction = utility.masked_fill(~self.present, -2)
        selected = prediction.argmax(dim=1, keepdim=True)
        report = {}
        for budget, raw in self.targets.items():
            target = raw.masked_fill(~self.present, -2)
            regret = target.max(dim=1).values - target.gather(1, selected).squeeze(1)
            by_group = defaultdict(list)
            by_phase = defaultdict(list)
            for (group, phase), difference in zip(self.groups_and_phases, regret.tolist()):
                by_group[group].append(difference)
                by_phase[phase].append(difference)
            rng = random.Random(8629)
            samples = list(by_group.values())
            boots = []
            for _ in range(1000):
                sample = [v for group in rng.choices(samples, k=len(samples)) for v in group]
                boots.append(sum(sample)/len(sample))
            boots.sort()
            report[budget] = {'mse': float((utility[live]-target[live]).square().mean()),
                              'top1_within_delta': float((regret <= delta).float().mean()),
                              'mean_regret': float(regret.mean()),
                              'regret_opening_group_interval_95': [boots[25], boots[974]],
                              'phase_regret': {str(k):sum(x)/len(x) for k,x in by_phase.items()}}
        margins = utility[:, :, None] - utility[:, None, :]
        judged = margins[self.order]
        report['confident_deep_pairs'] = {'count': len(judged),
                                           'order_accuracy': float((judged > 0).float().mean()) if len(judged) else None}
        return report


def sampler(rows, candidates, teacher, parent, cfg, seed):
    rng = random.Random(seed)
    flattened = []
    count = cfg['steps'] * cfg['root_batch']
    while len(flattened) < count:
        epoch = list(range(len(rows)))
        rng.shuffle(epoch)
        flattened.extend(epoch)
    flat = flattened[:count]
    exposures = Counter(flat)
    if max(exposures.values()) > cfg['exposure_cap']:
        raise ValueError('C7 common root exposure cap was exceeded')
    root_indices = torch.tensor(flat, dtype=torch.long).reshape(cfg['steps'], cfg['root_batch'])
    settings = parent['training']
    anchor = batches(teacher, {**settings, 'domain_batch': settings['anchor_batch']}, seed + 1, True)[:cfg['steps']]
    forwards = (candidates.ids[root_indices] >= 0).sum((1, 2)).tolist()
    # Draw both domains in advance. Match the per-step total and approximate the 3:1 source mix.
    domain_plans = {}
    for domain in settings['domain_batch']:
        domain_plans[domain] = batches(teacher, {**settings, 'steps':cfg['steps'], 'domain_batch':{domain:80}},
                                      seed + 102 + len(domain_plans), True)
    controls = []
    for index, n in enumerate(forwards):
        total = n+anchor.shape[1]
        brainking = round(.75*total)
        controls.append(torch.cat((domain_plans['brainking'][index][:brainking],
                                   domain_plans['npz_restart'][index][:total-brainking])))
    return root_indices, anchor, controls, {
        'indices':root_indices.tolist(), 'anchor':anchor.tolist(),
        'control':[v.tolist() for v in controls], 'forwards_per_step':forwards,
        'root_ids':[r['id'] for r in rows], 'teacher_row_ids':[r['id'] for r in teacher],
        'sha256':{'roots':hash_plan(root_indices),'anchor':hash_plan(anchor)},
        'root_exposure':{rows[i]['id']: exposures[i] for i in exposures},
        'candidate_exposure':{rows[i]['id']:{str(child['move']):exposures[i] for child in rows[i]['children']}
                              for i in exposures},
        'game_exposure':dict(Counter(rows[i]['game_id'] for i in flat)),
        'wdl_exposure':dict(Counter('WLD'[rows[i]['z'].index(1)] for i in flat)),
        'max_root_exposure': max(exposures.values()),
    }


def calibrate(model, data, root_indices, cfg):
    measured = []
    ratios = []
    for index in range(0, len(root_indices), len(root_indices)//16):
        terms = data.terms(model, root_indices[index], '6144', cfg['tau'], True)
        parts = gradients(terms, dict.fromkeys(terms, 1.), tuple(model.parameters()))
        measured.append({'index':index, 'parts':parts})
        if parts['ranking']['unweighted'] > 0 and parts['value']['unweighted'] > 0:
            ratios.append(parts['value']['unweighted']/parts['ranking']['unweighted'])
    if not ratios:
        raise ValueError('C7 probe found no learnable confident pairs')
    ratio = .5*median(ratios)
    beta = max(.05, min(.8, ratio/(1+ratio)))
    weighted = [beta/(1-beta)/r for r in ratios]
    return {'beta':beta,'weighted_rank_over_value_median':median(weighted), 'probe':measured}


def terms_for(name, model, roots, old, controls, candidate_data, step, beta, cfg):
    root_data, root_q, root_indices = roots
    _, anchor, teacher = controls
    old_x, old_wld, _ = old
    old_ids = teacher[step] if name == SUPERVISOR else anchor[step]
    teacher_loss = losses(model(*(x[old_ids] for x in old_x)), old_wld[old_ids])[0]
    if name == SUPERVISOR:
        return {'teacher': teacher_loss}, {'teacher': 1.}
    ids = root_indices[step]
    if name == 'R0':
        inputs, wld, _ = root_data
        _, value = losses(model(*(x[ids] for x in inputs)), wld[ids], root_q[ids])
        terms = {'value':value}
    else:
        terms = candidate_data.terms(model, ids, '768' if name == 'A1' else '6144', cfg['tau'], name == 'A3')
    terms['teacher'] = teacher_loss
    weights = {'teacher':.15, 'value':.85*(1.-beta) if name == 'A3' else .85}
    if name == 'A3':
        weights['ranking'] = .85*beta
    return terms, weights


def train_arm(root, folder, name, initial, identity, cfg, spec, roots, old, plans, candidates, held, beta, deadline):
    started = time.time()
    folder.mkdir(parents=True, exist_ok=True)
    result_path = folder/'result.json'
    if result_path.exists():
        cached = read(result_path)
        if cached['binding'] != identity:
            raise ValueError('C7 existing model identity changed')
        for ref in [cached['model'], *cached['checkpoints']]:
            _binding(root, ref)
        return cached
    model = RelationNetwork(spec, seed=identity['seed'])
    model.load_state_dict(initial, strict=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
    params = tuple(model.parameters())
    dev, dev_q, dev_children, old_dev, dev_rows = held
    initial_norm = math.sqrt(sum(float(w.square().sum()) for w in initial.values()))

    def evaluate(step):
        drift = math.sqrt(sum(float((p-initial[key]).square().sum()) for key,p in model.state_dict().items()))
        return {'step':step, 'dev_parent':scores(model, dev, dev_q),
                'dev_candidate':dev_children.validation(model, cfg['delta']),
                'dev_teacher':scores(model, old_dev, None), 'relative_parameter_drift':drift/initial_norm}

    curve, trace, window = [], [], []
    last = sorted(folder.glob('step-*.pt'))
    step = 0
    if last:
        state = torch.load(last[-1], map_location='cpu', weights_only=True)
        if state['binding'] != identity:
            raise ValueError('C7 restored checkpoint does not match frozen inputs')
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        torch.random.set_rng_state(state['torch_rng'])
        step, curve, trace, window = state['step'], state['curve'], state['gradient'], state['window']
    else:
        curve.append(evaluate(0))
        save_checkpoint(folder, model, optimizer, 0, identity, curve, trace, window, root)
    for number in range(step+1, cfg['steps']+1):
        if time.time() >= deadline:
            raise TimeoutError(f'C7 training wall-time cap reached in {name}')
        optimizer.zero_grad(set_to_none=True)
        terms, weights = terms_for(name, model, roots, old, plans, candidates, number-1, beta, cfg)
        total = sum(terms[key]*weight for key,weight in weights.items())
        if number in (1, *CHECKPOINTS[1:]):
            trace.append({'step':number, 'parts':gradients(terms, weights, params),
                          'output':gradients(terms, weights, tuple(model.fc2.parameters()))})
        total.backward()
        norm = gradient_norm(params)
        if not math.isfinite(norm) or not math.isfinite(float(total.detach())):
            raise ValueError('C7 nonfinite training update')
        optimizer.step()
        window.append({'loss':float(total.detach()), 'gradient_norm':norm, 'step':number,
                       **{key:float(value.detach()) for key,value in terms.items()}})
        if number in CHECKPOINTS:
            row = evaluate(number)
            row['window'] = {key:sum(batch_i[key] for batch_i in window)/len(window)
                             for key in window[0] if key != 'step'}
            window.clear()
            curve.append(row)
            save_checkpoint(folder, model, optimizer, number, identity, curve, trace, window, root)
            print('C7', name, number, 'dev regret', row['dev_candidate']['6144']['mean_regret'], flush=True)
    with (folder/'curves.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('step','deep_mse','deep_top1_within_delta','deep_regret','dev_parent_ce','dev_teacher_ce','drift'))
        for row in curve:
            deep = row['dev_candidate']['6144']
            writer.writerow((row['step'], deep['mse'], deep['top1_within_delta'], deep['mean_regret'],
                             row['dev_parent']['ce'],row['dev_teacher']['ce'],row['relative_parameter_drift']))
    export = folder/'model.json'
    weights = weight_hash(model)
    portable_error = verified_export(export, model, {**identity,'steps':cfg['steps'],'weights_sha256':weights},
                                     dev[0], dev_rows[:32])
    result = {'binding':identity, 'curve':curve, 'gradients':trace, 'portable_max_error':portable_error,
              'model':bound(root, export), 'weights_sha256':weights, 'seconds_this_attempt':time.time()-started,
              'checkpoints':[bound(root,folder/f'step-{n:06d}.pt') for n in CHECKPOINTS]}
    _write(result_path, result)
    return result


def train(root, base, cfg, run, config, *, seed=None, names=(*CONTRASTS, SUPERVISOR)):
    out = base/'training' if seed is None else base/f'training-seed-{seed}'
    out.mkdir(parents=True, exist_ok=True)
    label_ref = bound(root,base/'labels/full.json')
    label_info = read(_binding(root, label_ref))
    rows = [row for row in read_jsonl(_binding(root,label_info['rows'])) if row['id'] not in label_info['excluded']]
    training = [r for r in rows if r['split'] == 'train']
    development = [r for r in rows if r['split'] == 'dev']
    spec = {**MODEL_SPEC,'hidden':512}
    c6 = read(_binding(root,cfg['c6_config']))
    parent = read(_binding(root,c6['parent']))
    old, old_dev, teacher_ids = supervised_rows(root,parent)
    p = cfg['seed'] if seed is None else seed
    torch.set_num_threads(parent['training']['torch_threads'])
    torch.use_deterministic_algorithms(True)
    model_state, initial = starting_weights(root,parent)
    candidates = CandidateData(training,spec)
    held_candidates = CandidateData(development,spec)
    roots,_ = root_tensors(training,spec)
    root_q = torch.tensor([r['search']['6144']['q'] for r in training],dtype=torch.float32)
    dev, dev_rows = root_tensors(development,spec)
    dev_q = torch.tensor([r['search']['6144']['q'] for r in development],dtype=torch.float32)
    plan, anchor, supervised, manifest = sampler(training,candidates,old,parent,cfg,p)
    historical = read(_binding(root,cfg['c6_training']))
    if seed is None:
        history = read(_binding(root,historical['binding']['sampler']))
        expected = history['anchor'][:cfg['steps']]
        if anchor.tolist()!=expected:
            raise ValueError('C7 12/4 anchor differs from C5/C6')
    _write(out/'sampler.json',{**manifest,'teacher_subpool':teacher_ids})
    probe = RelationNetwork(spec,seed=p)
    probe.load_state_dict(model_state,strict=True)
    result = calibrate(probe,candidates,plan,cfg)
    if seed is not None:
        result['frozen_beta_from_first_seed'] = read(base/'training/gradient-probe.json')['beta']
    beta = result.get('frozen_beta_from_first_seed', result['beta'])
    _write(out/'gradient-probe.json',result)
    build = subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
    receipt = {'config':bound(root,config),'git':build,'labels':label_ref,'sampler':bound(root,out/'sampler.json'),
               'probe':bound(root,out/'gradient-probe.json'),'start_sha256':initial,'seed':p,
               'checkpoint_format':'pytorch_adam_fp32','torch':str(torch.__version__),'device':'cpu'}
    held = (dev,dev_q,held_candidates,tensors(old_dev,spec),dev_rows)
    players, arms = {'H0':parent['model'],'S-80-256':historical['players']['S-80-C6']}, {}
    deadline = run['deadline'] - cfg['confirmation_reserve_seconds']
    teacher = tensors(old,spec)
    for name in names:
        n = (sum(manifest['forwards_per_step']) if name != 'R0' else plan.numel())
        total = n+anchor.numel()
        model = train_arm(root,out/name,name,model_state,{**receipt,'arm':name,'input_forwards':total},
                          cfg,spec,(roots,root_q,plan),teacher,(plan,anchor,supervised),candidates,held,beta,deadline)
        players[name] = model['model']
        arms[name] = bound(root,out/name/'result.json')
    report = {'passed':True,'players':players,'arms':arms,'binding':receipt,'rank_beta':beta}
    _write(out/'result.json',report)
    return report
