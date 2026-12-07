"""Train F1 and PT relation-v3 value models with CPU or CUDA."""

from collections import defaultdict
import argparse
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import time

import torch

from .data.development import sha256_file
from .data.standard_training_inputs import load
from .features import FEATURE_SCHEMA
from .inference import CPUModel
from .model import F1Network
from .pikafish_transfer import relation_model, relations_v3
from .training import equal_group_weights, export_model, metrics, tensors, weighted_loss, write_json

CHECKPOINT = 'jungle-f1-value-learner-checkpoint-v1'
CONFIG = 'jungle-f1-value-training-v1'
RELATION_CHECKPOINT = 'jungle-relation-value-learner-checkpoint-v1'
RELATION_CONFIG = 'jungle-relation-value-training-v1'
PORTABLE_TOLERANCE = 1e-5


def device_for(name):
    device = torch.device(name)
    if device.type == 'cuda':
        index = 0 if device.index is None else device.index
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise ValueError(f'CUDA device {name} is unavailable in this process.')
        return torch.device('cuda', index)
    return device


class ValueLearner:
    """Update on an observation, W/L/D distribution and weight from any data source."""

    def __init__(self, model, device, learning_rate):
        self.device = device
        self.model = model.to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)

    def train_batch(self, inputs, targets, weights):
        inputs = tuple(value.to(self.device) for value in inputs)
        targets = targets.to(self.device)
        weights = weights.to(self.device)
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        loss = weighted_loss(self.model(*inputs), targets, weights, batch_mean=True)
        loss_value = float(loss.detach())
        if not math.isfinite(loss_value):
            raise ValueError('nonfinite training loss')
        loss.backward()
        self.optimizer.step()
        return loss_value

    def probabilities(self, inputs, *, batch_size):
        self.model.eval()
        with torch.inference_mode():
            return torch.cat([
                self.model(*(value[start:start + batch_size].to(self.device) for value in inputs)).softmax(1).cpu()
                for start in range(0, len(inputs[0]), batch_size)
            ])


def bounded_rows(rows, limit, seed):
    """Select complete components for a small run. Zero means use the full split."""
    if not limit or len(rows) <= limit:
        return rows
    groups = defaultdict(list)
    for row in rows:
        groups[row['group_id']].append(row)
    selected = []
    for group in sorted(groups, key=lambda g: hashlib.sha256(f'{seed}:{g}'.encode()).digest()):
        members = groups[group]
        if len(selected) + len(members) <= limit:
            selected.extend(members)
        if len(selected) == limit:
            break
    if not selected:
        raise ValueError('No complete component fits the requested subset size.')
    return selected


def training_domains(rows, weights, quotas):
    row_indices = {name: [] for name in quotas}
    group_domains = {}
    for index, row in enumerate(rows):
        name, group = row.get('training_domain'), row['group_id']
        if name not in quotas or group_domains.setdefault(group, name) != name:
            raise ValueError('Training domains must be declared and have disjoint components.')
        row_indices[name].append(index)
    pools = []
    for name, indices in row_indices.items():
        if not indices:
            raise ValueError(f'Training domain is empty: {name}')
        ids = torch.tensor(indices, dtype=torch.long)
        weights[ids] = equal_group_weights(weights[ids], [rows[i]['group_id'] for i in indices])
        pools.append((ids, quotas[name]))
    return pools, {name: len(indices) for name, indices in row_indices.items()}


def weight_hash(model):
    digest = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        digest.update(key.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def checkpoint_schema(binding):
    return RELATION_CHECKPOINT if 'relation_spec' in binding else CHECKPOINT


def save_checkpoint(path, learner, binding, steps, shuffle, selection=None):
    temporary = path.with_suffix('.tmp')
    checkpoint = {'schema': checkpoint_schema(binding), 'binding': binding, 'steps': steps,
                  'model': learner.model.state_dict(), 'optimizer': learner.optimizer.state_dict(),
                  'shuffle_state': shuffle.get_state()}
    if selection is not None:
        checkpoint['development_selection'] = selection
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def restore(path, learner, binding, shuffle):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['schema'] != checkpoint_schema(binding) or checkpoint['binding'] != binding:
        raise ValueError('Checkpoint is from a different dataset, configuration, code or device.')
    learner.model.load_state_dict(checkpoint['model'], strict=True)
    learner.optimizer.load_state_dict(checkpoint['optimizer'])
    shuffle.set_state(checkpoint['shuffle_state'])
    return checkpoint['steps'], checkpoint.get('development_selection')


def import_weights(path, model, binding):
    """Start a new optimizer from a matching value model checkpoint."""
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if (checkpoint.get('schema') != checkpoint_schema(binding)
            or checkpoint['binding'].get('relation_spec') != binding.get('relation_spec')):
        raise ValueError('Warm start requires a checkpoint with a matching value model specification.')
    model.load_state_dict(checkpoint['model'], strict=True)


def frozen_revision(root):
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=root, text=True).strip()

    if git('status', '--porcelain'):
        raise ValueError('Run with frozen code in a clean checkout.')
    return git('rev-parse', 'HEAD')


def read_config(path):
    cfg = json.loads(path.read_text())
    ranges = {'hidden': (1, 4096), 'seed': (0, 2**32 - 1), 'threads': (1, 64),
              'batch_size': (1, 8192), 'train_limit': (0, 1000000),
              'dev_limit': (0, 1000000), 'checkpoint_every': (1, 100000)}
    fields = set(ranges) | {'schema', 'learning_rate'}
    if cfg.get('schema') == RELATION_CONFIG:
        fields.add('mode')
        if 'evaluation_steps' in cfg:
            fields.add('evaluation_steps')
        if 'domain_batch' in cfg:
            fields.add('domain_batch')
    if (cfg.get('schema') not in (CONFIG, RELATION_CONFIG) or set(cfg) != fields or
            any(type(cfg[k]) is not int or not low <= cfg[k] <= high for k, (low, high) in ranges.items()) or
            type(cfg['learning_rate']) not in (int, float) or not 0 < cfg['learning_rate'] < 1):
        raise ValueError('Invalid value training configuration.')
    if 'evaluation_steps' in fields:
        points = cfg['evaluation_steps']
        if (not isinstance(points, list) or not points or any(type(step) is not int for step in points)
                or points[0] != 0 or points != sorted(set(points))):
            raise ValueError('Development evaluation steps must increase strictly from step 0.')
    if 'domain_batch' in fields:
        quotas = cfg['domain_batch']
        if (not isinstance(quotas, dict) or len(quotas) < 2
                or any(not key or type(count) is not int or count < 1 for key, count in quotas.items())
                or sum(quotas.values()) != cfg['batch_size']):
            raise ValueError('Domain quotas must be positive and add up to the batch size.')
    return cfg


def train(root, config_path, manifest_path, output, *, name, steps, resume=None, warm_start=None):
    if output.exists() or steps <= 0 or (resume and warm_start):
        raise ValueError('Use a new output directory, positive step target, and at most one checkpoint input.')
    revision = frozen_revision(root)
    cfg = read_config(config_path)
    relation_spec = None
    if cfg['schema'] == RELATION_CONFIG:
        relation_spec = relations_v3.validate_spec({'hidden': cfg['hidden'], 'mode': cfg['mode'], 'mirror': True})
    manifest_raw = manifest_path.read_bytes()
    manifest = json.loads(manifest_raw)
    started = time.perf_counter()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(cfg['threads'])
    device = device_for(name)
    runtime = {'device': name, 'torch': str(torch.__version__), 'cuda': torch.version.cuda,
               'python': platform.python_version(), 'platform': platform.platform(),
               'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None}
    binding = {'revision': revision, 'config_sha256': sha256_file(config_path),
               'dataset_sha256': hashlib.sha256(manifest_raw).hexdigest(), 'feature_schema': FEATURE_SCHEMA,
               'target_source': manifest.get('target_source'), 'runtime': runtime}
    torch.manual_seed(cfg['seed'])
    if relation_spec is None:
        model = F1Network(cfg['hidden'])
        encode_rows, export_portable, portable_type = tensors, export_model, CPUModel
        result_schema = 'jungle-f1-value-training-result-v1'
    else:
        binding.update(feature_schema=relations_v3.FEATURE_SCHEMA, relation_spec=relation_spec)
        model = relation_model.RelationNetwork(relation_spec, seed=cfg['seed'])
        encode_rows = partial(relation_model.tensors, spec=relation_spec)
        export_portable, portable_type = relation_model.export_model, relation_model.RelationCPU
        result_schema = 'jungle-relation-value-training-result-v1'
    rows = load(manifest_path.parent, manifest)
    for split in ('train', 'dev'):
        rows[split] = bounded_rows(rows[split], cfg[split + '_limit'], cfg['seed'])
    train_inputs, targets, weights = encode_rows(rows['train'])
    domain_counts = None
    if 'domain_batch' in cfg:
        pools, domain_counts = training_domains(rows['train'], weights, cfg['domain_batch'])
    else:
        weights = equal_group_weights(weights, [row['group_id'] for row in rows['train']])
    dev_inputs, dev_targets, dev_weights = encode_rows(rows['dev'])

    if warm_start:
        import_weights(warm_start, model, binding)
    learner = ValueLearner(model, device, cfg['learning_rate'])
    shuffle = torch.Generator(device='cpu').manual_seed(cfg['seed'])
    evaluation_steps = set(cfg.get('evaluation_steps', []))
    start_step, selection = restore(resume, learner, binding, shuffle) if resume else (0, None)
    if evaluation_steps and not resume:
        selection = {'curve': [], 'best': None}
    if evaluation_steps and selection is None:
        raise ValueError('Checkpoint lacks the development history for this configuration.')
    if start_step > steps or (start_step == steps and not evaluation_steps):
        raise ValueError('Step target has already been reached by the input checkpoint.')
    output.mkdir(parents=True, exist_ok=False)
    checkpoint_path = output / 'checkpoint.pt'
    start_weights = weight_hash(model)
    probe = tuple(value[:32] for value in dev_inputs)
    initial_probabilities = learner.probabilities(probe, batch_size=32).tolist()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)

    prepare_seconds = time.perf_counter() - started
    first_loss = last_loss = None
    checkpoint_seconds = 0.0
    group_ids = [row['group_id'] for row in rows['dev']]

    def score_development():
        probabilities = learner.probabilities(dev_inputs, batch_size=cfg['batch_size'])
        return probabilities, metrics(probabilities, dev_targets, dev_weights, group_ids)

    def observe(step):
        _, scores = score_development()
        score = scores['equal_group_cross_entropy']
        if not math.isfinite(score):
            raise ValueError('Nonfinite development cross-entropy.')
        selection['curve'].append({'step': step, 'development': scores})
        if selection['best'] is None or score < selection['best']['score']:
            selection['best'] = {'step': step, 'score': score,
                                 'model': {key: value.detach().to('cpu', copy=True)
                                           for key, value in model.state_dict().items()}}
        print(f'[development] step {step}, component-equal CE {score:.8f}', flush=True)

    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    training_start = time.perf_counter()
    if evaluation_steps and not resume:
        observe(0)
    if start_step == steps:
        save_checkpoint(checkpoint_path, learner, binding, steps, shuffle, selection)
    for step in range(start_step + 1, steps + 1):
        if domain_counts is None:
            indices = torch.randint(len(targets), (cfg['batch_size'],), generator=shuffle)
        else:
            indices = torch.cat([ids[torch.randint(len(ids), (count,), generator=shuffle)] for ids, count in pools])
        last_loss = learner.train_batch(tuple(value[indices] for value in train_inputs), targets[indices], weights[indices])
        if first_loss is None:
            first_loss = last_loss
        if step in evaluation_steps:
            observe(step)
        if step % cfg['checkpoint_every'] == 0 or step in evaluation_steps or step == steps:
            tick = time.perf_counter()
            save_checkpoint(checkpoint_path, learner, binding, step, shuffle, selection)
            checkpoint_seconds += time.perf_counter() - tick
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    train_seconds = time.perf_counter() - training_start

    probabilities, validation = score_development()
    terminal_weights = weight_hash(model)
    portable_path = output / 'model.json'

    def export_checked(path, model_step, digest, expected):
        export_portable(path, model, {**binding, 'steps': model_step, 'weights_sha256': digest})
        portable = portable_type.load(path)
        delta = max(abs(a - b) for row, values in zip(rows['dev'][:32], expected[:32].tolist())
                    for a, b in zip(portable.predict(row), values))
        if not math.isfinite(delta) or delta > PORTABLE_TOLERANCE:
            raise ValueError('CPU export differs from PyTorch predictions.')
        return delta

    portable_delta = export_checked(portable_path, steps, terminal_weights, probabilities)
    updated_steps = steps - start_step
    result = {
        'schema': result_schema, 'binding': binding,
        'start_step': start_step, 'completed_steps': steps,
        'subset_rows': {split: len(rows[split]) for split in ('train', 'dev')},
        'subset_components': {split: len({r['group_id'] for r in rows[split]}) for split in ('train', 'dev')},
        'start_weights_sha256': start_weights, 'final_weights_sha256': terminal_weights,
        'initial_probe_wld': initial_probabilities, 'final_probe_wld': probabilities[:32].tolist(),
        'first_loss': first_loss, 'last_loss': last_loss, 'development': validation,
        'prepare_seconds': prepare_seconds, 'training_seconds': train_seconds,
        'checkpoint_seconds': checkpoint_seconds,
        'positions_per_second_excluding_checkpoints': updated_steps * cfg['batch_size'] / max(train_seconds - checkpoint_seconds, 1e-9),
        'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
        'portable_probability_max_delta': portable_delta,
        'resume_checkpoint_sha256': sha256_file(resume) if resume else None,
        'warm_start_checkpoint_sha256': sha256_file(warm_start) if warm_start else None,
        'checkpoint_sha256': sha256_file(checkpoint_path), 'portable_model_sha256': sha256_file(portable_path),
        'elapsed_seconds': time.perf_counter() - started,
    }
    if selection is not None:
        best = selection['best']
        model.load_state_dict(best['model'], strict=True)
        best_probabilities, best_scores = score_development()
        if best_scores['equal_group_cross_entropy'] != best['score']:
            raise ValueError('Selected development score differs when replayed.')
        selected_path = output / 'selected-model.json'
        selected_weights = weight_hash(model)
        delta = export_checked(selected_path, best['step'], selected_weights, best_probabilities)
        result['development_curve'] = selection['curve']
        result['selected'] = {'step': best['step'], 'weights_sha256': selected_weights,
                              'development': best_scores, 'model': selected_path.name,
                              'model_sha256': sha256_file(selected_path), 'portable_probability_max_delta': delta}
        result['elapsed_seconds'] = time.perf_counter() - started
    if domain_counts is not None:
        result['training_domains'] = {name: {'rows': count, 'each_batch': cfg['domain_batch'][name]}
                                      for name, count in domain_counts.items()}
    write_json(output / 'result.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda:0'), required=True)
    parser.add_argument('--steps', type=int, required=True, help='Total step target, including resumed steps')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--warm-start', type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    result = train(root, args.config, args.manifest, args.output, name=args.device, steps=args.steps,
                   resume=args.resume, warm_start=args.warm_start)
    keys = ('completed_steps', 'subset_rows', 'training_seconds', 'positions_per_second_excluding_checkpoints',
            'portable_probability_max_delta', 'peak_cuda_allocated_bytes')
    print(json.dumps({key: result[key] for key in keys}, indent=2))
