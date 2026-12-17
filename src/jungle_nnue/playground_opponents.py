"""Frozen local opponents; native work happens only on explicit AI turns."""
import json
import time
import uuid
import hashlib
import subprocess

from .capacity_restart_matches import WideF1Evaluator
from .data.development import sha256_file
from .data.standard_teacher import assets
from .data.teacher_session import TeacherSession
from .dandelion_matches import request_for
from .engine.misty_match_experiment import long_players
from .engine.native_misty import Misty
from .leaf_transfer_matches import FastEvaluator
from .pikafish_transfer.relation_evaluator import RelationFastEvaluator
from .restart_matches import _binding, _write

MIXED_TERRA_H512 = 'mixed-terra-h512'
LABELS = {'P-H128-R10-seed1729': 'P · H128 · 旧一万',
          'F1-H512-R10-seed1729': '宽 F1 · H512 · 旧一万'}
for architecture, label in (('P-H128', 'P · H128'), ('PT-H128', 'PT · H128'),
                            ('F1-H64', '小 F1 · H64'), ('F1-H512', '宽 F1 · H512')):
    for pool, size in (('C10', '一万'), ('C100', '十万')):
        LABELS[f'{architecture}-{pool}-L-seed1729'] = f'{label} · CUDA{size}'
LABELS[MIXED_TERRA_H512] = 'PT-Terra-H512 · BrainKing＋NPZ 混合版'
M1_TERRA = 'm1-terra-h512'
LABELS[M1_TERRA] = 'PT-Terra-H512 · M1 G8-L（研究版）'
LABELS.update({'Dandelion-V201-root64': 'Dandelion · V201 · root64',
               'Misty-D1': 'Misty · 1 层', 'Misty-D2': 'Misty · 2 层',
               'Misty-D4': 'Misty · 4 层', 'Misty-T100': 'Misty · 100 毫秒'})
NATIVE = {name for name in LABELS if name.startswith(('Dandelion-', 'Misty-'))}


def mixed_terra_h512_player(root):
    item = json.loads((root / 'configs/playground/mixed-terra-h512-v1.json').read_text())
    path = _binding(root, item['training_verification'])
    receipt = json.loads(path.read_text())
    selected = receipt['models']['terra-h512']
    if (receipt['passed'] is not True or receipt['revision'] != item['binding']['revision']
            or selected['selected_step'] != item['binding']['steps']
            or selected['selected_model_sha256'] != item['sha256']
            or (path.parent / selected['selected_model']).relative_to(root).as_posix() != item['path']):
        raise ValueError('PT-Terra-H512 混合版与训练核验记录不一致')
    return item


def frozen_teacher_root(root, built):
    """Keep old native source binding intact across later CUDA bridge changes."""
    revision = 'cae188eba8d2d7259d17a02ab769ce3bd83a11be'
    workspace = hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:12]
    target = root / 'artifacts/runs/playground/native-runtime' / ('dandelion-v201-' + workspace)
    target.mkdir(parents=True, exist_ok=True)
    for path, expected in built['code_sha256'].items():
        payload = subprocess.check_output(['git', 'show', revision + ':' + path], cwd=root)
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError('Dandelion 历史源码与本机构建不一致：' + path)
        dest = target / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if dest.read_bytes() != payload:
                raise ValueError('Dandelion 本机冻结源码已改变：' + path)
        else:
            dest.write_bytes(payload)
    for name in ('artifacts', 'reference-sources', 'docs'):
        dest = target / name
        if not dest.exists(): dest.symlink_to((root / name).resolve(), target_is_directory=True)
        if dest.resolve() != (root / name).resolve():
            raise ValueError('Dandelion 本机资源链接指向其他目录')
    return target


class NativeOpponent:
    def __init__(self, root, name, cfg):
        self.root, self.name, self.cfg = root, name, cfg
        if name.startswith('Misty-'):
            self.kind = 'native_misty'
            self.limits = cfg['tiers'][name]
            self.source = {k: cfg[k] for k in ('native_binary', 'native_provenance',
                           'snapshot_commit', 'native_rule_assumptions')}
            _binding(root, cfg['native_binary'])
            provenance = json.loads(_binding(root, cfg['native_provenance']).read_text())
            if not provenance['success'] or provenance['snapshot_commit'] != cfg['snapshot_commit']:
                raise ValueError('Misty 本机构建记录不一致')
            for path, expected in provenance['source_sha256'].items():
                if sha256_file(root / 'reference-sources/misty-jungle' / path) != expected:
                    raise ValueError('Misty 参考源码已改变')
        else:
            self.kind = 'native_dandelion_v2'
            self.limits = {'visits': cfg['teacher_visits'], 'request_timeout_seconds': 60}
            teacher = json.loads(_binding(root, cfg['teacher_protocol']).read_text())
            built = json.loads(_binding(root, cfg['teacher_build']).read_text())
            if built['protocol_sha256'] != cfg['teacher_protocol']['sha256']:
                raise ValueError('Dandelion 本机构建协议不一致')
            _binding(root, {'path': built['binary'], 'sha256': built['binary_sha256']})
            self.teacher_root = frozen_teacher_root(root, built)
            assets(self.teacher_root, teacher)
            self.teacher_cfg = teacher
            self.source = {**{k: cfg[k] for k in ('teacher_protocol', 'teacher_build')},
                           'model_assets': built['model_assets'], 'source_revision': 'cae188e',
                           'code_sha256': built['code_sha256']}

    def choose(self, game, folder):
        folder.mkdir(parents=True, exist_ok=False)
        started = time.perf_counter()
        if self.kind == 'native_misty':
            with Misty(_binding(self.root, self.cfg['native_binary']), folder / 'stderr.txt') as engine:
                reply = engine.choose(game.position, self.limits)
                _write(folder / 'response.json', {'search': reply, 'handshake': engine.handshake})
            return {**reply, 'value': None, 'stop_reason': 'native_reply',
                    'pv': [reply['move']], 'resigned': False}
        request = request_for(game.to_dict(), uuid.uuid4().hex, self.limits['visits'])
        with TeacherSession(self.teacher_root, self.teacher_cfg, folder / 'transport',
                            started + self.limits['request_timeout_seconds']) as engine:
            reply = engine.ask(request, independent=True)
        _write(folder / 'response.json', {'request': request, 'response': reply})
        move = reply['chosen_move']
        return {'move': move, 'completed_depth': None, 'nodes': None, 'value': None,
                'seconds': time.perf_counter() - started, 'stop_reason': 'native_reply',
                'pv': [] if move is None else [move],
                'resigned': reply['action']['kind'] == 'surrender'}


class CandidateModels:
    def __init__(self, root):
        self.root = root
        self.old = json.loads((root / 'configs/experiments/dandelion-matches-v1.json').read_text())
        self.large = json.loads((root / 'configs/experiments/misty-scale-v1.json').read_text())
        self.cfg = {'players': dict(self.old['players'])}
        self.cache = {}; self.large_result = None

    def __call__(self, name):
        if name not in LABELS:
            raise ValueError('请选择列表中的对手')
        if name in self.cache:
            return self.cache[name]
        if name in NATIVE:
            opponent = NativeOpponent(self.root, name, self.large if name.startswith('Misty-') else self.old)
            self.cfg['players'][name] = opponent.source
            self.cache[name] = opponent
            return opponent
        if name == M1_TERRA:
            from .playground_simd import frozen_binding, portable_model, VECTOR
            ref = frozen_binding(self.root, VECTOR, 'M1')['models']['M1']['source']
            portable = portable_model(str(self.root.resolve()), ref['path'], ref['sha256'])
            self.cache[name] = RelationFastEvaluator(
                portable.document, {'kind': 'relation-v3', **portable.spec},
                portable.document['provenance'])
            self.cfg['players'][name] = ref
            return self.cache[name]
        if name == MIXED_TERRA_H512:
            item = mixed_terra_h512_player(self.root)
        elif name in self.old['players']:
            item = self.old['players'][name]
            result = json.loads(_binding(self.root, self.old['training_result']).read_text())
            trials = [t for t in result['trials'] if t['condition'] == item['binding']['condition']
                      and t['seed'] == item['binding']['seed']]
            if len(trials) != 1 or any(trials[0][k] != item[k] for k in ('path', 'sha256', 'binding', 'spec')):
                raise ValueError('模型与冻结训练记录不一致')
        else:
            if self.large_result is None:
                result = json.loads(_binding(self.root, self.large['training_result']).read_text())
                checked = json.loads(_binding(self.root, self.large['training_verification']).read_text())
                if (not checked['passed'] or result['schema'] != 'jungle-large-data-training-result-v1'
                        or checked['training_result_sha256'] != self.large['training_result']['sha256']):
                    raise ValueError('需要对应的已核验训练记录')
                self.large_result = result
            architecture = name.split('-C')[0]
            item = long_players(self.large_result, architecture, seeds=(1729,))[name]
            self.cfg['players'][name] = {**item, 'training_result': self.large['training_result'],
                                       'training_verification': self.large['training_verification']}
        document = json.loads(_binding(self.root, item).read_text())
        cls = {'f1': WideF1Evaluator, 'relation-v3': RelationFastEvaluator}.get(item['spec']['kind'], FastEvaluator)
        self.cache[name] = cls(document, item['spec'], item['binding'])
        if name == MIXED_TERRA_H512:
            self.cfg['players'][name] = item
        return self.cache[name]
