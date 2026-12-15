"""Build and verify the C7 review package with actual replayable games."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

from export_c6_review import Export, ROOT, csv_bytes, enhanced_games, read, serialized

RUN = 'artifacts/runs/rl-c7/20261209-v1'
BASE = ROOT / RUN
STAGES = ('history', 'replication', 'development', 'confirmation', 'second_confirmation')
CONFIG = 'configs/experiments/rl-c7/terra-h512-v1.json'


def format_pp(number):
    return f'{100*number:+.2f}'


def interval(bounds):
    return f'{100*bounds[0]:+.2f}～{100*bounds[1]:+.2f}'


def evidence():
    return {stage:read(BASE/'evaluation'/stage/'result.json') for stage in STAGES
            if (BASE/'evaluation'/stage/'result.json').is_file()}


def results(stages, rollout_stats):
    receipt = read(BASE/'status.json')
    started = read(BASE/'run.json')['started']
    finished = max((p.stat().st_mtime for p in (
        BASE/'status.json', BASE/'evaluation/history/result.json', BASE/'evaluation/replication/result.json',
        BASE/'rollouts/result.json') if p.is_file()), default=started)
    lines = ['# C7 候选走法蒸馏结果', '', '记录日期：2026-12-09。', '更新日期：2026-12-10。', '',
             f"启动 {datetime.fromtimestamp(started).strftime('%m-%d %H:%M:%S')}，"
             f"最近一项回执 {datetime.fromtimestamp(finished).strftime('%m-%d %H:%M:%S')}。"
             f"当前主流程状态 `{receipt['phase']}`，当前基线 H0。", '',
             '[冻结计划](plan.md) · [外部原稿](../../external-reviews/2026-12-09-ai-review-c7-candidate-move-distillation.md)', '',
             '## 标注与训练', '']
    for name in ('probe','full'):
        path = BASE/'labels'/f'{name}.json'
        if path.is_file():
            label = read(path)
            valid = label['usable']
            lines += [f"- {name} 完成 {label['all']['roots']} 根，保留 {valid['roots']} 根与 "
                      f"{valid['counts']['children']} 个候选，实际墙钟 {label['wall_seconds']/60:.2f} 分钟。"
                      f"深搜间隔对 {valid['deep_gap_pairs']} 个，参与排序 {valid['pairs_eligible']} 个。"
                      f"12288 节点复核 {valid['pairs_checked_12288']} 对，其中 {valid['pairs_stable_12288']} 对同方向且达门槛。"]
    path = BASE/'training/result.json'
    if path.is_file():
        train = read(path)
        sampling = read(ROOT/train['binding']['sampler']['path'])
        probe = read(ROOT/train['binding']['probe']['path'])
        lines += ['', f"统一训练 256 步。父根最高曝光 {sampling['max_root_exposure']} 次，排序 β "
                  f"{train['rank_beta']:.4f}，加权排序／价值梯度中位比 "
                  f"{probe['weighted_rank_over_value_median']:.4f}。", '',
                  '| 训练组 | 实际训练输入 | 深搜开发 MSE | 深搜平均遗憾 | 开发父根 CE | 教师开发 CE |',
                  '| --- | ---: | ---: | ---: | ---: | ---: |']
        for name, ref in train['arms'].items():
            arm = read(ROOT/ref['path'])
            last = arm['curve'][-1]
            metric = last['dev_candidate']['6144']
            lines.append(f"| {name} | {arm['binding']['input_forwards']} | {metric['mse']:.5f} | "
                         f"{metric['mean_regret']:.5f} | {last['dev_parent']['ce']:.5f} | {last['dev_teacher']['ce']:.5f} |")
    lines += ['', '## 960 节点棋力', '']
    for stage in STAGES:
        report = stages.get(stage)
        if report is None:
            lines.append(f'- {stage} 未触发。')
            continue
        lines += [f"### {stage}", '',
                  f"{len(report['games'])}／{report['expected']} 盘已核验，重合对局 {report['training_overlap_games']} 盘。"
                  f"墙钟 {report['wall_seconds']/60:.2f} 分钟。", '',
                  '| 对阵 | 胜／和／负 | 得分 | 95% 开局区间 |', '| --- | ---: | ---: | ---: |']
        for key, item in report['pairings'].items():
            point = item['score_fraction']
            if point is None:
                continue
            lines.append(f"| {key} | {item['wins']}／{item['draws']}／{item['losses']} | {point:.2%} | "
                         f"{100*item['opening_bootstrap_95'][0]:.2f}%～{100*item['opening_bootstrap_95'][1]:.2f}% |")
        contrasts = {'history': ('T2-256-T1-256','T2-256-H0','D10-128-H0','R5K-T3-512-S-80-512'),
                     'replication':('T2-256-seed1730-T1-256-seed1730','T2-256-seed1730-S-80-256-seed1730'),
                     'development':('A2-A1','A3-A2','A2-R0','R0-H0','R0-S-forward','A1-H0','A2-H0','A3-H0',
                                    'A1-S-forward','A2-S-forward','A3-S-forward')}
        names = contrasts.get(stage)
        if names is None:
            candidate = (receipt.get('confirmation',{}) if stage=='confirmation'
                         else receipt.get('second_confirmation',{})).get('candidate','')
            names = (f'{candidate}-H0',f'{candidate}-S-forward')
        lines += ['']
        for name in names:
            if name in report.get('comparisons',{}):
                stat = report['comparisons'][name]
                lines.append(f"- {name} 同开局同执色差 {format_pp(stat['difference'])} 个百分点，"
                             f"95% 区间 {interval(stat['opening_bootstrap_95'])} 个百分点。")
        if 'tactics' in report:
            tactic = report['tactics']
            lines.append(f"- 32 道独立复杂题正确数 {tactic['complex_correct']}，通过简单及复杂战术守门 {tactic['guards']}。")
        lines.append('')
    lines += ['', '## 晋级与后续', '',
              f"- 开发过筛 {receipt.get('qualified', [])}。",
              f"- 单种子确认 {receipt.get('confirmation', {}).get('gate_passed', '未触发')}。"
              f"第二种子独立确认 {receipt.get('second_confirmation', {}).get('gate_passed', '未触发')}。",
              '- 晋级建议以独立确认及第二种子为准。部署权重仍为 H0。',
              '- E 高预算行为策略未执行。本批优先执行历史配对、候选消融与条件确认。']
    rollout_path = BASE/'rollouts/result.json'
    if rollout_path.is_file():
        rollout = read(rollout_path)
        lines.append(f"- F 软 WLD 试采完成 {rollout.get('complete_roots',0)} 个根、{rollout.get('complete_rollouts',0)} 次续局。"
                     '续局使用固定 H0、768 节点和预定的近优着抽样。')
        if rollout_stats:
            pooled = rollout_stats['all']
            low, high = pooled['cluster_bootstrap_95']
            lines.append(f"- 前四次软 WLD 对后四次经验 WLD 的平均平方距离为 {pooled['soft_squared_error']:.3f}，"
                         f"第一次单局标签为 {pooled['one_hot_squared_error']:.3f}。"
                         f"前者比后者低 {pooled['one_hot_minus_soft']:.3f}，"
                         f"按原棋局关联组重采样的 95% 区间为 {low:.3f}～{high:.3f}。"
                         f"八次中平均 {pooled['mean_distinct']:.2f} 条不同轨迹，"
                         f"按重复轨迹折算的样本数均值为 {pooled['mean_duplicate_adjusted']:.2f}。"
                         '本阶段验证固定策略下的标签重复性，尚无软标签训练和棋力试验。')
    else:
        lines.append('- F 多次续局未执行。候选标签来自独立的后继搜索。')
    if receipt['phase']=='complete' and not receipt.get('qualified'):
        lines += ['', 'A2 相对 A1 的浅深点估计向好，A3 加排序的点估计转弱，两个区间均跨零。'
                  'R0 是预先指定的父根单值方法对照，开发得分居首，与匹配前向监督相差 +1.04 个百分点，'
                  '95% 区间跨零。历史 T2 两个种子在直接面对 T1 时点估计均过半，两个区间均含 50%，'
                  '共同对手 Misty-D4 的浅深差也未在两次复赛同向。']
    lines += ['','完整的输入绑定、采样流、梯度、局面标签、逐盘回执及原始棋谱随本地压缩包保存。','']
    return '\n'.join(lines)


def read_checked(item):
    blob = (ROOT/item['path']).read_bytes()
    if sha256(blob).hexdigest() != item['sha256']:
        raise ValueError(f"Evidence hash changed for {item['path']}")
    return blob


def rollout_diagnostics():
    folder = BASE/'rollouts'
    index = folder/'index.jsonl'
    if not index.is_file():
        return {}
    metadata = {row['id']:row for row in map(json.loads,(folder/'roots.jsonl').read_text().splitlines())}
    trajectories = defaultdict(Counter)
    for ref in map(json.loads,index.read_text().splitlines()):
        record = json.loads(read_checked(ref))
        moves = bytes(square for turn in record['turns'] for square in turn['move'])
        trajectories[record['root']][sha256(moves).hexdigest()] += 1
    data = [row for row in map(json.loads,(folder/'summaries.jsonl').read_text().splitlines()) if row['replicates']==8]
    if not data:
        return {}
    result = {}
    for split in ('train','dev','all'):
        subset = [row for row in data if split=='all' or row['split']==split]
        if not subset:
            continue
        groups = defaultdict(list)
        for row in subset:
            difference = row['first_one_hot_to_last4_sse']-row['first4_to_last4_sse']
            groups[metadata[row['root']]['group_id']].append(difference)
        rng = random.Random(1730)
        cluster = list(groups.values())
        samples = sorted(mean(value for group in rng.choices(cluster,k=len(cluster)) for value in group)
                         for _ in range(10000))
        soft = mean(row['first4_to_last4_sse'] for row in subset)
        one_hot = mean(row['first_one_hot_to_last4_sse'] for row in subset)
        result[split] = {'roots':len(subset),'groups':len(groups),'soft_squared_error':soft,
                         'one_hot_squared_error':one_hot,'one_hot_minus_soft':one_hot-soft,
                         'cluster_bootstrap_95':[samples[250],samples[9749]],
                         'mean_distinct':mean(len(trajectories[row['root']]) for row in subset),
                         'mean_duplicate_adjusted':mean(64/sum(n*n for n in trajectories[row['root']].values())
                                                        for row in subset)}
    return result


def detailed_pairs(phase, summary, book, primary_baseline):
    lookup = defaultdict(dict)
    for item in summary['games']:
        match = item['assignment']
        if match['pair'][1]=='Misty-D4':
            lookup[(match['opening'],match['swap'])][match['pair'][0]] = item
    pairsets = ('A1','A2','A3') if phase=='development' else ('T2-256','D10-128','R5K-T3-512')
    contrasts = []
    for (opening,color), group in lookup.items():
        for name in pairsets:
            if name not in group or primary_baseline not in group:
                continue
            x,y = group[name],group[primary_baseline]
            def point(item):
                side = item['result']['winner']
                return .5 if not side else float(item['assignment']['players'][int(side==-1)]==item['assignment']['pair'][0])
            contrasts.append((point(x)-point(y),opening,color,name,x,y))
    for differential in (1,-1):
        family_seen = set()
        given = 0
        for delta,opening,color,name,x,y in sorted(contrasts,key=lambda v:(-differential*v[0],v[1],v[2],v[3])):
            if differential*delta<=0 or opening in family_seen:
                continue
            family_seen.add(opening)
            given += 1
            rx,ry = (json.loads(read_checked(item)) for item in (x,y))
            end = min(len(rx['turns']),len(ry['turns']))
            indexes = [idx for idx in range(end) if rx['turns'][idx]['search'].get('move') != ry['turns'][idx]['search'].get('move')]
            first = indexes[0] if indexes else None
            turns = []
            for idx in range(max(len(rx['turns']),len(ry['turns']))):
                cells = {}
                for key,record in (('candidate',rx),('baseline',ry)):
                    if idx<len(record['turns']):
                        turn = record['turns'][idx]
                        cells[key] = {'move':turn['search'].get('move'),'root_value':turn['search'].get('value'),
                                      'nodes':turn['search'].get('nodes'),'player':turn['player']}
                turns.append({'turn_after_opening':idx,**cells})
            book.append({'stage':phase,'candidate':name,'baseline':primary_baseline,'opening':opening,'swap':color,
                         'score_difference':delta,'first_move_difference':first,'turns':turns,
                         'game_files':[f"c7/evaluation/{phase}/replays/{Path(item['path']).name}" for item in (x,y)]})
            if given==4:
                break


def export(output, stages, content, rollout_stats):
    temporary = output.with_suffix('.part')
    with ZipFile(temporary,'w',ZIP_DEFLATED,compresslevel=5) as archive:
        book = Export(archive)
        book.add('c7/results.md',content.encode(),'docs/experiments/rl-c7/results.md')
        book.file('c7/protocol/plan.md','docs/experiments/rl-c7/plan.md')
        book.file('c7/protocol/actual_config.json',CONFIG)
        book.file('c7/protocol/external.md','docs/external-reviews/2026-12-09-ai-review-c7-candidate-move-distillation.md')
        if rollout_stats:
            book.add('c7/rollouts/exploratory_diagnostics.json',serialized(rollout_stats),
                     'finished rollout trajectories and game-group bootstrap')
        for name in ('run.json','status.json','result.json','tests.log','suite.log','suite-recovery.log'):
            if (BASE/name).is_file():
                book.file(f'c7/{name}',f'{RUN}/{name}')
        for pattern in ('protocol/*.json','labels/*.json','labels/*roots.jsonl',
                        '*training*/*.json','*training*/*/*.json','*training*/*/curves.csv',
                        'historical-seed-1730/training/*.json','historical-seed-1730/training/*/result.json',
                        'rollouts/*.json','rollouts/*.jsonl'):
            for path in sorted(BASE.glob(pattern)):
                if path.name=='model.json':
                    continue
                rel = path.relative_to(BASE).as_posix()
                book.file(f'c7/{rel}',f'{RUN}/{rel}')
        rollout_index = BASE/'rollouts/index.jsonl'
        if rollout_index.is_file():
            with rollout_index.open(encoding='utf-8') as stream:
                for line in stream:
                    ref = json.loads(line)
                    name = Path(ref['path']).name
                    book.add(f'c7/rollouts/games/{name}',read_checked(ref),ref['path'])
        for filename in ('scripts/run_c7.py','scripts/export_c7_review.py','src/jungle_nnue/c7_labels.py',
                         'src/jungle_nnue/c7_training.py','src/jungle_nnue/c7_pipeline.py','src/jungle_nnue/c7_rollouts.py',
                         'tests/test_c7_candidates.py'):
            if (ROOT/filename).is_file():
                book.file(f'c7/source/{filename}',filename)
        trials = []
        documented = []
        for phase, summary in stages.items():
            folder = BASE/'evaluation'/phase
            prefix = f'{RUN}/evaluation/{phase}'
            for name in ('result.json','schedule.json','recovery/schedule.json','tactics/result.json','tactics/complex.jsonl'):
                if (folder/name).is_file():
                    book.file(f'c7/evaluation/{phase}/{name}',f'{prefix}/{name}')
            table = list(enhanced_games(folder,phase,summary['native']['sha256']))
            recovery = {(v['assignment']['id']) for v in summary['games'] if '/recovery/' in v['path']}
            for row in table:
                row.update({'nodes_unit':'nodes per move','wall_unit':'seconds','recovered':row['match_id'] in recovery})
            book.add(f'c7/evaluation/{phase}/games.csv',csv_bytes(table),'frozen schedule and verified records')
            for item in summary['games']:
                name = Path(item['path']).name
                book.add(f'c7/evaluation/{phase}/replays/{name}', read_checked(item), item['path'])
            if phase in ('history','development'):
                detailed_pairs(phase,summary,documented,'H0')
            trials.append({'stage':phase,'wall_seconds':summary['wall_seconds'],'workers':
                           len(read(folder/'schedule.json')['schedule']['cpus']),
                           'complete_games':len(summary['games']),'nodes':summary['audit']['nodes']})
        book.add('c7/diagnostics/paired_move_divergences.json',serialized(documented),'verified replay comparison')
        book.add('c7/protocol/evaluation_resources.csv',csv_bytes(trials),'individual evaluation receipts')
        bindings = read(BASE/'protocol/inputs.json')
        training = {}
        for folder in (*BASE.glob('training*'),BASE/'historical-seed-1730/training'):
            for path in folder.glob('*/result.json'):
                receipt = read(path)
                for ref in [receipt['model'],*receipt['checkpoints']]:
                    read_checked(ref)
                training[path.parent.relative_to(BASE).as_posix()] = {
                    key:receipt[key] for key in ('model','weights_sha256','checkpoints','portable_max_error','binding')}
        book.add('c7/models/checkpoint_manifest.json',serialized({
            'start_and_history':bindings['players'],'historical_checkpoints':bindings['historical_checkpoints'],
            'training':training,
        }),'training and historical bindings')
        book.add('c7/protocol/schemas.md',
                 ('# Units and schemas\n\nCandidate utilities are from the father side, ordinary utility W−L. '
                  'Stored WLD arrays are win, loss, draw. Candidate time is wall seconds, nodes are per child visit. '
                  'Score uses one point per win and half per draw. CSV game colors and deltas are from the named model. '
                  'Evaluation intervals resample opening families, keeping the two colors together. '
                  'Each replay is an independently checked JSON game with opening, moves and per-turn search traces.\n').encode(),
                 'C7 protocol')
        archive.writestr('manifest.json',serialized({'schema':'jungle-c7-review-v1','members':book.entries}))
    with ZipFile(temporary) as archive:
        assert archive.testzip() is None
        index = json.loads(archive.read('manifest.json'))['members']
        assert set(archive.namelist()) == {'manifest.json',*index}
        for name, identity in index.items():
            payload = archive.read(name)
            assert len(payload)==identity['bytes'] and sha256(payload).hexdigest()==identity['sha256']
    temporary.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-only',action='store_true')
    args = parser.parse_args()
    stages = evidence()
    rollout_stats = rollout_diagnostics()
    report = results(stages,rollout_stats)
    path = ROOT/'docs/experiments/rl-c7/results.md'
    path.write_text(report, encoding='utf-8')
    if not args.report_only:
        output = BASE/'Jungle-NNUE-C7-review-20261209.zip'
        export(output,stages,report,rollout_stats)
        print(output)


if __name__=='__main__':
    main()
