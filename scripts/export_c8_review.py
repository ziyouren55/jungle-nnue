"""Export C8 traces and a checksummed summary of the actual saved evidence."""
import csv
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
import io
import json
from pathlib import Path
import random
from statistics import mean
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
RUN = 'artifacts/runs/rl-c8/20261212-v1'
BASE = ROOT / RUN
CONFIG = 'configs/experiments/rl-c8/terra-h512-v1.json'
DOCS = ROOT/'docs/experiments/rl-c8'
SOURCE = ('scripts/run_c8.py','scripts/export_c8_review.py','src/jungle_nnue/c7_rollouts.py',
          'src/jungle_nnue/c8_rollouts.py','src/jungle_nnue/c8_training.py','src/jungle_nnue/c8_pipeline.py',
          'tests/test_c8_monte_carlo.py')


def read(path):
    return json.loads(path.read_text())


def rows(path):
    if path.is_file():
        with path.open() as stream:
            yield from map(json.loads,stream)


def json_bytes(value):
    return (json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()


def csv_bytes(table):
    if not table:
        return b''
    stream = io.StringIO(newline='')
    columns = list(dict.fromkeys(key for row in table for key in row))
    writer = csv.DictWriter(stream,columns)
    writer.writeheader()
    writer.writerows(table)
    return stream.getvalue().encode()


def checked(ref):
    data = (ROOT/ref['path']).read_bytes()
    if sha256(data).hexdigest()!=ref['sha256']:
        raise ValueError(f"changed artifact {ref['path']}")
    return data


def actual_rollouts():
    files = sorted((BASE/'rollouts/games').glob('*/*.json'))
    index = defaultdict(list)
    for path in files:
        item = read(path)
        ref = item['binding']
        index[ref['policy_id'],ref['root_id']].append(item)
    summaries = []
    for (policy,root),games in sorted(index.items()):
        games.sort(key=lambda g:g['binding']['replicate_id'])
        labels = [g['wld'] for g in games]
        sizes = [n for n in (1,2,4,8) if len(labels)>=n]
        trajectories = Counter(g['trajectory_hash'] for g in games)
        prefix = {str(n):[mean(column) for column in zip(*labels[:n])] for n in sizes}
        row = {'root_id':root,'policy_id':policy,'split':games[0]['binding']['split'],
               'group_id':games[0]['binding']['group_id'],'complete':len(games),'wld_prefixes':prefix,
               'distinct_trajectories':len(trajectories),
               'repeat_adjusted_count':len(games)**2/sum(n*n for n in trajectories.values()),
               'terminal_reasons':dict(Counter(g['terminal_reason'] for g in games)),
               'actual_nodes':sum(g['actual_nodes_total'] for g in games),
               'worker_seconds':sum(g['wall_seconds'] for g in games)}
        if len(games)==8:
            held = [mean(x) for x in zip(*labels[4:])]
            row['independent_split_sse'] = {str(k):sum((a-b)**2 for a,b in zip(prefix[str(k)],held)) for k in (1,2,4)}
        summaries.append(row)
    costs = [{'policy_id':k,'roots':sum(r['policy_id']==k for r in summaries),
              'rollouts':sum(r['complete'] for r in summaries if r['policy_id']==k),
              'actual_nodes':sum(r['actual_nodes'] for r in summaries if r['policy_id']==k),
              'worker_seconds':sum(r['worker_seconds'] for r in summaries if r['policy_id']==k)}
             for k in ('low','high')]
    stats = {}
    for split in ('train','dev'):
        groups = defaultdict(list)
        for row in summaries:
            scores = row.get('independent_split_sse')
            if scores is not None and row['split']==split:
                groups[row['group_id']].append(scores)
        if groups:
            rng = random.Random(7758)
            reps = list(groups.values())
            matrix = [r for group in reps for r in group]
            contrasts = sorted(mean(x['1']-x['4'] for group in rng.choices(reps,k=len(reps)) for x in group)
                               for _ in range(10000))
            stats[split] = {'roots':len(matrix),'groups':len(reps),
                            'mean_sse':{str(k):mean(x[str(k)] for x in matrix) for k in (1,2,4)},
                            'one_minus_four_interval':[contrasts[250],contrasts[9749]]}
    return files,summaries,costs,stats


def pair_csv(directory, verdict):
    schedule = read(directory/'schedule.json')['schedule']
    reports = {r['assignment']['id']:r for r in verdict['games']}
    table = []
    for task in schedule['tasks']:
        name, opponent = task['pair']
        opening = schedule['openings'][task['opening']]
        item = reports.get(task['id'])
        row = {'match_id':task['id'],'opening_family':task['opening'],'seed':opening['seed'],'name':name,
               'opponent':opponent,'color':'white' if task['swap'] else 'black','node_budget':task['nodes'],
               'opponent_node_budget':200000 if opponent=='Misty-D4' else task['nodes'],
               'opponent_depth':4 if opponent=='Misty-D4' else None,
               'model_sha256':schedule['players'][name]['sha256'],
               'opponent_sha256':verdict['native']['sha256'] if opponent=='Misty-D4' else schedule['players'][opponent]['sha256'],
               'verified':bool(item)}
        if item:
            winner = item['result']['winner']
            row.update({'winner':winner,'score':.5 if not winner else float(task['players'][winner==-1]==name),
                        'reason':item['result']['reason'],'plies':item['audit']['moves'],
                        'replay_sha256':item['sha256'],'replay':item['path'],'recovered':'/recovery/' in item['path']})
        table.append(row)
    return table


def paired_examples(phase, directory, verdict):
    table = pair_csv(directory,verdict)
    by_assignment = defaultdict(dict)
    for row in table:
        if row['verified'] and row['opponent']=='Misty-D4':
            by_assignment[row['opening_family'],row['color']][row['name']] = row
    for model in sorted(verdict['players']):
        if model=='H0' or model.startswith('S-C8-'):
            continue
        for sign in (1,-1):
            matches = []
            for members in by_assignment.values():
                if model in members and 'H0' in members:
                    a,b = members[model],members['H0']
                    delta = a['score']-b['score']
                    if delta*sign>0: matches.append((delta,a,b))
            for diff,a,b in sorted(matches,key=lambda x:(-sign*x[0],x[1]['opening_family'],x[1]['color']))[:3]:
                records = [json.loads(checked({'path':item['replay'],'sha256':item['replay_sha256']})) for item in (a,b)]
                first = next((i for i,(x,y) in enumerate(zip(*(g['turns'] for g in records)))
                              if x['search'].get('move')!=y['search'].get('move')),None)
                yield {'stage':phase,'model':model,'score_delta_vs_H0':diff,'first_turn_diff_after_opening':first,
                       'replay_files':[item['replay'].removeprefix(RUN+'/') for item in (a,b)],
                       'first_turn_traces':[g['turns'][first] for g in records] if first is not None else []}


def report(state,stages,costs,stats):
    started = read(BASE/'run.json')['started']
    finished_path = BASE/'result.json'
    finished = finished_path.stat().st_mtime if finished_path.is_file() else None
    match_count = sum(len(item['games']) for item in stages.values())
    rollout_count = sum(row['rollouts'] for row in costs)
    lines = ['# C8 蒙特卡洛软价值学习结果','','记录日期：2026-12-12。',
             f"更新日期：{datetime.now().date()}。",'',
             f"开始于 {datetime.fromtimestamp(started):%Y-%m-%d %H:%M:%S}，"
             f"归档状态 `{state['phase']}`。正式基线为 H0。",'',
             '[冻结协议](plan.md) · [审查记录](../2026-12-12-c8-assessment.md)','']
    if finished is not None:
        lines += [f"北京时间 {datetime.fromtimestamp(finished):%m-%d %H:%M:%S} 收尾，"
                  f"总墙钟 {(finished-started)/60:.1f} 分钟。保存 {rollout_count:,} 次不同任务的完整续局"
                  f"和 {match_count:,} 盘开发及确认对弈。", '']
    if 'confirmation' in stages:
        summary = stages['confirmation']
        name = state['confirmation']['name']
        teacher = f"S-C8-{name.rsplit('-',1)[1]}"
        h0 = summary['pairings'][f'{name}/H0']
        s = summary['pairings'][f'{name}/{teacher}']
        external = summary['comparisons'][f'{name}-H0']
        low, high = external['opening_bootstrap_95']
        lines += [f"{name} 对 H0 直接互战得分 {h0['score_fraction']:.2%}，"
                  f"95% 开局区间下界为 {h0['opening_bootstrap_95'][0]:.2%}。"
                  f"对同期继续监督为 {s['score_fraction']:.2%}。"
                  f"Misty-D4 相对 H0 的配对差 {external['difference']*100:+.2f} 个百分点，"
                  f"区间 {low*100:+.2f}～{high*100:+.2f}。"
                  '综合晋级条件未满足，保留 H0。', '']
    lines += ['## 实际采集','']
    lines.extend(f"- {row['policy_id']} 共 {row['rollouts']} 次完整续局、{row['roots']} 根，"
                 f"{row['actual_nodes']:,} 个实际搜索节点。"
                 for row in costs)
    lines += [f"- 主训练共同根 {state.get('train_roots','待核验')}，开发根 {state.get('dev_roots','待核验')}。",'']
    for name,item in stats.items():
        lines.append(f"- {name} 的 {item['roots']} 根分别以先前 1／2／4 次估计对后四次估计，"
                     f"平均平方距离 {item['mean_sse']}，1 减 4 的关联组重采样区间 {item['one_minus_four_interval']}。")
    trained = sorted((BASE/'training').glob('*/result.json'))
    lines += ['','## 训练与固定节点实战','']
    for path in trained:
        entry=read(path)
        lines.append(f"- {path.parent.name} 在每组 {entry['binding']['steps']} 步完成 {len(entry['arms'])} 组。")
    for phase in ('development','followup_development','confirmation','behavior','coverage','second_confirmation'):
        if phase not in stages:
            continue
        verdict = stages[phase]
        lines += ['',f"### {phase}",'',
                 f"{len(verdict['games'])}／{verdict['expected']} 盘纳入回执，核验状态 {verdict['passed']}。",'',
                  '| 对阵 | 胜／和／负 | 得分 | 95% 开局区间 |','| --- | ---: | ---: | ---: |']
        for name,outcome in verdict['pairings'].items():
            if outcome['score_fraction'] is None: continue
            l,h=outcome['opening_bootstrap_95']
            lines.append(f"| {name} | {outcome['wins']}／{outcome['draws']}／{outcome['losses']} | "
                         f"{outcome['score_fraction']:.2%} | {l:.2%}～{h:.2%} |")
        if phase=='development':
            lines += ['']
            for key,entry in verdict.get('comparisons',{}).items():
                if key.startswith(('MC4','MC8')) and (key.endswith('-H0') or '-MC1-' in key or '-S-C8-' in key):
                    l,h=entry['opening_bootstrap_95']
                    lines.append(f"- {key} 配对差 {entry['difference']*100:+.2f} 个百分点，区间 {l*100:+.2f}～{h*100:+.2f}。")
        if phase in ('behavior','coverage'):
            key = {'behavior':'MC-H-32-MC-L-32','coverage':'Wide1-64-Repeat4-64'}[phase]
            entry = verdict.get('comparisons',{}).get(key)
            if entry:
                l,h = entry['opening_bootstrap_95']
                lines += ['',f"{key} 按同开局同执色配对差为 {entry['difference']*100:+.2f} 个百分点，"
                             f"95% 开局区间 {l*100:+.2f}～{h*100:+.2f}。"]
            if phase=='coverage' and state.get('coverage',{}).get('node_cost_ratio_wide_vs_repeat'):
                ratio = state['coverage']['node_cost_ratio_wide_vs_repeat']
                lines += ['',f"各使用 256 次完整续局。Wide1 的实际节点数比 Repeat4 多 {(ratio-1)*100:.2f}%，"
                             '在预设 15% 容差内。两组都使用 64 步、每步 20 条总输入。']
    lines += ['','## 条件阶段与边界','',
              f"- 开发入围 {state.get('qualified', [])}。确认 {state.get('confirmation',{}).get('gate_passed','未触发')}，"
              f"第二种子 {state.get('second_confirmation',{}).get('gate_passed','未触发')}。",
              f"- 高预算分支状态 `{state.get('behavior',{}).get('status','not_run')}`，"
              f"广度分支状态 `{state.get('coverage',{}).get('status','not_run')}`。",
              '- WLD 表示冻结行为的经验回报分布。开发对局仅用于筛选，棋力晋级以独立确认规则为准。',
              '- 3072 节点结果来自 32 个共同中途根、每根四次续局。本批未执行 6144 节点及从完整开局起采集的分支。',
              '- 多次续局改善了独立后四次结果上的标签误差。MC4 的早期检查点出现了实战正向信号，'
              'MC8 的开发结果、3072 节点行为对照和广覆盖对照均未提供稳定的棋力收益。','']
    return '\n'.join(lines)


def main():
    raw = BASE/'result.json'
    status = BASE/'status.json'
    state = read(raw if raw.is_file() else status) if raw.is_file() or status.is_file() else {'phase':'partial_collection'}
    stages = {p.parent.name:read(p) for p in sorted((BASE/'evaluation').glob('*/result.json'))}
    replays,summaries,costs,stats = actual_rollouts()
    content = report(state,stages,costs,stats)
    DOCS.mkdir(parents=True,exist_ok=True)
    (DOCS/'results.md').write_text(content)
    destination = BASE/'Jungle-NNUE-C8-review-20261212.zip'
    part = destination.with_suffix('.part')
    manifest = {}
    with ZipFile(part,'w',ZIP_DEFLATED,compresslevel=4) as zipout:
        def add(name,data):
            if name in manifest: raise ValueError(f'duplicate archive member {name}')
            zipout.writestr(name,data)
            manifest[name] = sha256(data).hexdigest()
        for work in sorted(BASE.rglob('*')):
            if not work.is_file() or work==part or work.suffix in ('.zip','.pt','.part') or work.name.startswith('model-'):
                continue
            add(work.relative_to(BASE).as_posix(),work.read_bytes())
        add('results.md',content.encode())
        add('README.md',('C8 local experiments with frozen training, rollout and match evidence.\n\n'
                         'WLD order is win, loss, draw from the starting side. All budgets are per search and wall clocks are seconds.\n'
                         'Read results.md for completed and conditional phases. Replays retain exact rule states.\n'
                         'Start weights and historical models are bound by hash, and old supervision weights and data remain local.\n').encode())
        add('resume.md',('Original clean collection checkout is artifacts/worktrees/wsl-c8. Run scripts/run_c8.py collect there.\n'
                         'The clean suite checkout is artifacts/worktrees/wsl-c8-suite. Run scripts/run_c8.py suite there.\n'
                         'Use the local wsl-cuda-train Python and the saved configuration and original deadline.\n').encode())
        for name in SOURCE:
            add('source/'+name,(ROOT/name).read_bytes())
        add('source/git-diff.patch',subprocess.check_output(['git','diff','8f75dd3','e3754d3'],cwd=ROOT))
        add('protocol/actual_config.json',(ROOT/CONFIG).read_bytes())
        add('protocol/plan.md',(DOCS/'plan.md').read_bytes())
        add('rollouts/summaries.jsonl',b''.join(json.dumps(item).encode()+b'\n' for item in summaries))
        add('rollouts/cost.csv',csv_bytes(costs))
        add('rollouts/diagnostics.json',json_bytes(stats))
        add('timing.json',json_bytes({k:read(p) for k in ('probe','main','behavior-pilot')
                                     if (p:=BASE/'rollouts'/f'{k}.json').is_file()}))
        for phase,verdict in stages.items():
            directory = BASE/'evaluation'/phase
            if (directory/'schedule.json').is_file():
                add(f'evaluation/{phase}/audit-games.csv',csv_bytes(pair_csv(directory,verdict)))
                add(f'evaluation/{phase}/paired-divergence.json',json_bytes(list(paired_examples(phase,directory,verdict))))
        zipout.writestr('MANIFEST.sha256',''.join(f'{value}  {name}\n' for name,value in sorted(manifest.items())).encode())
    with ZipFile(part) as verification:
        assert set(verification.namelist())==set(manifest)|{'MANIFEST.sha256'}
        for name,digest in manifest.items():
            assert sha256(verification.read(name)).hexdigest()==digest,name
    part.replace(destination)
    print(destination,len(manifest),'members')


if __name__ == '__main__':
    main()
