"""Pack the lightweight C5/C6 receipts and reproducible indices for local transfer."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
C5 = 'artifacts/runs/rl-c5/20261209-v1'
C6 = 'artifacts/runs/rl-c6/20261209-v1'


def read(path):
    return json.loads(path.read_bytes())


def csv_bytes(rows):
    if not rows:
        return b''
    keys = list(dict.fromkeys(key for row in rows for key in row))
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, keys)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode('utf-8')


def serialized(value):
    return (json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()


class Export:
    def __init__(self, stream):
        self.stream = stream
        self.entries = {}

    def add(self, name, data, source):
        if name in self.entries:
            raise ValueError(f'duplicate bundle member {name}')
        self.entries[name] = {'source':source,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
        self.stream.writestr(name,data)

    def file(self, name, source):
        self.add(name,(ROOT/source).read_bytes(),source)

    def group(self, section, directory, paths):
        for relative in paths:
            self.file(f'{section}/{relative}',f'{directory}/{relative}')


def c5(export):
    for new,old in (
        ('plan.md','docs/experiments/rl-c5/plan.md'),
        ('results.md','docs/experiments/rl-c5/results.md'),
        ('config.json','configs/experiments/rl-c5/terra-h512-v1.json')):
        export.file(f'c5/{new}',old)
    export.group('c5',C5,(
        'run.json','result.json','production/result.json','production/games.jsonl','production/pilot.json',
        'data/dataset.json','training/sampler.json','training/result.json',
        'training/D10/result.json','training/D20/result.json','training/D20-small/result.json',
        'evaluation/games.csv','evaluation/result.json','search/games.csv','search/result.json'))


def root_index(base):
    with (base/'labels/full/roots.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            r=json.loads(line)
            state=r['state']
            yield {'root_id':r['id'],'split':r['split'],'game_id':r['game_id'],'group_id':r['group_id'],
                   'opening_seed':r['opening_seed'],'opponent':r['opponent'],'family':r['family'],
                   'state_sha256':r['state_sha256'],'ply':state['ply'],'no_capture':state['no_capture'],
                   'black_to_move':state['side']==1,'terminal_wld':'WLD'[r['z'].index(1)]}


def training_tables(base):
    train=read(base/'training/result.json')
    curves=[]; gradients=[]
    for name,item in train['arms'].items():
        ref=ROOT/item['result']['path']
        result=read(ref)
        for point in result['curve']:
            dev=point['selfplay_dev']; teacher=point['teacher_dev']; extra=point['extra_dev']
            check=next(r for r in result['checkpoints'] if int(Path(r['path']).stem.split('-')[-1])==point['step'])
            curves.append({'group':name,'step':point['step'],'q_budget':item['q_budget'],
                           'loss_coeff_search_inside_rl':item['search_weight'],'seed':train['binding']['seed'],
                           'dev_terminal_ce':dev['ce'],'dev_brier':dev['brier'],
                           'teacher_dev_ce':teacher['ce'],'relative_parameter_drift':extra['relative_parameter_drift'],
                           'dev_mse768':extra['root_utility']['768']['mse'],
                           'dev_mse6144':extra['root_utility']['6144']['mse'],
                           'mean_W':dev['mean_wld'][0],'mean_L':dev['mean_wld'][1],'mean_D':dev['mean_wld'][2],
                           'checkpoint_sha':check['sha256'],**{f'train_{k}':v for k,v in point.get('window',{}).items()}})
        for value in result['gradients']:
            for field,scope in (('parts','global'),('output_parts','output')):
                row={'group':name,'step':value['step'],'scope':scope,'update_norm':value['parameter_update_norm']}
                for metric,x in value[field].items():
                    if isinstance(x,dict):
                        row[f'{metric}_raw']=x['unweighted'];row[f'{metric}_weighted']=x['weighted']
                    else:
                        row[metric]=x
                gradients.append(row)
    return curves,gradients


def enhanced_games(path, phase, native):
    summary=read(path/'result.json')
    schedule=read(path/'schedule.json')['schedule']
    openings=schedule['openings']
    records={r['assignment']['id']:r for r in summary['games']}
    for task in schedule['tasks']:
        item=records.get(task['id'])
        first,second=task['pair']
        opening=openings[task['opening']]
        encoded=json.dumps(opening['log'],sort_keys=True,separators=(',',':')).encode()
        row={'stage':phase,'match_id':task['id'],'opening_family':task['opening'],
             'opening_seed':opening['seed'],'opening_hash':hashlib.sha256(encoded).hexdigest(),
             'color':'white' if task['swap'] else 'black','model_id':first,'model_sha':schedule['players'][first]['sha256'],
             'opponent_id':second,'opponent_sha_or_version':native if second=='Misty-D4' else schedule['players'][second]['sha256'],
             'model_nodes':task['nodes'],'opponent_budget':'D4/200000' if second=='Misty-D4' else task['nodes'],
             'valid':bool(item)}
        if item is not None:
            payload=(ROOT/item['path']).read_bytes()
            if hashlib.sha256(payload).hexdigest()!=item['sha256']:
                raise ValueError(f'changed game receipt {task["id"]}')
            raw=json.loads(payload)
            winner=item['result']['winner']
            score=.5 if not winner else float(task['players'][0 if winner==1 else 1]==first)
            row.update({'score':score,'WLD_from_model':{1:'W',.5:'D',0:'L'}[score],
                        'terminal_reason':item['result']['reason'],'plies':item['audit']['moves'],
                        'nodes_actual':item['audit']['nodes'],
                        'sum_turn_seconds':sum(turn['search'].get('seconds',0) for turn in raw['turns']),
                        'replay_path':item['path'],'replay_sha256':item['sha256']})
        yield row



def followup_files(export, base, native):
    path=base/'followup.json'
    if not path.is_file():
        return
    export.file('c6/followup.json',f'{C6}/followup.json')
    status=read(path)
    for name,phase in (('expansion','screen'),('replication','confirm')):
        if name not in status:
            export.add(f'c6/{name}/status.json',serialized({'status':status[f'{name}_status']}),
                       'derived from c6/followup.json')
            continue
        section=f'{C6}/{name}'
        export.file(f'c6/{name}/result.json',f'{section}/result.json')
        if name=='expansion':
            export.group(f'c6/{name}',section,('choice.json','data/dataset.json','labels/full/result.json',
                                              'labels/full/roots.jsonl','training/sampler.json'))
        export.file(f'c6/{name}/training/result.json',f'{section}/training/result.json')
        for arm in read(base/name/'training/result.json')['arms']:
            export.file(f'c6/{name}/training/{arm}/result.json',f'{section}/training/{arm}/result.json')
        evaluation=base/name/'evaluation'/phase
        if (evaluation/'result.json').exists():
            export.file(f'c6/{name}/evaluation/{phase}/result.json',f'{section}/evaluation/{phase}/result.json')
            export.file(f'c6/{name}/evaluation/{phase}/schedule.json',f'{section}/evaluation/{phase}/schedule.json')
            export.add(f'c6/{name}/evaluation/{phase}/games.csv',csv_bytes(list(enhanced_games(evaluation,phase,native))),
                       'derived from frozen schedule and phase records')


def c6(export):
    base=ROOT/C6
    final=read(base/'result.json')
    if not final['passed']:
        raise ValueError('C6 primary receipts incomplete')
    export.file('c6/plan.md','docs/experiments/rl-c6/plan.md')
    export.file('c6/results.md','docs/experiments/rl-c6/results.md')
    export.file('c6/config.json','configs/experiments/rl-c6/terra-h512-v1.json')
    export.group('c6',C6,('run.json','result.json','status.json','data/dataset.json','training/sampler.json',
                         'training/gradient-probe.json','training/result.json','labels/probe/result.json',
                         'labels/full/result.json','labels/full/roots.jsonl','tactics/result.json',
                         'tactics/cases.jsonl','tactics/answers.jsonl','early-models/result.json'))
    trained=read(base/'training/result.json')
    for name in trained['arms']:
        export.file(f'c6/training/{name}/result.json',f'{C6}/training/{name}/result.json')
    export.add('c6/training/checkpoint_manifest.json',
               serialized({name: arm['checkpoints'] for name,arm in trained['arms'].items()}),
               'derived from c6/training/result.json')
    export.add('c6/data/root_index.csv',csv_bytes(list(root_index(base))),'derived from c6/labels/full/roots.jsonl')
    curves,gradients=training_tables(base)
    export.add('c6/training/curves.csv',csv_bytes(curves),'derived from C6 per-arm checkpoints and validation traces')
    export.add('c6/training/gradient.csv',csv_bytes(gradients),'derived from C6 per-arm gradient traces')
    config=read(ROOT/'configs/experiments/rl-c6/terra-h512-v1.json')
    native=read(ROOT/config['parent']['path'])['native_binary']['sha256']
    resources=[]
    for name in ('probe','full'):
        receipt=read(base/f'labels/{name}/result.json')
        profiles=[x for item in receipt['summary'].values() for x in item['budgets'].values()]
        resources.append({'stage':f'label_{name}','wall_seconds':receipt['wall_seconds'],'workers':len(config['cpus']),
                          'worker_search_seconds':sum(r['seconds'] for r in profiles),
                          'search_nodes':sum(r['nodes'] for r in profiles),
                          'scope':'full includes labels reused from the probe stage' if name=='full' else 'probe'})
    resources.append({'stage':'primary_training','wall_seconds':trained['seconds_this_attempt'],'workers':2})
    verification={'label_groups':read(base/'labels/full/result.json')['summary'],
                  'portable_errors':{name:r['portable_error'] for name,r in trained['arms'].items()},
                  'stages':{}}
    simple_path=base/'evaluation/screen/tactics/result.json'
    if simple_path.is_file():
        export.file('c6/tactics/simple-regression.json',f'{C6}/evaluation/screen/tactics/result.json')
    tactical=[]
    directories=['tactics']
    supplement=base/'tactics/supplement/result.json'
    if supplement.is_file():
        directories.append('tactics/supplement')
        export.group('c6',C6,('tactics/supplement/result.json','tactics/supplement/cases.jsonl',
                             'tactics/supplement/answers.jsonl'))
        resources.append({'stage':'tactical_supplement','wall_seconds':read(supplement)['wall_seconds'],
                          'workers':len(config['early_cpus'])})
    for directory in directories:
        for line in (base/directory/'answers.jsonl').read_text().splitlines():
            row=json.loads(line)
            for name,by_budget in row['results'].items():
                for budget,detail in by_budget.items():
                    tactical.append({'case':row['id'],'kind':row['proof']['kind'],'model':name,'nodes':budget,
                                     'correct':detail['correct'],'move':str(detail['move']),
                                     'proof_horizon_plies':row['proof']['horizon_plies']})
    export.add('c6/tactics/results.csv',csv_bytes(tactical),'derived from independent tactical answers')
    for phase in ('early','screen','selection','confirm'):
        folder=base/'evaluation'/phase
        if not (folder/'result.json').is_file():
            export.add(f'c6/evaluation/{phase}/status.json',serialized({'status':final.get(f'{phase}_status','not_run')}),
                       'derived from c6/result.json')
            continue
        export.file(f'c6/evaluation/{phase}/result.json',f'{C6}/evaluation/{phase}/result.json')
        export.file(f'c6/evaluation/{phase}/schedule.json',f'{C6}/evaluation/{phase}/schedule.json')
        rows=list(enhanced_games(folder,phase,native))
        export.add(f'c6/evaluation/{phase}/games.csv',csv_bytes(rows),'derived from schedule and verified individual records')
        receipt=read(folder/'result.json')
        resources.append({'stage':phase,'wall_seconds':receipt['wall_seconds'],
                          'workers':len(config['early_cpus' if phase=='early' else 'cpus']),
                          'games':len(receipt['games']),'search_nodes':receipt['audit']['nodes']})
        verification['stages'][phase]={'passed':receipt['passed'],'expected':receipt['expected'],
                                       'complete':len(receipt['games']),'overlap_games':receipt['training_overlap_games'],
                                       'audit':receipt['audit']}
    export.add('c6/resources.csv',csv_bytes(resources),'derived from phase receipts')
    export.add('c6/verification.json',serialized(verification),'derived from paired labels, evaluation checks and training exports')
    followup_files(export,base,native)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    output=args.output
    temporary=output.with_suffix('.part')
    if output.exists():
        raise FileExistsError(output)
    with ZipFile(temporary,'w',compression=ZIP_DEFLATED,compresslevel=6) as stream:
        export=Export(stream)
        c5(export)
        c6(export)
        export.add('README.md',(
            '# C5 与 C6 外部复核材料\n\n'
            '外测及搜索对照的逐盘成绩、同根标签和可复算采样索引均按阶段存放。'
            'manifest.json 列出原工程路径与归档文件哈希。报告中的工程路径和回放路径指向本地仓库。'
            '完整回放 JSON、模型和训练包留在本地，可从清单核对身份。'
            '训练曲线为检查点窗口，梯度为预定批次的实测值。逐盘时间为落子搜索累计秒数，阶段墙钟见机器回执。\n'
        ).encode(),'bundle description')
        stream.writestr('manifest.json',serialized({'schema':'jungle-c5-c6-review-v1','files':export.entries}))
    with ZipFile(temporary) as stream:
        if stream.testzip() is not None:
            raise ValueError('C6 export ZIP verification failed')
    temporary.replace(output)
    print(output,output.stat().st_size)


if __name__=='__main__':
    main()
