"""Audit each C10 result and package the run without copying checkpoints."""
import json,csv,time,subprocess,zipfile,resource
from collections import Counter,defaultdict
from hashlib import sha256
from .c10_history import ROOT,BASE,P,DATA,A,read,read_jsonl,write_rows,_binding,_write,replay,bound
from .c3_expansion import summarize_games
from .c5_evaluation import pair_differences

def table(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def training():
    for path in (BASE/'training').glob('*/*/result.json'):
        result=read(path)
        d=path.parent
        arm=result['binding']['arm']
        sampler=read(_binding(ROOT,result['binding']['sampler']))
        _write(d/'checkpoints.json',dict(checkpoints=result['checkpoints'],weights=result['weights_sha256'],portable=result['exports']))
        curve=[]
        for r in result['curve']:
            curve.append(dict(arm=arm,step=r['step'],seed=result['binding']['seed'],lr=result['binding']['learning_rate'],
                exposure=0 if arm=='S-C10' else r['step']*16,unique=r['unique'],ce=r['development']['ce'],
                brier=r['development']['brier'],mse=r['development']['q_mse'],teacher=r['teacher_development']['ce'],
                drift=r['parameter_drift'],wall=r['elapsed'],loss=r.get('window',{}).get('total_loss'),strata='result.json'))
        table(d/'curve.csv',curve)
        table(d/'gradient.csv',[dict(step=r['step'],norm=r['gradient_norm'],update=r['update_norm'],
            components=json.dumps(r['components'])) for r in result['gradients']])
        pool={'G2':'G2048','G8':'G8192','Narrow':'Narrow','T8':'G8192','T16':'G8192'}.get(arm.split('-')[0],'legacy')
        def batches():
            for i in range(sampler['steps']):
                ctl=arm=='S-C10'
                yield dict(step=i+1,seed=result['binding']['seed'],
                    roots=[] if ctl else [sampler['roots'][pool][idx] for idx in sampler['indices'][pool][i]],
                    teacher=[sampler['teacher_row_ids'][idx] for idx in sampler['control' if ctl else 'anchor'][i]])
        write_rows(d/'sampler.jsonl',batches())

def evaluate(path):
    report=read(path)
    d=path.parent
    openings=read(_binding(ROOT,report['opening_set']))['games']
    write_rows(d/'openings.jsonl',openings)
    extra=[]
    pairs=[]
    seen=set()
    for i,r in enumerate(report['games']):
        t=r['assignment']
        left,right=t['pair']
        key=left,right,t['opening'],t['swap']
        assert key not in seen
        seen.add(key)
        if (left,right) not in pairs:pairs.append((left,right))
        game=read(_binding(ROOT,r))
        if i<8:replay(game['log'])
        winner=r['result']['winner']
        z=0.5 if winner==0 else float((winner==1)==(t['swap']==0))
        extra.append(dict(stage=d.name,matchup=left+'/'+right,opening=opening_family(openings[t['opening']]),
            color='white' if t['swap'] else 'black',left=report['players'][left]['sha256'],
            right=report['players'].get(right,report['native'])['sha256'],score=z,ending=r['result']['reason'],
            plies=r['audit']['moves'],nodes=t['nodes'],actual_nodes=r['audit']['nodes'],
            seconds=sum(v['search'].get('seconds',0) for v in game['turns']),trace=r['path'],sha256=r['sha256'],
            verified=report['passed']))
    table(d/'games-detail.csv',extra)
    ok,summary=summarize_games(report['games'],report['settings'],1729,report['expected'],pairs)
    paired=pair_differences([x for x in report['games'] if x['assignment']['pair'][1]=='Misty-D4'],report['players'],1729,10000)
    checks=dict(complete=ok,intervals_match=all(v['score_fraction']==report['pairings'][k]['score_fraction']
        and list(v['opening_bootstrap_95'])==list(report['pairings'][k]['opening_bootstrap_95']) for k,v in summary.items()),
        differences_match=json.loads(json.dumps(paired))==report['comparisons'],overlap=report['training_overlap_games'],
        games=len(extra),wall=report['wall_seconds'],actual_nodes=sum(x['actual_nodes'] for x in extra))
    _write(d/'verification.json',checks)
    return report,checks

def opening_family(o):return o['seed']

def export():
    run=read(BASE/'run.json')
    stats={}
    reports={}
    files={}
    missing={}
    summary=read(BASE/'result.json') if (BASE/'result.json').exists() else {}
    lines=['# C10 覆盖与更新强度复验','实验日期：2026-12-13。','正式模型保留 PT-Terra-H512 H0。']
    if summary:
        lines.append(f"确认配方 {summary['candidate']}，开发入围 {summary['eligible']}，首种子通过 {summary['first']['passed']}，第二种子 {summary['second_reason']}，建议人工晋级审查 {summary['recommendation']}。")
    audit=read(DATA/'audit.json')
    lines+=['## 数据供给',f"重放 {audit['trajectories']} 条轨迹。原始 H0 决策数 {audit['raw_h0']}，最小间距 {audit['gap']} 半步。"]
    for k,v in audit['profiles'].items():
        lines.append(f"- {k} 共 {v['rows']} 个状态、{v['groups']} 个来源组。来源 {v['source']}，结果 {v['wld']}。")
    (DATA/'audit.md').write_text('\n\n'.join(lines)+'\n')
    lines+=['## 比赛','每项按开局族换色，胜计 1 分、和计半分。区间按开局族重采样 10000 次。A 与 B 用于筛选。']
    for stage in ('probe','history','development','confirmation','second_confirmation'):
        path=BASE/'evaluation'/stage/'result.json'
        if not path.exists():
            missing[stage]=summary.get('second_reason','incomplete') if stage=='second_confirmation' else 'incomplete'
            continue
        report,checks=evaluate(path)
        reports[stage]=report
        stats[stage]=checks
        lines.append(f"### {stage} 共 {len(report['games'])} 盘")
        for k,v in report['pairings'].items():
            lo,hi=v['opening_bootstrap_95']
            lines.append(f"- {k}，{v['wins']} 胜 {v['draws']} 和 {v['losses']} 负，得分 {v['score_fraction']:.2%}，95% 区间 {lo:.2%} 至 {hi:.2%}。")
    training()
    if summary and any(not all(v[k] for k in ('complete','intervals_match','differences_match')) or v['overlap'] for v in stats.values()):raise ValueError('independent verification failed')
    lines+=['## 假设与边界','以下开发对比均对共同 Misty-D4，按相同开局和执色配对。多模型筛选后的区间只作探索。']
    tests={}
    for h,stage,a,b in [('H1','history','Low-MC','R-MC'),('H1-L','development','G8-L-512','G8-N-512'),
        ('H2','development','G8-L-512','G2-L-512'),('H2-N','development','G8-N-512','G2-N-512'),
        ('H3','development','G2-L-512','Narrow-L-512'),('H4','development','G8-L-512','G8-L-128'),
        ('H4-one-pass','development','G8-L-512','G2-L-128'),('H5-8','development','T8-L-512','G8-L-512'),
        ('H5-16','development','T16-L-512','G8-L-512')]:
        v=reports.get(stage,{}).get('comparisons',{}).get(a+'-'+b)
        if v:
            lo,hi=v['opening_bootstrap_95']
            verdict='探索性支持' if lo>0 else '探索性反向证据' if hi<0 else '不确定'
            lines.append(f"- {h} {a} 相对 {b} 得分差 {100*v['difference']:+.2f} 个百分点，区间 {100*lo:+.2f} 至 {100*hi:+.2f}，{verdict}。")
            tests[h]=v
        else:missing[h]='未执行，见剩余预算与分支记录'
    lines.append('G2 与 G8 同为 512 步时分别遍历四次与一次。各一遍对比改变了计算预算。独立棋局数对照还受棋段分布影响。')
    if summary:
        lines.append('H6 首种子综合门槛'+('已通过。' if summary['first']['passed'] and summary['eligible'] else '未通过或仅为机制验证，尚不能确认自主学习的额外收益。'))
    lines.append('## 行为参考')
    for part in ('old','history'):
        d=BASE/'diagnosis'/part
        if (d/'result.json').exists():
            counts=read(d/'result.json')['counts']
            lines.append(f"- {part} 参考等级 {counts}。A 为有限步证明，B 仅为候选内稳定教师参考。")
            if (d/'teacher_error.json').exists():missing[part+'-teacher']=read(d/'teacher_error.json')
            for i,r in enumerate(read_jsonl(d/'search.jsonl')):
                if i<8:
                    for s in r['sources']:
                        path=ROOT/s['path']
                        files['diagnosis/examples/'+path.name]=path
        else:missing[part+'-diagnosis']='no verified receipt'
    (BASE/'diagnosis/decision.md').write_text('\n'.join(lines[lines.index('## 行为参考'):])+'\n')
    for origin in ('C5','C8'):
        included=Counter()
        for r in read_jsonl(DATA/'replays.jsonl'):
            k=r['split']
            if r['source']==origin and included[k]<8:
                files[f'data/examples/{origin}/{k}/'+(ROOT/r['path']).name]=_binding(ROOT,r)
                included[k]+=1
    missing['G16384']='可选扩量，未预设足以支持扩量的独立证据，优先保障确认。'
    if 'G8-L-1024' not in reports.get('development',{}).get('players',{}):missing['G8-1024']='剩余预算未达扩展门槛。'
    elapsed=time.time()-run['started']
    lines+=['## 预算',f"归档前累计 {elapsed/60:.1f} 分钟。未执行项见 missing.json。训练样本预算未含旧教师标注及对弈收集成本。",'后续优先在新开局复验有支持的固定配方。未通过门槛时保留 H0。']
    if summary:
        summary.update(paired_tests=tests,coverage=audit['groups'],schedules=stats,missing=list(missing))
        _write(BASE/'result.json',summary)
    _write(BASE/'missing.json',missing)
    _write(BASE/'timing.json',dict(elapsed_before_zip=elapsed,schedules=stats,remaining=run['deadline']-time.time(),
        process_cpu_seconds=time.process_time(),child_user_seconds=resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime))
    (BASE/'results.md').write_text('\n\n'.join(lines)+'\n')
    (BASE/'README.md').write_text('# C10 回传包\n\n实验日期：2026-12-13。\n\n先读 results.md、plan.md、missing.json。冻结版本见 protocol/revision.txt。在独立工作树用 PYTHONPATH=src 和原 WSL PyTorch 环境依次运行 python -B -m jungle_nnue.c10_history、c10_data、c10_diagnosis、c10_suite，各模块均须带 jungle_nnue 前缀。复现要另设新输出。原始训练权重及大轨迹保留本地，按回执路径和摘要定位。\n')
    (P/'revision.txt').write_text(subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True))
    (P/'source.diff').write_bytes(subprocess.check_output(['git','diff','111023d','HEAD'],cwd=ROOT))
    for p in BASE.rglob('*'):
        if p.is_file() and p.suffix not in ('.pt','.zip','.part') and not p.name.startswith('model-') and 'local-cache' not in p.parts:
            files[p.relative_to(BASE).as_posix()]=p
    for p in [*ROOT.glob('src/jungle_nnue/c10*.py'),*ROOT.glob('tests/test_c10*.py')]:
        files['source/'+p.relative_to(ROOT).as_posix()]=p
    target=BASE/'Jungle-NNUE-C10-review-20261213.zip'
    tmp=target.with_suffix('.part')
    manifest=[]
    if summary:
        _write(BASE/'status.json',dict(stage='matches_complete',official='H0',candidate=summary['candidate'],time=time.time()))
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for k,p in sorted(files.items()):
            data=p.read_bytes()
            if k.endswith('.json'):json.loads(data)
            if k.endswith('.jsonl'):
                for line in data.splitlines():json.loads(line)
            if k.endswith('.csv'):list(csv.reader(data.decode().splitlines(),strict=True))
            z.writestr(k,data)
            manifest.append(sha256(data).hexdigest()+'  '+k)
        z.writestr('manifest.sha256','\n'.join(manifest)+'\n')
    with zipfile.ZipFile(tmp) as z:
        for entry in manifest:
            h,k=entry.split('  ',1)
            assert sha256(z.read(k)).hexdigest()==h
    tmp.replace(target)
    receipt=bound(ROOT,target)
    receipt['bytes']=target.stat().st_size
    _write(BASE/'archive.json',receipt)
    print(receipt,flush=True)

if __name__=='__main__':export()
