"""Package C11 reports, complete match records and a compact upload subset."""
import csv,hashlib,json,random,shutil,subprocess,time,zipfile
from .c11_matches import BASE,ROOT,T,AN,P,EV,read,_binding,_write,table,analyze,primary,replay

def training():
    roster={}
    for seed in ('1729','1730','1731'):
        if not (T/seed/'roster.json').exists():continue
        roster.update(read(T/seed/'roster.json'))
        for arm in ('MC','TD8','S'):
            d=T/seed/arm
            r=read(d/'result.json')
            common=dict(seed=seed,arm=arm,lr=r['binding']['learning_rate'])
            curve=[]
            for a in r['curve']:
                dev=a['development']
                curve.append(dict(**common,step=a['step'],actual_exposure=a['step']*20,unique=a['unique'],
                    loss=a.get('window',{}).get('total_loss'),CE=dev['ce'],Brier=dev['brier'],MSE=dev['q_mse'],
                    teacher_CE=a['teacher_development']['ce'],parameter_drift=a['parameter_drift'],wall=a['elapsed']))
            table(d/'curve.csv',curve)
            table(d/'gradient.csv',[dict(**common,step=g['step'],components=json.dumps(g['components']),
                  gradient_norm=g['gradient_norm'],update_norm=g['update_norm']) for g in r['gradients']])
    _write(T/'model-manifest.json',roster)

def verify(group):
    d=EV/group
    summary=read(d/'summary.json')
    check=analyze(d/'games.csv')
    assert all(summary[k]==v for k,v in check.items())
    if group=='E':assert primary(check)==read(AN/'primary-tests.json')
    _write(d/'bootstrap.json',check)
    seeds=['1731'] if group=='F' else ['1729','1730']
    _write(d/'tactics.json',{s:read(T/s/'guards.json')['guards'] for s in seeds})
    dest=EV/'representative_replays'/group
    dest.mkdir(exist_ok=True,parents=True)
    with (d/'games.csv').open() as f:rows=list(csv.DictReader(f))
    seen=set()
    assert sum(int(r['included']) for r in rows)==summary['valid_games']
    for r in rows:
        file=_binding(ROOT,dict(path=r['trace_path'],sha256=r['trace_sha256']))
        key=(r['pairing'],r['wdl'])
        if key not in seen or not int(r['included']):
            shutil.copyfile(file,dest/(r['stage']+'-'+file.name))
            seen.add(key)
    for row in random.Random(73411).sample(rows,8):
        replay(read(ROOT/row['trace_path'])['log'])
    return summary

def brief(result,reports):
    lines=['# C11 跨种子复验','2026-12-14。正式模型保留 H0。','',
        '复用 C10 原始 1729，按原配方新增 1730。937 份棋谱重放，480 组共 8192 个局面。'
        '同种子 MC 与 TD8 每步相同 16 个自主局面和 4 个监督锚。TD8 混合 25% 冻结预测。'
        'S 每步 20 个教师样本等权，共享锚权重 20%，自主组为 15%。S 退化时，相对胜出不能证明超过 H0。',
        'H1 检验 MC 对 S，H2 检验 TD8 对 MC。区间仅描述固定权重的开局波动，不能推断所有训练种子。','']
    tests=read(AN/'primary-tests.json')
    for h,v in tests.items():
        j=v['joint']
        lines.append(f"{h} 联合得分差 {100*j['mean']:+.2f} 个百分点，97.5% 区间 [{100*j['ci975'][0]:+.2f}, {100*j['ci975'][1]:+.2f}]，"+('支持。' if v['supported'] else '证据不足。'))
    for group,r in reports.items():
        if group=='probe':continue
        lines.extend(['',f"## {group} 独立结果，共 {r['valid_games']} 盘",'','|左方/右方|胜和负|得分|95% 区间|','|---|---|---|---|'])
        for pair,x in sorted(r['pairs'].items()):
            lines.append(f"|{pair}|{x['wins']}/{x['draws']}/{x['losses']}|{x['mean']:.2%}|{x['ci95'][0]:.2%} 至 {x['ci95'][1]:.2%}|")
    for model,v in result['decision']['models'].items():
        failed=[s+' '+k for s,a in v['checks'].items() for k,b in a.items() if not b]
        lines.append('\n'+model+' 工程检查'+('未通过 '+', '.join(failed) if failed else '通过，可提交人工复核。'))
    lines.extend(['',f"独立 F 计划 {result['third_planned']} 盘，完成 {result['third_completed']} 盘。触发依据见 protocol/third-seed.json，F 单列。",
        '建议优先复核已通过工程检查的候选。若均未通过，暂停扩大训练。TD8 还需 H2 支持，正向结果仍可能源自正则化。',
        '对弈耗时为逐手搜索秒数之和。训练曲线曝光为累计总行数，unique 沿用原训练计数。历史结果单列，缺项见 missing.json。'])
    for name in ('C11-AI-brief.md','results.md','README.md'):(BASE/name).write_text('\n'.join(lines)+'\n')

def package(name,lite):
    files={}
    for p in sorted(BASE.rglob('*')):
        if not p.is_file() or p.suffix not in ('.json','.jsonl','.md','.py','.csv','.diff','.log'):continue
        k=p.relative_to(BASE).as_posix()
        if k=='archive.json' or k.startswith('training/fit-'):continue
        if lite and k.startswith('evaluation/jobs/'):continue
        files[k]=p
    temp=BASE/(name+'.part')
    hashes={}
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for k,p in files.items():
            raw=p.read_bytes()
            if k.endswith('.json'):json.loads(raw)
            elif k.endswith('.jsonl'):
                for row in raw.splitlines():json.loads(row)
            elif k.endswith('.csv'):
                with p.open() as f:
                    for row in csv.DictReader(f):assert None not in row
            hashes[k]=hashlib.sha256(raw).hexdigest()
            z.writestr(k,raw)
        z.writestr('manifest.sha256',''.join(h+'  '+k+'\n' for k,h in hashes.items()))
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None
        for k,h in hashes.items():assert hashlib.sha256(z.read(k)).hexdigest()==h
    with temp.open('rb') as f:
        digest=hashlib.sha256()
        for b in iter(lambda:f.read(1048576),b''):digest.update(b)
    dest=BASE/name
    temp.replace(dest)
    return dict(name=name,sha256=digest.hexdigest(),size=dest.stat().st_size)

def export():
    result=read(BASE/'result.json')
    training()
    reports={g:verify(g) for g in ['probe','E']+(['F'] if result['third_completed'] else [])}
    source=BASE/'source'
    source.mkdir(exist_ok=True)
    for pat in ('c11*.py','c10*.py','c9_targets.py','c3_rollouts.py','c3_training.py','c3_expansion.py','restart_matches.py','c7_pipeline.py'):
        for p in (ROOT/'src/jungle_nnue').glob(pat):shutil.copyfile(p,source/p.name)
    (source/'changes.diff').write_bytes(subprocess.check_output(['git','diff','3e42b19','HEAD'],cwd=ROOT))
    (source/'commands.md').write_text('从独立工作树执行，PYTHONPATH=src OMP_NUM_THREADS=1。先运行 python -Bu -m jungle_nnue.c11_prepare，再运行 python -Bu -m jungle_nnue.c11_matches。\n')
    _write(BASE/'missing.json',dict(omitted='模型权重及原始来源库留在本地。精简包仅含代表性对弈。',F=read(P/'third-seed.json'),
        incomplete=result['third_completed']!=result['third_planned'],stage=read(BASE/'status.json')))
    _write(BASE/'timing.json',dict(run=read(BASE/'run.json'),archive_started=time.time(),
        events=[json.loads(x) for x in (BASE/'events.jsonl').read_text().splitlines()]))
    brief(result,reports)
    files=[package('C11-AI-lite.zip',True),package('Jungle-NNUE-C11-review-20261214.zip',False)]
    _write(BASE/'archive.json',dict(files=files,finished=time.time()))

if __name__=='__main__':export()
