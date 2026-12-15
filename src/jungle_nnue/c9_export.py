"""Archive evidence and report incomplete branches explicitly."""
from hashlib import sha256
import subprocess,zipfile,time,json
from .c9_diagnosis import ROOT,BASE,D,OLD,CONFIG,read,read_jsonl,_write,correct,M,S
from collections import Counter

def export():
    lines=['# C9 关键局面与短程回传','实验日期：2026-12-13。','正式权重保留 H0。']
    summary=read(BASE/'status.json')
    lines.append('运行状态 '+summary['stage']+'。')
    examples=[]
    groups=Counter()
    for p in sorted((D/'search').glob('*.json')):
        r=read(p)
        grade=r['grade']
        if grade=='U':continue
        h,m=[correct(r,r['960'][n]['move']) for n in ('H0',M)]
        kind='共同正确' if h and m else '共同错误' if not h and not m else '改善' if m else '退化'
        if groups[grade+kind]<2:
            examples.append((p,r,grade+kind))
        groups[grade+kind]+=1
    lines+=['## 复盘','A 为有限步独立证明，C 为 H0 深搜参考。抽样比例不能外推到实战。',str(dict(groups))]
    files={}
    for p,r,kind in examples:
        lines.append(f"- {kind}，{r['key']}，H0 {r['960']['H0']['move']}，MC4 {r['960'][M]['move']}，见 diagnosis/search/{p.name}")
        for source in r['sources']:
            path=ROOT/source['path']
            files['diagnosis/history/'+path.name]=path
    (D/'decision.md').write_text('\n\n'.join(lines)+'\n')
    lines+=['## 目标可靠性','以同根后四次终局均值为参照，报告 WLD 平方距离。']
    if (BASE/'targets/result.json').exists():
        metrics=read(BASE/'targets/result.json')
        for key,value in metrics['mse'].items():
            lines.append(f'- {key}  {value:.5f}')
        lines.append(f"广覆盖训练 {metrics['wide']} 根，开发 {metrics['dev']} 根，保留 {metrics['hold']} 根。来源组内存在相关性。")
    lines+=['## 对弈','开发赛用于筛选。未入围时确认仅为机制对照。区间按开局族重采样，未校正多重比较。']
    for stage in ('probe','development','confirmation','second_confirmation'):
        path=BASE/f'evaluation/{stage}/result.json'
        if not path.exists():
            lines.append(stage+' 未完成。')
            continue
        report=read(path)
        lines.append(f"### {stage}  {len(report['games'])} 盘，通过核验 {report['passed']}")
        for pair,v in report['pairings'].items():
            lines.append(f"- {pair}  {v['wins']}胜 {v['draws']}和 {v['losses']}负，得分 {v['score_fraction']:.2%}，95% 区间 {v['opening_bootstrap_95']}")
    lines+=['## 结论边界',json.dumps(summary,ensure_ascii=False),'保留 H0。复盘和旧根的目标距离仅作诊断。未执行奖励塑形或多代策略迭代。']
    (BASE/'results.md').write_text('\n\n'.join(lines)+'\n')
    (BASE/'README.md').write_text('# C9 复核包\n\n实验日期：2026-12-13。\n\n先读 results.md 和 status.json。旧轨迹按 targets/trajectories.jsonl 在 C8 原包定位。权重保留本地。按冻结版本在仓库根设置 PYTHONPATH=src，依次用 python -B -m jungle_nnue.c9_diagnosis、jungle_nnue.c9_targets、jungle_nnue.c9_pipeline，复现须另设独立输出目录。\n')
    revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    (BASE/'protocol').mkdir(exist_ok=True)
    (BASE/'protocol/revision.txt').write_text(revision+'\n')
    (BASE/'protocol/source.diff').write_bytes(subprocess.check_output(['git','diff','e3754d3',revision],cwd=ROOT))
    for path in BASE.rglob('*'):
        if path.is_file() and path.suffix not in ('.zip','.part','.pt') and not path.name.startswith('model-'):
            files[path.relative_to(BASE).as_posix()]=path
    for path in [*ROOT.glob('src/jungle_nnue/c9*.py'),CONFIG,ROOT/'tests/test_c9_td.py',ROOT/'docs/experiments/rl-c9/plan.md']:
        files['source/'+path.relative_to(ROOT).as_posix()]=path
    path=BASE/'Jungle-NNUE-C9-review-20261213.zip'
    pending=path.with_suffix('.part')
    manifest=[]
    with zipfile.ZipFile(pending,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for k,v in sorted(files.items()):
            data=v.read_bytes()
            z.writestr(k,data)
            manifest.append(sha256(data).hexdigest()+'  '+k)
        z.writestr('manifest.sha256','\n'.join(manifest)+'\n')
    with zipfile.ZipFile(pending) as z:
        assert z.testzip() is None
    pending.replace(path)
    print('archive',path,sha256(path.read_bytes()).hexdigest(),flush=True)

if __name__=='__main__':export()
