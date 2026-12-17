"""Read saved C17 audits, reconstruct diagnostics and write a Chinese report."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
from jungle_nnue import c15_collect as source, playground_simd as assets
from jungle_nnue.c16_policy import summarize, onehot
from jungle_nnue.c17_calibration import score_dataset, metrics, calibrated
from jungle_nnue.engine.rules import Position
from jungle_nnue.engine.game import position_hash, Game
from jungle_nnue.engine.context import observation
from jungle_nnue.engine.profiles import digest
from jungle_nnue.restart_matches import _write

ROOT=source.ROOT
BASE=ROOT / "artifacts/runs/rl-c17/coverage-v1"
DOCS=ROOT / "docs/experiments/rl-c17"
read=assets.read


def interval(values, seed=74718):
    values=np.asarray(values, dtype=float)
    idx=np.random.default_rng(seed).integers(0,len(values),(20000,len(values)))
    return np.quantile(values[idx].mean(1),[.025,.975]).tolist()


def main():
    receipt=read(DOCS / "summary.json")
    for ref in receipt['evidence']:
        source.checked(ref)
    cfg=read(ROOT / "configs/experiments/rl-c17/coverage.json")
    roots=read(BASE / "roots.json")
    proto=read(BASE / "source-protocol.json")
    population=read(BASE / "population.json")
    if len(roots)!=512 or len({r['board_family'] for r in roots})!=512:
        raise ValueError("root count or mirror dedup differs")
    if Counter(r['split'] for r in roots)!=dict(fit=384,heldout=128):
        raise ValueError("family split differs")
    for family in range(64):
        for side in (-1,1):
            selected=[r for r in roots if r['family']==family and r['producer_side']==side]
            if [r['relative_slot'] for r in selected]!=[0,1,2,3]:
                raise ValueError("four stage slots per color differ")
            if [r['offset'] for r in selected]!=sorted(r['offset'] for r in selected):
                raise ValueError("source stage order differs")
    source_games={}
    for root in roots:
        if root['split']!=("heldout" if root['family']%4==3 else "fit"):
            raise ValueError("family split drift")
        pos=Position.from_dict(root['position'])
        if pos.side!=root['producer_side'] or position_hash(pos)!=root['state_sha256'] or source.family(pos)!=root['board_family']:
            raise ValueError("full root or mirror family differs")
        path=source.checked(root['source_game'])
        if path not in source_games:
            packet=read(path)
            if digest(packet['data'])!=packet['sha256']:
                raise ValueError("source packet checksum")
            source_games[path]=packet['data']
        data=source_games[path]
        if (data['overlap'] or data['family']!=root['source_family']
                or population['accepted'][root['family']]!=root['source_family']):
            raise ValueError("source family acceptance differs")
        off=root['offset']
        if (root['history']['moves']!=data['log']['moves'][:off]
                or Game.replay(root['history']).position!=pos
                or root['baseline_outcome']!=data['log']['result']['winner']*pos.side
                or root['baseline_trajectory']!=digest([m['move'] for m in data['log']['moves'][off:]])):
            raise ValueError("deterministic suffix binding")
    rows=[]
    rproto=read(BASE / "rollouts/protocol.json")
    for i in range(4096):
        packet=read(BASE / f"rollouts/audit-{i:04}.json")
        row=packet['data']
        if digest(row)!=packet['sha256'] or row['id']!=i or row['run']!=digest(rproto):
            raise ValueError("saved audit binding")
        rows.append(row)
    recalculated=summarize(rows,roots,cfg)
    if any(receipt[k]!=v for k,v in recalculated.items()):
        raise ValueError("independent aggregate differs")
    predictions={}
    for name,model in proto['binding']['models'].items():
        ref=model['source'];portable=assets.portable_model(str(ROOT),ref['path'],ref['sha256'])
        predictions[name]=np.asarray([portable.predict(observation(Position.from_dict(r['position']))) for r in roots])
    params=read(ROOT / "configs/experiments/rl-c17/calibration.json")
    labels=np.asarray([[onehot(y) for y in m['outcomes']] for m in receipt['root_metrics']])
    families=np.asarray([r['family'] for r in roots])
    cal=read(BASE / "expanded-calibration.json")
    if score_dataset(predictions,labels,families,params,lambda f:f%4==3)!=cal['results']:
        raise ValueError("expanded calibration recomputation differs")
    holdout=np.asarray([r['split']=="heldout" for r in roots]);stages=[]
    for j in range(4):
        selected=[m for m in receipt['root_metrics'] if roots[m['root']]['relative_slot']==j]
        rs=[roots[m['root']] for m in selected]
        cluster=[np.mean([m['soft_brier']-m['single_brier'] for m in selected if m['family']==f]) for f in sorted(set(families))]
        mask=holdout & np.asarray([r['relative_slot']==j for r in roots])
        raw=metrics(predictions['M1'][mask],labels[mask,4:],params['probability_floor'],5)
        p=cal['results']['M1']['parameters']
        q=calibrated(predictions['M1'],p['temperature'],p['draw_bias'],params['probability_floor'])
        adjusted=metrics(q[mask],labels[mask,4:],params['probability_floor'],5)
        plies=[r['position']['ply'] for r in rs]
        pieces=[sum(v!=0 for v in r['position']['board']) for r in rs]
        stages.append(dict(slot=j,roots=len(rs),ply_min=min(plies),ply_mean=float(np.mean(plies)),ply_max=max(plies),
                           mean_pieces=float(np.mean(pieces)),all_16_pieces=sum(n==16 for n in pieces),
                           mean_no_capture=float(np.mean([r['position']['no_capture'] for r in rs])),
                           soft_brier=float(np.mean([m['soft_brier'] for m in selected])),
                           single_brier=float(np.mean([m['single_brier'] for m in selected])),
                           mean_half_total_variation=float(np.mean([m['half_total_variation'] for m in selected])),
                           soft_minus_single_ci95=interval(cluster),unanimous=sum(m['unanimous'] for m in selected),
                           heldout_raw=raw,heldout_calibrated=adjusted))
    prior=labels[~holdout,:4].mean((0,1));priorp=np.tile(prior,(int(holdout.sum()),1))
    prior_metrics=metrics(priorp,labels[holdout,4:],params['probability_floor'],5)
    m1=cal['results']['M1']
    adjusted=calibrated(predictions['M1'],m1['parameters']['temperature'],m1['parameters']['draw_bias'],params['probability_floor'])
    clean=holdout & np.asarray([not m['protected_overlap'] for m in receipt['root_metrics']])
    clean_raw=metrics(predictions['M1'][clean],labels[clean,4:],params['probability_floor'],5)
    clean_cal=metrics(adjusted[clean],labels[clean,4:],params['probability_floor'],5)
    clean_difference=((labels[clean,4:]-adjusted[clean,None,:])**2).sum(2).mean(1)-((labels[clean,4:]-predictions['M1'][clean,None,:])**2).sum(2).mean(1)
    clean_clusters=[float(clean_difference[families[clean]==f].mean()) for f in sorted(set(families[clean]))]
    sensitivity=dict(roots=int(clean.sum()),excluded_roots=[r['id'] for r in roots if r['split']=='heldout' and not clean[r['id']]],
                     parameters_refitted=False,raw=clean_raw,calibrated=clean_cal,
                     paired_family_mean_difference=float(np.mean(clean_clusters)),ci95=interval(clean_clusters))
    difference=((labels[holdout,4:]-adjusted[holdout,None,:])**2).sum(2).mean(1)-((labels[holdout,4:]-priorp[:,None,:])**2).sum(2).mean(1)
    prior_delta=[float(difference[families[holdout]==f].mean()) for f in sorted(set(families[holdout]))]
    independent=dict(record_date="2026-12-17",aggregate_recomputed=True,calibration_recomputed=True,
                     complete_roots_verified=512,unique_source_trajectories=len(source_games),reused_root_suffixes=512,
                     stages=stages,unprotected_heldout_sensitivity=sensitivity,posthoc_constant_prior=dict(fit_only=prior.tolist(),heldout=prior_metrics,
                         calibrated_M1_minus_prior=float(np.mean(prior_delta)),ci95=interval(prior_delta),
                         scope="posthoc reference only; never selects calibration or checkpoints"))
    _write(BASE / "diagnostics.json",independent)
    _write(BASE / "calibration-predictions.json",dict(predictions={n:p.tolist() for n,p in predictions.items()},families=families.tolist(),
                                                        root_sha256=[r['state_sha256'] for r in roots]))
    light=dict(record_date="2026-12-17",development_C16=read(ROOT / "artifacts/runs/rl-c17/calibration-v1/summary.json"),
               expanded=cal,independent=independent,evidence=[source.reference(BASE/n) for n in ("diagnostics.json","calibration-predictions.json","expanded-calibration.json")])
    _write(DOCS / "calibration-summary.json",light)
    gain=100*(1-receipt['mean_soft_brier']/receipt['mean_single_brier'])
    stage_lines=[f"| {s['slot']+1} | {s['roots']} | {s['ply_min']}～{s['ply_max']}／{s['ply_mean']:.2f} | {s['mean_pieces']:.2f} | {s['soft_brier']:.6f} | {s['single_brier']:.6f} | {s['unanimous']} |" for s in stages]
    stage_calibration_lines=[f"| {s['slot']+1} | {s['heldout_raw']['roots']} | {s['heldout_raw']['brier']:.6f} | {s['heldout_calibrated']['brier']:.6f} | {s['heldout_raw']['mean_predicted'][2]*100:.2f}% | {s['heldout_raw']['mean_observed'][2]*100:.2f}% |" for s in stages]
    calibration_lines=[]
    for name in ("M1","H0"):
        v=cal['results'][name];p=v['parameters']
        calibration_lines.append(f"| {name} | {p['temperature']}／{p['draw_bias']} | {v['raw']['brier']:.6f}→{v['calibrated']['brier']:.6f} | {v['raw']['cross_entropy']:.6f}→{v['calibrated']['cross_entropy']:.6f} | {v['calibrated_minus_raw']:+.6f} | {v['ci95'][0]:+.6f}～{v['ci95'][1]:+.6f} |")
    ci=receipt['soft_minus_single_ci95']
    supported="区间支持降低" if ci[1]<0 else "区间未确认降低"
    calibration_supported="区间支持降低" if m1['ci95'][1]<0 else "区间未确认降低"
    text=f"""# C17｜跨阶段同根标签与概率校准结果

实验日期：2026-12-17。更新日期：2026-12-17。

512个跨阶段根的4次平均标签相对单次，独立终局Brier降低{gain:.2f}%，{supported}。M1的扩展留出校准{calibration_supported}。本轮没有执行优化器，不能报告模型棋力提升。

## 同根标签估计

64个新来源族换色得到128盘来源棋谱，全部通过隔离与供给条件，无备用族替换。从中选512个镜像去重根，每族8根；每根8条受控续局，共4096条。512份确定性标签与路径复用128条来源轨迹的对应后缀，不计为512盘新确定性对局。

| 指标 | 实测 |
|---|---:|
| 前4次平均标签Brier，对后4次终局 | {receipt['mean_soft_brier']:.6f} |
| 第1次单次标签Brier，对后4次终局 | {receipt['mean_single_brier']:.6f} |
| 平均减单次／按64族95%区间 | {receipt['soft_minus_single']:+.6f}／{ci[0]:+.6f}～{ci[1]:+.6f} |
| 来源确定性标签Brier | {receipt['mean_deterministic_brier']:.6f} |
| 前后两半经验分布平均总变差 | {receipt['mean_half_total_variation']:.6f} |
| 8次终局一致根 | {receipt['unanimous_roots']}／512 |
| 多条实际轨迹根 | {receipt['roots_with_multiple_trajectories']}／512 |

Brier为三个类别向量与终局one-hot的平方差之和，范围0～2。每根先对后4次终局平均，再按来源族保持根、颜色和重复的依赖，20000次bootstrap。平均标签多用了3次续局；本结果不是等算力训练收益。来源确定性标签来自另一策略，不能将其差异单独归因于去噪。

## 覆盖范围

| 每盘相对分位档 | 根数 | 绝对ply范围／均值 | 平均存活子 | 平均标签Brier | 单次标签Brier | 8次一致根 |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(stage_lines)}

分位在每盘首次出现的M1去重棋盘序列上选取；末档是相对后段，不等同于绝对残局。末档仍有{stages[-1]['all_16_pieces']}／128根保留16子。完整行棋方、绝对ply、无吃子计数及400／200规则都保留。每个根重新开启24半步受控窗口，因此受控标签描述根相对策略，不是原整盘确定性策略或最优价值。阶段校准和标签区间详见[概率与独立复核摘要](calibration-summary.json)。

末档128根的8次结果全部一致，单次与平均标签误差均为0；这档没有平均标签的额外收益。全体总变差降低也受这类根影响，前三档平均总变差仍为{np.mean([s['mean_half_total_variation'] for s in stages[:3]]):.6f}，不能由全体均值宣称随机标签已稳定。仍有344根出现多个终局。

## 概率校准

48拟合族的384根只用前4次终局拟合；16留出族128根只用后4次终局评价。温度和和棋logit偏置沿用事前7×7网格，按拟合CE选定；没有追加网格。H0只作相同输入的静态评价参照。

| 模型 | 温度／和棋偏置 | 留出Brier | 留出CE | Brier差 | 按16族95%区间 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(calibration_lines)}

同一组全局参数固定后，分阶段留出结果如下，未对各阶段重新调参。

| 相对分位档 | 留出根 | M1原Brier | 校准Brier | 原和棋预测 | 观测和棋 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(stage_calibration_lines)}

前三档误差点估计下降，末档从{stages[-1]['heldout_raw']['brier']:.6f}增至{stages[-1]['heldout_calibrated']['brier']:.6f}。全体收益不能推广到每个阶段，这也是不直接将全局校准变换接入搜索的具体限制。

M1留出平均和棋预测{m1['raw']['mean_predicted'][2]*100:.2f}%，观测{m1['raw']['mean_observed'][2]*100:.2f}%；校准后{m1['calibrated']['mean_predicted'][2]*100:.2f}%。原生与便携输出最大误差{max(cal['native_reference_errors'].values()):.3g}。这检验原网络概率与当前受控续局结果的对应关系，不证明最优局面价值算错；诊断变换不接入网络、搜索或正式默认。

参数选择限于已冻结网格；若落在边界，只保留该诊断，不据留出结果扩网格或追加调参。

主诊断按原协议保留保护碰撞根。额外排除留出碰撞根{sensitivity['excluded_roots']}后，{sensitivity['roots']}根的M1 Brier为{clean_raw['brier']:.6f}→{clean_cal['brier']:.6f}，按来源族配对差{float(np.mean(clean_clusters)):+.6f}，95%区间{sensitivity['ci95'][0]:+.6f}～{sensitivity['ci95'][1]:+.6f}。参数没有重拟合；后续模型诊断使用这份未碰撞留出清单，完整128根仅作原协议诊断保留。

旧C16开发诊断单独保留：M1和棋预测59.79%／观测21.09%，Brier0.904492→0.655812。旧样本不与扩展样本合并。事后补充仅用拟合族拟合的常量类别先验，留出Brier为{prior_metrics['brier']:.6f}；校准M1减常量先验为{float(np.mean(prior_delta)):+.6f}，95%区间{independent['posthoc_constant_prior']['ci95'][0]:+.6f}～{independent['posthoc_constant_prior']['ci95'][1]:+.6f}。该参照帮助区分类别比例修正与局面信息，不参与参数或检查点选择。

## 资源、隔离与复核

来源与受控采集活动{receipt['activity_seconds']:.2f}秒，在4800秒额度内，12物理核。完整来源主体、4096条续局的主体／候选补搜／实际动作、原前缀、策略种子和终局均由保存数据独立核验；没有重复搜索或重跑已完成棋谱。接手时原任务仍在运行，额外恢复尝试被锁拒绝，没有产生重复采集或另一次活动记录。

实际干预{receipt['interventions']}次，补搜{receipt['probe_calls']}次／占总节点{receipt['probe_node_fraction']*100:.2f}%，零完成补搜{receipt['zero_probes']}次，保护碰撞根{receipt['protected_overlap_roots']}个。当前受控策略共{receipt['wdl'][0]}胜{receipt['wdl'][1]}和{receipt['wdl'][2]}负，得分{receipt['score']*100:.2f}%；这是采集策略结果，不是模型升级对局。后续评测须排除本轮全部实际来源及续局轨迹。

采集实现冻结于42570de，原始数据在artifacts/runs/rl-c17/coverage-v1。运行绑定见[采集摘要](summary.json)，包含完整根、原始记录／审核索引、模型、原生库及源码哈希。独立报告再次核对512完整根和来源后缀、重算4096份审核聚合与校准，均与已保存结果一致。命令为PYTHONPATH=src python3 -B scripts/summarize_c17.py；只读保存数据，不启动采集或训练。

## 后续短训

匹配384拟合根的来源确定性硬标签、受控第1次硬标签和受控前4次平均标签；旧教师继续监督另作控制。所有候选仍标为准备状态，128留出根不进入训练。完整配置与限制见[短训准备](short-train.md)，当前不运行优化器、内部模型赛或外部赛。
"""
    (DOCS / "results.md").write_text(text,encoding="utf-8")
    print(json.dumps(dict(roots=512,new_rollouts=4096,label_gain_percent=gain,calibrated_M1_minus_raw=m1['calibrated_minus_raw'],ci95=m1['ci95'],training_executed=False)))


if __name__=="__main__":
    main()
