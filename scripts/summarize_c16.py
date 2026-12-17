"""Read-only C16 target estimator checks and report generation; no training."""
from collections import defaultdict
import json,math
from pathlib import Path
import numpy as np
from jungle_nnue import c16_rollouts as run,playground_simd as assets
from jungle_nnue.restart_matches import _write

def main():
    base=run.BASE;folder=run.ROOT/'docs/experiments/rl-c16';receipt=assets.read(folder/'summary.json')
    for r in receipt['evidence']:run.checked(r)
    s=assets.read(base/'summary.json');roots=assets.read(base/'roots.json');root_rows=s['root_metrics']
    for m in root_rows:
        labels=np.eye(3)[[0 if y==1 else 1 if y==-1 else 2 for y in m['outcomes']]];a=labels[:4].mean(0);b=labels[4:]
        soft=float(((b-a)**2).sum(1).mean());hard=float(((b-labels[0])**2).sum(1).mean())
        if not math.isclose(soft,m['soft_brier'],abs_tol=1e-12) or not math.isclose(hard,m['single_brier'],abs_tol=1e-12) or not np.array_equal(a,m['fit_mean']):raise ValueError('independent estimator aggregation differs')
    frames=defaultdict(list)
    for m in root_rows:frames[m['family']].append(m)
    delta=np.asarray([sum(m['soft_brier']-m['single_brier'] for m in g)/2 for _,g in sorted(frames.items())]);rng=np.random.default_rng(run.CFG['bootstrap_seed']);idx=rng.integers(0,len(delta),(20000,len(delta)));ci=np.quantile(delta[idx].mean(1),[.025,.975]).tolist()
    if not math.isclose(float(delta.mean()),s['soft_minus_single'],abs_tol=1e-12) or ci!=s['soft_minus_single_ci95']:raise ValueError('paired interval aggregation differs')
    gain=1-s['mean_soft_brier']/s['mean_single_brier'] if s['mean_single_brier'] else None
    group_table=[]
    for side in (1,-1):
        g=[m for m in root_rows if m['producer_side']==side];group_table.append(f"| M1执{'黑' if side==1 else '白'} | {len(g)} | {sum(m['unanimous'] for m in g)} | {sum(m['distinct_trajectories']>1 for m in g)} | {np.mean([m['soft_brier'] for m in g]):.6f} | {np.mean([m['single_brier'] for m in g]):.6f} |")
    row_table=[]
    for m in root_rows:
        row_table.append(f"| {m['root']} | {m['family']} | {m['producer_side']:+d} | {','.join(map(str,m['outcomes']))} | {m['distinct_trajectories']} | {m['soft_brier']:.4f} | {m['single_brier']:.4f} | {m['half_total_variation']:.3f} |")
    _write(base/'estimator-check.json',dict(record_date='2026-12-17',source=run.ref(Path(__file__).resolve()),roots=len(root_rows),mean_difference=float(delta.mean()),ci95=ci,checked=True,evidence=[run.ref(base/'summary.json'),run.ref(base/'roots.json')]))
    size=sum(p.stat().st_size for p in base.iterdir() if p.is_file())/2**20
    gain_text=f'{gain*100:.2f}%' if gain is not None else '不适用（单次误差为零）'
    conclusion='本批次中4次平均标签对独立受控终局的Brier误差更低，按开局族配对区间也低于0。' if ci[1]<0 else '本批次配对区间包含0或非负，尚未确认平均标签对独立受控终局的稳定优势。'
    text=f'''# C16｜同完整根受控续局与平均标签结果

实验日期：2026-12-17。更新日期：2026-12-17。

64个完整根、每根8次、512条新受控续局已完成，全部前缀／主搜索／候选补搜／实际落子／真实终局保存核验通过。64条确定性对照和旧预算标签直接复用C15，没有重跑。两份模型及共同增量哈希库固定，不训练、不开展外部赛、不修改默认。

{conclusion} 平均标签与单次标签来自同一受控策略，前4次构造估计，后4次使用不重叠随机种子检验。这里只检验标签估计，不是新模型训练收益或真实最优胜率证明。

## 主结果

| 指标 | 结果 |
|---|---:|
| 前4次平均MC，对后4次终局的平均Brier | {s['mean_soft_brier']:.6f} |
| 第1次单次MC，对后4次终局的平均Brier | {s['mean_single_brier']:.6f} |
| 平均减单次的配对差 | {s['soft_minus_single']:+.6f} |
| 按32开局族重采样的95%区间 | {ci[0]:+.6f}～{ci[1]:+.6f} |
| 相对单次Brier降低 | {gain_text} |
| 旧确定性基准标签，对后4次受控终局的Brier | {s['mean_deterministic_brier']:.6f} |
| 两半各4次经验分布的平均总变差 | {s['mean_half_total_variation']:.6f} |
| 8次终局标签全部一致的根 | {s['unanimous_roots']}／64 |
| 有多条不同实际轨迹的根 | {s['roots_with_multiple_trajectories']}／64 |

Brier为三个类别预测向量与真实one-hot终局的平方误差之和，范围0～2，越低越好。以根为单位计算，再合并同一开局的两色配对，重采样20000次，种子74516；不能把512条续局当成512个独立起点。前4次平均相比单次多用了3次续局，成本不同，不能当成等算力训练结论。

确定性基准属于另一种续局策略，其误差差异包含策略改变；不从该对照单独证明平均收益。8次经验均值也不能认证真实概率。两半平均总变差0.383，且64根全部出现不止一种终局，说明样本均值仍不稳定。本批根全部是开局后首个M1决策，尚未覆盖中后盘；有限样本和未触发分支的边界仍保留。

## 分色与轨迹

| 起点类型 | 根数 | 8标签一致 | 多轨迹根 | 平均标签Brier | 单次标签Brier |
|---|---:|---:|---:|---:|---:|
{chr(10).join(group_table)}

新受控续局从M1看共{s['wdl'][0]}胜{s['wdl'][1]}和{s['wdl'][2]}负，得分{s['score']*100:.3f}%。这是一种新受控采集策略的结果，不能解释为模型变强，也不是正式对弈确认。不同轨迹不一定产生不同终局；区分路径探索与标签变化。

## 策略、计算与隔离

[冻结协议](plan.md)、configs/experiments/rl-c16/continuations.json和实现冻结于a6a6e81。所有根来自C15共同3072条件，完整计步和原棋谱前缀保留；M1执白根在原H0一手之后，不把不同完整状态合并。主体双方各3072节点，50000项TT，64层上限，Float64与直接攻防穴不变。

仅前24半步尝试25%近分改选，双方按各自原模型评分；两候选分别以当前决策者的同一模型补搜至主体完成深度减一，各至多8192节点，差值不超过0.05且通过既有静着／攻防穴／立即被吃检查才改选。更长变化没有安全或棋力证明。补搜零完成独立记账，不编造分数，拒绝改选。主体PV和首选始终保留，实际落子另存。

新数据主体决策{s['main_decisions']}次，实际干预{s['interventions']}次，资格{s['eligible_decisions']}次，补搜调用{s['probe_calls']}次；主体{s['main_nodes']}节点、补搜{s['probe_nodes']}节点，补搜占总节点{s['probe_node_fraction']*100:.2f}%。零完成补搜{s['zero_probes']}次，未当候选评分。活跃时间{s['activity_seconds']:.2f}秒，在2400秒额度内，12个不同物理核按局并行，保存复核另计；目录约{size:.1f}MiB。

{s['protected_overlap_roots']}个根的至少一条新轨迹碰撞C15保护集。全体64根保留在本轮诊断，碰撞根标记隔离失败，未来训练不能直接纳入；所有平均向量仍为诊断数据，不生成训练池。未来正式评测需要排除C15／C16全部实际候选轨迹，未运行C15预留的未来评测开局。

六项相关检查通过，覆盖同深度近分、无评分零补搜拒绝、白方前缀及计数、两组重复Brier／族配对、确定性重复和恢复复用，以及真实C15前缀／主搜索复现。保存核验重放策略种子与实际动作，主体与补搜均审核身份／预算／PV，完成轨迹按摘要缓存复用，不重打比赛。末尾纯汇总再独立重算64根Brier和配对区间。

## 下一步

C16完成标签估计诊断，尚无新模型或训练增益结论。后续C17先检查当前冻结模型的概率校准，并设计足够独立根、同样本数／更新量／教师锚的短训对照。需要分别检验单次与平均标签、采集策略改变和额外计算成本；不把64根上的估计收益直接推广为模型提升。训练和外部保护继续暂缓，原默认不变，未push。

机器摘要见[summary.json](summary.json)。逐根结果保留8次终局（胜1／负−1／和0）、轨迹数量和两半差异：

| 根 | C15族 | M1方向 | 8次终局 | 不同轨迹 | 平均Brier | 单次Brier | 两半总变差 |
|---|---:|---:|---|---:|---:|---:|---:|
{chr(10).join(row_table)}
'''
    (folder/'results.md').write_text(text)
    print('C16 estimators rechecked and report written')
if __name__=='__main__':main()
