"""Saved C15 results and exact-anchor policy dependence; no search or training."""
from collections import defaultdict,Counter
import json
from pathlib import Path
from jungle_nnue.c15_collect import ROOT,BASE,reference,checked
from jungle_nnue import playground_simd as assets
from jungle_nnue.restart_matches import _write

def main():
    receipt=assets.read(ROOT/'docs/experiments/rl-c15/summary.json')
    for ref in receipt['evidence']:checked(ref)
    s=assets.read(BASE/'summary.json');anchors=assets.read(BASE/'anchors.json');arms=('768-3072','3072-3072','8192-3072');groups=defaultdict(dict)
    for r in anchors:
        if r['condition'] not in arms:continue
        key=r['state_sha256']
        if r['condition'] in groups[key]:raise ValueError('duplicate exact anchor within condition')
        groups[key][r['condition']]=dict(game_id=r['id'],outcome=r['outcome'])
    if len(groups)!=64 or any(set(g)!=set(arms) for g in groups.values()):raise ValueError('incomplete exact-anchor triplets')
    rows=[dict(state_sha256=k,conditions=v,consistent=len({r['outcome'] for r in v.values()})==1) for k,v in sorted(groups.items())]
    _write(BASE/'same-root-diagnostic.json',rows)
    diagnostic=dict(record_date='2026-12-17',kind='posthoc_saved_policy_dependence',conditions=arms,exact_states=len(rows),consistent=sum(r['consistent'] for r in rows),different=sum(not r['consistent'] for r in rows),patterns=[dict(outcomes=list(pattern),count=count) for pattern,count in sorted(Counter(tuple(r['conditions'][a]['outcome'] for a in arms) for r in rows).items())],source=reference(Path(__file__).resolve()),evidence=[reference(BASE/'anchors.json'),reference(BASE/'same-root-diagnostic.json')],interpretation='different continuation policies; not label error rate, no training targets exported')
    folder=ROOT/'docs/experiments/rl-c15';_write(folder/'same-root-diagnostic.json',diagnostic)
    table=[];labels=[]
    for key,r in s['results'].items():
        table.append(f"| {key.replace('-', '／')} | {r['wdl'][0]}／{r['wdl'][1]}／{r['wdl'][2]} | {r['score']*100:.2f}% | {r['mean_depth']:.2f} | {r['repeat_fraction']*100:.2f}% | {r['unique_families']} | {r['unique_per_core_hour']:.0f} |")
        c=r['counts'];n=c['turns'];labels.append(f"| {key.replace('-', '／')} | {c['label_win']/n*100:.2f}% | {c['label_draw']/n*100:.2f}% | {c['label_loss']/n*100:.2f}% |")
    comps=[]
    for key,r in s['comparisons'].items():
        a,b=key.split('/');lo,hi=r['ci95'];comps.append(f"| {a} 对 {b} | {100*r['score_delta']:+.2f} | {100*lo:+.2f}～{100*hi:+.2f} | {r['identical_first_M1_states']} | {r['changed_outcome_at_identical_first_M1_state']} |")
    text=f'''# C15｜双方搜索预算与经验质量结果

实验日期：2026-12-17。更新日期：2026-12-17。

320原始盘／320有效盘、五条件各64盘已完成全部棋谱和逐层搜索审核。没有历史碰撞、补赛、技术故障或零完成。双方权重和共同增量哈希引擎固定，没有新训练、外部比赛或默认切换。

本轮进一步显示固定对手预算会显著影响生产方得分与标签分布。M1 8192／H0 3072得分74.22%，双方8192为52.34%；配对差−21.88个百分点，95%区间−35.16～−8.59。对称深搜没有提高去重供给，循环更多。该结论针对当前32族、两份权重和确定性续局，不认证训练收益。

## 五条件对照

所有数字“左／右”表示M1／H0节点上限，胜和负从M1看。每条件同32开局族换色。

| M1／H0节点 | 胜／和／负 | 得分 | M1平均完成层 | M1盘内重复率 | 去重棋盘族 | 每核小时去重族 |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

- 相比共同3072基准，对称8192的得分低6.25个百分点，区间跨0；不能认定稳定退化或等价。每盘去重族54.88→53.66，每核小时供给为基准约32.79%，重复率32.98%→48.24%。更深搜索并未在这一批次产生更多不同经验。
- 固定H0 3072时，增加M1预算仍明显提高采集得分。双方一起加深改变了相对实力、轨迹和终局，不宜将固定弱对手的高得分解释为模型变强或经验更好。
- 每核小时分母为该条件各盘墙钟之和，包含搜索、调用、落子、一次规则重放和历史检查，不含模型加载／准备、写盘或本次独立PV审核。与C14处理边界不同，主要作本轮条件间比较。没有用12核活动墙钟冒充单核供给。

## 配对差与相同完整根

按32开局族配对重采样20000次，种子74450。差值为左条件减右条件，单位为百分点。完整根必须包括棋盘、行棋方、两个计数器与规则，忽略计数器的镜像族不用于判定输入相同。

| 条件对照 | 得分差 | 95%区间 | 相同首个M1完整根／64 | 其中终局标签不同 |
|---|---:|---|---:|---:|
{chr(10).join(comps)}

这里未校正多重比较，单个条件只有32独立开局族。两种预算都改变的对称比较不隔离完整交互；相同M1预算、仅改变H0预算的两项对照更直接支持对手预算效应。M1执白先经历H0一手，比较完整根时只纳入实际完全相同者。

## 标签分布和策略依赖

下表按全部M1实际决策计，一个真实终局结果用于本盘M1各根。它包含盘内重复，尚未经过训练抽样、每盘限额或组间匹配，不能当成最终训练池比例。

| M1／H0节点 | 胜标签 | 和标签 | 负标签 |
|---|---:|---:|---:|
{chr(10).join(labels)}

M1 8192、H0从3072升到8192后，全部决策的胜标签51.24%→25.47%，和标签39.57%→59.48%。标签比例同时受真实胜负、轨迹长度、循环和抽样方式影响，不能直接据此校正标签权重。

本次额外只读复用320个已保存首个M1决策根：固定H0 3072的三种M1预算，共享64个完全相同完整状态。三种终局标签全部相同的只有7个，57个至少两种预算不同。完整三元组和模式计数见[同根诊断](same-root-diagnostic.json)。这是策略依赖证据，不能称为89.06%的错误标签或固定策略噪声率，也不能据此认定平均标签必然更好。各单一条件内重复棋盘／完整状态没有出现标签冲突，符合确定性续局，不认证真实价值。

## 实现、资源与隔离

[协议](plan.md)和configs/experiments/rl-c15/collect.json冻结于bfa9432。共同引擎库SHA256为7fee5291ca3652b5181be839b795ea1b51b778aa1ae018dc6218961559b2de19，H0／M1原权重与列掩码保持。32个预留未来评测开局没有运行，开局后状态加入采集保护；未来正式评测仍需排除本轮全部候选轨迹。

活动时间{s['activity_seconds']:.2f}秒，在2400秒额度内，保存复核另计；12个不同物理核按局并行。实际目录约562MiB。原始输出位于artifacts/runs/rl-c15/collect-v1，协议／输入、320盘、320份逐盘审核、320个完整根及汇总均绑定摘要。有效M1决策{s['valid_M1_decisions']}次，两方合计实际决策另见记录索引。暂停快照不当完整盘，续跑复用已绑定完成盘；运行锁与源文件／库／模型／开局／保护集摘要参与恢复校验；恢复用例覆盖完成盘复用、配置字段篡改拒绝及暂停快照。

五项C15检查及原Profiles四项共9项通过，真实C14两方固定节点根由新入口复现。保存审核不重跑对局，已审核盘通过绑定缓存复用；复核／导出之后的纯汇总只读结果。status.json的completed表示采集完成，summary.json和records.json表示独立保存核验完成。

## 后续取舍

保持3072／3072作为C16诊断参照，先在完全相同训练候选根上比较明确记录的受控续局策略及标签稳定性。相同确定性策略重复运行不会增加独立信息；若生成平均软标签，先定义所平均的策略分布，再与单次MC对照。不将本次对局作为正式新模型评测，也不自动生成训练池。暂缓加大采集预算或增加新搜索机制来解决标签问题。

本轮采集诊断已收束，尚无新模型或训练增益结论；外部保护依用户要求继续暂缓，正式默认不变，未push。机器证据见[汇总](summary.json)。
'''
    (folder/'results.md').write_text(text)
    print('C15 reports written; exact triplets',len(rows),'consistent',diagnostic['consistent'])
if __name__=='__main__':main()
