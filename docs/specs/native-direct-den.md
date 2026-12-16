# 原生直接入穴补搜 E4a

更新日期：2026-12-16。实验边界见[E4a协议](../experiments/engine-search-v1/e4a.md)。

独立search_direct_den_acc_f64.cpp仅启用精确缓存、E3a历史与JUNGLE_DIRECT_DEN；搜索ABI为jungle-search-native-acc-history-direct-den-f64-v1，统计ABI为jungle-direct-den-two-ply-v1。主Result与Position布局不改，完整路径上限64，第d迭代实际额外额度min(2,64-d)。模型、正式入口与旧算法身份保持原语义。

裁判终局优先。普通叶子若任一方有一步合法入穴着，剩余额度大于零时搜索全部合法回复，不使用stand-pat；额度耗尽／威胁解除后调用原评价。C++邻穴六格判定和独立合法着判定须一致，己穴禁入、入穴优先于达限、吃子重置计数等均由真实规则执行。TT标签3×普通剩余深度＋剩余额度，无损区分两者；关闭时用原深度标签。普通静着历史学习不变，补搜不另加历史奖励。

额外统计enabled、extra以及全局／64轮counts；counts包含checks、triggers、own_threats、opponent_threats、nodes、limit_leaves。nodes仅计真实进入额外层的节点，属于总节点子集；trigger节点本身可能位于普通叶子边界。checks=triggers＋evaluations，双方威胁可重叠，不可相加作互斥总数。总计含中断工作，各轮计数只存完整迭代增量。

Python NativeDenSearcher固定布尔开关，检查实际ABI、统计布局、缓存恢复与逐轮统计。audit_den_native独立检查身份、预算、完整迭代、统计与可变长PV；普通深度外的每一步必须在仍有直接威胁且额度未尽时执行，非终局不能在应补搜处提前停止。最终叶分用便携模型复算，终局按真实PV距离换方。旧普通搜索审计器保持拒绝新身份。
