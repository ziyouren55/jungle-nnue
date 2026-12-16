# 原生浮点PVS E3c

更新日期：2026-12-16。执行见[E3c协议](../experiments/engine-search-v1/e3c.md)。

search_pvs_acc_f64.cpp单独启用JUNGLE_ACCUMULATOR／JUNGLE_HISTORY／JUNGLE_PVS。默认与历史排序编译入口不启用PVS。搜索ABI为jungle-search-native-acc-history-pvs-f64-v1，历史及缓存ABI不变，Position／StateResult／Result布局与E3a相同。额外统计ABI为jungle-pvs-nextafter-f64-v1，Python检查实际大小、库哈希和布尔开关。

首着沿用完整窗口；后续着在当前方浮点alpha与其朝正无穷的相邻double之间试探，上界不超过beta。以负窗口进入对手节点，返回后只对alpha<probe<beta做同深度完整重搜；probe>=beta直接有效截断，probe<=alpha不重搜。相邻上界非严格时使用原完整窗口，不使用固定epsilon或整数±1。

试探和重搜在同一次可撤销走子／缓存帧内完成，退出或异常均恢复父状态。根内TT沿用原精确／上下界规则，模型、规则、深度、排序和历史学习不变；所有工作计入原节点／时间额度，完整迭代提交和原子取消顺序不变。未完成试探或重搜不能替换上一完整层。

jungle_search_run启用PVS；jungle_search_pvs_plain_run只关闭PVS且保持历史开启。NativePvsSearcher构造时选择固定入口，禁止非布尔开关。独立audit_pvs_native先核验新身份、PVS统计和原历史开启状态，再经历史、缓存及普通搜索审计核对每轮PV／叶分；旧审计仍拒绝未经适配的新身份。

统计包括enabled、试探调用、越界／未越界、完整重搜、退回完整窗、完整窗节点、试探窗节点、重搜节点。窗口节点按调用标志互斥计数，其和等于实际访问数，包含未完成层；重搜节点只在重搜作用域内计一次，可同时属于某类窗口，是总节点子集。重搜作用域用RAII在正常／取消／异常时退栈，不可把这些统计视为已发布层。
