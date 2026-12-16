# 原生静着历史排序 E3a

更新日期：2026-12-16。执行边界见[E3a协议](../experiments/engine-search-v1/e3a.md)。

独立编译search_history_acc_f64.cpp启用JUNGLE_ACCUMULATOR与JUNGLE_HISTORY。默认原生搜索与E2b编译入口不启用历史。模型、Float64运算、完整规则、Alpha-Beta、TT与完整迭代提交不变。新搜索ABI为jungle-search-native-acc-history-f64-v1，Position／StateResult／Result布局与E2b相同；独立历史统计ABI为jungle-history-quiet-piece-to-v1，绑定实际结构大小和库SHA。

历史表为每次搜索新建的2×8×63个有界整数，键为颜色、棋子等级、落点。在同一调用内跨迭代共享，搜索后丢弃。排序优先级为直接入穴、局面提示、被吃子等级、静着历史、源格与目标格。只在静着Beta截断后按depth²奖励当前着，并等幅惩罚此前搜索的静着；直接入穴不记历史。更新采用h+bonus−h×abs(bonus)/16384并夹在±16384内，bonus最多2048。

jungle_search_run启用历史；jungle_search_history_plain_run保留相同参数、TT和提示，仅关闭历史。NativeHistorySearcher构造时绑定布尔开关及所选入口，拒绝错误ABI和非布尔开关。use_ordering=False也关闭历史学习和排序。原子取消、节点与时间检查顺序保持不变；所有异常走子均回退，缓存push/pop相等。

统计保存实际enabled、排序节点、静着及非零历史数量、奖励／惩罚、全部Beta截断、首着截断、截断序号和最大历史绝对值。截断序号从1计数；统计包含未完成层的实际工作，不能当作该层已发布。Python校验计数边界、历史边界、与搜索截断数一致及关闭时无历史更新。无截断时首着比例与平均序号报告null。

独立audit_history_native先验证绑定的身份、开关、历史统计与新ABI，再经E2b缓存审计和原普通搜索审计核对每轮PV／叶分；旧审计器继续拒绝新机制身份。历史排序允许同节点计数／选择变化，同深度完整迭代根分与最优集合必须不变。
