# 原生根部窗口 E3d

更新日期：2026-12-16。执行见[E3d协议](../experiments/engine-search-v1/e3d.md)。

独立编译search_aspiration_acc_f64.cpp启用JUNGLE_ACCUMULATOR／JUNGLE_HISTORY／JUNGLE_ASPIRATION，保留E3a的完整键TT、FIFO、历史与精确Float64缓存，不启用PVS。搜索ABI为jungle-search-native-acc-history-aspiration-f64-v1，Position／StateResult／Result布局沿用E3a；独立统计ABI为jungle-aspiration-root-f64-v1，绑定结构大小、库哈希与布尔开关。

首层全窗；之后以当前调用的上一完整迭代根分为中心，仅对[-1,1]内有限中心使用半宽0.125的窗口。失败含等于边界，必须扩大重搜，半宽逐次乘2，达到2后使用全窗；最多五次根调用。根分成功严格在窗内或全窗完成才更新最终结果，中断不发布试探界值。失败搜索的TT、历史和缓存复用及全部节点／时间计入当前根预算，分数与所有完整迭代根分须和E3a同深度一致。终局证明沿用真实根距离。

统计字段enabled、root_calls、window_calls、fail_highs、fail_lows、researches、fallbacks、full_window_nodes、window_nodes、research_nodes。完整窗／窄窗节点互斥且和为总节点，重搜节点为子集；每次窗口失败触发一次research，full回退也是其子集。root_calls减researches为已完成迭代数或多一个中断迭代，终局直接返回时二者为零。关闭入口保留历史，只关闭根窗口，关闭统计允许root_calls与full_window_nodes，其余操作计数为零。

Python NativeAspirationSearcher检查实际ABI、模型／库身份和统计约束。独立审核先核对新身份与计数，再归一化交给原历史／缓存／规则／PV及叶分审计。普通默认入口、模型及训练不变。
