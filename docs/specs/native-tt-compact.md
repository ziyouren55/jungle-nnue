# 紧凑完整TT键实验接口

更新日期：2026-12-17。

JUNGLE_TT_COMPACT仅压缩键的棋盘表示，要求JUNGLE_TT_HASH，默认关闭。合法棋子编码为−8至8，int8_t可完整保存；Key包含63格棋盘、原int行棋方／深度、原int64计步和uint64缓存哈希，仍比较全部原状态字段。本机Key为96字节，原增量哈希Key为288字节。

## 根内缓存与布局

Search构造时把棋盘转换至私有packed_board，之后实际走子更新源格和目标格，撤销恢复两格；与position_hash同步维护。每次构造Key复制packed_board，避免重复转换全部63格。整数标签转换是无损存储，模型权重、网络层、Float64分值和PV保持原精度。

原C ABI的Position、StateResult和Result不变。哈希算法、完整相等比较、unordered_map／FIFO、容量、根内生命周期、补搜深度编码、边界、排序和返回PV保持。未做连续表、短键指纹命中、替换策略或容量修改。

## 身份与审核

NativeCompactSearcher先验证原增量哈希身份，再检查jungle-tt-full-key-i8-board-f64-v1及实际96字节键布局，身份新增tt_compact_abi。audit_compact核对新增身份后调用原增量哈希／SIMD审核器，保留完整迭代、独立规则PV和便携叶分要求。

debug在每次键访问逐格比较packed_board与完整棋盘，并重算指纹；退出再检查两份根状态恢复。全量哈希碰撞及UBSan使用独立夹具库，性能库不含测试开关。针对性测试复用已验证的捕获／跳河、计步、FIFO、补搜、预算／取消和原C ABI案例，增加紧凑库身份与96字节结构检查。

## 成本与验收

键尺寸下降66.67%是结构指标；整个进程还包含模型、Python、容器节点、PV和分配器内存，实际内存须另用独立进程峰值RSS测量。Search额外保留63字节packed_board，移动与撤销各更新两个格。运行时性能以同模型、同节点、同源码关闭版的交错计时为准，不能从尺寸推导提速。

实验条件与保留门见[V2-3B2协议](../experiments/engine-search-v1/v2-tt-compact.md)。此库独立于已验收增量哈希库，不加入棋牌室后端菜单，不更改采集／评估默认或正式Python入口；保留原库回退。
