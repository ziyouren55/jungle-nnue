# 完整状态TT增量哈希实验接口

更新日期：2026-12-17。

JUNGLE_TT_HASH编译开关默认关闭，只改变哈希计算和键访问。H0/M1使用V2-1的Float64 front／block数值内核。新增NativeTTHashSearcher绑定jungle-tt-hash-zobrist-full-key-f64-v1，身份包含tt_hash_abi及库SHA256；旧SIMD加载器和正式接口继续绑定原库。

## 根内状态与命中

指纹在Search构造时从63格棋盘计算，盐由固定SplitMix64常量生成，为每格／棋子准备constexpr表，空格为零。指纹保存在Search私有成员，不改变C ABI的Position、StateResult或Result布局。

实际移动成功后，以源格棋子、目标格被吃子和目标格新棋子三项盐异或更新；撤销成功后用同一差分恢复。节点／时间／取消截止和评价异常的回退都经过同一恢复路径。新搜索重新生成指纹，不跨根复用。原移动溢出校验在更新指纹前执行。

键缓存棋盘指纹混入side、实际查表深度、ply和nc后的64位哈希；开启后Hash不再遍历整个键的棋盘。Key仍完整存储并比较63格棋盘、行棋方、深度和两项计步，缓存哈希不参与相等判断。任意哈希碰撞都必须再通过完整比较。

直接穴补搜继续使用原table_depth编码，走法提示继续使用深度零；两张unordered_map、FIFO、容量、PV及边界保存逻辑保持。规则上限在同一搜索内固定，Key依旧不额外包含它们；根内生命周期阻止不同规则根之间复用。缓存字段令本机Key由280增至288字节，未做紧凑布局。

## 校验和独立审核

JUNGLE_TT_HASH_DEBUG仅用于夹具，在每次键访问从完整棋盘重算指纹，退出时再检查根指纹。JUNGLE_TT_HASH_COLLISIONS强制所有Hash返回零，仅允许debug测试，覆盖完整相等比较；该库同时用UBSan，不用于测速或接入。性能库不包含两项测试开关。

NativeTTHashSearcher先验证原SIMD身份，再检查新增ABI；audit_tt_hash先核对新增身份，归一化后使用原audit_simd_native对全部完整迭代PV、规则和便携叶分独立审核，不放宽原审核器。

本次实验条件、固定节点等价与限时验证见[V2-3B协议](../experiments/engine-search-v1/v2-tt-hash.md)。本接口是独立工程候选，未加入棋牌室后端菜单或更改play／collect／eval默认；保留原冻结V2-1回退。
