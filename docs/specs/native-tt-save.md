# TT保存合并查表实验接口

更新日期：2026-12-17。

JUNGLE_TT_SAVE要求JUNGLE_TT_HASH，默认关闭。保留已验收288字节完整键、增量哈希、两个unordered_map和FIFO、有效容量、根内生命周期与完整PV。未叠加紧凑键、替换或容量修改。

## 保存行为

提示表用try_emplace一次取得键是否存在及迭代器；已有键仍更新最佳着，新键加入FIFO。TT使用try_emplace(k,line,bound)，Entry构造函数只在实际新插入时复制Line／PV；已有键仍按“旧非EXACT或新EXACT”规则更新。

新项插入后若超容量，删除原FIFO最旧项，再把新键加入FIFO。保存过程中临时最多超出一项，保存完成后回到原上限；已有项不增加FIFO，不改变年龄顺序。TT容量为零仍关闭TT，走法提示保留50000项默认上限。插入先于淘汰可能影响分配器／rehash成本，不能从减少find调用推导实际提速。

新项已经插入时，FIFO被淘汰键必为不同的旧键；erase不会使当前新项迭代器失效。发生分配异常时保持原搜索异常回退，整次根调用失败，不导出未审核结果。

## 身份与审核

NativeSaveSearcher先检查原增量哈希身份，再检查jungle-tt-save-try-emplace-fifo-f64-v1，新增tt_save_abi。原C ABI的Position／StateResult／Result、评分与搜索ABI保持。audit_save核对新增身份后归一化调用原哈希／SIMD审核器，完整迭代、规则PV、便携叶分和预算要求不放宽。

针对性检查复用完整状态碰撞、0／1／3／64容量、计步边界、捕获／跳河、补搜、中断／取消、根间恢复及C ABI案例，强制碰撞库同时带UBSan。性能库不含debug／强制碰撞开关，旧库拒绝保存版加载器。

正式对照与保留条件见[V2-3C1协议](../experiments/engine-search-v1/v2-tt-save.md)。仅为独立工程候选，不加入棋牌室菜单或更改采集／评估及正式默认。深度／代际替换与容量保持待独立验证。
