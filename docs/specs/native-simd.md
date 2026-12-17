# 精度保持Float64 SIMD

更新日期：2026-12-17。

V2-1 候选由 native_simd.build 的 front 和 block 独立启用，默认均关闭。front 对两半向量执行加偏置、裁剪和乘积，保留负零与计算顺序。block 对 16 个输出共享输入广播，尾部沿用原实现。两项均保留运行时标量回退。下文描述原冻结版本。

实现由terra_simd_acc_f64.cpp条件启用，搜索仍为E4a直接穴补搜。AVX2每次并行四个独立神经元，后层按输入维顺序依次乘、加，不做横向归约、不重排和、不用FMA。低于四个输出和尾部元素保持标量。权重加载时构造列主序副本，增加154,880字节。首层及精确列加减使用相同逐行顺序；不安全列沿用原重算。上下文、激活、乘积及softmax保持原版。

SIMD ABI为jungle-terra-simd-exact-f64-v1，搜索ABI为jungle-search-native-acc-history-direct-den-simd-f64-v1。结果布局沿用E4a；native_identity增加simd_abi及simd_backend（avx2或scalar）。运行时检查CPU能力，目标函数局部启用AVX2，未对整个库启用-mavx2。不支持AVX2或强制标量构建时使用标量路径，不静默宣称向量化。Python先严格核验独立身份，再显式归一到E4a审核；原审核器继续拒绝新身份。

浮点精度与每个输出内部累加顺序保持，但仍须实际逐层／搜索精确检查，不仅依赖算法推断。[实验协议](../experiments/engine-search-v1/simd.md)要求原E4a独立库对照及固定预算完整非时间结果一致。量化不属于本项。
