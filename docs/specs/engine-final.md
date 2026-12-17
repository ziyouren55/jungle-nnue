# 引擎剩余路线收束与显式版本

更新日期：2026-12-17。

正式默认仍为 Python。新增 simd-v23 为两模型共同验收的 Float64 SIMD／front／block／增量哈希组合，simd-v23-window 为在该组合上增加根窗口的 M1 专项工程候选。窗口在独立非终局根上通过 M1 至少5%节时、H0最多2%退化保护门；它没有通过原先两模型共同5%门，不把两项结论混写。

冻结清单为 configs/engine/engine-v23.json，安装库分别为 artifacts/engine/engine-v23/hash.so、window.so；原实验库及所有失败记录保留。启动前检查库、模型、原生 ABI、AVX2 和列掩码；每次完整迭代的 PV 仍按原 Float64 严格参考审核。资产变化或搜索失败拒绝落子。回退可选 simd-v21、simd-f64、python，无需改模型或存档。

棋牌室 H0/M1 可选增量哈希，M1 菜单另提供专项窗口。离线三种用途、精简 Agent CLI 同样支持两个新后端；实验不得在暂停／续跑时切换后端。库身份与配置、模型、预算一起写入记录。

在仓库根执行，例如：

    PYTHONPATH=src artifacts/envs/wsl-cuda-train/bin/python -B -m jungle_nnue.engine_modes play --backend simd-v23-window --model M1 --time-ms 100
    PYTHONPATH=src artifacts/envs/wsl-cuda-train/bin/python -B -m jungle_nnue.engine_modes collect --backend simd-v23 --model M1 --nodes 8192

冻结源码提交记录在清单中。跨机器应按冻结提交重建原生库，复核模型／库身份后使用；编译器或平台变化可能产生不同二进制，不能直接替换本机清单中的 SHA256 或沿用本机验收。当前交付验证 Linux/WSL、AVX2 和本地 HTTP，未新增 Windows 或浏览器视觉验收。

依赖本机资产的集成检查在未安装冻结库时跳过。HTTP单独以CHECK_ENGINE_HTTP=1显式运行，需要允许127.0.0.1临时socket；普通快速发现默认跳过这项网络集成检查，不启动服务。

时间预测、LMR、精度转换和四核根拆分都是独立试验，不接入这两个版本。外部保护赛仍暂缓，内部小样本不能认证正式棋力晋级。各项取舍遵循[统一推进协议](../experiments/engine-search-v1/all-engine.md)。
