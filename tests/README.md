# 测试约定与入口

更新日期：2026-12-24。

## J31 批次登记

运行 `python3 -B -m unittest discover -s tests -p test_j31_ledger.py -v`，用内存数据库核对重复登记、同号异批和跨族重复键事务回滚。主机真实权重及独立启动包检查见[交接记录](../docs/experiments/rl-j31-m4/handoff.md)。

## C17校准与跨阶段覆盖

校准检查覆盖概率归一、Brier／CE、留出标签不得选参数、多根来源族配对；覆盖检查验证结构分位／全局去重、来源完成注释在原子落盘之前以及旧完成盘复用／暂停快照。当前七项相关检查通过，先前多根配对对C16旧默认的回归通过。新来源与受控续局按scripts/rl_c17.sh独立调度，配置及资源见C17协议。

短训准备的test_c17_short_train另有三项检查：384拟合根各一次、三分支共用根序与教师控制；缺根／留出混入／完整状态漂移／非有限标签拒绝；碰撞留出保留诊断并从后续模型评估清单排除、拟合批次不变。入口为PYTHONPATH=src:tests artifacts/envs/wsl-cuda-train/bin/python -B -m unittest test_c17_short_train -v。c17_short_train只核对真实M1检查点、池、教师并冻结采样与配置，不执行优化器；旧教师与M1的实际资产核对已通过。

scripts/summarize_c17.py只重算保存的审核聚合与校准，不重跑对局。C17全部128来源盘与4096续局已核验，完整结果见[报告](../docs/experiments/rl-c17/results.md)。

## C16受控同根重复

六项test_c16检查通过：近分同深度比较与零完成补搜拒绝、白方M1真实前缀及计数保留、前后重复组Brier与开局族配对、确定性重复无估计收益、完成轨迹复用与重复编号拒绝、真实C15两种执色前缀和主搜索复现。真实来源检查用CHECK_C16=1显式启用；修改零补搜处理后单项复核通过，不重复其余已通过检查。完整512条新续局由scripts/rl_c16.sh调度，旧C15确定性对照只读复用；所有前缀、主体与候选PV／预算、策略种子和实际落子已独立核验，详见[C16结果](../docs/experiments/rl-c16/results.md)。scripts/summarize_c16.py只读绑定结果、独立重算64根Brier及族配对区间，再生成报告，不重跑对局。

## C15固定节点批次

五项test_c15检查覆盖五条件换色／整族排除、完整状态与棋盘族区分、完成盘复用／配置篡改拒绝、暂停保存且不搜索，以及真实C14双方根复现；连同原Profiles四项，共9项通过。真实根用CHECK_C15=1显式启用；普通发现跳过该资产依赖项。完整320盘由scripts/rl_c15.sh调度，verify审核保存数据、export只核对摘要，不重跑比赛。320原始／有效盘均核验通过，详见[C15结果](../docs/experiments/rl-c15/results.md)；scripts/summarize_c15.py只读已绑定汇总与完整候选根，重算报告及三种策略同根诊断。

## 剩余引擎路线与最终接入

[完整结果](../docs/experiments/engine-search-v1/all-engine-results.md)记录51项不同相关检查通过。新入口为test_native_all、test_native_selective、test_native_precision和test_engine_final_integration。精度检查含可逆F64缓存、三种真实typed层、非有限权重拒绝和INT16 UBSan；HTTP测试以CHECK_ENGINE_HTTP=1显式运行，需允许127.0.0.1临时socket，使用临时存档并回收服务；普通发现默认跳过。纯快速相关入口包含test_engine_modes、test_playground、test_playground_agent和test_playground_simd。3个CHECK_C14历史专用检查本轮跳过。

完整试验由engine_all_screen、engine_precision_native、engine_time_native、engine_remaining_profile与engine_final_internal独立调度；engine_remaining_verify --export、engine_final_internal verify只审核已保存结果，不重复搜索／比赛。最终库清单为configs/engine/engine-v23.json。

## V2-3C2 深度优先替换

[结果](../docs/experiments/engine-search-v1/v2-tt-priority-results.md)记录新策略四项与哈希／SIMD／直接穴检查，共16项通过：

    PYTHONPATH=src:tests OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 artifacts/envs/wsl-cuda-train/bin/python -B -m unittest test_native_tt_priority test_native_tt_hash test_native_simd test_native_direct_den -v

独立小树minimax核对评分／最优着，强制碰撞库带UBSan，覆盖计步、低容量、捕获／跳河／直接穴、预算／取消、根隔离和策略计数。替换生效后允许节点／缓存计数变化，固定深度根分及完整PV须独立审核；完整实验按[V2-3C2协议](../docs/experiments/engine-search-v1/v2-tt-priority.md)单独运行。

## V2-3C1 保存合并查表

[结果](../docs/experiments/engine-search-v1/v2-tt-save-results.md)记录保存四项及哈希／SIMD／直接穴相关检查，共16项通过：

    PYTHONPATH=src:tests OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 artifacts/envs/wsl-cuda-train/bin/python -B -m unittest test_native_tt_save test_native_tt_hash test_native_simd test_native_direct_den -v

覆盖完整键碰撞、小容量FIFO、计步、捕获／跳河、补搜、中断／取消、根间恢复及旧库拒绝；强制碰撞库带UBSan。完整性能按[V2-3C1协议](../docs/experiments/engine-search-v1/v2-tt-save.md)独立运行，verify仅审核保存记录。正确性通过不替代提速保留门。

## V2-3B2 紧凑完整TT键

[验收结果](../docs/experiments/engine-search-v1/v2-tt-compact-results.md)记录紧凑键四项及哈希／SIMD／直接穴相关检查，共16项通过。紧凑测试复用完整状态碰撞、计步、FIFO、捕获／跳河、补搜、中断／取消案例，并验证原C ABI和96字节键。全量碰撞库带UBSan。

    PYTHONPATH=src:tests OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 artifacts/envs/wsl-cuda-train/bin/python -B -m unittest test_native_tt_compact test_native_tt_hash test_native_simd test_native_direct_den -v

完整性能与内存按[V2-3B2协议](../docs/experiments/engine-search-v1/v2-tt-compact.md)独立运行。保存复核使用scripts/verify_engine_v2_tt_compact.py，原ru_maxrss与修正VmHWM分列；已有内存记录不重复搜索。

## V2-3B 完整状态TT哈希

[原生四项检查](../docs/experiments/engine-search-v1/v2-tt-hash-results.md)包含每次键访问重算、全部哈希强制碰撞、UBSan、计步／FIFO、吃子／跳河、补搜、中断与根间恢复：

    PYTHONPATH=src:tests OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 artifacts/envs/wsl-cuda-train/bin/python -B -m unittest test_native_tt_hash -v

原SIMD、直接穴、累加器、历史、搜索、PVS和窗口31项相关回归通过。完整验收按[V2-3B协议](../docs/experiments/engine-search-v1/v2-tt-hash.md)独立运行；保存记录复核使用scripts/verify_engine_v2_tt_hash.py，不重复性能搜索。

## V2-1显式接入

[接入报告](../docs/experiments/engine-search-v1/v2-interface-results.md)记录H0/M1、旧SIMD/V2-1交错HTTP、状态概率、资产拒绝和失败不落子。已有本机冻结资产时运行：

    CHECK_V21=1 PYTHONPATH=src:tests OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 artifacts/envs/wsl-cuda-train/bin/python -B -m unittest test_vector_integration -v

HTTP只监听127.0.0.1随机端口，使用临时存档并回收工作进程。原有test_engine_modes、test_playground_simd、test_playground及test_playground_agent继续覆盖默认路径和故障回退；本机C14记录重放仍由CHECK_C14单独启用。

## E6独立确认与显式SIMD接入

[E6协议](../docs/experiments/engine-search-v1/e6.md)固定M1／H0各192盘及外部384盘；不重编原SIMD／E4a库，不混入32盘开发赛。[故障及常驻接入](../docs/experiments/engine-search-v1/e6-interface-results.md)通过：主确认编排五项、外部编排五项、常驻接入十项及原棋牌室／Agent回归17项，共37个不同用例，实际HTTP另13项。原默认与固定深度兼容；H0仅在显式simd-f64限时模式使用冻结库。

短验收入口为PYTHONPATH=src:tests artifacts/envs/wsl-cuda-train/bin/python -B -m unittest test_engine_simd_confirm test_engine_simd_external test_playground_simd test_playground test_playground_agent -v。常驻测试含实际模型、四个时间档、真实进程崩溃／挂起／帧错误与恢复，非仅模拟。完整对局／独立verify使用scripts/engine_e6_main.sh及scripts/engine_e6_external.sh单独运行，verify只审核保存结果。M1的200原始盘／192有效盘已完整独立复核，不重复搜索；H0的192盘已完成且完整独立复核通过，合计392原始盘／384有效盘，见[阶段结果](../docs/experiments/engine-search-v1/e6-results.md)；按用户2026-12-17要求，外部保护暂不执行，仅保留编排与测试。

## SIMD、E4b有限交换与E5影子剖析

按[三项探索协议](../docs/experiments/engine-search-v1/next-three.md)分别冻结，父版均为原E4a，不混合三种机制。SIMD新增三项原生检查（含强制标量回退、非结合求和顺序、独立身份）及一项编排检查，三项原生另通过UBSan；实际H0/M1的256份逐层输出与64对固定预算搜索工程检查一致。修改评价源码后，原缓存／直接穴／编排相关12项回归通过。

E4b新增五项原生检查（独立捕获／穴回复穷举、关闭精确对照、取消恢复和路径边界、审核拒绝）及三项编排检查，五项原生另通过UBSan。入口PYTHONPATH=src:tests artifacts/envs/wsl-cuda-train/bin/python -B -m unittest test_native_exchange test_engine_exchange_trial -v。

E5新增三项影子检查，覆盖非时间结果与所有旧统计一致、实际资格计数、浅层与和棋边界排除、中断子树及篡改拒绝；入口同上使用test_native_lmr_profile。影子计数不代表实际缩减，原始候选子树存在嵌套。

[三项完整验收与取舍](../docs/experiments/engine-search-v1/next-three-results.md)已完成：合计27个不同快速用例、八项原生UBSan；7,328份保存搜索、66原始盘、1,536份影子搜索独立复核通过。

性能／对局与独立verify单独运行：scripts/engine_simd.sh、scripts/engine_e4b.sh及scripts/profile_engine_lmr.py；不纳入日常快速回归，不因已完成而重复搜索。

## E4a 直接入穴与防穴补搜

PYTHONPATH=src:tests artifacts/envs/wsl-cuda-train/bin/python -B -m unittest test_native_direct_den test_engine_direct_den_trial -v。五项原生检查用独立合法着／转移／小树穷举核对可变深度与完整回复，覆盖关闭时原E3a计数／PV／FIFO／缓存一致、直接穴败、捕获防守、反入穴、达限和棋优先级、共享预算／取消恢复、64步上限与统计／PV篡改。三项编排检查绑定父版／候选／关闭身份，区分关闭精确对照与开启后的分值变化，并拒绝战术退化或超额成本。

真实模型、128根三轮四档、H0/M1各50题的一层／三层与有条件32盘按[E4a协议](../docs/experiments/engine-search-v1/e4a.md)单独执行，入口bash scripts/engine_e4a.sh。独立可变长PV审计不放宽旧审计器；verify核对保存结果，不重跑性能或对局。关闭对照仍要求全部非时间结果相同。

[E4a验收及完整独立复核](../docs/experiments/engine-search-v1/e4a-results.md)已通过：38个不同相关快速用例、五项新增原生UBSan、1,954状态／33,141转移、3,664份保存搜索与32盘（6,870决策）完整审核。

## E3b TT剖析与E3d根部窗口

E3b按[剖析协议](../docs/experiments/engine-search-v1/e3b-profile.md)完成1536次原版／计时版搜索，全部非时间结果一致；独立verify重算全部区域与嵌套统计，不重复搜索。脚本scripts/export_engine_e3b_profile.py只导出保存证据。计时有扰动，不能将区域占比写成原版真实耗时或提速结果。

PYTHONPATH=src:tests artifacts/envs/wsl-cuda-train/bin/python -B -m unittest test_native_aspiration test_engine_aspiration_trial -v。五项原生检查覆盖保持历史的关闭对照、窗口两类失败与同深度精确重搜、零分和入穴全窗回退、重搜中断恢复／根间重置、身份及统计篡改。三项编排检查绑定原E3a／新库／关闭开关与工作进程、精确关闭比较、同深度速度门及重搜子集。

真实1,954状态、128根三轮四档与条件性32盘按[E3d协议](../docs/experiments/engine-search-v1/e3d.md)从独立干净冻结工作树运行；入口bash scripts/engine_e3d.sh，verify复核保存结果与PV，不重打性能或对局。独立本地克隆及冻结历史bundle用于主仓库Git审批服务故障时续跑；原仓库.git和旧冻结工作树保留。

30个不同相关快速用例及五项窗口UBSan通过。真实1,954状态／33,141转移、3,464份保存搜索的独立verify通过；[E3d结果](../docs/experiments/engine-search-v1/e3d-results.md)同三层提速3.56%，未达10%门，按协议无对局。python3 -B scripts/export_engine_e3d.py已保存128根、协议、父库／候选库、模型与日志哈希，screen=null／raw_games=0。

## E3c 浮点PVS

PYTHONPATH=src:tests artifacts/envs/wsl-cuda-train/bin/python -B -m unittest test_native_pvs test_engine_pvs_trial -v。五项原生检查覆盖关闭时与原历史排序的全部非时间计数／PV／缓存／历史一致，开启时连续浮点评分、零分相邻窗口和终局距离，真实重搜、根间重置、节点／时间／取消回退，以及身份／节点统计篡改拒绝。三项编排检查覆盖父版／候选／关闭开关与历史保留、严格关闭比较及同深度门。相关原生规则／缓存／历史共21个不同快速用例通过。

真实1,954状态、128根三轮四档与条件性32盘按[E3c协议](../docs/experiments/engine-search-v1/e3c.md)从干净冻结工作树运行；入口bash scripts/engine_e3c.sh，verify独立核对保存结果，不重打对局或性能。

五项PVS原生检查另通过UBSan未定义行为检测，包含真实重搜、零分窗口和预算／取消回退；轻量检查不读取真实模型或训练数据。

真实1,954状态／33,141转移／8轨迹及3,464份基准／战术／关闭对照搜索已通过独立verify；[结果](../docs/experiments/engine-search-v1/e3c-results.md)同三层耗时降低5.44%，未过10%速度门，按协议无对局。python3 -B scripts/export_engine_e3c.py已保存128根、协议、原E3a库／新库、模型和日志哈希，明确screen=null／raw_games=0。

## E3a 静着历史排序

PYTHONPATH=src:tests artifacts/envs/wsl-cuda-train/bin/python -B -m unittest test_native_history test_engine_history_trial -v。四项原生检查覆盖历史关闭与父版完整计数／PV／缓存一致、开启时同深度根分与独立Python一致、根间清零、直接入穴优先、取消／预算回退，以及身份和统计篡改拒绝；三项编排检查覆盖原E2b／新候选／关闭开关身份、同深度允许换序但关闭要求完全相同，以及性能门仅采信同深度。相关原生规则、缓存和原编排共20个不同快速用例通过。

真实模型、128根三轮性能及条件性32盘开发赛按[E3a协议](../docs/experiments/engine-search-v1/e3a.md)在干净冻结工作树运行；入口bash scripts/engine_e3a.sh，verify只复核保存结果，不重打对局或性能。

四项原生历史检查另通过UBSan未定义行为检测；标准快速检查与此项均不读取真实模型、不生产训练数据。

真实1,954状态／33,141转移／8轨迹，3,464份基准／战术／关闭对照搜索及32盘对局已通过独立verify，结果见[E3a验收报告](../docs/experiments/engine-search-v1/e3a-results.md)。python3 -B scripts/export_engine_e3a.py逐行核对CSV，导出原E2b／新库、模型、协议、根／对局和复核日志的哈希，不重跑测量。

## E2b独立扩样复验

test_engine_acc_confirm.py的四项检查覆盖双颜色碰撞整族替换和固定备用顺序／不依得分选择、扩样ID上限与CPU／协议身份、改善／退化和5个百分点非劣边界的区分，以及封存摘要先校验checksum再比较统计正文。最后一项确认正常校验字段不导致失败，但真实统计差异和checksum篡改仍被拒绝。标准unittest使用本地夹具，不读真实模型、不打对局。真实192盘按[固定协议](../docs/experiments/engine-search-v1/e2b-confirm.md)从干净冻结工作树运行，独立verify复核已有棋谱／PV／CPU／统计，不重打比赛。

本次192有效／194原始盘的成绩与边界见[复验报告](../docs/experiments/engine-search-v1/e2b-confirm-results.md)。入口bash scripts/engine_e2b_confirm.sh verify使用主目录的修正适配器，只在原checksum校验后剥离摘要包字段，原冻结工作树、棋谱和检查保持不变。python3 -B scripts/export_engine_e2b_confirm.py在完整verify之后导出轻量证据，校验记录身份／checksum、逐行CSV、每族双颜色覆盖和分色／总计分，并保留2剔除盘、两次复核日志及适配器／入口／修复提交的哈希。

## E2b 原生首层缓存

`PYTHONPATH=src:tests artifacts/envs/wsl-cuda-train/bin/python -B -m unittest test_native_accumulator -v` 的四项检查覆盖精确与全量列、80步长序列／分支回退、未移动狮子的阻跳关系、镜像切换、上下文、FIFO与全部搜索计数、零层／取消／时间、容量和坏回合。使用小型确定性模型，原全量前向与Python搜索作独立参照；四项另通过未定义行为检测。

原生／规则／搜索／CPU队列／验证编排及新增缓存的50项快速回归与 `test_engine_acc_trial` 两项边界检查通过，共52个不同用例。后两项确认剖析预算扣除、原E2a与候选二进制的身份／工作进程绑定，以及拒绝仅在旧容差内的非零分差。真实模型、性能及新开局32有效盘使用 `bash scripts/engine_e2b.sh verify` 从冻结工作树复核，不重复计时或对弈；保留34盘原记录与一族碰撞的预定替换，结果见[E2b验收报告](../docs/experiments/engine-search-v1/e2b-results.md)。

## E2a 原生搜索检查

更新日期：2026-12-16。`PYTHONPATH=src artifacts/envs/wsl-cuda-train/bin/python -B -m unittest discover -s tests -p test_native_search.py -v` 的五项检查覆盖独立规则分支、随机序列回退／小树路径、FIFO 淘汰及完整迭代计数、预算／取消／零层／终局恢复、坏请求和整数溢出。测试编译 C++17 并使用确定性模型夹具，不读取真实权重或运行对局。正式性能与对局另按 [E2a 协议](../docs/experiments/engine-search-v1/e2a.md)执行。

`PYTHONPATH=src:tests artifacts/envs/wsl-cuda-train/bin/python -B -m unittest test_engine_root_trial -v` 的三项检查覆盖整轮计数／PV 拒绝、CPU／模型身份与精确根覆盖、保存记录篡改与按族换色计分；使用本地夹具和模拟工作进程。核心五项还通过 `-fsanitize=undefined -fno-sanitize-recover=all` 编译检查。E2a 核心及原生／规则／搜索相关 42 项快速回归、编排新增三项均通过，共 45 个不同用例。

真实 E2a 使用 `bash scripts/engine_e2a.sh verify` 从原冻结工作树检查 1,954 状态、33,141 转移、100 组战术对照、3,072 次搜索及 32 盘开发赛；已另起进程通过，不重打性能或对局。结果与边界见[E2a 验收报告](../docs/experiments/engine-search-v1/e2a-results.md)。

## E1b 原生评价与 CPU 队列

原生后端、工作进程、固定 CPU 队列及其规则／搜索接口的快速回归：

```bash
PYTHONPATH=src:tests OMP_NUM_THREADS=1 artifacts/envs/wsl-cuda-train/bin/python -B -m unittest test_native_terra test_native_transport test_engine_native_trial test_cpu_lanes test_engine_rules test_engine_search test_optimized_search test_engine_benchmark test_terrain_lookup test_c12_session -v
```

本机 37 个用例通过。原生后端测试使用小型合成权重和临时编译目录，需要 NumPy 与 C++17 编译器；不读取实际训练数据或启动正式训练。CPU 队列测试用不等长任务确认每 CPU 仅一个在途任务，检查故障传播及区间重叠拒绝。原生模块自身不依赖训练框架。

真实数据的逐层、固定预算与性能结果保留在原 E1b 工作树，主目录 `bash scripts/engine_e1b.sh verify` 先核对原性能，再核对修正调度后的新开局 32 盘；不重复打性能或对局。首批开发赛只作诊断，相关边界见[验收报告](../docs/experiments/engine-search-v1/e1b-results.md)与[固定队列协议](../docs/experiments/engine-search-v1/e1b-screen-v2.md)。

## C4 至 C13 与引擎工程归档

C4 至 C12 的受控采样、经验分组、目标、选点和暂停恢复检查：

```bash
PYTHONPATH=src:tests artifacts/envs/wsl-cuda-train/bin/python -B -m unittest test_c4_sampling test_c5_experience test_c6_targets test_c7_candidates test_c8_monte_carlo test_c9_td test_c10_coverage test_c10_selection test_c11_statistics test_c12_session -v
```

上述本机解释器已有训练依赖。其他环境安装项目的 `training` 可选依赖后替换解释器路径；仅有 NumPy 的 `.venv` 不能运行导入 PyTorch 的这些模块。用例使用小夹具，不启动正式训练或完整对弈。

E0/E1a、规则与共同搜索接口检查：

```bash
PYTHONPATH=src:tests artifacts/envs/wsl-cuda-train/bin/python -B -m unittest test_engine_rules test_engine_search test_optimized_search test_den_extension test_den_extension_records test_misty_interface test_relation_v3 test_engine_benchmark test_terrain_lookup test_c11_statistics test_c13_review -v
```

覆盖独立 minimax、完整迭代、终局优先级、预算和坏响应、回退、关系查表的水陆／陷阱差分，以及显式 Misty-T100 统计。`test_c13_review.py` 另验证剔除记录保留、重复颜色和错误计分拒绝、评审包必须包含 C 阶段、封存局面排除及篡改报告检测，可用标准库 Python 单独运行。

真实 C13 收尾使用 `python3 -B scripts/export_c13_review.py --verify`，读取旧 CSV 与新包，不重跑原实验；结果见[C13 最终报告](../docs/experiments/rl-c13/results.md)。E0/E1a 的历史性能与对局证据见[验收记录](../docs/experiments/engine-search-v1/results.md)，不因文档归档重复长赛或计时基准。

## 既有入口

BrainKing 训练转换使用 `PYTHONPATH=src:tests artifacts/envs/wsl-cuda-train/bin/python -B -m unittest test_brainking_training test_standard_training_inputs test_features test_f1_training -v`。覆盖整分量划分、镜像泄漏拒绝、教师和真人结果分别存放、现有 F1 特征、短训练和 CPU 导出。实际 GPU 验收见 [WSL 训练说明](../docs/specs/wsl-cuda-value-training.md#本机验收)。

BrainKing价值审查：`PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -p 'test_brainking_audit.py' -v`。6项风险检查覆盖来源结果区域／缺失BKR／未转义名称、零吃子合法入穴与公共前缀边界、循环棋盘真实计数保留、预选次序稳定性／隔离／数量与间距、稀有层及玩家／对手配额、冻结输入变更拒绝。仅用小夹具，不读真实归档，不运行教师／训练。全包统计及独立重放按[审查规范](../docs/specs/brainking-value-audit.md)单独执行，结果见[本轮报告](../docs/experiments/2026-12-06-brainking-value-audit.md)。

BrainKing 五万条准备通过 `PYTHONPATH=src:tests .venv/bin/python -B -m unittest test_brainking_prepare -v` 检查真人赛果视角、只读访问封存注册表、保护通过共同旧分量传播、回执绑定，以及现有标准任务校验接口。测试使用临时 SQLite 夹具。

BrainKing 独立标注使用 `PYTHONPATH=src:tests .venv/bin/python -B -m unittest test_brainking_label_production -v` 验证中断后复用已提交标签、试跑完成门以及真人和教师标签分别导出。测试使用内置替代教师和临时 SQLite，真实 GPU 运行按[规范](../docs/specs/brainking-value-audit.md#从-wsl-单独标注)执行。

BrainKing标签／Terra混合对照：入口为 `PYTHONPATH=src:tests .venv/bin/python -B -m unittest test_brainking_labels test_brainking_terra_study test_brainking_terra_matches -v`。3项导入风险、5项训练风险和8项比赛风险覆盖完整前缀／供应别名／传递保护、分量等权与固定域配额、相同采样流／不重复乘权、完整分量探针、独立换方regret及非有限回执、18份权重身份／8组互战／六学生四档／同开局配对。实现时分别通过，关联19项旧width／Misty回归通过；真实12条训练和32＋96盘对局按[冻结协议](../docs/experiments/brainking-terra/protocol.md)独立执行，不加入日常单测。

Misty关系表示对照：`PYTHONPATH=src:tests .venv/bin/python -B -m unittest test_relation_misty test_misty_scale test_misty_interface -v`，风险检查覆盖45轨迹完整身份／固定十万种子选择、外来核验拒绝、共同搜索／档位／数量预算，以及独立的一秒32盘协议和旧开局配对／新开局排除。真实v3加载前向、原生探针与完整棋谱／PV核验另作独立阶段，不加入默认单测。

Misty数据规模复核：`PYTHONPATH=src:tests .venv/bin/python -B -m unittest test_misty_scale test_misty_interface -v`，新增三项检查覆盖九个预选种子身份／缺失与重复拒绝、外来训练核验receipt拒绝，以及独立概率模型与真实优化搜索PV接口。实际288局按[方案](../docs/experiments/misty-scale/plan.md)独立执行，不进入默认单测。

Dandelion 预算停止核验边界：`.venv/bin/python -B -m unittest discover -s tests -p 'test_dandelion_audit_scope.py' -v`，五项小检查覆盖完整赛程／显式前缀、缺盘乱序、伪造完成／中断胜负、未回答请求的完整历史，以及中断盘不进入胜负分母。真实保存记录独立核验见[范围说明](../docs/experiments/dandelion-matches/scope-and-analysis.md)，不重跑比赛。

Dandelion 战术复盘辅助：`.venv/bin/python -B -m unittest discover -s tests -p 'test_dandelion_tactical_helpers.py' -v`，两项检查保证局部威胁统计尊重计步终局，以及冻结效用正确换方。完整棋谱事件统计与短期证明另作有界分析，不进入默认单测。

人机棋盘接口：`PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -p 'test_playground.py' -v`，四项小检查覆盖非法／重复落子、概率换方、AI 后悔棋及接手完整历史，使用合成评价器，不调用真实教师。浏览器交互与冻结模型的少量落子另行验收，见[使用说明](../docs/playground.md)。

Dandelion 混合对弈：`PYTHONPATH=src:tests .venv/bin/python -B -m unittest test_dandelion_matches test_capacity_restart_matches test_teacher_v2 -v`，检查完整历史、换色计分、认输语义、回答缓存恢复、未完成深度拒绝与冻结权重。真实 48 盘按[协议](../docs/experiments/dandelion-matches/protocol.md)独立执行，不进入默认测试。

容量与既有关系模型新标签对照：`PYTHONPATH=src:tests .venv/bin/python -B -m unittest test_capacity_restart_training test_capacity_restart_matches -v`，六项针对性检查覆盖H64初值复现、H512独立导出、变长稀疏输入补零的前向/梯度不变、复用契约及宽度不同的冻结对弈身份；真实18条新训练与160盘比赛按[冻结协议](../docs/experiments/capacity-restart/protocol.md)独立执行，不进入默认测试。

新增F1重启对照的6项风险检查：`PYTHONPATH=src:tests .venv/bin/python -B -m unittest test_restart_training test_restart_matches -v`，覆盖域内质量与48／16配对采样、请求嵌套与标签变化、镜像隔离、开局碰撞跳过、换色与续尾合并。真实九次训练／80盘比赛单独执行；scripts/verify_restart_training.py复算保存预测和恢复checkpoint，不重训，见[验收](../docs/experiments/f1-restart/results.md)。

正式CUDA交接新增3项风险检查：`test_label_transfer.py`验证完整状态/封存/重复状态拒绝、选择性审查不会宣称未选中的坏标签已核验、控制器中断后保留已提交标签并仅续待办。入口：`PYTHONPATH=src:tests .venv/bin/python -B -m unittest test_label_transfer test_cuda_label_dev test_label_production test_label_store test_teacher_interface test_teacher_v2 test_teacher_pv_prefix -v`，23项检查通过。

WSL/CUDA新增3项风险检查：`test_cuda_label_dev.py`验证坏ZIP不会发布或越界写入、CUDA启动不引用Mac tuner且旧启动参数保持一致、开发库拒绝正式任务/不同包/不同教师。入口：`PYTHONPATH=src:tests .venv/bin/python -B -m unittest test_cuda_label_dev test_teacher_interface test_teacher_v2 test_teacher_pv_prefix test_label_store test_label_production -v`。20项快速回归通过；原生编译、64真实完整状态与GPU对照独立记录，见[WSL开发记录](../docs/experiments/2026-12-04-wsl-cuda-label-dev.md)。

连续控制器新增4项边界／接口检查：`PYTHONPATH=src:tests .venv/bin/python -B -m unittest test_npz_recovery_pipeline -v`，验证未封存预算停止不会调用教师、专用队列拒绝篡改／其他封存、教师正确性错误阻止大批入队与导出、标准行可接入现有F1张量加载器。均使用小型合成NPZ与替身，不代替真实教师验收。

原包回收流程风险入口：`PYTHONPATH=src:tests .venv/bin/python -B -m unittest test_npz_recovery test_recovery_isolation -v`，12项合成检查覆盖跨stage／规则／重复库存的图桥接、公共名单、全量封存门、整片回滚／续扫、输入变更拒绝、restart任务与重复缓存；不调用教师或读取旧评价标签。向量格式单独入口为 `test_npz_recovery_decode.py`，真实原包与教师验收另作运行记录。

原包小规模回收统计新增四项检查：test_recovery_audit.py核对互斥资格／少子保留、跨规则和阶段的棋盘镜像去重、保存来源哈希变更拒绝及预算超时。入口：`PYTHONPATH=src python3 -B -m unittest discover -s tests -p test_recovery_audit.py -v`；关联V201和来源抽样检查按已有入口运行。真实六分片扫描是独立有界统计，不纳入默认单测，见[计划](../docs/experiments/recovery-audit/plan.md)。

持久化标注新增9项独立风险：test_label_store.py覆盖完整历史/预算/规格身份、来源角色隔离、租约防旧worker、有限重试、重开持久化与事务故障回滚；test_label_production.py核对来源状态/保护角色、第一阶段WLD换方和不可覆盖的分预算导出。入口：PYTHONPATH=src python3 -B -m unittest discover -s tests -p 'test_label*.py' -v。下载另用test_supplementary_download.py的两个离线用例核对缓存改写及章节/记谱边界。真实教师恢复检查单独执行，不进入默认测试，见[施工](../docs/experiments/data-label-production/plan.md)。

0028新增独立风险：`test_leaf_teacher_check.py`核对两步胜负主类及完整PV输入；`test_search_leaf_sampling.py`覆盖实际调用路径、重叠隔离、成对选择与元信息边界；`test_search_leaf_labels.py`检查三层显式权重、完整历史缓存身份与确认不读；`test_pikafish_transfer_features.py`／`test_pikafish_transfer_model.py`核对同异方语义、静态闭包、双视角镜像、完整后层与独立导出；`test_leaf_transfer_preflight.py`检查不同友方等级仍保留关系、水岸和阻塞跳河oracle；`test_leaf_transfer_training.py`核对完整曝光、指定TRAIN/dev读取、NumPy指标、P/PT同初始函数与断点身份。真实教师、训练和比赛已按[0028协议](../docs/experiments/search-leaf-transfer/protocol.md)执行并核验，不纳入默认重测试。

确认／比赛／分析风险由`test_leaf_transfer_confirmation.py`、`test_leaf_transfer_matches.py`、`test_leaf_transfer_analysis.py`覆盖：显式分量权重、三种子先平均后配对、缺失种子／分量拒绝、同子力高差和终局成员边界、完整历史教师缓存、冻结文件身份、共同搜索预算及证明胜负的换方。确认汇总int64序列化失败后，增加原生JSON整数检查，并以`test_leaf_transfer_recovery.py`检查缺失／多余预测拒绝、保存行身份和精确终局值。运行前44项集成及修复后13项相关回归通过；真实15轨迹、725确认行和128棋谱的独立核验见[验收](../docs/experiments/search-leaf-transfer/results.md)。整理文档不重复已通过的测试、教师、模型前向或比赛。

0027选点与排序辅助新增7项风险：test_decision_selection.py核对KL护栏/最早并列、子方L−W与逐对间隔、终局成员不被删除后升级；test_teacher_pv_prefix.py检查独立规则允许的上游无法移动选子截断、错所属方不改写和实际非法目的格拒绝；test_decision_rank_training.py检查概率排序梯度方向。按文件pattern在虚拟环境unittest运行，关联6项scale/2项standard评价回归通过。33＋33检查点与415,404保存概率向量、原C复现、175根表及原生教师核验另行执行，见[0027验收](../docs/experiments/decision-selection/results.md)，不加入默认单测。

正式F1规模：test_scale_training.py的六项风险检查完整epoch无漏行/重复、平衡尾批、epoch0/最早并列选点、整分量嵌套、缺策略及跨策略关联的种子轮次、终局子节点保持成员和名义分母梯度。运行 `.venv/bin/python -B -m unittest discover -s tests -p test_scale_training.py -v`；真实教师与正式训练另行执行，不进入日常默认集。

方法迁移：test_method_transfer.py的4项风险检查旧断点严格身份／形状、便携模型条件、NumPy指标可JSON保存及同子力分组；test_transfer_dataset.py的3项风险检查旧标准确认结构保护整盘、新采集命名空间保留种子身份／拒绝重复应用，以及同子力判断忽略位置。虚拟环境unittest按文件pattern运行，已通过，相关17项standard快速回归已通过。真实33次训练及教师／对局不是日常单测。

保存证据入口：verify_method_transfer.py复算train/dev及选点；evaluate_method_transfer.py的verify_confirmation／verify_matches核对首次确认及完整棋谱，不重训／重跑搜索；analyze_transfer_confirmation.py仅从已核验保存预测分解误差，使用原全局权重的贡献可相加，切片重新归一指标不可相加。完整入口和结果见[0025验收](../docs/experiments/nnue-training-method-transfer/results.md)。

新教师训练／确认／比赛新增5项独立风险用例：test_standard_evaluation.py检查独立分量／行权重及模型元信息拒绝；test_standard_confirmation.py检查确认角色边界和终局排除后的质量；test_standard_matches.py检查共享对手参与32盘的成本计算。虚拟环境unittest按上述pattern运行，均已通过。真实12断点／115教师评分／32棋谱核验单独执行，见[本轮验收](../docs/experiments/standard-training/round-summary.md)，不进入默认重实验。

新训练预检：虚拟环境运行test_standard_training_preflight.py，四项风险覆盖同宽度同初始函数、软CE与KL区别、子局面效用换方/预测并列，以及存在性展开和非零共享关系导出到独立CPU。只构造夹具和前向，不执行backward/Adam更新。真实输入预检使用check_standard_training_inputs.py；0022后已完成真实训练与独立核验。

追加准备复核：test_standard_readiness_verification.py检查合法棋谱仍必须匹配声明种子/双方策略；scripts/verify_standard_readiness.py另核实真实完整走法集合、元信息选定的搜索最优值、模型资产和资源预算，不调用教师或训练。

新软目标加载：test_standard_training_inputs.py检查软目标、终局不进优化/质量重算和确认集合拒绝；不导入优化器。真实四个候选的输入/独立初始前向与标签元信息隔离使用scripts/check_standard_training_inputs.py，无backward或训练步。

新标准包：PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p 'test_standard_dataset.py' -v。两项新风险检查公开前缀后的跨角色关联必须隔离整局、历史命中隔离，以及锚点不读标签/不进入前缀。真实24盘、教师transport、分组/标签/特征前向检查单独运行，见[施工](../docs/experiments/training-readiness/plan.md)。

训练前教师v2：

PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p 'test_teacher*.py' -v。新增两项风险检查根评分不冒充完整走法、负索引拒绝，以及认输绑定落点阶段的已选棋子；不启动训练或GPU。真实14状态检查和根/推荐成本试跑见[0021](../docs/decisions/0021-training-readiness.md)。

标准分支教师小包：`PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p test_standard_teacher.py -v`。三个用例覆盖共享根/计数去重、WLD视角/精确终局、进程失败保留前缀并续尾/初始化失败。实际生成/教师成本与保存输出独立复核单独执行，见[方案](../docs/experiments/standard-teacher/plan.md)。

成本子包另有test_standard_teacher_subset.py一项元信息选择风险：保留所有锚点，只保留事前指定进度的备选，不按标签过滤。入口同上，pattern改为该文件名。

冻结CNN接入：`.venv/bin/python -B -m unittest discover -s tests -p test_cnn_engine.py -v`。两项风险覆盖白方22平面坐标/WLD尺度及共同深度中断不落子；原14项引擎回归通过。75状态前向、六状态成本与真实配对比赛单独执行，见[方案](../docs/experiments/cnn-common-search/plan.md)。

外部教师适配：`PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p test_teacher_interface.py -v`。三项风险覆盖完整状态/历史输入、原生响应中丢失计数/两阶段/白方棋子平面，以及半步PV非法/终局后继续；不构建或运行GPU。真实原生接口和小批模型成本单独执行，见[方案](../docs/experiments/teacher-interface/plan.md)。

浅/深交叉对局：PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p test_depth_matches.py -v。4项新风险检查深档中断不落子/保留证据、三层已证明胜例外、颜色/档位及配对得分、独立PV/深度审计拒绝伪证据；14项既有引擎快速回归通过。真实24盘新增/8盘复用及57状态证明已独立复核，见[结果](../docs/experiments/search-depth-matches/results.md)；不加入默认测试。

完整深度走法诊断：PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p test_decision_diagnostic.py -v。4项独立风险检查逐候选精确值（避免剪枝界限冒充评分）、中断隐藏排序/累计预算、按元信息选点及捕获历史镜像计数，以及独立复核拒绝漏走法/伪终局值。既有14项引擎快速测试也已通过；真实40状态/376表诊断和602条终局AND/OR证明已独立复核，见[结果](../docs/experiments/fixed-depth-decisions/results.md)，不加入默认测试。

比赛与独立复核：test_engine_diagnostic.py 的2项风险检查短完整对局/预算中断仍可重放，以及另一套全起终点方法的水陆/跳河/捕获转移。14项引擎快速测试统一入口：PYTHONPATH=src python3 -B -m unittest discover -s tests -p 'test_engine*.py' -v。24局真实诊断通过独立入口执行。

共同搜索：test_engine_search.py 的5项风险覆盖穷举minimax一致、终局优先/两层防守、预算中断保留完整迭代/合法兜底、错误尺度拒绝，以及冻结WLD/白方映射。真实冻结导出和24局小比赛单独执行，不进入默认测试。

完整来源规则：test_engine_rules.py 的7项风险检查覆盖地形/捕获、跳河、换方/上下文、计步终局、NONE重复、撤销/重放篡改及非法完整状态。标准库 unittest 可运行；258个局面的可选来源编译差分另行执行，见 [规则核验](../docs/experiments/rules-search-baseline/rules-check.md)。

双目标准备与训练：test_paired_supervision.py 的三项风险覆盖候选筛选等价、hint／空间平面及新桥接隔离；test_dataset_sampling.py 补首次未用成员与冻结名单。test_paired_training.py 的三项风险覆盖 CNN 坐标／边界手算与独立前向、软优化仍按硬结果选点／相同初值批次，以及分量等权教师指标。真实 30 条件训练和保存概率复核另行执行，不加入默认测试。

双监督确认：test_paired_evaluation.py 的两项用例手算六个主效应（含直接交互与近容量控制），并检查没有E文件时能完成全部权重核验、最后一份权重篡改也会拒绝。实际E概率与10,000次分量配对复算单独执行，见首次E规范。

来源参照的三项风险检查覆盖分量权重/种子误差聚合、源行身份和稀疏读取、无 C 的小完整采集及独立评分/篡改拒绝。测试文件为 test_source_values.py，虚拟环境 unittest discover 命令与真实 91 分片诊断见 [协议](../docs/experiments/source-values/plan.md)。

路线收束：虚拟环境Python运行 `-B -m unittest discover -s tests -p 'test_convergence.py' -v`，两项风险覆盖存在性±上下文的F1展开导出/手算概率，以及无C文件的冻结核验、篡改拒绝、分量等权评价与首次结果保护。真实预算检查及C评价单独执行，见 [协议](../docs/experiments/feature-convergence/plan.md)。

棋种共享与位置修正：虚拟环境Python运行 `-B -m unittest discover -s tests -p 'test_piece_sharing.py' -v`，四项用例覆盖手算输入/填充、相同初始预测与未见格梯度、专用断点/折叠前向、无test文件及哈希拒绝。原两项supervision训练用例回归通过；30次真实训练独立执行，见 [协议](../docs/experiments/piece-sharing/plan.md)。

数据扩容审查：设置PYTHONPATH=src后运行 python3 -B -m unittest discover -s tests -p 'test_supervision_data.py' -v，三项风险覆盖新桥接与历史隔离、手算分量权重及不依赖test文件的历史审查。

输入控制与训练选择：虚拟环境Python运行 unittest discover -s tests -p 'test_supervision_training.py' -v，两项风险覆盖五种输入的手算输出、独立前向及短训练/保存/恢复。30次真实对照与标准库概率复算单独运行，见 [训练协议](../docs/experiments/data-supervision-study/training-plan.md)。

稳定性候选：设置PYTHONPATH=src后，虚拟环境Python运行 unittest discover，pattern为test_stability_model.py（三项粗分档、共享修正、续训/CPU导出）和test_stability_training.py（两项非均匀加权贡献/嵌套保序、短训练轨迹/选轮/train-dev读取边界）。60次开发训练及逐轮复算单独执行，见 [探索计划](../docs/experiments/pikafish-stability/plan.md)。

## 选择测试

测试的目标是在可接受的时间内发现影响正确性和实验可信度的错误。用例数量、测试类型比例和代码覆盖率都只是观察指标，不作为完成任务的硬指标；不要求全项目达到 100% 覆盖率。核心规则有未覆盖的关键分支时应补测试，即使总体覆盖率已经很高。

新增测试前先说明它验证的行为，以及它能发现已有测试发现不了的哪类错误。优先保留明确规则、边界条件、模块接口和真实缺陷的回归用例；简单转发、占位代码、可逆的低影响修改，以及单纯镜像实现的断言通常无需专门测试。期望结果应来自规则、手算样例或独立参考方法。

日后核心算法建立后，可用约 70% 单元测试、25% 集成测试、5% 完整流程测试作为按用例数量观察的起点，不据此凑数量或删测试，也不将参数化展开的样本数视作新增风险覆盖。规则与特征模块通常偏向单元测试；Git 同步这样的工具主要与文件系统和外部程序协作，以集成测试为主更合适。既有 10 个用例为本地 Git 集成测试，新增 4 个 ZIP 导入用例检查另一条离线路径的独立风险，无需为了比例凑测试。

| 类型 | 主要验证 | 成本控制 |
| --- | --- | --- |
| 单元测试 | 规则语义、状态恢复、特征索引和转换等核心逻辑 | 尽量使用纯逻辑、小样本，避免启动外部程序或训练 |
| 集成测试 | 数据到模型、保存到加载、导出到推理、Git 到源码快照等接口 | 每条协作路径选择少量代表场景，不重复穷举底层逻辑 |
| 完整流程测试 | 小数据从准备、训练到导出推理能否连通 | 固定小规模与随机种子，先用最短流程验证连接；训练充分性和棋力另做实验 |
| 性能、压力与研究实验 | 推理耗时、大规模运行、棋力和消融效果 | 单独入口按需运行，记录环境与结果，不纳入日常默认回归 |

## 避免重复与过慢

- 同一等价类别选代表值，真正不同的边界和历史缺陷分别保留；类似输入可参数化，但参数化本身不会减少执行成本。
- 高成本的正常流程通常在集成层验证一次，细节组合在单元层验证。同一功能可在不同层测试，但各层必须有不同的失败判断目的。
- 当前同步测试多次创建临时仓库是为了隔离状态；固定版本、显式更新、离线导入和本地改动保护验证不同风险。共享准备步骤不等于重复覆盖，不能仅凭代码相似删掉用例。
- 核心算法可用不变量或独立实现对照验证，例如走棋后撤销恢复原状态、增量特征等于全量重算；使用固定种子和有限样本，长随机检查单独运行。
- 全集变慢时先查看耗时最久的测试及其准备过程，排查重复训练、反复启动进程和过大样本。可复用不可变输入；会被修改的仓库、状态和文件应保持隔离，避免引入运行顺序依赖。
- 精简用例前确认剩余测试仍覆盖该独立风险；保留真实缺陷的回归证据。不要用测试数量上限替代这项判断。

## 运行范围与时间预算

开发时先跑受影响模块和相关接口；交付前跑适用的快速回归集。修改公共规则、状态表示或特征格式时应扩大到依赖它们的模块。纯文档修改检查内容和链接即可，不必重跑代码测试。检查通过后，只有新的改动、失败或未解决风险才需要重跑或扩大范围。

初期以开发机上受影响模块的快速验证约 30 秒以内、默认快速回归约 2 分钟以内为目标。这是待实测调整的预算，不是当前耗时承诺；超过预算时先分析瓶颈，再优化准备步骤或拆出慢测试，不能仅为了达标删除关键验证。不同平台分别记录耗时，不强求性能一致。

长训练、完整对弈、大数据、性能和压力测试分别运行；有对应行为变更或实验任务时才执行。尚未建立统一快慢测试分组，后续出现实际慢测试时再建立入口，不提前增加框架或配置。

## 当前入口

当前已建立参考源码同步工具的标准库 `unittest` 集成测试，需要 Python 与 Git，不需要安装第三方测试框架。测试使用临时本地 Git 仓库，不访问外部网络：

```sh
python3 -B -m unittest discover -s tests -p 'test_reference_sync.py' -v
```

ZIP 导入验证：`python3 -B -m unittest discover -s tests -p 'test_reference_archive.py' -v`。四个用例覆盖字节与重复导入、归档/版本错误、路径穿越/大小写冲突、已有修改保护。全体参考工具的快速回归可用 `python3 -B -m unittest discover -s tests -p 'test_reference*.py' -v`，本机本轮 14 个用例约 5.5 秒通过。

V201 观察数据适配检查（源码检出时指定包路径；安装主包后可省略 PYTHONPATH）：

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests -p 'test_katago_v201.py' -v
```

9 个小用例覆盖手工局面的视角/坐标、位填充/碰撞/水域、规则/部分历史、阶段、标签/元数据、镜像族、同种多子、固定数值容器和一次端到端筛选/分组；本机约 0.02 秒。无需真实下载分片、NumPy 或 PyTorch。PowerShell 未安装包时先设置 `$env:PYTHONPATH = 'src'`。

真实分片的逐行审计属于有界数据检查，用独立 CLI 按需运行，见 [报告](../docs/experiments/data-adaptation/README.md)，不把大数据扫描加入默认单元测试。完整来源规则测试已建立，见本文开头。

有限抽样：`PYTHONPATH=src python3 -B -m unittest discover -s tests -p 'test_dataset_sampling.py' -v`。三个小 ZIP 用例覆盖确定性时期/字典序选择、历史核验与既有内容保护、缺少时期/大小上限失败；不读取真实 12.63 GB 数据包。

开发集：`PYTHONPATH=src python3 -B -m unittest discover -s tests -p 'test_development_dataset.py' -v`。三个小用例验证连接分量划分不受输入顺序影响、不能拆开唯一分量，以及一次保存来源/共同上下文/零泄漏的实际数据准备和输入变化保护。V201 数值样例复用 v201_fixtures.py，不依赖真实下载数据。

F1 特征：`.venv/bin/python -B -m unittest discover -s tests -p 'test_features.py' -v`，两个标准库用例验证手算索引/公共上下文/标签隔离与不兼容状态拒绝。F1 模型：`.venv/bin/python -B -m unittest discover -s tests -p 'test_f1_training.py' -v`，两个用例验证稀疏对照稠密计算、真实 ID 0 的填充 mask，以及小训练/断点恢复/续一步/导出/禁用 site-packages 的独立 CPU CLI。Windows 使用 .venv\Scripts\python.exe；未安装包时按上文设置 PYTHONPATH。

真实 12 轮开发训练单独运行，不放入默认回归；它同时检查训练器、清单和实际观察的协作，结果见 [F1 开发闭环](../docs/experiments/f1-development/README.md)。后续按新风险补充规则与状态恢复、F2 和完整研究协议的验证。

新增测试入口后，同步更新主 README 和 [状态文档](../docs/status.md)。不将规划中的测试写成已经通过。

Pikafish迁移：设置PYTHONPATH=src后，分别用虚拟环境Python运行 unittest discover，pattern为 test_pikafish_adaptation.py（6项语义/运算/恢复）、test_pikafish_protocol.py（2项图桥接/所选状态）、test_pikafish_holdout.py（1项冻结门禁与小完整评价）。共9个独立风险检查已通过，只用小夹具与短优化步；不依赖真实大数据或联网。39次训练、真实保留集评分与计时为独立研究实验，见 [结果](../docs/experiments/pikafish-adaptation/results.md)，不加入默认测试。

增量缓存与数据边界：`PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p 'test_accumulators.py' -v`。五个用例分别验证未裁剪隐藏值与换方的手算 softmax、吃子/上下文/分支/坏输入恢复、鼠解除远处跳河捕获关系及两种关系 ID、来源两阶段转移与错误几何、去重并且没有 test 文件也能读取 train/dev。只用标准库，不训练。真实状态差分与计时使用 [独立实验入口](../docs/experiments/incremental-comparison/README.md)，不放入日常测试。

F2 捕获与索引：`.venv/bin/python -B -m unittest discover -s tests -p 'test_capture_features.py' -v`。四个标准库用例验证来源规则的独立分支、旗标去重/索引和方向转换。可选真实来源差分用 `python3 -B scripts/check_capture_reference.py artifacts/data/katago-none-development-v1/prepared --output artifacts/runs/f2-development/new-capture-check`，需本机 C++17 编译器及固定快照；不联网、不修改来源。当前 Mac 的 5,568 个棋盘/367,524 个异方捕获对检查通过；编译检查不加入默认回归，范围见 [规范](../docs/specs/potential-captures.md)。

F2 模型：`.venv/bin/python -B -m unittest discover -s tests -p 'test_f2_model.py' -v`。一个小用例验证新增旗标索引/32 项 padding 的稠密对照、F2 断点/JSON 恢复与混用模型 schema 拒绝。共享训练接口修改后，原 F1 特征及两项模型测试已回归通过；九次真实开发训练单独运行并保留结果，不加入默认回归。

棋盘信号诊断：设置PYTHONPATH=src后，用虚拟环境Python运行 unittest discover，pattern为 test_signal_diagnostics.py。三个用例覆盖gain1原版梯度兼容、手算分支尺度、观测对训练/RNG的隔离与部分小批次/选点。真实15次短实验独立运行，见 [计划](../docs/experiments/pikafish-signal/plan.md)。
