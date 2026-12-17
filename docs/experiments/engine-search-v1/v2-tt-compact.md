# V2-3B2 紧凑完整键布局验收

实验日期：2026-12-17。更新日期：2026-12-17。

承接[V2-3B增量哈希](v2-tt-hash-results.md)，只压缩TT键的棋盘存储：合法棋子范围为−8至8，63个int改为int8_t，完整相等比较保留。行棋方、搜索／补搜深度、两项计步和缓存哈希仍用原精度。本机Key由288字节降至96字节，哈希、FIFO、容量、完整PV、边界、排序、补搜、Float64模型和默认接口不变。

根内保留packed_board，初始化一次，实际走子／撤销同步两个格，避免每次构造键重复转换63格。原C ABI的Position／StateResult／Result不变。JUNGLE_TT_COMPACT要求增量哈希并默认关闭，有独立tt_compact_abi。debug逐次比对完整棋盘与packed_board，退出核对根恢复，强制碰撞库带UBSan；性能库不带测试开关。

## 冻结参照与条件

冻结参照为v2-tt-hash-v1/hash库，SHA256 7fee5291ca3652b5181be839b795ea1b51b778aa1ae018dc6218961559b2de19。本次同源码编译关闭紧凑键的哈希版和开启版，H0/M1权重仍从原simd-v2协议取。原库与历史记录不覆盖。

先运行紧凑键四项及哈希、SIMD、直接穴相关回归，复用完整状态碰撞、计步边界、捕获／跳河、补搜、中断／取消、根间隔离和原C ABI规则布局检查。实测96字节布局须与声明一致。

真实模型沿用上轮条件，避免更换场景后直接归因：E0全部128根、两权重、768／8192节点，共512组三方搜索；既定16根、65536节点、三轮交错计时，共96组三方记录。原冻结哈希版、同编译关闭版和紧凑版的全部非时间字段、迭代PV及缓存计数必须一致。

性能以同编译关闭版为参照，两模型各自配对总耗时下降至少5%，且耗尽节点根三轮中位的跨根中位耗时下降，才保留为工程候选。固定CPU22、预热、轮换顺序；只计Python搜索调用至返回字典，不含加载及PV审核。未过门明确不采用，不按结果换根或调门槛。

另用既定8根、两模型、350／1000ms、ABBA／BAAB，共64对／128次搜索，独立审核完整迭代PV、规则及便携叶分，记录吞吐、深度和响应尾部，不要求限时树完全相同，不打对局。

## 内存检查与额度

H0/M1各在独立新Python进程加载同一原生模型，关闭版和紧凑版分别搜索同一E0第0根、262144节点、50000项容量，共4次额外搜索。用Linux ru_maxrss记录整个进程峰值KiB，保存实际entries／hints及完整结果；两版结果须相同。该读数含Python、模型和源码资产校验，不把键尺寸下降66.67%写成整个进程内存下降66.67%。峰值受分配器和运行环境影响，仅作同条件诊断，不改性能保留门。

240秒共同额度覆盖正式编译、真实搜索、即时审核及四个内存进程；最后10秒不开始新条件，内存进程单次硬上限20秒。单元／回归准备和随后保存记录verify另计。故障、差分或预算不足保留记录并报告不完整，不减样本认证。

输出artifacts/runs/engine-search/v2-tt-compact-v1，含独立库、protocol、672份完整记录、memory及summary。运行代码须先提交干净。

    PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 artifacts/envs/wsl-cuda-train/bin/python -B -m jungle_nnue.engine_v2_tt_compact start
    PYTHONPATH=src artifacts/envs/wsl-cuda-train/bin/python -B scripts/verify_engine_v2_tt_compact.py export

verify／export只复核保存的源、模型、库、记录摘要、完整条件、同树签名、限时PV及内存记录；原冻结库从本次protocol绑定，不使用旧simd-v2的库字段。不会重跑搜索。通过也仅保留独立工程库，棋牌室和采集／评估默认不变，外部赛与训练继续暂缓。替换策略与容量V2-3C另立对照。

2026-12-17内存测量修订：原ru_maxrss在fork／exec前已计入父进程高水位，四个值均为371480KiB，不能用于归因紧凑键。原memory与summary保留，scripts/verify_engine_v2_tt_compact.py仅补做四个同条件内存搜索，用新地址空间的/proc/self/status VmHWM记录峰值，保存memory-v2及源码摘要；每个完整搜索结果和身份须与原记录相同。额外耗时继续计入240秒，共同提速门不改。

首次运行scripts/verify_engine_v2_tt_compact.py correct生成补充内存记录；已有记录仅用上方export／verify复核，不重复搜索。轻量导出分列原内存读数、修正读数、额外搜索及累计耗时。
