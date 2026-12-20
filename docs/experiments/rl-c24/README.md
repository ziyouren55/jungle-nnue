# C24 复审包说明

2026-12-20

先读 results.md、RUN.md 和 decision.json。各阶段的目录标识使用 main、standard、external。各自的 CSV 给左方视角赛果，JSONL 按同序收录完整谱与物理终局。side 是左方阵营，1 先行，-1 后行。H0 对 Misty 使用 seed 0 标明共享基线，实际对手固定 seed 1729。外部配对矩阵方向是同色 H0 到新模型；两种训练种子共用 H0，矩阵按两种子对比次数计，基线自身的实际局数不翻倍。diffs 的 wdl 顺序胜和负，值为比例之差。标签组互战以同种子换色为单位。

解压后在包根目录运行 python3 -B verify.py。Python 3.10 以上，仅用标准库，约需几分钟。核对摘要、种子开局、样本选择、首批损失、完整合法棋谱、按族配对和置信区间。历史全集、模型和搜索运行时的检查在本地执行，包中有绑定哈希与结果。STATE 和 NEXT 为首次制包前快照，完整终态在本地。

走法编码为每两个字符一手，码点各减 33 为起止格，0 至 62 行优先。collection.jsonl 中每手依次为走法、行棋方、搜索分、类型、深度、节点。all.jsonl 和 dev.jsonl 每行依次为族、槽位、手数、状态 ID、q、z、quiet。quiet_preferred 与 changes 仅用于核对沿用的采样流程，C24 三组均只用 all。训练和开发索引哈希见 indices.json。训练目录 config、curve、result 依次记录配置、过程、各检查点评估和部署核验。原始检查点保留在本地。

C23 的复用源文件仅用于解释共同流程。C24 的独立入口是 scripts/c24.py，主赛程和外部赛在 jungle_nnue/c24，根目录 verify.py 是本轮复算入口。
