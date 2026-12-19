# C20 本地运行与外审复核

2026-12-19

先读 results.md，逐局原谱在 d10_games 和 cases，续局在 branches。每盘两种颜色按 row.side 换算学生胜和负。每手一方走一次，ply_before 与手号相差 1。原谱 turns 的每项从第 17 手开始，依次为行动者、学生根分、深度、节点和耗时。D10 访问预算记录在协议中，选子与落点每阶段 10 访问，D64 为 64。原始教师首着请求和响应见 probes.jsonl。候选逐层表见 probes、extra、divergences，无法观测兄弟排序。proof.csv 的 -1 为未知，0 为界内排除，1 为已证，证明线只展示一种遍历路径。pressure.csv 为实际和未走的候选，不能把未走的候选计入战绩。

补充双次复验见 cases/follow.md 与 supplement.csv，另行执行 `$py -B -m jungle_nnue.c20_follow`。补充棋谱中的 D 或 C 只标明首着来源，后续由原学生走。

另用 `$py -B -m jungle_nnue.c20_second` 复验 T100 系统根的首次分歧。64 份棋谱位于 cases/second-*.json。C 和 D 只表示分歧处的动作来源，后续一律由学生续走。最终核验包括逐条比对分歧着前缀、结果和原始分支。

## 压缩包复算

解压后用 Python 3 标准库即可执行以下两条命令。第一条需要 Linux 的 sha256sum。

```sh
sha256sum -c checksums.sha256
python3 -B scripts/c20_metrics.py .
python3 -B scripts/c20_final_metrics.py .
```

## 本地仓库

下列命令在仓库根执行，需要 C19 原始归档、WSL CUDA 环境、原生库、模型和对手工作树。不要覆盖已冻结的批次。history 和 features 只用于新批次。程序默认写 artifacts/runs/rl-c20/20261219-v1。主续局需干净 Git 工作树，独立组按文件恢复。将空文件 STOP 放入输出目录暂停，移走后重新执行 branches。未完成分支从根重跑。教师响应中断或超时不计和。归档共用固定文件名，每次生成前先校验临时包。

```sh
export PYTHONPATH=src:tests OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=artifacts/envs/wsl-cuda-train/bin/python
$py -B -m jungle_nnue.c20_history
$py -B -m jungle_nnue.c20_features
$py -B -u -m jungle_nnue.c20_branches
$py -B -m jungle_nnue.c20_proof
$py -B -m jungle_nnue.c20_extra
$py -B -m jungle_nnue.c20_pressure
$py -B -m jungle_nnue.c20_risk
$py -B -m unittest test_c20 test_relation_study -q
$py -B -m jungle_nnue.c20_report
```

本次测试 5 项通过，短程证明用 Python 独立极小极大枚举对照。主续局运行中可在同环境另行执行 `python -B -m jungle_nnue.c20_watch`（使用上述虚拟环境解释器）按组自动刷新快照，调度退出后再打包一次。核验会在临时目录完整解压，复算分组与配对表，并回放所有入包分支、D10 原谱与案例。

本轮在主续局运行期间完成短程验证、压力表和追加检查点。单独的 probe 会话与主分支状态隔离。默认运行窗口 4 小时，含至少 20 分钟归档预留，时钟按累计使用记录，冷启动和开发工时另计。运行中快照仅针对已经落盘的分支，缺失组见 roots.csv 对照 branches.csv。无权重更新。
