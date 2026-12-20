# C21 外审包与复算方法

2026-12-20

先看 results.md 与 transitions.csv。数列默认我方胜、和、负；网络输出胜、负、和。半步从 1 起算，ply 为已走数。A 为正常学生，S 为全候选等深复评，U 为前三里首个不同于 A 的动作，T 为教师一步。F00–F23 为进攻，F24–F31 为防守。p 后数字为此前教师控制的我方步数，R 后缀为重跑。重复只用于一致性验证。参考谱检查前 12 次我方决策，主根分歧与主组共用同一实战。games 保留未触发局。

解压后在包根目录运行以下命令即可复算统计。

```sh
sha256sum -c --quiet checksums.sha256
python3 -B scripts/c21_metrics.py .
```

在原项目根可按下述命令复核压缩包的完整棋谱。运行需项目的 Python 环境、C20 清单和本地依赖。

```sh
export PYTHONPATH=src:tests OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=artifacts/envs/wsl-cuda-train/bin/python
d=artifacts/runs/rl-c21/20261220-v1
$py -B -m jungle_nnue.c21_verify "$d"
$py -B -m jungle_nnue.c21_metrics "$d"
```

采集在干净提交 22504bd 使用 `$py -B -u -m jungle_nnue.c21`，重定向至 run.log。仅在原采集提交和相同模型、路径下可续跑。创建输出目录内 STOP 暂停，移走后重跑同命令。按已完成的棋谱跳过，未完成从分支根重建。首轮回归遇到元组与列表不相等，已在正式采集前修复并保留失败目录。后续离线分析曾修正 TRAPS 导入，未重采。统计与打包在带后续脚本的干净提交执行 `$py -B -m jungle_nnue.c21_analysis` 和 `$py -B -m jungle_nnue.c21_export`。scripts 中为代码快照和差异，实际搜索依赖原项目，未打包权重或二进制。

检查涉及 32 份自然谱、8 份参考谱、120 份独立续局及全部教师前缀。audit.json 记录核验数。rankings.jsonl 和 teachers.jsonl 按根连接。pv 中的 offline_leaf_wld 以叶节点行棋方为准，cold_no_tt 为指定首着后的子节点复核。pairs.csv 差值为左减右，flip 只比较非零偏好。events.csv 记录双子首次到达和陷阱行动，guards.csv 记录守卫吃后实际及可选接替。cycles.csv 以棋盘与行棋方检测，首次重复与四手周期分开。数据源之间有共享前缀，禁止作为独立训练或确认数据。
