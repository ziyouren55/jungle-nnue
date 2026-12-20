# C22 循环选着执行协议

2026-12-20

采用[外部施工单](../../external-reviews/2026-12-20-ai-review-c22-cycle-search.md)及[审查](../2026-12-20-c22-assessment.md)。冻结 H0，CPU 单进程，主组 T100。Misty 无计时副组 M 取 v2 自然局全部 10205 次常规应答的节点中位数 200001，另取两倍。命令未直接返回停止原因，按计数推断。旧根诊断限制 3600 秒，若不足优先保主组。单次运行预算 14400 秒含归档，执行到 13500 秒停止派发。首 16 族按耗时乘 1.15 估算在累计 11700 秒前能跑的完整批数，至多八批。副组到 13200 秒停止派新根。未完成单列。重复运行同一命令跳过完成项，STOP 文件置于运行目录，移走后继续。运行时钟累计实际工作时间。

新开局从 76300000 起，种子 20261222 决定哈希顺序，保留 32 族不运行。沿用 C21 循环触发和每族一次干预。按原施工单冻结 G 和主指标，双层分差均须大于 1e−9，特殊分跳过，B 实际预算包含正常搜索与在线复评节点。A 提前退出时离线排名不算入。A/G/B 同着共用。支线无教师。标准根使用 search_f64.cpp 的完整窗口，已完成迭代按精确根值。静态子局 W/L 已转回我方。深度含首着，PV 叶值离线复算，TT 和剪枝仅整次统计。F30、F113 关闭 TT、排序、早停对照，保留同一兽穴扩展。

工作目录为项目根。使用如下命令。all 可拆为 preflight、regression、book、old、main、extras。main 逐盘生成自然谱，在每根决策原子保存后启动对应去重续局。

```sh
export PYTHONPATH=src:tests OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=artifacts/envs/wsl-cuda-train/bin/python
$py -B -m unittest test_c22
$py -B -u -m jungle_nnue.c22 all
```
