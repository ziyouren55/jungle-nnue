# 本地 Agent 入口

先读同目录的施工任务书第 0 节。若 C27 在跑，不要停、不要改、不要跟它争资源。已跑过则复用。其余按 J28v1 一次执行，建议本批上限 24 小时。按日程统一回传，禁止自动换代。任务书含 C27 未启动时的精简入口。

- protocol.json 是科学配置及旧权重引用。另建执行配置绑定代码、档位、时钟、原生库及候选队列，不要原地覆盖旧轮常量。
- streams.py 接受项目提供的完整局面键与合格索引。首个循环按最早确认定义。函数不执行棋规或搜索。
- budget.py 的 elapsed、limit 是秒，ext、low、high 是并发后的墙钟秒/盘。打印档位，须在第一盘正式赛之前封存。
- score.py 只认完整的 C30 三份 CSV 与 schedule.json，不能用于 C27。只核验赛程与数值门槛，棋谱、冻结、有效样本差异需单独验证。
- timing_report.py 可在 C26 复审包上重算 C26-costs.json，C30 使用时另给 stage_times.json，含 external、main、standard 三个键，各值为 [赛段墙钟秒,并发数,区块盘数]。模拟只用于估算调度差异。
- selftest.py 只使用模拟数据。Python 3.11+ 与 NumPy，未携带模型、框架或原始训练缓存。

在解压目录运行以下自检。后两条是参数示例，应在相应阶段用实值和真实目录替换。

```bash
sha256sum -c SHA256SUMS
python3 -B selftest.py
python3 -B budget.py --elapsed 50000 --limit 86400
python3 -B score.py /path/to/completed-review
```

交付摘要和复审包后停止。任何成绩都不自动替换 H0。
