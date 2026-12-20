# C21 循环扩样外审包

2026-12-20

先读 plan.md、results.md。book.json 内 cohort 标识 loop 循环或 control 近穴，主表 stage 中循环记 main，重复记 repeat。编号在本包内独立。games/F113.json 保存完整自然局，groups/F113.json 内 rows 的 id 对应 branches 下同名 JSON 完整续局。ranks 和 teachers 分别记录学生全排名与教师决策。replication.csv 记录复跑，transitions.csv 的 AU 表示从 A 到 U。未做 D10 对局，预算文件保留旧版配置。

解压后在包根目录执行以下命令复算。

```sh
sha256sum -c --quiet checksums.sha256
python3 -B scripts/c21_metrics.py .
```
