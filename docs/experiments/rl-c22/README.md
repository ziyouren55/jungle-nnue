# C22 精简复审包

2026-12-20

先读 results.md 和 plan.md。实际运行代码 f17fbef，原始日志和模型留在本地。报告包含主实验之后增加的解释性诊断，未改主实验配置。manifest.json 固定运行环境、输入和源码身份。freeze.json 中的开局清单哈希需完整本地 book.json 才能核对，未启用确认池的棋谱不随包发送。

## 离线使用

解压后在包根目录用 Python 3.10 以上执行以下命令，无需 GPU、模型或第三方包。

```sh
python3 -B verify.py
```

验证脚本检查文件摘要、完整合法走法、终局、先后手、开局前缀、循环触发、首着、候选覆盖和排序、决策重算、主要配对统计及补测。决策仅依赖 rankings.jsonl、初始棋盘和规则代码。不能据此验证模型数值和搜索耗时本身。锁定规则源码在 jungle_nnue/c22_policy.py。引擎配置和每次搜索的过程证据留在本地。非独立自包含的采集与制表源码只供审阅。

## 读谱和查表

- games.jsonl 每行一条完整棋谱。initial.json 给初始棋盘。编号 i 的横坐标为 abcdefg 中第 i%7 项，纵坐标为 i//7+1。正方先行，绝对值 1 至 8 依次为鼠猫狗狼豹虎狮象。结果 1、0、−1 从 H0 方看。moves 从开局起，ply 是已走半回合数，干预动作索引正好为 ply。
- C 开头为新族。自然局与触发根共用编号，分支编号含对手档位和起止格。actions.csv 将 A/G/U/B/S1 至 S5 映射至去重分支，同动作可对应多个标签。仅当前缀和配置相同时复用。结果表中某个 S 有值不意味着整根都完成了 Top-5。实际副组见 coverage.csv。
- roots.csv 的 O 是自然谱原着。decisions.csv 的 flags 是逐候选停留原因。rankings.jsonl 的 layers 在我方视角，静态 wld 已交换子局胜负。完整精度排序，非终局仅记录完整窗口已完成层。特殊杀棋分按原引擎约定编码。examples.json 和 old-pv.json 的 raw_wld 是离线叶端行棋方原始概率，顺序胜、负、和。旧根 divergence 为从强制首着起的零基偏移，示例 delta 和对手表 first 为从 1 开始的半回合号。搜索访问统计为整次计数，不能归因到某一个叶节点。
- zones.csv 里 by=1 表示我方先偏离四手前走法，−1 表示对方。reentry 以偏离后再连续匹配 20 次为准。位置分组用触发前四个落点，半径 4 和 3。subset 统计见 subsets.csv。risks.csv 列出每个转移的局面编号。
- old.csv 保存历史首轮与固定节点结果，v3.csv 为此前 99 条复验结果索引，另附 F06 波动棋谱。counter.csv 为额外强制指定一着后双方重新接管的结果。F31 带 d4、d8 后缀的四谱是主组完成后补查的不同分歧点。alternate.csv 为新根不同档位比较，按标签展开展示，计数要按动作去重。coverage.csv 的 saved 和 saved2 分别表示在 M 和 M2 档仍优于该档 A 的漏选着。M2 新组仅覆盖事后选定的五根，不计入主比较。
- 除 plan.md 中的命令，补充流程依次使用下列模块。原始提交执行主实验。补测和制表使用同一运行目录，完整库可复现。运行目录 artifacts/runs/rl-c22/20261220-v1。

```sh
$py -B -m jungle_nnue.review_c22_extra
$py -B -m jungle_nnue.review_c22_m2
$py -B -m jungle_nnue.review_c22 reduce
$py -B -m jungle_nnue.review_c22 pack
```
