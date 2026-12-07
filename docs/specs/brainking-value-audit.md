# BrainKing 离线分布审查与候选预选

规范日期：2026-12-06。

更新日期：2026-12-07。

本入口回答已有归档有哪些局面、哪些对局值得优先支付教师标注成本。优先级是覆盖与事件启发式，不证明人类落子正确或棋力较高。输入原文不修改，输出没有训练标签，也不分配 TRAIN/dev/confirmation。

## 输入及复用证据

入口 `scripts/audit_brainking.py`，实现 `src/jungle_nnue/data/brainking_audit.py`。必须提供此前完整原文、严格记谱和最终棋盘审查的轻量 evidence；核对聚合棋谱 SHA-256、逐盘审查文件 SHA-256、所有已绑定规则/重放源码 SHA-256 及游戏 ID 清单。当前审查再次读取每份原网页并核对原文 SHA-256，对此前兼容的完整棋谱重新执行项目标准 400/200 重放，并比较非终局候选数及裁判结果。此前隔离谱不回收合法前缀。

原文绑定、严格记谱及网页最终棋盘检查复用冻结证据，不重复声称本轮重新独立解析了全部棋盘。BrainKing 来源初始状态与完整规则契约仍沿用既有审查的假设边界，不能把此次审查当作正式生产认证。

补提取只读取 `game-info-section` 内明确结果文字，区分入穴、认输、超时、吃光棋子、协议和棋与其他明确和棋。保存结果原句和网站胜者；来源白黑色单独命名，不套用项目内部颜色名。网页显示的玩家 ID、BKR 和 Last move 年份是页面快照信息，不宣称 BKR 是对局发生时的历史评级，也不把两名玩家最后落子年份当作开局时间。

## 逐盘层级

顺序适用，互斥输出：

1. `quarantine`：此前项目规则/计步冲突或完整性问题；整盘暂不进入候选。
2. `duplicate_moves`：完整坐标走法与更小游戏 ID 完全一致；保留来源指向，首轮不重复取样。
3. `no_post16_states`：完整合法，但排除前 16 半步及终局后没有非终局状态。这是当前公共前缀政策下无样本，不是判定棋局质量差。
4. `priority`：有候选，且至少满足一项：全盘至少 4 次吃子；候选中总子力不超过 8；当前方至少 2 个合法吃子选择；任一方存在一步可入对方兽穴的合法着。
5. `regular`：有候选，至少发生过一次吃子，未触发上述条件。
6. `quiet_reserve`：有候选，但零吃子且未触发上述条件；保留为安静局面储备。

一步入穴机会检查双方分别轮到行棋的合法着；“对方若行棋可以入穴”不是强制败势证明。吃子多、残局少子、一步获胜都不自动代表更强人类棋力，统计不使用网站胜负作为局面 W/L/D。

## 状态统计与预选

所有兼容谱的第 17 半步起非终局状态均计数，保留真实总半步、无吃子半步、完整来源走法和来源 ID。分别统计完整 Markov 状态哈希、忽略计数的棋盘/左右镜像族、同盘重复棋盘/行棋方，以及按整个来源盘连接的本包关联分量。分组沿用现有 `standard_dataset.family`，与项目 V201 视角规范一致。

本包分量只反映兼容归档的候选状态关联，没有与 Mac 历史保护材料联合，也不据此直接随机分配训练和评价。完整状态哈希不是教师请求缓存身份；后者仍须绑定完整请求、历史、教师与生产规则。

预选目标 10,000 条，固定种子、每盘至多 6 条，同盘所选半步至少相隔 3。同一玩家至多参与 400 条、同一对玩家至多 60 条；限额只用于预选，保留完整统计与原文，不把频繁对手当成坏数据。分层按优先顺序互斥归类：

- `den`：当前方一步入穴机会，或对方若行棋的一步入穴机会。
- `endgame`：无上述机会且总子力不超过 8。
- `capture`：不属前两类且距实际吃子前后不超过 2 半步，或当前方至少 2 个合法吃子选择。
- `quiet`：其余非终局状态。

目标配额为 capture 40%、den 20%、endgame 20%、quiet 20%。为保留稀少的少子局面，先取 endgame，再取 den、capture、quiet；各层按盘轮询，优先访问 priority 盘，再访问其余盘。缺口按 capture、den、endgame、quiet 顺序补足，**这些是目标配额，不保证实际达到**。同盘 den 层至多 2 条，避免同盘一串明显入穴状态占满。全局每个棋盘族与 `ply//50、no_capture//20` 桶最多取一条，只用于预选降采样，不改写计数，不声称同桶状态或标签等价；完整审查状态仍保留。

## 输出与验收

输出目录必须不存在，避免覆盖此前审查。`games.jsonl` 保存全部逐盘统计和隔离原因，`observations.jsonl` 保存全部兼容状态的哈希、真实计数及事件；各层 ID 清单方便后续处理。`review.csv` 可直接按层级、长度、吃子数、来源结束方式、玩家和预选条数筛选。`selected-games.jsonl` 保存实际来源走法、项目坐标走法和初始状态，`selected-positions.jsonl` 保存完整候选状态并引用来源盘及半步。两者均 `role=unassigned、ready_for_training=false`，局面 `label=null`，不能直接作为已有标签训练文件。

从预选的事件层、逐盘层级和来源结束方式组合确定性抽取不同对局，使用既有独立全目标规则实现重放完整历史。保存摘要中的实际验证 ID；不把这些抽样核验称为所有盘的独立核验。输入/输出/代码哈希、实际目标达成数和资源耗时写入 `summary.json`。

运行示例（主项目根目录；目录已存在时使用新版本）：

```sh
.venv/bin/python -B scripts/audit_brainking.py \
  --data artifacts/data/brainking-win \
  --baseline docs/experiments/2026-12-05-brainking-archive-assessment.json \
  --output artifacts/runs/brainking-value-audit/2026-12-06/v3
```

新单测覆盖来源结果范围与缺失评级、零吃子正常入穴和公共前缀边界、重复棋盘真实计数保留、预选的次序稳定性/隔离/上限/间距、稀有层预留和玩家/对手配额，以及证据变更拒绝。按 `test_brainking_audit.py` 单独运行；无联网、教师、训练或新对局。

## 五万条预选索引

用 `scripts/compare_brainking_preview.py` 从已通过哈希核验的审查结果生成五万条索引。它保留原一万条，增加一批完整后段，保留至多八子的候选，再沿各盘间隔补足局面。输出包含 `preview-50000.csv` 和 `comparison.json`，后者记录输入和索引哈希，以及与仅选完整对局后段的同预算比较。本批实际索引 SHA-256 为 `4e7cc5d1ca7eb67a72f1cdcc53e82dbd4e71fdad5dd6753b942481ca2184a262`。

```sh
.venv/bin/python -B scripts/compare_brainking_preview.py \
  --audit artifacts/runs/brainking-value-audit/2026-12-06/v3 \
  --source artifacts/data/brainking-win/candidate_games.jsonl \
  --output artifacts/runs/brainking-value-audit/2026-12-06/scale-preview
```

## 五万条自然局面的准备和交接

`scripts/prepare_brainking.py` 消费冻结的五万条索引及其比较摘要，并与本机旧十万条请求清单比较棋盘族。按源盘核对原网页哈希和完整重放，检查每条候选的状态哈希、镜像族、非终局和无吃子计数。数据包中的 `candidates.jsonl` 保存标准 400/200 下从起局到该手的全部走法及 root/64 请求。`games.jsonl` 承载整盘走法、原网页标识及实际终局。真人 `human_result_wld` 以该局面的行棋方为准，保留平台认输、超时和和棋等原因。它与 `teacher_wld` 两个字段独立，所有请求保持 `role=unassigned`。

```sh
.venv/bin/python -B scripts/prepare_brainking.py \
  --audit artifacts/runs/brainking-value-audit/2026-12-06/v3 \
  --preview artifacts/runs/brainking-value-audit/2026-12-06/scale-preview \
  --source artifacts/data/brainking-win \
  --old-tasks artifacts/data/cuda-label-transfer/100k-2026-12-04/input/tasks.jsonl \
  --output artifacts/data/brainking-50k/2026-12-06/prepared-v2
```

`mac-history-check.zip` 只包含查询清单、棋盘族对照表和标准库脚本。查询涵盖完整本地候选关联图，包括未入选五万条的局面，以保留间接连接。Mac 解包后运行下面的命令。注册表需与既有十万条原包交接使用的封存身份一致。

```sh
python3 check_brainking_registry.py --registry /path/to/registry.sqlite3 --output receipt.json
```

脚本只读打开注册表并生成 `receipt.json`，区分公共族、已保护族或分量及其他重叠。将该文件带回 WSL。`freeze_brainking_tasks.py --pack <准备目录> --receipt <回执> --output <新任务文件>` 核对包和回执的身份，再通过共同旧分量连接本地图。保护传递到合并后的整个分量，命中公共族的候选也从正式请求中排除。输出为现有 `produce_labels.py` 可接受的标准 TRAIN 任务，只覆盖该封存注册表的保护范围。Mac 若另外建立了新版保护集合，须一并核对。作为同批独立评测用的真人对局应在训练选集前另行划分。

准备后先用现有教师的 `--inspect` 检查规则、计步和完整历史接口。真实 GPU 标签由冻结 CUDA 教师另行计算、核验和导出。检查模式无 W/L/D 计算。运行 `test_brainking_prepare.py` 可核对真人标签视角、回执绑定、保护跨分量传递及现有标签队列的输入契约。

## 从 WSL 单独标注

独立评分先保存未分配角色的标签。以后并入已有训练集、复用旧验证集时再核对对应的保护集。旧十万条查重已完成，Mac 注册表查询用于历史隔离和正式训练任务准备。

在 `nvidia-smi -L` 能看到显卡的 WSL 终端，从仓库根目录运行以下命令。入口转交到本机干净的 `artifacts/worktrees/brainking-labeling`，按提交、固定教师和准备包哈希绑定单独的数据库。

```sh
.venv/bin/python -B scripts/run_brainking_labels.py pilot
.venv/bin/python -B scripts/run_brainking_labels.py status
.venv/bin/python -B scripts/run_brainking_labels.py run
```

`pilot` 最多评分64条，最长运行10分钟，逐条核验后写入 SQLite，全部通过后导出 `pilot-labels.jsonl`。`run` 复用小批并继续，用一次最多8小时的运行预算，全部完成后导出 `labeled-50000.jsonl`。`Ctrl+C` 后再运行原命令即可续跑，已提交的标签会复用。超时或评分错误时已提交结果仍可查询，失败详情和原生传输日志保存在 `artifacts/data/brainking-50k/2026-12-06/cuda-labels-v1/`。导出保留真人赛果、完整请求、原始教师响应哈希及独立的教师 W/L/D，始终使用 `role=unassigned`。

## 从标签导出准备独立训练材料

导入入口核对 `last-run.json` 的完成状态和导出文件哈希。它逐行核对状态和镜像族，将整个连通分量放入同一集合。训练目标取教师 W/L/D，真人赛果和结束原因仍随样本保存。本批开发集仅用于 BrainKing 独立训练。和旧训练材料合用前，先核对旧评测集合与新训练集的交叉身份。

```sh
labels=artifacts/data/brainking-50k/2026-12-06/cuda-labels-v1
.venv/bin/python -B scripts/prepare_brainking_training.py \
  --source "$labels/labeled-50000.jsonl" --receipt "$labels/last-run.json" \
  --output artifacts/data/brainking-50k/2026-12-06/standalone-training-v1
```

实际准备得到44,970条训练样本和5,030条开发样本。两者无来源棋局、分量或镜像族交集。

已有标注库绑定实际运行的提交。续跑同一个库时沿用原冻结工作区。新设备准备新的标签库时，可从已验收教师资产对应的源码提交建独立检出，复制本分支的标注入口和模块，再将两份文件提交到该检出。对本批已有 CUDA 资产，参考以下首次准备步骤。模型、二进制和构建记录按 [CUDA 教师规范](cuda-teacher-dev.md) 在本机备齐。

```sh
runtime=artifacts/worktrees/brainking-labeling
git clone --shared --no-checkout -- . "$runtime"
git -C "$runtime" checkout --detach 20a59c909d306f3f208ddfa61a6e390a74e931fd
ln -s ../../../data "$runtime/artifacts/data"
ln -s ../../../runs "$runtime/artifacts/runs"
cp scripts/run_brainking_labels.py "$runtime/scripts/"
cp src/jungle_nnue/data/brainking_label_production.py "$runtime/src/jungle_nnue/data/"
git -C "$runtime" add scripts/run_brainking_labels.py src/jungle_nnue/data/brainking_label_production.py
git -C "$runtime" commit -m 'feat(data): 固定 BrainKing GPU 标注入口'
.venv/bin/python -B scripts/run_brainking_labels.py check
```
