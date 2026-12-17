# 引擎运行模式 v1

更新日期：2026-12-17。

新增显式simd-v23通用增量哈希、simd-v23-window专项窗口，见[最终版本规范](engine-final.md)。三种用途均校验对应库及ABI，旧默认和历史实验仍保持原配置。

[C15批次协议](../experiments/rl-c15/plan.md)以collect／simd-v23支持不同双方节点预算、按族换色、历史保护、完成盘复用与活动额度累计；scripts/rl_c15.sh支持run／resume／status／pause／verify／export。completed指采集完成，summary.json和records.json指完整保存核验完成。320盘实际验收已通过，不运行未来评测预留开局，不输出训练池。

[C16协议](../experiments/rl-c16/plan.md)在相同collect主预算之外叠加独立受控选着层：保留原首选／PV，另存两候选补搜、种子、策略身份与实际落子；不伪装为SearchProfile内置8192节点的c14-near。512条受控续局与64条复用确定性对照完成核验，平均标签仅用于诊断，训练／评测版本保持冻结。

三种用途共用 SearchProfile，原生入口为 ModeSearch。默认固定 SIMD v2 Float64、根内历史、直接攻防穴、走法排序和 50000 项置换表。用途控制预算和实际落子，未改搜索算法。棋牌室默认 Python，显式simd-f64支持H0限时实战，simd-v21支持H0/M1限时实战。离线play／collect／eval可用--backend simd-v21选择已冻结V2-1库；不指定时仍为simd-f64。外部教师保持原协议。

| 用途 | 主预算 | 实际落子 |
|---|---|---|
| play 实战 | 限时，棋牌室 Python 另保留固定深度 2 或 4 | 最后一层完整迭代首选 |
| collect 采集 | 固定节点 | 默认首选，可显式探索 |
| eval 评估 | 固定节点或限时，双方一致 | 强制首选，禁止探索 |

## 本地复现

在 jungle-nnue 仓库根执行，依赖本地冻结 SIMD v2 协议、原生库、模型和 AVX2。每次向标准输出写一个 JSON，默认只走一步。

```bash
export PYTHONPATH=src
py=artifacts/envs/wsl-cuda-train/bin/python
$py -B -m jungle_nnue.engine_modes play --model H0 --time-ms 500
$py -B -m jungle_nnue.engine_modes collect --model M1 --nodes 3072
$py -B -m jungle_nnue.engine_modes collect --model M1 --nodes 8192 --policy c14-near --seed 74201 --game-id 3
$py -B -m jungle_nnue.engine_modes eval --model M1 --white H0 --nodes 768
CHECK_C14=1 PYTHONPATH=src:tests $py -B -m unittest test_engine_modes
```

可用 --opening 指定含历史的 jungle-game-v1 棋谱前缀。省略时从初始局面开始。指定 --white 后采集或评估跑完整单局，--model 执黑，双方共用参数。换色需交换模型再跑。评估记录仅作评测，禁止进入训练池。单局入口不负责批次调度、续跑或训练。

## 记录与核验

- decision.main.result 保存搜索首选、分值、逐层主变、节点、深度和停止原因。decision.move 是实际落子。整局逐步记录在 turns，log 含开局历史和终局。每次搜索独立审核主变，整局另行回放。取消、无完整层、模型身份变化或复核失败时拒绝结果。
- c14-near 只允许 8192 节点采集并显式给出种子和局号。前 24 个开局后半步按 C14 安全条件筛选，双候选各可额外搜索 8192 节点。合格且分差不超过 0.05 时以 25% 概率改着。exploration 记录探测、概率、派生种子与选择。整局开启时双方均应用该策略，非 C14 单方探索复刻。
- 输出记录代码提交、相关源码摘要、开局摘要、模型与库身份、规则及展开预算。match_binding 的 previous 可核对双方配置和版本。后续批次还需独立绑定源码摘要、开局、局号与数据划分。限时预算只计引擎搜索，另有加载和复核开销，上限为 200 万节点和 64 层。
- 本地验收取 C14-A 第 000 至 005 盘各前两个开局后局面，比对两种实验模式的着法、分值、主变、深度、节点、评价次数与截止原因。另用同一根对 H0 和 M1 分别核对 768、3072、8192 节点，C14-B 第 003 盘偏移 19 验证实际改着。此项验证不评定棋力。
