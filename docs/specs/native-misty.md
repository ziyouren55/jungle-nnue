# 原生Misty对手接口

规范日期：2026-12-05。

更新日期：2026-12-07。[Mac 四档96局验收](../experiments/misty-ladder/results.md)已完成，77合法着集合／32真实探针与全部保存记录通过。Linux／WSL 的官方发布二进制已通过四档接口和独立合法着集合核对。

接入固定3b2babb源码快照的纯手工CLI，复用MIT来源，原快照与Linux发行资产保持不变。本机二进制来源与版本见[运行审查](../references/2026-12-05-misty-native-review.md)。此接口当前适用于Mac／Linux／WSL的标准库子进程管道。

2026-12-06完成[地形共享PT一秒32盘](../experiments/pt-terrain-misty-1s/results.md)：学生改为每手1秒，Misty原四档与协议保持不变；77合法着集合／32探针响应和全部1,889实际原生响应／3,776真实半步／7,729学生PV半步独立核验通过。原生时间未增加，T100比较不是双方同时间；旧两开局的时间配对与新两开局单列。

2026-12-05新增[十万v3关系模型同期48盘](../experiments/pt-relations-misty/results.md)：P／完整PT／地形共享PT接入相同原生接口和学生100毫秒预算，43合法着集合／16响应／12前向及全部真实棋谱／学生PV通过独立核验；原生协议、规则假设和来源快照未改。模型加载按v3版本、便携权重与已核验选点绑定，比赛配置为jungle-misty-relations-v1。

每局启动一个原生进程，核对uci名称、progress200、contempt80和classical_skill；每手传最新完整FEN，再发go depth／movetime／nodes／noise 0／seed 1729。不使用moves后缀，不发送历史reps；原生内部路径重复假设仍保留。数字格索引相同，项目负白映射原生red／大写，项目正黑映射black／小写；原生a7a6对应项目[42,35]、页面A3→A4。

保存每次实际FEN、go、完整响应行、选着、实际完成深度／节点、原生毫秒与宿主墙时。节点中止会因PVS／LMR回溯再搜超过请求帽，初次诊断复现+3、正式96局最高+4；按每祖先至多两次再搜，容许深度帽两倍+1的有界余量，全部实际节点收费，超出余量拒绝。时间每1024节点检查，不冒称严格100毫秒。原生PV只有选着，不伪装完整主变；score cp是原生手工单位，不和NNUE的W−L直接比较。缺深度、首轮未完成、无着、重复／含糊响应、超时或非法着保留为错误／未完成，不算投降或正常败局。

本项目400／200／NONE裁判决定真实落子和终局，完整历史保存；每手先裁判再调用引擎。原生内部没有400总步限制、有路径重复判断及临界时钟优先级差异，因此这是“原生Misty＋项目外部裁判”，不是内部规则完全一致的适配版。

运行前用只读Rust入口调用原生FEN与完整合法着集合，对照四开局全轨迹及水陆鼠、象鼠例外、己鼠／敌鼠阻跳和陷阱用例。正式落子用独立Python规则重放核验；学生完整PV使用便携模型前向核对。原生分数没有完整PV或独立终局证明，不据cp值宣称每次必胜判断已认证。

## Linux/WSL 验收

2026-12-07 从 [Misty v0.0.7 官方发布](https://github.com/brianhliou/misty-jungle/releases/tag/v0.0.7)取得 Linux x86-64 `jungle-engine`。该发布指向本项目固定的 `3b2babb5439104ad991016abf12c1e6edb689dcb`，二进制 SHA-256 与[官方资产列表](https://github.com/brianhliou/misty-jungle/releases/expanded_assets/v0.0.7)一致，为 `4493c1749286e96d1b9b0dc852509b89d1b6e84bafd7e66932ee610de14de376`。

保存目录为 `artifacts/runs/misty-linux-v0.0.7/`。`uci-probe.json` 记录启动握手及 D1／D2／D4／T100 在两个局面的八次合法应手。`cuda-models-search-smoke.json` 记录 PT-Terra-H128、PT-Terra-H512 和 PT-Dedup-H512 的 CUDA 导出与 Misty-D2 两边换色，每段四半步，共 24 个实际半步，独立核验学生搜索主变并重放了六个片段。

同目录的 `movegen-probe` 从仓库 `engine/misty/probe.rs` 和固定源码快照编译。本机使用仅解包到 `artifacts/envs/misty-rust-1.85/` 的 Ubuntu Rust 1.85.1，可将 `artifacts/envs/misty-rust-1.85/rustc` 传给正式预检的 `--rustc`。`movegen-check.json` 记录四份旧开局的完整走法前缀和九个规则用例，77 个局面的 FEN、计步、棋盘和全部合法着均与独立 Python 实现一致。
