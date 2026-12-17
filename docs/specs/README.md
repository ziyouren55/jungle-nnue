# 规范入口

更新日期：2026-12-17。

[最终显式引擎版本与回退](engine-final.md)记录通用增量哈希、M1专项窗口和失败拒绝；[剩余路线完整结果](../experiments/engine-search-v1/all-engine-results.md)逐项记录已试未采用及有证据暂缓，外部保护未执行、正式默认不变。

[深度优先TT替换](native-tt-priority.md)独立记录深度队列、准入／拒绝和原边界更新。[V2-3C2结果](../experiments/engine-search-v1/v2-tt-priority-results.md)固定七层评分／PV及策略统计通过，但未过共同提速门，不采用；哈希父版保持。

[保存合并查表](native-tt-save.md)有独立身份，try_emplace保留完整键、FIFO和原EXACT更新。[V2-3C1结果](../experiments/engine-search-v1/v2-tt-save-results.md)同树／PV与16项检查通过，但未达到共同提速门，不采用。

[紧凑完整TT键](native-tt-compact.md)有独立身份和96字节布局，根内维护无损int8棋盘。[V2-3B2结果](../experiments/engine-search-v1/v2-tt-compact-results.md)完成同树／PV与内存复核，峰值约降17.7%，但未过共同提速门，原哈希父版保持。

[TT完整状态增量哈希](native-tt-hash.md)记录默认关闭的独立编译开关、根内指纹、完整键比较与新增身份。[V2-3B结果](../experiments/engine-search-v1/v2-tt-hash-results.md)通过同树／PV复核及性能门，保留独立实验库，原接口默认不变。

[引擎运行模式](engine-modes.md)记录实战、采集和评估的预算、选着、离线命令与复核方法。

[V2-1 H0/M1显式接入](../experiments/engine-search-v1/v2-interface-results.md)完成，原默认保持。[向量化后TT剖析](../experiments/engine-search-v1/v2-tt-profile-results.md)64对同树与独立复核通过，搜索修改待下一候选独立验收。

新增[棋牌室限时SIMD](playground-simd.md)：常驻工作进程、有界帧和递增序号、逐次来源哈希与独立PV审核，失败不落子。[工程及HTTP验收](../experiments/engine-search-v1/e6-interface-results.md)已通过，正式默认保留，[主确认阶段收尾](../experiments/engine-search-v1/e6-results.md)已完成，棋力优势未确认、外部未执行，未正式晋级。

新增[Float64 SIMD](native-simd.md)：运行时AVX2／标量回退，每个神经元保留运算顺序，独立搜索身份。新增[有限捕获补搜](native-exchange.md)：捕获与穴威胁分别限额、共享64步路径限制，启用时不以选择性终局分发布提前证明。两项分别对原E4a，[完整结果](../experiments/engine-search-v1/next-three-results.md)已复核：SIMD暂保留实验后端，有限交换未过开发保留线、不采用；E5影子剖析后暂缓实际LMR。

新增[E4a原生直接入穴补搜](native-direct-den.md)：仅直接入穴威胁触发、全部真实回复、两半步路径额度与64步总上限、独立统计和可变长PV审核；验证与开发赛按[冻结协议](../experiments/engine-search-v1/e4a.md)。[结果及完整复核](../experiments/engine-search-v1/e4a-results.md)已完成，一层战术修正且无新错，32盘得分56.25%，棋力未确认；按协议暂保留实验后端，正式默认不变。

新增[E3d原生根部窗口](native-aspiration.md)：上一完整层根分的有限窗口、失败扩大重搜和有界全窗回退，独立关闭入口保留E3a历史，新增统计及PV审核。[验收及独立复核](../experiments/engine-search-v1/e3d-results.md)已完成，同三层提速3.56%，未达10%门，未打对局；保留E3a实验后端。[TT剖析](../experiments/engine-search-v1/e3b-profile-results.md)已完成，暂缓E3b实现修改。

新增[E3c原生浮点PVS](native-pvs.md)：相邻double试探、必要的同深度完整重搜、保持历史的关闭对照及预算／回退／独立统计审核。[结果与独立复核](../experiments/engine-search-v1/e3c-results.md)已完成，同三层耗时降低5.44%，未达10%升级门，未启动对局；保留可开关试验，继续使用E3a实验后端。

新增[E3a原生静着历史排序](native-history.md)：根内颜色／棋子／落点历史、有界奖励与惩罚、原E2b关闭对照和独立身份／统计校验。[完整验收](../experiments/engine-search-v1/e3a-results.md)及独立复核通过，同三层耗时减少19.02%，32盘得分59.38%，棋力增益未确认，保留实验后端。

新增[E2b原生首层精确增量](native-accumulator.md)：固定双视角、按需就绪帧、Float64精确列与4列全量回算、镜像刷新和快照回退。52个不同快速用例、[真实模型逐层／完整基准和开发赛](../experiments/engine-search-v1/e2b-results.md)通过工程验收，保留实验后端，棋力收益未确认。

新增[E2a 原生整根搜索](native-search.md)：完整规则状态、可逆落子、根内 FIFO TT、普通 Alpha-Beta、原子取消与独立身份审核。[规则／固定预算、128 根性能和新开局开发赛](../experiments/engine-search-v1/e2a-results.md)已验收，保留实验后端，默认入口不切换。

新增[PT-Terra-H512 原生全量评价器](native-terra.md)：E1b 的 Float64 标量 C ABI、二进制模型与地形映射身份、双视角和上下文、逐层差分及工作进程异常边界。默认搜索和评价器不切换，性能与棋力另按冻结协议验收。

新增[WSL 的 CPU / CUDA 价值网络训练](wsl-cuda-value-training.md)。记录独立训练环境、BrainKing 整分量划分、F1 GPU 更新、断点恢复及 CPU 权重导出。

新增[BrainKing分布审查与候选预选](brainking-value-audit.md)：复用冻结原文检查、完整重放、来源结束元信息、事件覆盖优先级与稀有层预留、按盘／玩家／对手组合限制；只产生保留真实计步的未标注候选，不直接分配训练与评价。

新增[BrainKing离线标签导入](brainking-labels.md)：完整已保存请求前缀、供应分量别名与封存NPZ传递保护、显式TRAIN和原始unassigned保留，区分训练公共前16步和比赛前8步排除；实际49,987条可用于本轮探索，未取得的原生响应／来源末段仍未核验。

新增[PT关系粒度v3](pikafish-relations-v3.md)：独立版本保留P／完整PT，增加互反去重、相对共享与地形共享，明确旧格式兼容、折叠和数值／搜索接入；三档训练另按冻结协议执行。

新增[跨设备教师标签回收](labeled-transfer.md)：ZIP逐文件与原请求绑定、保留真实CUDA身份、TRAIN隔离与嵌套子集；缺失原生响应时只确认结构／来源支持的扩大训练探索。

新增[原生Misty对手接口](native-misty.md)：固定源码快照与完整FEN、实际预算消费／原生单着输出、非法或未完成响应拒绝，项目外部裁判及内部规则差异明确保留。

新增[精简Agent棋盘接口](playground-agent.md)：复用同一活动会话／规则／修订校验，CLI直接操作，按步精简状态／分页回放／文件导出；网页刷新载入URL会话，未增加自动轮询。

新增[按时完整α–β与置换表](optimized-search.md)：独立新算法、完整状态／同剩余深度／界限缓存、最佳着排序、最后完整迭代、预算和证明败势早停；旧search.py保留。实际性能与棋力尚待冻结实验，不把新增机制直接写成收益。

新增[CUDA正式请求交接与续跑](cuda-label-transfer.md)：10万完整TRAIN请求的文件/封存/任务检查、独立生产库、分段预算与导出登记、停止及跨进程续尾。

新增[WSL/CUDA教师开发与跨后端对照](cuda-teacher-dev.md)：固定V201权重的独立CUDA/FP32身份、开发包完整校验、原生状态检查、独立持久化库与已完成TRAIN样本重评分；正式待办交接仍需独立实现。

新增[原包全量回收与标准教师接入](npz-recovery.md)：观察图／全量封存／教师队列三阶段、明确新初始棋盘任务、全来源保护与固定公共family名单、来源身份和批次续跑。

新增[补充外部来源适配](supplementary-data-adaptation.md)：Mistboard完整重放和最终四字段一致性、OpenML来源残局／未知状态、教学棋盘明确先手与计数边界；输出role=unassigned，不直接进入教师队列。

新增[持久化标签生产接口](standard-label-production.md)：TRAIN完整请求、冻结教师规格、原root/recommend方式下的根WLD、SQLite租约及恢复、原文/独立审查、兼容标签复用和不可覆盖导出；外部记谱须先独立完成来源适配。

新增[普通／实际搜索叶子数据规范](search-leaf-transfer.md)：完整历史缓存、联合隔离、显式分量／层权重、一次确认边界及独立oracle。完整位置与关系模型见[pikafish-transfer-v2](pikafish-transfer-v2.md)。0028真实训练、唯一新确认与共同搜索已[验收](../experiments/search-leaf-transfer/results.md)，当前T整体拟合退化，部署效率仍未验证。

[正式F1规模协议](../experiments/f1-data-scale/plan.md)沿用标准行/导出契约，固定F1-H64与根WLD，规定六锚点采样、旧TRAIN复用、完整epoch预算、共同新开发集与九模型冻结后的首次新确认。三档训练、一次确认及64盘比赛已完成，实际证据与候选范围边界见[整体验收](../experiments/f1-data-scale/results.md)。

[标准教师冻结与评价契约](standard-teacher-evaluation.md)记录12模型断点／便携权重、确认权重与KL／走法换方、恢复报告及共同完整深度。0022～0024已执行，见[验收总结](../experiments/standard-training/round-summary.md)。

[新标准完整对局教师数据](standard-teacher-dataset.md)规定24盘、多策略/分支、公开前缀例外、整盘/历史族隔离、固定根WLD与非终局优化权重。0021的[准备清单](../experiments/training-readiness/review-checklist.md)保留当时停止点，后续训练／确认／搜索已完成。

[标准开局分支教师试验包](standard-teacher-pilot.md)规定完整可达历史、候选/镜像/关联、缺失标签、WLD换方、32/64预算变化与分支差；当前只做开发可行性，不建新训练划分。

[外部教师完整状态接口](teacher-interface.md)记录V201原生桥、两阶段转换、计数/历史、WLD视角、来源认输分支及当前Mac/根认输限制。冻结小CNN复用既有22平面和共同搜索契约，实际对局见[0019](../experiments/cnn-common-search/results.md)。

[共同搜索与冻结评价接口](engine-search.md) 规定评分换方、终局优先、完整加深结果、节点/时间截止和已有权重导出。

[完整来源规则](ruleset-v1.md) 与 [完整局面/重放格式](position-format.md) 已由0015固定；实现和实际验收见项目状态。

[双目标观察与独立 E 准备](paired-supervision.md) 规定搜索／终局标签并存、hint 排除、来源信息核验与历史关联图隔离；实际门槛及首次E结果见[本批报告](../experiments/supervision-feature-study/results.md)。

[双监督 NNUE／CNN 接口](paired-value-models.md) 固定两类目标的优化／硬结果选点分离、CNN 通道与独立前向、研究断点和成本口径。

[首次 E 确认](paired-confirmation.md) 固定全部30模型冻结、先验绑定、六项主比较、配对区间和一次性评价保护。

本轮 [路线收束协议](../experiments/feature-convergence/plan.md) 将存在性模型展开为既有F1浮点JSON进行标准库确认，保持原F1格式。[首次C结果](../experiments/feature-convergence/results.md) 与保存预测复核已完成，存在性可靠优势未确认；C现为已观察材料。

[棋种共享与位置修正](piece-sharing.md) 固定存在性、去上下文、同初值F1和共享位置修正的语义及研究断点；可折叠为F1，不扩展生产导出/搜索。

当前已建立 V201 观察、开发/研究数据、F1/F2与Pikafish迁移特征/浮点模型、冻结保留评价及观察转移增量规范；完整来源规则及状态已实现，完整附件规则、局部关系更新仍待确定。

| 后续文档 | 应明确的内容 | 当前状态 |
|---|---|---|
| `ruleset-v1.md` | 地形坐标、初始摆法、移动与吃子优先级、终局与历史规则 | 来源scoring0/DRAW/NONE已固定并核验；附件规则待定 |
| `position-format.md` | 棋子、颜色、格子索引、序列化与必要历史信息 | 完整状态与日志已实现；7项风险和来源上下文核验通过 |
| [features.md](features.md) | 特征语义、索引、激活条件、视角和更新机制 | F1 开发 v1；全量与首层双视角增量均已验证 |
| [potential-captures.md](potential-captures.md) | 来源几何捕获子集与 F2 旗标 | F2 开发候选已核验；非完整规则状态 |
| [shared-captures.md](shared-captures.md) | 128 项跨位置共享捕获关系 | 语义/模型核对及开发、冻结 test 已完成；可靠收益未确认 |
| [research-dataset.md](research-dataset.md) | 旧材料隔离、保留 test、嵌套训练档位 | 扩充数据与结构复核已完成 |
| [dataset-schema.md](dataset-schema.md) | 观察字段、标签/来源、开发分组切分与版本约束 | 开发 v1 已建立；正式数据协议待定 |
| [model-format.md](model-format.md) | 导出权重、版本、数值范围、推理一致性要求 | F1 浮点 JSON 与断点 v1 |
| [training-selection.md](training-selection.md) | dev 分量等权选权重、旧配置兼容 | 三个选择/隔离用例通过 |
| [reserved-evaluation.md](reserved-evaluation.md) | 已提交协议、冻结权重与标准库保留测试评分 | dev 核对、首次 test 与保存预测独立复算已完成 |
| [accumulators.md](accumulators.md) | 双固定视角未激活缓存、观察转移与撤销 | 五个风险用例、十二份权重及 2,496 个转移对照通过；Python 完整路径未加速 |
| [pikafish-adaptation.md](pikafish-adaptation.md) | 完整空间关系、条件位置、镜像、双视角乘积与分档深层 | 39次训练/新保留评价与独立复核完成；完整组合未支持收益 |
| [pikafish-stability.md](pikafish-stability.md) | 粗分档、共享尾层/修正、缩小宽度及正则化 | 60次开发诊断与逐轮复核完成；粗档改善，正式路线未确认 |

另有 [棋盘信号诊断格式](pikafish-signal.md)，只供gain/早期观测实验，不扩展生产导出接口。

新的 [数据与监督研究](../experiments/data-supervision-study/plan.md) 沿用观察v1行格式，输出small/medium/dev/test及版本化manifest；联合隔离历史A/B并为新的D/C留出独立分量。

[输入消融及研究断点](../experiments/data-supervision-study/training-plan.md) 使用专用jungle-supervision-study-checkpoint-v1格式；稀疏核心保持原语义，新增仅棋盘/上下文/16项存在性控制，不扩展生产导出或续训接口。

规范供不同语言实现共同使用。确认后的文档需区分已决定内容与待定问题，记录版本和兼容性变化。原始规则说明是需求起点，尚未解决的歧义见 [status.md](../status.md)。
