# 基于 NNUE 的斗兽棋局面评估方法研究与实现

更新日期：2026-12-17。

[C17跨阶段标签与校准结果](docs/experiments/rl-c17/results.md)已完成，[匹配短训配置](docs/experiments/rl-c17/short-train.md)已准备，训练与外部赛未启动。[引擎三种运行模式](docs/specs/engine-modes.md)已接入棋牌室实战和离线入口，联合安排见[排期](docs/experiments/engine-search-v1/roadmap.md)。

历史进度记录。当时按[引擎升级任务清单](docs/experiments/engine-search-v1/tasks.md)推进：[E1b 原生全量评价](docs/experiments/engine-search-v1/e1b-results.md)通过等价与速度验收，新开局同权重 350ms 开发赛得分 68.75%。下一轮为 E2a 整根原生搜索。固定 H0/M1，默认评价器保持原版，新训练待引擎冻结与基线复核。[C13 最终报告](docs/experiments/rl-c13/results.md)汇总三阶段 6,400 盘有效对局与统一精简包。下方分轮记录保留历史截点。

WSL 的 `train_value.py` 支持 F1 与 PT 关系 v3。BrainKing 三模型的配置、训练恢复和对弈准备见 [WSL 价值训练说明](docs/specs/wsl-cuda-value-training.md)。

已完成 [BrainKing 分布与价值筛选审查](docs/experiments/2026-12-06-brainking-value-audit.md)：4,946 盘中优先候选 3,286、一般补充 339、安静储备 359；166 盘冲突隔离，另 253 盘重复短谱和 543 盘无前缀后候选暂不取样。实际导出 3,471 盘／10,000 条保留完整历史与真实计步的待标注状态；逐盘 CSV 和筛选口径可查，该次审查结束时尚未联合 Mac 历史隔离、标注或训练。复现入口与边界见 [审查规范](docs/specs/brainking-value-audit.md)。

[PT低／高数据外部对弈](docs/experiments/misty-pt-scale/results.md)已完成192盘及独立核验，三种子同100毫秒搜索得分10.42%→18.23%，主要在Misty D2改善，高档仍弱；没有新训练。[棋牌室](docs/playground.md)已支持Dandelion、Misty四档和四种主要结构的一万／十万模型。WSL 新增 PT-Terra-H512 BrainKing＋NPZ 混合版。

[10万条CUDA正式标注](docs/experiments/2026-12-04-cuda-label-transfer-100k.md)已全部完成、独立核验并导出，failed=0；累计标注工作约11.52小时，约2.411条/秒。逐条持久化、分批导出和中断续跑已验收，[完成证据](docs/experiments/2026-12-05-cuda-label-transfer-100k-complete.json)保留实际结果。

新增[WSL/CUDA教师开发入口](docs/specs/cuda-teacher-dev.md)：64条同权重root64/FP32样本真实评分与续跑核验通过；教师计算25.50秒，对同样本Mac165.28秒约快6.48倍，实际评分/审查/写库约2.32条/秒。见[速度与差异记录](docs/experiments/2026-12-04-wsl-cuda-label-dev.md)。


已完成[教师实战与关键失误复盘](docs/experiments/dandelion-matches/results.md)：原48盘计划在预算内完成36盘，另1盘中断；P／宽F1各0胜5和13负，全部保存记录核验。已定位4盘可避短期入穴着，以及预想失子后仍乐观的叶子；[36盘速查](docs/experiments/dandelion-matches/games.md)可配合本地棋盘阅读。

2026-12-04已完成[容量与关系模型新标签对照](docs/experiments/capacity-restart/results.md)：F1-H64／H512、P／PT共24轨迹（18新训练、6复用）及160盘共同搜索全部核验。R10开发KL分别0.564892／0.591886／0.509240／0.674033；P对手工8胜5和3负、对自身N为4胜10和2负；宽F1对小F1为4胜10和2负，PT对P为0胜11和5负。结果只是旧dev与八个新开局、单模型种子的有限证据，无新独立概率确认或人类水平认证。建议冻结P与宽F1候选、小F1成本基线，先验证更多新开局和训练种子，再决定泛化／特征干预；本轮已收束。

新增[12.63GB原包回收接入审查](docs/experiments/2026-12-03-npz-recovery-integration-assessment.md)：复用六片统计，明确状态恢复、来源隔离与标注请求转换的缺口；18行字段核对未产生新TRAIN，正式NPZ接入仍待实现。

完成[原包小规模回收统计](docs/experiments/recovery-audit/results.md)：六个新分片／262,885行，706旧候选，110,959其他规则stage0和90,774 stage1观察通过库存限制；合计154,326棋盘／镜像族，完整状态与新教师标签尚未建立。无教师或训练，入口scripts/audit_recovery.py，边界见[计划](docs/experiments/recovery-audit/plan.md)。

最新[0028完整核心迁移与搜索叶子验收](docs/experiments/search-leaf-transfer/results.md)已收束：15条真实训练、725行独立确认和128盘共同搜索全部核验。叶子采样没有可靠收益，完整T使整体教师KL退化；模型学到信息但没有稳定棋力收益。新87个两步证明状态的教师主类全部正确，学生仍有少量高置信度错向。下一建议固定模型诊断新实战失误，见[当前研究状态](docs/research-state.md)。以下分轮记录保留历史截点，当前事实以最新报告和status为准。

最新[新教师训练／确认／共同搜索验收](docs/experiments/standard-training/round-summary.md)已收束：12次训练、105非终局确认行及32盘对局核验完成，全部模型冻结。确认位置／共享平均KL较低，走法优势未稳定保持；F1对手工0胜4和4负，共享0胜7和1负，未确认可靠冠军或普通人棋力。新增约40.64MB产物被Git忽略。

此前[训练前验收清单](docs/experiments/training-readiness/review-checklist.md)是0021准备阶段记录，“0优化／待评审”已由用户授权和0022实际训练推进；原数据、预算及边界继续保留。

最新[标准开局分支教师核验](docs/experiments/standard-teacher/results.md)已完成：91可达状态/67标签/79响应复核通过，同子力分支有位置差，三对预算排序保持；覆盖/分组尚不足直接训练。完整包约27.37MB忽略，下一步完善多策略采集与隔离，无新权重。

最新[外部教师完整状态接口](docs/experiments/teacher-interface/results.md)与[冻结CNN共同搜索](docs/experiments/cnn-common-search/results.md)已完成：原V201本机可运行；CNN75状态前向与12局完整两层复核通过，对手工4和、对F1为3和1负，尚未确认架构棋力优势。下一候选先核验新标准开局分支与固定教师监督的小包，不重用旧E继续选择。

此前[浅/深搜索交叉对局](docs/experiments/search-depth-matches/results.md)已完成：32份棋谱及57状态独立复核通过。只加深F1为4胜3和1负，双方完整四层仍1胜1和6负；预算改善不能替代评价器/数据改进。其教师/CNN参照建议已由0018/0019推进。

此前 [完整深度失败棋谱诊断](docs/experiments/fixed-depth-decisions/results.md) 已完成：40状态/376表独立复核通过，三处原两层选择会允许四层强制入穴，冻结软F1完整四层可避开。左右镜像一致性仍有问题；完整四层比赛建议已由0017执行，没有新训练。

此前 [完整规则与共同搜索验收](docs/experiments/rules-search-baseline/results.md) 已完成：Python规则/重放/上下文与冻结NNUE可运行，24局全部复核。软F1对手工评价1胜1和6负，离线CE改善没有自动变成棋力。

本项目是本科毕业设计的研究与实现仓库。已完成观察数据适配、F1/F2与共享筛选、首层增量、Pikafish迁移及诊断、数据扩容和棋种共享对照。共同预算与首次C评价现已收束：存在性＋上下文平均误差较低，但两项主区间均含零，尚未确认可靠胜出特征。完整来源规则与Python共同搜索已实现，局部关系更新与原生搜索仍待推进，Python完整增量路径尚未加速。

此前 [监督×特征与固定CNN结果](docs/experiments/supervision-feature-study/results.md) 已完成30条件和首次独立E：软监督改善F1，固定CNN软训练优于F1软训练；共享关系未满足双对照，存在性平均误差仍更低。完整来源规则／搜索随后由0015补齐，CNN共同搜索初步对局由0019完成，最终棋力仍待验证。

## 从这里开始

- [本地棋盘：人机对弈、教师棋谱回放与接手试下](docs/playground.md)
- [C3 自对弈价值学习首轮](docs/experiments/rl-c3/plan.md)
- [模型名称与对应关系：PT-Terra、完整PT、宽度及具体权重](docs/model-names.md)
- [从最小基线到皮卡鱼：已训练模型、逐层参数与特征详解](docs/2026-12-04-model-architecture-guide.md)
- [0028本轮验收：完整特征、采样、确认、128盘与下一步](docs/experiments/search-leaf-transfer/results.md)
- [0022～0024历史验收：12次训练、独立确认、32盘](docs/experiments/standard-training/round-summary.md)
- [新一轮训练前清单：已做什么、检查结果、限制和待评审提案](docs/experiments/training-readiness/review-checklist.md)
- [冻结CNN实战对照：结果、教师参照与下一步](docs/experiments/cnn-common-search/results.md)
- [外部教师新完整状态：原生接口、计步/历史和成本](docs/experiments/teacher-interface/results.md)
- [完整深度诊断结果：搜索截断、镜像不一致与下一步](docs/experiments/fixed-depth-decisions/results.md)
- [完整规则与共同搜索：施工及诊断计划](docs/experiments/rules-search-baseline/plan.md)
- [已执行的方案：监督×特征、固定CNN与独立确认](docs/experiments/supervision-feature-study/plan.md)
- [探索清单：做过什么、还缺什么、下一步哪些值得试](docs/experiments/2026-11-30-exploration-map.md)
- [来源网络、搜索与F1的同局面误差：结果与下一步](docs/experiments/source-values/results.md)
- [完整实验复盘：每一步的目的、发现与论文边界](docs/experiments/2026-11-30-experiment-retrospective.md)
- [本批收束结果：共同预算、首次C评价与结论边界](docs/experiments/feature-convergence/results.md)
- [棋种共享与位置细节：30次结果、解释与下一步](docs/experiments/piece-sharing/results.md)
- [项目目标与待定范围](docs/project.md)
- [真实进展与下一步](docs/status.md)
- [Agent 开发约定](AGENTS.md)
- [测试取舍与运行入口](tests/README.md)
- [规则和接口规范入口](docs/specs/README.md)
- [本地参考资料索引](docs/references/README.md)
- [全部资源的内容、用途与查验状态](docs/references/resource-catalog.md)
- [首批源码的标签与训练流程审查](docs/references/source-review.md)
- [参考资料下载清单](docs/references/download-plan.md)
- [新资源优先级、数据适配与项目接入](docs/references/resource-review.md)
- [已执行的数据适配、筛选统计与路线结论](docs/experiments/data-adaptation/README.md)
- [F1 开发闭环、配置与复现入口](docs/experiments/f1-development/README.md)
- [F2 潜在捕获特征及来源规则验证](docs/specs/potential-captures.md)
- [F2 与容量开发比较、固定配置和复现](docs/experiments/f2-development/README.md)
- [F1/F2 实验目的入门说明](docs/experiments/f2-development/purpose.md)
- [共享关系：扩充数据、两档开发与复现](docs/experiments/shared-relations/README.md)
- [首次冻结测试：结果、判断与后续路线](docs/experiments/shared-relations/holdout-results.md)
- [Pikafish 完整执行链路与斗兽棋迁移](docs/references/pikafish-strategy.md)
- [Pikafish特征与网络迁移：39次训练及独立评价结果](docs/experiments/pikafish-adaptation/results.md)
- [60次稳定性探索：分档、共享、正则与学习曲线](docs/experiments/pikafish-stability/results.md)
- [棋盘分支尺度与早期训练诊断](docs/experiments/pikafish-signal/README.md)
- [后续思路与完整实验背景：供无上下文AI独立复审](docs/experiments/independent-review.md)
- [外部AI分析与评审材料](docs/external-reviews/README.md)
- [数据覆盖、上下文与有界扩容研究](docs/experiments/data-supervision-study/plan.md)
- [30次扩容与消融结果：简单棋种表示的收益及指标分歧](docs/experiments/data-supervision-study/results.md)
- [单/双视角与全量/增量计算对照](docs/experiments/incremental-comparison/README.md)
- [增量实际结果：首层节省与完整路径成本](docs/experiments/incremental-comparison/results.md)
- [扩展资料下载器](scripts/research_download/README.md)
- [参考仓库克隆与更新脚本](docs/references/sync.md)
- [重要决策](docs/decisions/README.md)
- [实验组织方式](docs/experiments/README.md)
- [研究问题、工作复用与课题范围](docs/experiments/research-questions.md)
- [Windows/WSL 与新设备初始化](docs/setup.md)

## 目录

```text
jungle-nnue/
├── src/jungle_nnue/  # 数据、特征、训练、全量/增量推理与冻结评估
├── engine/          # 未来原生引擎位置；Python基准在src包内
├── tests/           # 工具、数据、特征与小型模型集成检查
├── scripts/         # 维护与复现脚本
├── configs/         # 数据、训练/实验冻结配置与环境快照
├── docs/            # 目标、状态、规范、决策、实验和资料
├── reference-sources/ # 随 Git 交付的第三方源码快照
└── artifacts/       # 数据、权重和运行输出
```

正式参考源码快照收录到 `reference-sources/`，随主仓库交付；相邻的 `../references/` 可暂存原始下载和额外本机资料。已取得 Pikafish、nnue-pytorch 与 doushouqi-engine 的固定版本快照，并完成初步静态阅读。2026-11-29 又补充四份正式源码、完整训练数据的下载校验与小分片格式审查，见 [新资源审查](docs/references/resource-review.md)。选定源码、小型资料与审查已纳入主仓库本地提交，同步主仓库即可取得；完整数据及下载缓存留在外层，其他设备可用下载器另行准备。尚未运行第三方训练或引擎。

取得主仓库后，可以运行 `python3 scripts/init_workspace.py` 重建外层导航与可选缓存目录；Windows 可使用 `py -3 scripts/init_workspace.py`。模板随主仓库管理，脚本保留已有文件。外层导航和暂存不影响独立阅读与开发主项目。

## 开发环境

所有项目命令从本目录运行。Python 下限为 3.10；数据与独立推理只需标准库，训练需可选 training 依赖。每台设备分别建立虚拟环境：

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[training]'
```

Mac arm64 的独立环境已安装验证；实际版本见 [环境快照](configs/environments/macos-arm64-cpu.json)。新环境安装需要可用的软件包来源。已有构建/训练依赖时可用 `python -m pip install --no-index --no-build-isolation --no-deps -e .` 离线安装主包。训练命令和标准库推理见 [开发闭环](docs/experiments/f1-development/README.md)。

Windows 原生环境、WSL 和 Mac 分别建立虚拟环境；PowerShell 的命令与同步方式见 [跨设备说明](docs/setup.md)。

## 有限数据适配

已取得本机分片后，可运行：

```sh
python3 -B scripts/audit_dataset.py \
  ../references/research/samples/03FB68C6F5EC64F9.npz \
  ../references/research/samples/1F4A349056982E75.npz \
  --output artifacts/runs/data-adaptation/new-audit

PYTHONPATH=src python3 -B -m unittest discover -s tests -p 'test_katago_v201.py' -v
```

不依赖 NumPy、PyTorch 或联网；输出目录必须是新目录。输入路径可换成设备上的实际文件位置；初始化脚本不自动提供大数据。两份分片 100,000 行已完成观察解码，筛出多个外部规则候选；17-5/7-3 的适用性缺口及进入训练的条件见 [结论报告](docs/experiments/data-adaptation/README.md)。

PDF 文本提取脚本及其 macOS 使用方法见 [scripts/README.md](scripts/README.md)。原始文件校验值和资料版本见 [manifest.json](docs/references/manifest.json)。

## 参考源码准备与工具测试

```sh
python3 scripts/sync_references.py
python3 scripts/sync_references.py --update
python3 -B -m unittest discover -s tests -p 'test_reference_sync.py' -v
```

前两行分别用于固定版本同步与显式更新，需要 Git 和可访问源仓库的网络条件。第三行运行本地 Git 集成测试，不访问外部网络。Windows 可将 `python3` 换成 `py -3`。共七份参考源码已导入，固定版本见 manifest；新增 ZIP 导入验证可运行 `python3 -B -m unittest discover -s tests -p 'test_reference_archive.py' -v`。Windows/WSL 实机执行仍待验证。
