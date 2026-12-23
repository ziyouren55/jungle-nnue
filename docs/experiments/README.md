# 实验组织

更新日期：2026-12-24。

[J31 WSL 主机研究](rl-j31-m4/results.md)和[执行方案](rl-j31-m4/plan.md)已归档。独立 512 盘自弈与 1,024 盘近似等时换色赛均完成复演，LOCAL 对同权重浮点 B 得分 54.64%，整族 95% 区间 [52.44%, 56.84%]。全程 P95 分别为 103.45 和 102.94 毫秒。扩大 SIMD 分块仍为临时验证，未启用冲突早停。不含模型的主机复核包保存在 `artifacts/runs/rl-j31-m4/20261224-g1-a/J31-WSL-review-20261224.zip`。Mac 验收待设备回执。

[J31 Mac M4 启动包交接](rl-j31-m4/handoff.md)已完成 WSL 真实权重和仓库外重编译验证。64 族队列已登记，待 Mac 回执。私人权重和启动包只保留在本机。

[J30 G1 联合验证报告](rl-j30-final/results.md)和[运行说明](rl-j30-final/RUN.md)已归档。浮点 B 与整数 LOCAL 的 2,048 次自弈尝试、2,048 盘固定节点赛及 1,024 盘等时赛已完成独立复算。LOCAL 有效产能提高 52.94%，固定节点得分率 49.93%，通过非劣检验。100 ms 得分率 52.83%，校准通过，正式对局两方外层 P95 均超过 110 ms，严格等时收益待确认。正式引擎、H0 和原权重不变。单包为 `artifacts/runs/rl-j30-final/20261223-v1/J30-G1-review-full-20261223.zip`。

[J30 Stack 真实权重单核复测](rl-j30-stack/screen.md)承接 [J30-INT 首层整数化](rl-j30-int/paths.md)，比较整数全量、上次评价局面、双向栈及局部特征维护。[实验接口及 12 路验证](rl-j30-stack/parallel.md)已完成，下一步待核对独立局面误差和有效自弈产能。

[C17跨阶段同根标签与概率校准](rl-c17/results.md)已完成512根／4096条受控续局及全部核验，[匹配短训配置](rl-c17/short-train.md)已准备。当前尚未执行优化器或内部模型赛，外部赛暂缓。C15和C16的结论在各自报告中独立保留；下方记录保持历史截点。

[C14 采集方案](rl-c14/plan.md)、[补采](rl-c14/expansion.md)、[有限探索](rl-c14/explore.md)、[四组短训](rl-c14/fit.md)和[结果](rl-c14/results.md)已归档。

[V2 复盘与强化学习采样](engine-search-v1/v2-replay.md)记录 D10 同色对照、预算敏感性和下一轮建议。

[V2 同引擎与 Dandelion 直接对弈结果](engine-search-v1/v2-field-results.md)已归档。

[V2 引擎待办](engine-search-v1/v2.md)与[初版、SIMD、Misty 三方实战](engine-search-v1/v2-baseline-results.md)已归档。

[E1b 原生评价验收](engine-search-v1/e1b-results.md)完成：两模型逐层与固定预算一致，960 节点相对 E1a 查表配对耗时降低 60.6%；修正 CPU 调度的新开局开发赛 18 胜 8 和 6 负，得分 68.75%，独立复核通过。下一轮 E2a 整根原生搜索，默认评价器与 H0 保持原版。

[累计工作区归档](2026-12-15-workspace-closeout.md)记录实验与引擎代码的提交边界和验证。下方启动、预算与中间进度描述保留分轮历史截点，最新事实以各轮最终报告和项目状态为准。

[引擎 E0、E1a 实测](engine-search-v1/results.md) 已通过复核，保留历史结果。当前按[任务清单](engine-search-v1/tasks.md)推进 E2a。

**当前工程主线**：[对弈与棋力检验引擎升级指南](engine-search-v1/guide.md)。先做 E0 判定与性能基准，固定 H0/M1，独立于监督与自弈训练。

[Dandelion 与 PT-Terra-H512 搜索对照](dandelion-matches/2026-12-15-search-comparison.md) 比较战术、耗时和换色外测。

C13 A、B、C 已完成 6,400 盘有效对局，保留 H0。[最终报告与统一评审包](rl-c13/results.md)已补齐。B 中新教师池对旧池的主要检验通过，未证实超过原 M1；C 的知识保持改善未形成明确棋力收益。

C12 已于 05:11 完成 4,768 盘。M2-RL 对 M2-Control 得分 45.83%（95% 区间 40.10%～51.82%），未证实自主经验来源优势，保留 H0。结果在 `artifacts/runs/rl-c12/20261214-v1/`。BrainKing 新批 115,977 条教师标签已全部导出，与上次扩充合计 165,510 条 H0 未用标签，尚未扣除新留出集。[C13 方案与排期](rl-c13/plan.md)已于 08:30:02 启动，独立检出 `cef653e`。GPU 演练在第 37 步异常退出后从第 32 步续跑，64 步权重、损失和指标与连续训练一致。准备、A 与 B 共享 16 小时累计额度，C 另议。运行目录 `artifacts/runs/rl-c13/20261215-v1/`。在仓库根目录用 `bash scripts/c13.sh watch` 查看，`bash scripts/c13.sh pause` 请求暂停，确认 paused 和 active False 后可关机。重启后用 `bash scripts/c13.sh resume`。

C10 已完成 2,488 盘，TD8 对 S 得分 63.02%，对 MC 得分 46.88%，保留 H0。C11 [外部方案](../external-reviews/2026-12-14-ai-review-c11-cross-seed-replication.md)及[本地审查](2026-12-14-c11-assessment.md)已归档。C11 已按[执行计划](rl-c11/plan.md)及[统计协议](rl-c11/statistics.md)完成 2,704 盘，含探针 16 盘、E 组 1,824 盘和 F 组 864 盘。两项主要检验均未达到预设标准，正式模型保留 H0。结果见 `artifacts/runs/rl-c11/20261214-v1/results.md`。

C12 [外部建议节选](../external-reviews/2026-12-14-ai-review-c12-new-experience.md)已归档。[执行协议](rl-c12/plan.md)从同一 M1 分别学习 H0 与 M1 产生的新经验，另设旧经验和继续监督对照。[小规模试跑](rl-c12/smoke.md)已完成，8 盘采集主动暂停续跑、训练进程强制退出后恢复、四组短训及 2 盘换色检查通过。 北京时间 21:43:44 正式启动，独立工作树冻结版本 `e127796`。跨阶段暂停与续跑演练通过，主线计划 4,576 盘，另有条件消融 192 盘。用 `bash scripts/c12.sh status` 查看，`pause` 暂停，`resume` 恢复。输出在 `artifacts/runs/rl-c12/20261214-v1/`。

C10 [外部方案](../external-reviews/2026-12-13-ai-review-c10-coverage-and-learning-rate.md)与[本地审查](2026-12-13-c10-assessment.md)已归档。已核验 C9 旧候选权重、C5 棋谱和 C8 主续局。已于 23:22 启动[冻结协议](rl-c10/plan.md)，通过 16 盘探针后进入 1,152 盘历史复验。G2048 与 G8192 同为 480 个来源组，另有 239 组对照。新训练需等历史复验通过。独立工作树后续调度版本 e915f20，运行目录 `artifacts/runs/rl-c10/20261213-v1/`。

C9 [外部方案](../external-reviews/2026-12-13-ai-review-c9-diagnosis-and-td.md)与[本地审查](2026-12-13-c9-assessment.md)已归档。已按[执行协议](rl-c9/plan.md)于 16:15 启动。独立工作树冻结提交为 32bd8eb、487d183 和 111023d。已复盘 160 个状态，96 个追加深搜。已恢复 2,048 个广覆盖训练局面、278 个开发局面和 66 个保留局面。17:32 完成 1,016 盘。TD 对同数据 MC4 得分 48.96%，未确认增益，未触发第二种子。[核验结果](rl-c9/results.md)。保留 H0。

C8 完成 1,540 次续局、MC1／MC4／MC8 主比较和 1,128 盘开发及确认。MC4-64 对 H0 互战 57.81%，对同期监督 48.96%，保留 H0。3072 节点行为及广覆盖对照均已完成，未观察到稳定棋力收益。[结果](rl-c8/results.md) · [冻结协议](rl-c8/plan.md) · [本地审查](2026-12-12-c8-assessment.md) · [外部原件](../external-reviews/2026-12-12-ai-review-c8-monte-carlo-soft-value-learning.md)

C7 候选走法蒸馏已完成 5,120 个候选着标签、五组续训和 960 盘比赛。A2 相比 A1 的开发差 +5.21 个百分点，A3 相比 A2 的差 −7.29 个百分点，两项区间均跨零。保留 H0。另完成 64 根、512 次的软 WLD 标签试采。[结果](rl-c7/results.md) · [冻结协议](rl-c7/plan.md) · [本地审查](2026-12-09-c7-assessment.md) · [外部原稿](../external-reviews/2026-12-09-ai-review-c7-candidate-move-distillation.md)

C6 完成同根浅深重标、目标消融及 984 盘开发与确认。T2 对 H0 直接确认得分 60.94%，同期监督和 Misty 门槛未全过。R5K 中纯深搜相对纯浅搜的开发差为 −14.58 个百分点，保留 H0。[完整结果](rl-c6/results.md) · [执行协议](rl-c6/plan.md) · [本地审查](2026-12-09-c6-assessment.md)

C5 完成 640 盘采集、三组各 512 步续训、288 盘 Misty-D4 初筛和 96 盘同权重搜索互战。D10 的 Misty 得分为 44.79%，H0 为 43.75%，新组均未过筛。3072／6144 节点分别对 768 节点得分 70.83%／85.42%。[冻结协议](rl-c5/plan.md) · [结果与逐盘明细](rl-c5/results.md) · [本地审查](2026-12-09-c5-assessment.md)

C4 完成 160 盘历史审计、128 根三档搜索、六组续训和 168 盘独立开局外测。匹配曝光与低和棋组分别达到 29.99% 与 20.00%。历史 C3A 在本批最高，后续候选未过初筛，保留 H0。[施工安排](rl-c4/plan.md) · [历史与采样审计](rl-c4/audit.md) · [结果与逐盘明细](rl-c4/results.md) · [外部方案](../external-reviews/2026-12-08-ai-review-c4-data-quality-and-sampling.md)

H512 加锚组完成 24 份新开局、336 盘换色复验，全部核验。C3A 对原版互战得分 52.08%，对 Misty-D4 的外测配对差为 −2.08 个百分点。E0 筛查保留 H0 为基线。[E0 协议](rl-c3a-e0/plan.md) · [结果与逐盘明细](rl-c3a-e0/results.md)

H512 自对弈扩展完成 160 盘采集及 200 盘独立核验对弈。加锚组对 Misty-D4 得分率 56.25%，和混合 H512 原版互战持平。H128 早晚点同期复核、配对差值和可播放棋谱一起归档。[扩展协议](rl-c3-expansion/plan.md) · [结果与回放](rl-c3-expansion/results.md)

价值型强化学习单列为 [C3 自对弈首轮](rl-c3/plan.md)。统一从 WSL H128 混合监督选点起步，使用独立自弈清单、训练入口和棋力验收。12 月 8 日[首轮完成](rl-c3/results.md)，128 盘对弈全部核验，C3 晋级门未通过。原有监督学习实验继续记录教师数据、特征和模型容量对照。

新增[十万标签之后的完整实验总览与强化学习评审材料](2026-12-07-supervised-to-rl-review.md)：汇总同源C10/C100、五种关系表示、Terra一秒搜索、Dedup／Terra H512三档和BrainKing五万／联合来源全部实验，补齐一万标签、0028、教师与搜索诊断背景及未完成延伸。核心99条新训练／1,156盘新完整比赛，32复用比较另计；逐轮列原问题、配方、拟合／排序／实战、曝光、核验和限制。提供RL设施盘点、监督数据聚合／价值型RL／策略与MCTS候选区别及12项外部评审问题；只是整理，不启动新训练或决定进入RL。

2026-12-06完成[BrainKing五万标签Terra整体验收](brainking-terra/results.md)：实际49,987条／3,981盘，12新轨迹、六旧C100控制、32互战及96Misty全部核验。H128 B50／联合／旧C100菜单得分50%／62.5%／37.5%，H512为53.125%／65.625%／46.875%；联合组平均CE0.561370／0.548611，优于各自旧C100，联合组对自身旧控制互战H128为3胜1和、H512为2胜1和1负。但联合组H512对H128为0胜3和1负，不能全面升格宽度。训练20.90分钟／Misty109.05分钟，全部保存记录核验；[训练结果](brainking-terra/training-results.md)、[96盘CSV](brainking-terra/misty-games.csv)、[配对CSV](brainking-terra/misty-paired-comparisons.csv)与[核验](brainking-terra/misty-verification.json)可查。本轮收束，两开局／seed1729、已观察dev、无新教师／独立确认。

2026-12-06完成[Dedup／Terra H512三档训练](pt-relation-width/training-results.md)及[36盘互战／96盘Misty](pt-relation-width/results.md)，全部核验通过。18轨迹／三种子中，Dedup十万平均CE由0.715484降至0.700333；Terra一万由0.749188降至0.712753，十万由0.616610升至0.625930。H512对各自H128共同两层合计1胜16和7负；1秒Misty三档菜单得分Dedup37.5%／40.625%／37.5%，Terra34.375%／34.375%／46.875%，十万Terra本批最高但直接对十万Dedup四负，不能据CE或单菜单认定全面最强。[逐种子宽度差值](pt-relation-width/width-seed-comparisons.csv)、[曝光诊断](pt-relation-width/training-diagnostics.csv)、[Misty分析](pt-relation-width/misty-analysis.json)、[核验](pt-relation-width/misty-verification.json)及[96盘CSV](pt-relation-width/misty-games.csv)可查；本轮收束，仅两开局／seed1729，无新教师／独立确认。

2026-12-06完成[地形共享PT一秒Misty32盘](pt-terrain-misty-1s/results.md)：固定权重、学生1秒、原四档对手；两旧开局16条件配对25%→28.125%，完成深度中位2→4，4改善／9相同／3退化。新增两开局16盘62.5%，本轮32盘合计13胜3和16负／45.3125%，T100八负；全量独立核验通过，不能将新旧总分差全部归因时间。[方案](pt-terrain-misty-1s/plan.md)、[时间配对CSV](pt-terrain-misty-1s/timing-pairs.csv)、[32盘CSV](pt-terrain-misty-1s/games.csv)、[分析证据](pt-terrain-misty-1s/evidence.json)、[核验](pt-terrain-misty-1s/verification.json)和[源码不变对照](pt-terrain-misty-1s/control-check.json)可查，无新训练／教师。

2026-12-05完成[十万关系模型Misty同期48盘](pt-relations-misty/results.md)：P／完整PT／地形共享PT，四档、两新开局、固定1729种子、同100毫秒；菜单得分15.625%／12.5%／25%。地形D4独有一胜，D2完整PT更高，T100三组各4负；全部原生响应／实际步／学生PV核验通过，无新训练或教师。[方案](pt-relations-misty/plan.md)、[配对与搜索证据](pt-relations-misty/evidence.json)、[48盘CSV](pt-relations-misty/games.csv)、[三模型CSV](pt-relations-misty/models.csv)及[核验](pt-relations-misty/verification.json)可查；仍只支持两开局小样本观察，不作Elo／人类认证。

2026-12-05完成[三档PT关系粒度实验](pt-relation-optimization/results.md)：五表示×原始／加一万／加十万×三种子45新轨迹、675曲线点及48盘共同两层全部核验。原始／一万P平均CE最低，十万地形共享0.616610／相对0.643889低于P0.657697，完整PT0.777727；地形十万对P3胜1和，完整PT也3胜1负，拟合与实战分开解释。附[协议](pt-relation-optimization/protocol.md)、[675点CSV](pt-relation-optimization/learning-curves.csv)、[曝光与末点诊断](pt-relation-optimization/training-diagnostics.csv)、[48盘CSV](pt-relation-optimization/games.csv)及[比赛核验](pt-relation-optimization/matches.json)。旧dev／两开局／单比赛种子，互反有效Adam尺度仍待单独隔离，无新教师或确认。

新增[PT关系优化方案本地审查](2026-12-05-pt-relation-optimization-assessment.md)：外部原件归档，复算去重／相对／地形T18,380／896／2,676，10,180互反／阻跳组合及512合成棋盘、八份旧实战1,145状态通过。补清去重的推理无损与重训差异、最新十万及192盘背景、低／高数据研究与版本接入；[审计脚本](pt-relation-optimization-review/audit.py)和[JSON证据](pt-relation-optimization-review/audit.json)可查。只有审查，尚无新编码、训练、教师或对局。

2026-12-05完成[PT三种子一万／十万Misty192盘](misty-pt-scale/results.md)：得分10.42%→18.23%，主要D2改善，D4相同；两个种子改善、1730略降，T100十万0胜2和22负。77合法着集合／32探针／48前向及全部14,265实际步／19,374学生PV核验通过，冻结权重与搜索、无新训练或教师标注。[协议](misty-pt-scale/protocol.md)、[配对证据](misty-pt-scale/evidence.json)、[192盘CSV](misty-pt-scale/games.csv)、[六模型CSV](misty-pt-scale/models.csv)及[独立核验](misty-pt-scale/verification.json)已归档。四开局只支持有限改善，不认证普通人水平；棋牌室15个对手的[交互验收](2026-12-05-playground-opponents-verification.json)另存。

新增 [BrainKing短局和结束类型抽查](2026-12-05-brainking-sample-inspection.md)：冻结4,178份导出、20份原文／记谱／网页棋盘核对，确认早认输／超时和短入穴局并存；现行提示遗漏和棋／吃光棋子，两个长局与项目计步规则冲突。只作来源诊断，无新教师或训练；原文证据与角色边界保留。

2026-12-05完成[宽F1三种子Misty同期复核](misty-scale/results.md)：288局全部完成并核验。CUDA十万对同包一万的四档总得分率31.77%／21.88%，D2／D4主要改善；种子1729／1731提升、1730持平。旧Mac一万27.08%，只有1729更好；T100十万为0胜1和23负。[事前方案](misty-scale/plan.md)、[配对与事件证据](misty-scale/evidence.json)、[288盘CSV](misty-scale/games.csv)和[九模型CSV](misty-scale/models.csv)可查。模型／搜索／特征冻结，无新训练或教师；下一定位高档早期穴败及早选点，不把KL或四开局成绩当作人类认证。

2026-12-05完成[CUDA十万标签扩大训练与同期对弈](large-data/results.md)：24新轨迹／48所选模型、12旧R10复用，320比较（288实际＋32复用）全部核验。C10/C100长预算四组KL降低，宽F1对同包C10为8胜8和0负、对项目手工7胜8和1负；旧宽F1同期2胜10和4负。小F1总分未增，PT排序与拟合分离；旧dev／单实战种子／CUDA缺原生材料的边界保留。附[协议](large-data/protocol.md)、[交互曲线](large-data/learning-curves.html)、[60所选模型CSV](large-data/selected-models.csv)、[320比较CSV](large-data/games.csv)及[配对变化](large-data/paired-hand-changes.json)。下一优先其他种子／新Misty开局复核宽F1，不加新特征或教师。

新增[穴前延伸正确性与成本结果](den-extension/results.md)：60条件／58完整决策，避开一处已证明短期穴败；100毫秒两次零完成，新对局46实际步后也零完成。64局计划只有0完整＋1中断＋63未开始，无棋力收益结论；默认关闭，下一问题是保障完整普通迭代和收窄触发。附[冻结方案](den-extension/plan.md)、[成本拒绝记录](den-extension/preflight-cost.md)、[独立实现审查](den-extension/implementation-review.md)、[证据](den-extension/evidence.json)、[CSV](den-extension/diagnostics.csv)及[核验](den-extension/verification.json)，无新训练／教师。

新增[一万条标签后的问题清单](2026-12-05-r10-known-issues.md)，汇总已定位的危险叶子高估、提前穴防守、失子回复排序、加深边界与拟合／选着分离。逐项区分具体反例、有限短期证明与未查明原因；只整理既有证据，没有新训练、教师或对弈。

2026-12-05完成[Misty四档96局](misty-ladder/results.md)：同P旧两层1胜4和27负，优化100毫秒9胜3和20负；宽F1为10胜2和20负。低中档有胜局，最高档三设置各8负；T100大部分先触20万节点保险，实际中位8层。77合法着集合／32探针、全部保存记录及独立算术复核通过。[事前方案](misty-ladder/plan.md)、[证据](misty-ladder/evidence.json)、[96盘速查](misty-ladder/games.md)可查；四开局／单种子、不等计算预算，无新训练或人类认证。

2026-12-05完成[五盘手工败局与30次定点搜索](hand-loss-probe/results.md)：十状态固定权重，一处原着四半步强制败被加深避开，但陷阱失狮／狮象交换仍能移到新叶子。完整[只读复盘](hand-loss-probe/observations.md)、[事前方案](hand-loss-probe/plan.md)、[证据](hand-loss-probe/evidence.json)与[独立复核](hand-loss-probe/verification.json)可查；没有新教师／训练／完整对局。[精简棋盘接口](../playground-agent.md)另通过真实CLI／网页验收，人机试下不作为正式实验。

2026-12-05完成[搜索优化与互补对手验收](search-optimization/results.md)：63次新搜索、27四层同分、32完整新开局比赛及全部保存记录核验。P新按时对同P旧两层7胜1负、宽F1为4胜4和；P对同时间手工2胜1和5负、对小F1为5胜3负。新增按时人机入口，不改权重或调用教师。[计划](search-optimization/plan.md)、[轻量证据](search-optimization/evidence.json)、[32盘速查](search-optimization/games.md)及[对手选择](search-optimization/opponents.md)可独立阅读；更深搜索／更多预算有用，但不足证明静态评价或普通人棋力。

2026-12-05完成[搜索策略调研](../references/2026-12-05-search-strategy-review.md)与[时间预算诊断](timed-search-probe/results.md)：9模型×状态、54真实搜索，固定权重／规则，四层／3秒避开4个已知四半步入穴败着，低时间各3个；3秒完成4～7半步。仅旧局面开发测量，无新教师／训练／完整比赛，生产搜索未改；下一候选按时入口＋PV／有界TT，再独立补搜／实战。

2026-12-05完成[教师实战复盘](dandelion-matches/results.md)：预算内36完整＋1中断＋11未开始，P／宽F1各0胜5和13负，37份记录与最后未回答请求全部核验。78例末段证明找到4盘可避短期入穴着；65次失子中32次已在保存主变，10和局均零吃子循环。[36盘速查](dandelion-matches/games.md)、[轻量证据](dandelion-matches/evidence.json)与[预算范围](dandelion-matches/scope-and-analysis.md)可独立阅读。下一建议先固定这些局面诊断搜索与叶子，再决定干预；本轮无新教师／学生搜索／训练。

2026-12-04已完成[容量与关系模型新标签对照](capacity-restart/results.md)：F1-H64／H512、P／PT共24轨迹（18新训练、6复用）及160盘共同搜索全部核验。R10开发KL分别0.564892／0.591886／0.509240／0.674033；P对手工8胜5和3负、对自身N为4胜10和2负；宽F1对小F1为4胜10和2负，PT对P为0胜11和5负。结果只是旧dev与八个新开局、单模型种子的有限证据，无新独立概率确认或人类水平认证。建议冻结P与宽F1候选、小F1成本基线，先验证更多新开局和训练种子，再决定泛化／特征干预；本轮已收束。

阅读各轮结果前，可先看[从最小基线到皮卡鱼：结构和参数教程](../2026-12-04-model-architecture-guide.md)及[参数账本](2026-12-04-model-parameter-inventory.json)。它按实际训练家族解释构建逻辑，区分改结构、改监督和改数据，不把所有轨迹当作不同架构；本次没有新训练。

新增[Pikafish18项机制取舍与容量方案](2026-12-04-pikafish-transfer-capacity-review.md)：排除条件位置表／材料专家，区分已有374万参数迁移与最新小F1实验；提供新TRAIN关系覆盖、容量表及分开验证宽度／关系的候选顺序。仅源码／历史审查和元数据统计，无新训练或确认。

完成[一万条原包标签F1对照](f1-restart/results.md)：九次真实训练、80盘完整比赛，开发KL改善而同子力regret变差，棋力仅有有限积极信号；没有新独立概率确认。[数据特征说明](f1-restart/data-characteristics.md)区分72.23%和主类、剩余棋子分布、来源动作索引与未认证原始计步；配置、曲线、模型恢复与棋谱证据已保存。

新增[原包回收接入审查与待补清单](2026-12-03-npz-recovery-integration-assessment.md)：沿用六片统计，18行字段证据确认剩余预算／绝对计数的区别及stage1可回收边界。提供候选、状态、隔离、请求和验收的分工与建议文件，正式程序尚未实现，无新教师／训练。

完成[Mistboard终局字段恢复](2026-12-03-mistboard-terminal-recovery.md)：32份入穴终局恢复新增3,080候选，总5,810行；原FEN／历史及2,730旧候选不变，非终局冲突1份继续隔离。九项风险与全部候选独立历史核对通过，无教师或训练。

完成[补充来源格式适配与重放](2026-12-03-supplementary-data-adaptation.md)：58章节全部走法合法，25份最终字段一致并输出2,730候选，33份行棋方矛盾隔离；44,819来源残局和20教学棋盘结构化。仍未联合旧材料分组／赋予TRAIN，不调用教师或训练。

完成[原包小规模回收统计](recovery-audit/results.md)：六新分片262,885行，706旧候选、110,959其他规则stage0与90,774 stage1库存合格；棋盘／镜像族154,326，只有观察候选，完整状态及TRAIN仍未验证。累计接触381片，余1,946片无数组检查记录；无新教师或训练，[原计划](recovery-audit/plan.md)保留执行边界。

新增[补充数据与持久化标注器验收](data-label-production/results.md)：65份补充原文、3旧标签复用和3新评分完成；数据库退出续尾/空队列零调用及独立审查通过。外部棋谱尚待标准重放适配，没有新训练或确认评价；[施工](data-label-production/plan.md)与[标签规范](../specs/standard-label-production.md)可独立查阅。

新增[数据用量与训练不足原因复盘](2026-12-03-data-usage-recap.md)：362片适配审查、13片额外公共输入检查，累计接触375片，仍有1,952片没有数组检查记录；原包累计32,066条来源记录进入过已执行TRAIN集合，当前标准任务每臂6,134行。区分已得到答复与仍未验证的分布、表示、目标和搜索原因；只核对保存清单／历史TRAIN身份及文档，没有新训练或原始数组读取。

新增[局面采集与标准标签生产本地审查](2026-12-03-data-label-production-assessment.md)：四份外部材料按日期归档，源码核对确认常驻教师／完整请求键／关联分组已经存在；真正缺口是持久化标签队列和外部来源适配。两参考脚本有来源身份、原文哈希、静默覆盖、失败状态与解析边界问题，建议先做最小可恢复工具，再按实战错选证据选择干预。仅归档与静态审查，未启动下载、标签生产或新训练。

0028已完成[整体验收](search-leaf-transfer/results.md)：15轨迹、725行独立确认和128盘比赛全部核验。叶子采样没有可靠收益，同架构T使KL退化；87个两步证明状态教师主类正确，学生仍有严重错向，未确认棋力优势。[训练阶段](search-leaf-transfer/training.md)、[交互曲线](search-leaf-transfer/learning-curves.html)和[资源／环境](search-leaf-transfer/resources.json)可独立查阅。

[0028连续协议](search-leaf-transfer/protocol.md)与[准备门验收](search-leaf-transfer/preflight.md)保留当时冻结及准备证据；后续训练／确认／比赛已由上方报告收束。以下旧评审的“未启动”是当时记录。

新增[研究状态账本本地审查](2026-12-03-research-ledger-assessment.md)与[简短研究状态入口](../research-state.md)：复用教师／工程门，明确0027实际叶子尚未直接教师评分；建议只做一次有界普通／叶子采样，再以同完整架构P-only／P+T隔离特征。旧24轨迹菜单不再默认执行，原件已归档；新采集、训练和确认未启动。

新增[Pikafish 完整特征改造计划](pikafish-feature-redesign/plan.md)，配套[上游完整审计](../references/2026-12-02-pikafish-feature-system-audit.md)。18 项机制逐一对照，明确已有旧实现、当前标准任务缺口、关系语义、模型／工程文件、有限对照与材料／原生部署阶段；是候选方案，没有启动新训练、数据扫描、新确认或比赛。

新增[Pikafish特征迁移本地审查](2026-12-02-pikafish-feature-transfer-assessment.md)：用户希望重新讨论尽可能完整的皮卡鱼迁移，核对新原文固定提交及正式快照、真实F1与旧39次迁移，复算35,496候选词表并检验保护定义反例。建议保留完整目标，先语义/覆盖和当前标准任务对照，随后原生增量/量化；只有资料审查，没有新训练/教师/比赛或新确认读取。下方固定F1采样建议是0027收束时的建议，当前后续方案待讨论冻结。

最新：[0027走法诊断、选点与排序辅助验收](decision-selection/results.md)。35旧状态/175根表、原C三轨迹与33检查点、三次单一排序原型、144有效教师响应及保存叶子证明完成；P/R权重相同，排序原型开发门未过，未进入新确认/比赛。附[协议](decision-selection/protocol.md)、[证据](decision-selection/analysis-results.json)和[交互曲线](decision-selection/learning-curves.html)；下一建议为固定F1的普通/搜索叶子等规模采样对照，下列0026选点建议已执行。

新增[走法决策任务书本地审查](2026-12-02-decision-training-taskbook-assessment.md)：核对最新外部方案与0026结果、C检查点及候选支持，总体赞同先败局复盘、统一候选和选点标准对照；补充开发乐观偏差、候选对稳定性及专项确认边界。仅阅读与归档，尚未启动新实验。

最新：[正式F1数据规模整体验收](f1-data-scale/results.md)，实际548/2,057/5,750行，九模型、一次新确认及64盘共同两层比赛完成并核验。确认平均KL下降，但六项预定校正区间全部含零；排序与棋力未显示可靠收益。附[交互学习曲线](f1-data-scale/learning-curves.html)、[统计](f1-data-scale/analysis-results.json)和[候选范围事后诊断](f1-data-scale/natural-dev-ranking.json)。下一建议固定F1/C数据，统一新候选评价后单独比较选点标准，尚未追加训练。

[固定F1的数据规模原提案](nnue-training-method-transfer/next-batch-proposal.md)：用户要求暂缓特征设计，优先实际教师和原包标签复用，固定F1比较548／约2,000／约5,000～8,000行。附[已有源TRAIN上下文核对](nnue-training-method-transfer/source-context-check.json)；其当时未冻结状态保留，后续实际执行见上方0026。

[连续探索整体验收](nnue-training-method-transfer/results.md)：旧预训练／从零／冻结位置表、16／32独立训练盘、27模型新确认、共同两层／四层与误差分解完成。开发迁移收益反转，没有稳定默认成功路线，逐轮说明问题、答复、证据与限制。当时位置共享建议已由用户修订为先固定F1的数据规模对照。

[长期指导方案本地评审](2026-12-01-long-term-guidance-assessment.md)：新参考包已导入并核对成熟训练方法，建议将当前优先级从直接补数据改为固定一个方法迁移问题；提出旧软F1／同结构从零／旧权重补充三路、推进条件和子Agent条款草案。属于待定下一阶段建议，没有新训练或冻结协议。

[最新训练与下一步外部评审材料](../external-reviews/2026-12-01-training-results-and-next-steps-brief.md)：独立交接0022～0024结果、原始数据与新标准小包、已有生成／模型接口、预训练＋标准补充候选及具体评审问题；方案未执行。

[新教师训练、确认与共同搜索验收](standard-training/round-summary.md)：12次新训练、105非终局首次确认行、32完整两层对局与独立核验已收束。概率／走法／比赛没有一致可靠收益；给出覆盖缺口与下一步，不追加网格。

[新标准教师训练结果](standard-training/results.md)：12次512步已完成，501行×12模型恢复／独立前向通过，全部权重冻结。开发平均KL仍是存在性较低，高差走法则位置模型更好；仅5组／3分量，其后确认／搜索已完成，统一解释见本轮验收。

[外部复审之后的成果与结论](2026-12-01-post-review-retrospective.md)：汇总最近一次外部AI建议之后的0014～0021，解释软监督改善、搜索与估值问题、CNN边界、新数据及工程成果。0014已真实训练30条件；当前“0优化”只指待评审的新训练。

[此前训练前验收](training-readiness/review-checklist.md)：24完整比赛、548标签、501非终局优化行；16/4/4隔离分量、37同子力高差组及6组预算诊断通过。清单保留用户评审前的0优化状态，其后已授权并完成本轮训练／确认／搜索。

[完整深度走法诊断结果](fixed-depth-decisions/results.md)：40状态/376表独立复核完成，原深度18/18复现；三处可避免四层强制入穴，完整四层软F1可避开。镜像最优集合仍11/20对不相交，不能把问题全归因于浅搜索；下一步建议保持模型不变，另定完整四层小比赛。本批无训练、追加比赛或D/E读取。

[完整规则与共同搜索结果](rules-search-baseline/results.md)：来源差分、冻结权重接入、72关键局面和24局/5,684步独立复核完成。软F1对手工1胜1和6负，对硬F1为1胜7和；15局计步和棋，实际搜索多为2层。当时的失败棋谱诊断建议随后由0016执行，见本文开头。

[监督×特征与固定CNN收束结果](supervision-feature-study/results.md)：30条件、精度故障保留／修复、首次E和独立复核已完成。E上F1硬／软CE0.882921／0.808535、CNN软0.759331；监督、位置交互与固定CNN对F1软的预定区间支持改善，共享未满足双对照条件。存在性平均CE仍最低，位置问题未完全解决。D选定F1软路线冻结，本批结束；[事前方案](supervision-feature-study/plan.md)保留范围和停止条件，下方为历史阶段记录。

[最新外部验证建议的本地核对](2026-11-30-external-validation-review.md)：已归档用户提供的新评审，赞同先审查教师目标／可见信息，并把存在性加入监督×特征对照；补充 Small 为334分量、训练分量等权与512／4096步结果复用边界。四模型×两标签仍是候选，P0审查与新训练均未执行。

[探索清单与下一步候选](2026-11-30-exploration-map.md) 用中文整理已做实验、已验证事实和未确认解释，并对监督×特征、小型CNN、紧凑几何、规则搜索、目标数据与量化成本分别说明问题、状态和投入。候选尚未成为新协议；旧报告的下一步以此清单和项目状态为准。

[来源参照诊断结果](source-values/results.md)：同一D上生成时原始网络/搜索/F1的分量W−L MSE为0.129441/0.085300/0.461187，独立复算通过。来源评分更准，误差原因仍待区分；没有重训或读取C，也不提供理论CE下限/棋力排名。[固定协议](source-values/plan.md) 保留比较和停止条件。

[从离线实验走向可对弈 NNUE](2026-11-30-playing-strength-roadmap.md) 回答和棋较多、Pikafish 配方缺失及普通玩家棋力目标的疑问。建议先补共同规则/搜索，核验现有搜索监督，再作小型训练与实际比赛；属于讨论路线，尚未启动新实验。

[完整实验复盘](2026-11-30-experiment-retrospective.md) 面向初学者串联数据适配、F1/F2、Pikafish迁移、增量、扩容与共享、共同预算及C评价：逐项说明问题、结果和判断如何改变，区分已证实的现象与原因假设，并列出论文/棋力交付仍缺的证据。

[当前特征路线收束结果](feature-convergence/results.md)：共同4096步预算与首次C评价、独立复核均已完成。F1/存在性＋上下文/去上下文C主CE为0.909156/0.856389/0.926750；两项主区间均含零，尚未确认存在性可靠优势。按事前规则结束本批，C已观察；不继续增加结构或用C调参。

以下阶段介绍保留当时发现和边界；涉及“C未评价”“下一步”的历史状态，以本轮结果为准。

[棋种共享与位置细节](piece-sharing/results.md) 已完成五组两档共30次对照。Medium存在性＋上下文主CE0.732773，去上下文0.791325且行准确率76.14%；共享位置修正0.833369，仍弱于纯存在性。相同初始预测与九份历史重放核对通过；去上下文有预算边界，C继续保留。

[数据与监督研究](data-supervision-study/results.md) 已完成审查、160片扩容和30次固定对照。334→976训练分量带来开发均值改善，共享关系相对F1未扩大优势；2,371参数的存在性＋上下文主CE为0.794767，但行指标未同步改善。下一步优先研究子力共享/位置表示，新C未评价模型；报告末附外部AI需要判断的问题。

[扩容数据结果](data-supervision-study/data.md) 已取得334/976训练分量和135/144新D/C分量，保留原规则与硬标签；联合图隔离了49条旧训练行，位置/关系支持增加。后续模型结果见上方链接。

[外部数据与监督方案核对](external-review-assessment.md) 对用户提供的AI建议逐项回应：赞同先查有效数据和棋盘/上下文贡献；尺度主要诊断已完成，扩容档位、软标签及独立确认仍需具体协议。包含目标写入的源码核查与条件例外，没有新增训练。

[自弈来源影响与数据用量](selfplay-data-usage.md) 回答自弈是否适合NNUE、训练与强化学习的区别。当前累计362／2,327分片、剩1,965片；原始包最近训练31,630行，与399行标准教师小包分别说明，正文保留122片阶段的历史记录。

[棋盘分支尺度与早期检查](pikafish-signal/results.md) 已完成15次短诊断：原16头早期更好权重曾被漏掉，gain80也有局部改善，但仍弱于F1并更快过拟合。小梯度没有阻断Adam更新；后续先审查可学习信号与来源分布。

[独立复审与交接材料](independent-review.md) 可单独交给没有聊天上下文的AI，汇总论文目标、数据/标签/规则、模型、历次实验、失败与控制缺口。最新已补齐共同预算和首次C，区分开发线索与独立确认不足；后续问题转为证据解释与最低交付范围。

[迁移稳定性探索](pikafish-stability/results.md) 已完成20组×3种子的宽度、分档、共享尾层、正则与嵌套数据对照，仅读train/dev并保存逐轮预测。粗4档改善原16档，但全部新组主CE仍高于F1；误差贡献区分早期稀有档与后期普遍过拟合，学习曲线仍混合更新/检查预算。它用于解释完整迁移失败，不提供新的保留检验。

[Pikafish 特征与网络迁移](pikafish-adaptation/README.md) 已完成完整空间关系、条件位置、镜像及双视角乘积/分档深层的13组×3种子训练、新8,322行/229分量首次检验与保存预测复核。[结果](pikafish-adaptation/results.md) 未支持完整16头组合收益，部件/单头方案有诊断价值，不能借本次test挑正式胜出路线。

当前已完成 F1/F2 开发比较、共享关系筛选、一次冻结三组保留测试及观察转移首层增量对照；完整附件规则、局部关系更新和对弈协议尚待确定。原始 PROJECT_SEED 中的 E1/E2 等 ID 是候选计划，不直接作为已完成实验编号。

[论文实验路线与阶段复盘](roadmap.md) 汇总原流程、F1/F2 命名、当前位置、后续阶段与修订方法；已同步共享关系冻结检验与增量成本。完整规则、局部关系更新、对弈与导师验收待确认，观察任务协议已按 0007 执行。

[增量计算对照](incremental-comparison/README.md) 复用十二份权重，在 2,496 个 train/dev 转移上比较单/双视角与全量/差量；[结果](incremental-comparison/results.md) 证明输出与恢复一致、首层运算下降，但当前 Python 完整路径仍慢约 3%～6%。不重新训练、不打开已观察 test，不作为新的特征质量或棋力证据。

[共享关系筛选](shared-relations/README.md) 保留扩大数据、两版各 24 次开发训练和统一权重修订。[首次保留测试](shared-relations/holdout-results.md) 在先冻结的数据、三组及九份权重上完成；共享主 CE 均值改善，相对容量对照的区间低于零，但相对基础 F1 仍含零，未满足共同收益条件。完整结果与复核随 Git 记录，test 不继续用于选择新候选。

[F1 开发闭环施工计划](f1-development/plan.md) 的四步已完成；[实际结果](f1-development/results.md) 保存 12 轮训练、基线、过拟合迹象和独立 CPU 验收，尚不是正式 F1/F2 对照实验。

[F2 开发比较](f2-development/README.md) 已完成三组模型、三个固定种子的九次短训练。[结果](f2-development/results.md) 保存混合预测指标、每局/捕获子集、覆盖与成本；[入门说明](f2-development/purpose.md) 解释两轮实验目的、学习过程和对照。当前没有可靠特征收益或棋力结论。

[有限数据适配施工与结果](data-adaptation/README.md) 保留最初两份分片的观察、规则/标签、棋子数量与分组分析。后续依据 0003 已采用外部规则开发口径并完成开发集；附件历史规则适用性与正式数据协议仍待确定。

[方案审查与讨论起点](plan-review.md) 记录当前规划在教师标签、输入状态、公平对照、数据分布与实施顺序上的缺口，属于待讨论建议，不是已确认的实验协议。

[实验设计候选路线与调查结论](design-options.md) 根据首批本地源码比较搜索评分、外部教师与对局结果路线，给出 F1/F2 容量对照示例、增量实现取舍、评价证据与后续资料缺口。标签、具体特征与正式协议仍待讨论确认，文中计算不是训练或性能实测。

[新资源对方向与实施顺序的影响](resource-impact.md) 根据全部资源索引，建议先核验现成数据适配，再决定监督路线；说明已有特征研究对贡献定位的影响，并列出下一阶段产物与前置条件。主线仍是不同特征设计比较，建议尚未成为执行或正式训练协议。

[研究问题与课题范围说明](research-questions.md) 直接回答 2026-11-29 的补充问题：棋力要求变化时的工作复用、完全求解声明的证据边界、已有强引擎下的研究价值，以及 NNUE 与 LLM/多模态训练的联系。用户已暂定特征比较主线，LLM 与多模态没有加入本项目范围。

论文目的确认后，先记录研究问题、假设、对照、指标、数据划分、预算与停止条件，再创建配置与运行入口。

新建或修订实验文档时，在正文开头标注记录/实验日期（`YYYY-MM-DD`）；跨日修订另加更新日期，保留原事件日期。实验起止时间仍以实际运行证据为准。已有目录和文件名可保持稳定；完整日期约定见 [项目开发约定](../../AGENTS.md)。

每次实际实验使用独立 ID，轻量记录放在 `docs/experiments/<experiment-id>/`，运行产物放在 `artifacts/runs/<experiment-id>/`。建议记录：

- 配置及代码版本，包括有无未提交修改。
- 规则、特征、数据与模型版本，以及来源与校验信息。
- 环境摘要、随机种子、预算、起止时间和恢复情况。
- 完整统计所需的指标、预测或对弈摘要。
- 观察、失败案例、限制以及产物位置。

上述记录结构是组织约定，具体文件格式随实验程序确定。正式结果应能追溯到实际运行，不能以选取少量有利案例替代完整统计。
