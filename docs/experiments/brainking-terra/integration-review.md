# BrainKing Terra训练与对弈接口集成只读复核

审查日期：2026-12-06。未修改或暂存主项目；未运行测试、训练、模型推理、比赛、数据重扫或注册表哈希。只读源码、配置及必要轻量旧比赛证据。

## 冻结前必须修正

### 1. 比赛准备的旧direct证据绑定必然不匹配

位置：src/jungle_nnue/brainking_terra_matches.py，prepare的sources第221～223行，以及extend_exclusions第178行。

prepare将旧direct来源绑定到docs/experiments/pt-relation-width/direct-run.json，但该文件是裁剪并补了original_result_path、original_result_sha256及精简audits的归档摘要，已经不是原始direct/result.json的逐字节副本。

实测：

- docs/.../direct-run.json SHA256：554c8cb35fdfdcc465146af4af4a8486a147a29fc1bc2876724755b1b3592e42
- direct-analysis.json.result_sha256：b0df3f22587ce63617ce0b43a67af362fe1f0978c26cc7407589359f8bc81165
- artifacts/runs/pt-relation-width/v1/direct/result.json SHA256：b0df3f22587ce63617ce0b43a67af362fe1f0978c26cc7407589359f8bc81165

extend_exclusions要求receipt.result_sha256等于sources.result.sha256，所以正式训练全部完成后的prepare会在此拒绝，无法生成新开局／正式比赛配置。修复建议：sources.direct.result直接绑定artifacts/runs/pt-relation-width/v1/direct/result.json，继续用已有docs/direct-analysis.json作为receipt。无需重跑旧比赛，也不应放宽hash检查。Misty归档副本与原matches逐字节相同，其来源无需类似替换。

### 2. 训练CLI默认配置路径不存在

位置：scripts/run_brainking_terra_study.py:11。

默认值是configs/experiments/brainking-terra-study-v1.json，但当前真实配置为configs/experiments/brainking-terra-v1.json；前者不存在。直接执行preflight/train/verify/analyze而不另给--protocol将失败。修复建议：默认值统一成brainking-terra-v1.json，与比赛CLI及实际配置一致。

## 本次接口与数学核对通过的部分

- 配置固定terrain、H128/H512、B50/B50C100、1729/1730/1731，共12新轨迹；每轨迹24,576 Adam更新，总294,912，15共同检查点、最早严格最小旧dev KL选择。6份旧C100三种子控制单独复用，不会被当作新训练。
- 导入manifest SHA及brainking split绑定、已有输入SHA绑定和loader接口一致。BrainKing实际49,987行的非空TRAIN身份／概率／权重校验接入；本次没有重新扫描这些标签。
- B50每批自然16＋BrainKing48；B50C100自然16＋BrainKing32＋NPZ16。每域独立种子／关联分量等权替换采样，loss不再次乘权；对应H128/H512使用相同条件／种子／池生成相同样本。两配方BrainKing的每步32条是48条流的前32条，自然流相同。旧C100控制自然质量0.75，新两配方0.25，analyze明确记录old_control_mass_differs，不能解释为只加BrainKing样本的因果干预。
- _packed / _source_rows / restart到c100000的映射正确，H实际传入RelationNetwork；后层32／32固定。检查点评分BrainKing／NPZ使用标签无关的固定整分量probe，所选模型最终评分使用全池，二者字段命名不同。
- verify核对新schema、12唯一轨迹、干净源码／协议SHA、历史控制精确一致、全部dev曲线和子力决策指标、最早选点、checkpoint／JSON／初始化／参数量／binding、每域所选和完整采样曝光、各域保存预测与有限便携前向。新增独立决策计算的子方WLD取负号转换至父方效用，与现有measure视角相符。
- analyze按H×B50/B50C100/C100形成六格，每格三种子；新旧各自原质量组合训练目标，宽度差方向512－128、配方差方向左－右正确。模型CSV包含18个新旧选点，曲线CSV保留reused标志，不混淆3种子平均与比赛seed1729。
- 比赛brainking_players／verified_brainking的schema、12轨迹、binding与receipt接口匹配训练输出；旧控制借verified_training正确取得H128/H512 C100各三份，总18份权重。实际student_names只有6份seed1729。
- direct_pairs共8组×两开局×换色=32盘；包含两组宽度、两组配方、四组新对旧C100。Misty为6学生×4档×两开局×换色=96盘。共同两层与1秒按时搜索分开；配方／宽度配对差是先列模型减后列模型，完整盘才计分。
- Misty新schema在run、模型装载、开局装载和probe三入口都有dispatch，未发现导入循环或漏分派；旧Misty分支保持原入口。
- 训练隔离公共前16半步与比赛开局排除前8半步保持分开；新比赛准备会在已导入历史排除表上追加上一轮36＋96盘已核验棋谱，旧direct来源修复后无需重放教师或旧实验。

结论：两项明确接口缺陷修正后，未发现需要改变模型、配方、选点或实验库存的集成问题。本次不是实际训练／比赛验收，不能把静态核对称为完整流程已执行。

## 主Agent后续修正与实际接口核对

2026-12-06：训练CLI默认路径已在55f2aed统一为brainking-terra-v1.json；旧direct来源已改为原始artifacts结果，不放宽回执SHA检查。实际extend_exclusions读取132份已核验棋谱成功，形成406,304个排除family。实际数据loader核对自然6,134／dev730／BrainKing49,987／C100100,000及六份旧C100权重通过。首次preflight因worktree根artifacts符号链接使Git将已跟踪README视作缺失，在执行计时更新前拒绝；已改为本地README及data/runs等子目录链接，干净树核对通过。以上接口修正未启动教师、训练或比赛。
