# 模型名称与对应关系

更新日期：2026-12-06。本文统一讨论和新报告中的名称，模型状态以对应实验的实际权重为准。

## 读法

结构名使用 `家族-表示方案-H宽度`，例如 **PT-Terra-H128**。没有表示变体时省略中间项，例如 `P-H128`、`F1-H512`。

- `P` 表示棋子位置（piece position）。
- `PT` 表示棋子位置加棋子关系。`T` 沿用皮卡鱼 threats 的命名，本项目包括异方与同方的几何关系；它不是 terrain 的缩写。
- `Terra` 是本项目约定的 **terrain（地形）简称**，对应代码 `mode=terrain`。英文正文仍写 terrain。
- `H128` 表示前层特征向量／主隐藏宽度为128，不表示输入只有128个特征，也不表示后续各层都宽128。

今后提及地形模型写 `PT-Terra-H128`，不单写“PT”“PT-T”或“最后一种PT”。仅说“加宽PT”也不足以区分完整关系与地形共享关系。

## 当前主要模型

| 统一结构名 | 中文称呼 | 旧称／代码对应 | 单模型参数 | 当前状态与入口 |
|---|---|---|---:|---|
| `F1-H64` | 小位置基线 | 小F1；1,008位置地址、单隐藏层 | 65,859 | 已训练；[数据规模对照](experiments/large-data/results.md) |
| `F1-H512` | 宽位置基线 | 宽F1；同F1输入、加宽单隐藏层 | 526,851 | 已训练；[Misty三种子对照](experiments/misty-scale/results.md) |
| `P-H128` | 位置迁移模型 | P；v2 `relations=none`／v3 `mode=none` | 136,291 | 已训练；[关系表示对照](experiments/pt-relation-optimization/results.md) |
| `PT-Full-H128` | 完整关系模型 | 完整PT／旧PT-H128；v2 `relations=both`／v3 `mode=full` | 3,742,819 | 已训练；[关系表示对照](experiments/pt-relation-optimization/results.md) |
| `PT-Dedup-H128` | 互反去重关系模型 | 互反去重PT；v3 `mode=dedup` | 2,488,931 | 已训练；[关系表示对照](experiments/pt-relation-optimization/results.md) |
| `PT-Dedup-H512` | 加宽互反去重关系模型 | v3 `mode=dedup, hidden=512` | 9,946,595 | 三档／三种子训练及互战／Misty已核验；[扩宽结果](experiments/pt-relation-width/results.md) |
| `PT-Relative-H128` | 相对位置共享关系模型 | 相对共享PT；v3 `mode=relative` | 250,979 | 已训练；[关系表示对照](experiments/pt-relation-optimization/results.md) |
| **`PT-Terra-H128`** | **地形共享关系模型** | 地形共享PT／PT-T-H128；v3 `mode=terrain` | **478,819** | 已训练；[一秒Misty对弈](experiments/pt-terrain-misty-1s/results.md) |
| `P-H3592` | 近参数位置迁移模型 | 0028中的CAP；位置输入，主宽度3,592 | 3,742,315 | 已训练；[0028结果](experiments/search-leaf-transfer/results.md) |
| `PT-Terra-H512` | 加宽地形共享关系模型 | v3 `mode=terrain, hidden=512` | 1,906,147 | 三档／三种子训练及互战／Misty已核验；[扩宽结果](experiments/pt-relation-width/results.md) |

F1与P虽然都使用位置输入，但视角、激活、上下文结合方式和后层不同，不能互称。完整PT与地形PT的差异是关系表示，名称中的H单独说明宽度。P／PT当前后续两层仍为32／32，单独把H改成512不会把后层也改成512。参数公式与编码见[迁移v2](specs/pikafish-transfer-v2.md)和[关系粒度v3](specs/pikafish-relations-v3.md)。

## 其他基线与历史家族

| 统一名称／命名方式 | 含义与旧称 | 说明 |
|---|---|---|
| `Prior-WLD` | 先验常量 | 无隐藏层，所有局面输出同一组概率 |
| `Handcrafted` | 项目手工评价 | 人工系数与规则，不是本地梯度训练网络 |
| `Context-Linear` | 仅上下文线性 | 17项直接输出胜／负／和，没有H宽度 |
| `Context-H64` | 仅上下文隐藏网络 | 棋盘输入屏蔽，实际可训练1,347参数 |
| `Exist-H64` | 动物存在性＋上下文 | 仅知道16种身份是否存在，实际可训练2,371参数 |
| `Exist-BoardOnly-H64` | 去上下文动物存在性 | 实际可训练1,283参数 |
| `F1-BoardOnly-H64` | 仅棋盘F1 | 上下文屏蔽，实际可训练64,771参数 |
| `F2-H64` | 位置＋被捕获旗标 | 130,371参数；不是F1-score指标 |
| `F1-CapShare-H64` | 位置＋共享捕获关系 | 74,051参数，与PT-Dedup的互反共享不同 |
| `F1-MatchedInit-H64` | 同动物初值F1 | 改初始化，不改变F1参数化 |
| `F1-PieceResidual-H64` | 动物共享向量＋位置修正 | 66,883参数，区别于同初值F1 |
| `F1-H72`／`F1-H128`／`F1-H2324` | 既有F1容量变体 | H均表示同一F1家族的隐藏宽度 |
| `CNN-Small-H64` | 本地小CNN | 22输入平面、两层卷积、H64后层、71,363参数；卷积通道数另见结构规范 |
| `PikaV1-<原条件ID>-H<宽度>` | 旧皮卡鱼迁移及稳定性／gain变体 | 保留原条件ID，并注明实验ID、tail宽度、专家头数与gain；不与当前P／PT混称 |
| `Dandelion-<版本/权重ID>` | 外部CNN教师／原生对手 | 不计作本地训练模型；对弈另注明root64等预算 |
| `Misty-<版本>-D1/D2/D4/T100` | 外部手工引擎的搜索设置 | D为其原生主深度，T100为100毫秒设置；不是四个训练网络 |

历史模型的逐层构成与出处见[模型结构教程](2026-12-04-model-architecture-guide.md)。旧条件ID、冻结配置、权重文件名及哈希继续作为原始证据；统一名称是可读别名，不改变它们的身份。

## 结构名怎样指向一份权重

`PT-Terra-H128`只指结构。指定一份训练权重时补充：**实验ID、数据档、训练种子、所选更新步**；正式清单同时保留模型路径、SHA-256、schema与完整spec。新报告首次提及使用统一名称，表格空间有限时可写中文简称，但须提供对应表。

当前刚进行一秒对弈的权重完整写作：

`PT-Terra-H128 / pt-relation-optimization-v1 / C100 / seed1729 / step18432`

对应权重为 `artifacts/runs/pt-relation-optimization/v1/training/terrain-C100-seed1729/model.json`，SHA-256为 `f6e4166e16cef268f12a1d09f1a0acc883c82fbb7a958578b14907a72ffd6209`。其他种子的选点和权重见[模型清单](experiments/pt-relation-optimization/models.csv)。

本实验N为6,134自然TRAIN局面；C10／C100分别在该池外加入同包10,000／100,000条CUDA教师重启标签。旧Mac的R10也是一万重启标签，但来源身份与训练配方另有记录，不改称C10。S／L是检查点选择的允许更新范围，不是新结构，也不必然产生不同权重。数据档缩写须与实验ID一起解释。

2026-12-06新增[brainking-terra-v1](experiments/brainking-terra/protocol.md)：B50表示原6,134条外加入本包经隔离的49,987条BrainKing自然历史标签，B50C100表示再加入既有100,000条重启标签；B50是本批五万包的固定简称，不把隔离的13条算作训练。具体名称如PT-Terra-H512-B50C100-seed1729，仍另绑定所选步数／哈希。两新组来源权重不同于旧C100，数据后缀不能脱离实验配方解释。 本批12条新训练及32互战／96Misty已[验收](experiments/brainking-terra/results.md)，保留PT-Terra-H128-B50C100紧凑候选和PT-Terra-H512-B50C100容量对照；具体权重见[模型清单](experiments/brainking-terra/models.csv)。

每手0.1秒或1秒属于**搜索配置**，不进入结构名。讨论比赛使用“PT-Terra-H128-C100，seed1729，每手1秒”，并链接正式报告，避免把增加思考时间说成重新训练。

## 当前地形模型的训练时间与加宽含义

2026-12-05的[关系表示实验](experiments/pt-relation-optimization/results.md)使用Mac arm64、CPU两线程、FP32、batch64，每轨迹24,576次Adam更新。C100地形三种子的单轨迹记录为：

| 种子 | 单轨迹耗时 | 保留权重的更新步 |
|---|---:|---:|
| 1729 | 48.34秒 | 18,432 |
| 1730 | 50.02秒 | 24,576 |
| 1731 | 51.53秒 | 24,576 |

这些时间来自各轨迹的`result.json`，包含随机初始化、抽样计划、完整训练、检查点评分、全池评分、导出与轨迹内前向核对；共享数据加载／特征编码在轨迹计时之外。三条合计约2.50分钟。完整五表示×三数据档×三种子的45条流程共50.43分钟，不能作为单个地形模型的训练耗时。seed1729虽保留18,432步权重，实际仍训练至24,576步，未单独记录到选点的纯训练用时。

仅将地形方案H128改为H512，输入地址仍3,684，后层仍32／32，参数由478,819变成1,906,147，约四倍。2026-12-06已完成[H512三档训练](experiments/pt-relation-width/training-results.md)：C100三个种子完整单轨迹为149.34／152.36／151.23秒，约为原对应H128的3.09／3.05／2.93倍；共享编码仍另计。Terra-H512一万档平均开发CE改善，十万档平均反而略退化。[互战与Misty](experiments/pt-relation-width/results.md)已完成：Terra-C100对自身H128为1胜3负，对Misty为6胜3和7负／46.875%，学生完成深度中位4半步；两新开局／seed1729，不从四倍参数或与旧异开局总分的比较推定宽度收益。
