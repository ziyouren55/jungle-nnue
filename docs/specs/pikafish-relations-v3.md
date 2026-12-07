# PT关系粒度 v3

更新日期：2026-12-06。状态：编码、数值核心、导出和搜索适配已实现；正式三档45轨迹、交叉熵复算及48盘共同两层对弈均已完成核验，见[结果](../experiments/pt-relation-optimization/results.md)。

沿用[固定v2规则与网络](pikafish-transfer-v2.md)，新增独立版本的表示，旧v2词表、spec和导出仍可加载。P固定1008行，H、镜像、乘积、17上下文、32／32后层及W/L/D顺序不变。

[统一模型名称](../model-names.md)将none／full／dedup／relative／terrain分别称为P-H128／PT-Full-H128／PT-Dedup-H128／PT-Relative-H128／PT-Terra-H128；H按实际spec填写。Terra是terrain的可读简称，代码mode和冻结证据ID继续沿用原值。

## 编码合同

spec只含hidden（2～8192偶数）、mode和mirror布尔。mode为none／full／dedup／relative／terrain。v3 feature schema为jungle-pikafish-relation-granularity-context-v3，model schema为jungle-pikafish-relation-granularity-float-json-v3；旧v2加载器拒绝v3文档。

原有关系键为(s,r,x,t,q,y)：两端所属方、动物和绝对格子。reverse交换完整两端；仅当反向键存在于冻结完整词表时，canonical取两向键字典序较小者，否则保留单向键。动态必须保持互反闭包；互反组仅加一次。

- full保留原28,176条有向关系，none不使用关系；这两种模式的实际活跃ID及同seed权重与v2对应模式一致。
- dedup使用canonical，T18,380（异方9,684／同方8,696）。
- relative先canonical，键为(s,r,t,q,mutual,dx,dy)，保留有符号方向；T896（568／328）。
- terrain在relative后加入源／目标地形water、den、trap、land，以及目标为源方陷阱／源为目标方陷阱两个标志；T2,676（1,340／1,336）。

每个视角先整盘镜像规范化，第二视角换色纵翻后独立规范化；P与T使用同一规范棋盘。共享后若不同canonical关系产生同一活跃ID则拒绝，不能用set隐藏碰撞。P前缀、合法ID0和mask、终局优先及静态终局候选地址不变。

词表按键排序编号，hash payload包含静态v3 schema、mode、v2完整词表SHA、几何schema、key_rule以及keys；保存完整old_to_new映射。审查工具的review_keys_sha256不是此正式hash。导出携带encoding合同、spec、维数、词表hash、数值、W/L/D类别与来源；加载严格核对并拒绝版本／维度／模式／非有限值混用。

## 数值和折叠

RelationNetwork继承既有数值核心；P／偏置／后层按同seed一致初始化，新增T置零但可更新。RelationCPU使用独立标准库前向，NumPy前向与Torch对照；RelationFastEvaluator只改变编码和加载版本，复用既有搜索评分计算。

旧full权重只读折叠：P保持，所有旧T向量按old_to_new求和，复制偏置和后层。fold_full不转换优化器，不取平均或预裁剪，不覆盖源权重。数学前向函数类不变，浮点求和误差须报告；重训的有效更新尺度／Adam状态不等价。

## 验证与实验

四项独立风险测试覆盖v2 ID／初值与参数数、非零FP32／FP64双视角折叠、空间共享／地形差异及镜像、梯度／恢复／独立前向／快路径／版本拒绝。静态完整枚举和真实旧检查点小批量折叠另记在三档实验的preflight，避免把大量组合变成默认单测。

三档实验按独立冻结协议完成：全部45轨迹各24,576更新，675曲线点／1,958,880行所选预测复算通过；48盘的12,084实际半步／24,120主变半步独立核验通过。共享表示在十万档获得开发拟合改善，原始／一万仍P较低，详见结果的边界说明。随后[十万三模型Misty48盘](../experiments/pt-relations-misty/results.md)全部核验，地形共享菜单得分25%、P15.625%、完整PT12.5%，仅两开局／单种子有限观察。当前只有浮点研究实现，无原生SIMD、量化或增量部署收益声明。
