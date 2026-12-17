# M1 新旧引擎时间预算小测

实验日期：2026-12-17。更新日期：2026-12-17。

固定 M1，沿用 V2-1 实战的冻结库 old 和组合库 new。严格 100 盘，无补赛。为比较用时主动复用历史开局，按原接受列表顺序取样，不用于训练或正式晋级。

- Dandelion D10 固定每阶段 10 访问，三进程共享 GPU，取 v2-vector-field-v1 前 4 族，双方轮换黑白。两引擎各 100、350、500、1000ms 四档，每格 8 盘，共 64 盘。轮换开局与档位。记录从请求到应答校验完成的实际时间，不能视作纯 GPU 推理时间。
- Misty-T100 固定 100ms。v2-baseline-v1、v2-field-v1、v2-vector-field-v1 各取前 3 族换色，新旧各 100ms，每格 6 盘，共 36 盘。均为历史子集，小样本仅观察趋势。
- 每盘独立保存，完整复核后报告胜和负、胜加半和得分率、逐手调用均值与中位数、节点、完整层数。使用 bash scripts/engine_v2_time.sh，参数 start、status、pause、resume、verify。冻结提交干净工作区运行，未完成局从开局重跑。输出 artifacts/runs/engine-search/v2-time-sweep-v1/。
