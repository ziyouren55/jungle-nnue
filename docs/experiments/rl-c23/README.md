# C23 复算说明

2026-12-20

解压后在包根目录执行以下命令。离线复算需要 Python 3.10 或以上，仅使用标准库。完整比赛逐着审计可能耗时数分钟。

```sh
python3 -B verify.py
python3 -B paired_score.py --selftest
```

先看 results.md 与 data.json。协议及运行身份见 protocol.json、manifest.json、freeze.json。STATE.json、NEXT.md 和 archive.json 是首轮空目录复算完成时的快照，包内 archive.json 对应本地 initial-audit 原件。补入解读与完整核验记录后再次独立解压复算。最终 ZIP 自身摘要见运行目录根部的 archive.json。完整运行目录见 RUN.md。累计时钟从实施开始，程序以独立 tmux 会话运行。执行偏差或待研究问题见 deferred.md。

- openings.json 逐池列出种子及走法。moves 字符串每两个字符一手，字符的 Unicode 码点减 33 得起格与终格，0 至 62 行优先。初始棋盘和精确规则在 jungle_nnue/engine/rules.py。family 为十进制种子，side 为左方执色，胜者使用物理正负。collection.jsonl 的 turns 依次给出实际首选、行棋方、原始评分、类型、最后完整深度、累计节点。拒绝失衡时只有首次搜索。admission.json 保留所有尝试、排除和终局。不同任务的正式原始记录保存在本地 raw 下。
- all、quiet_preferred 和 dev 每行依次为族、槽位、已走半回合、状态 ID、q、z、quiet。changes.jsonl 含同族槽位替换前后手数和原因，完整棋盘按谱还原。去重与分类使用同一纯规则实现。旧历史全集留在本地，仅把碰撞键和绑定摘要带入离线包。旧监督语料不可证明完全隔离。
- 每个模型的 config.json、curve.csv 和 result.json 记录末点、更新顺序摘要、诊断、首批预测与导出误差。局面标签固定，W/L/D 顺序，prob 为均值，predicted 为最大项频次，true 为真实比例。原生库、权重、每 64 步的检查点及优化器留本机。离线可重算首批样例损失，不依赖本机评估器；完整前向、搜索和权重验证在本地执行。
- main 和 standard 分开。每行赛谱和对应的五列计分表同序，comparison 的矩阵方向是 R3-H0 → R4-H0，同开局同种子同执色。每盘半和，族内四盘平均，区间按开局族自助重采样。配对表全部棋谱都提供，按 pair、family、seed、side 可检索任何改善和恶化案例。
