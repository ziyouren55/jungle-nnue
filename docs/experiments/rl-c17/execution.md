# C17 匹配短训与内部对局执行

更新日期：2026-12-17。

遵循[冻结设计](short-train.md)。仅作单种子开发筛查。真实输入在临时目录完成两步试训，逐分支比较连续第二步与恢复第二步的损失及权重哈希。CPU 单线程确定性训练，每四步原子保存模型、Adam、随机数状态和损失。停止时保留最近检查点，原提交干净工作区相同命令续跑。每个分支仅导出第 24 步。使用 127 个无保护碰撞留出根核对原生和便携推理，逐次终局 Brier 与平均分布 Brier 分列。前者与此前校准指标定义相同，根集合存在一条差异。

在项目根运行，正式训练活动上限 600 秒。输出 artifacts/runs/rl-c17/fit-v1/。暂停可创建该目录下的 STOP 文件。

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=artifacts/envs/wsl-cuda-train/bin/python
$py -Bu -m jungle_nnue.c17_fit smoke
$py -Bu -m jungle_nnue.c17_fit run
```

## 2026-12-17 内部赛修订

1d43f96 的 internal-v1 沿用采集防泄漏名单，预留开局命中自身，384 盘全部无效。原件保留，不看胜负选方案。internal-v2 从旧历史与逐盘记录重建，加入 C15、C16 后与 48 族预留键取并集，要求精确还原采集名单。实际评测只保留真实历史，再加入 C17 全部轨迹，真实重叠仍整族排除。扣除首次 137 秒，剩余活动上限 2263 秒。保持原六组配对、换色、节点、顺序和补位规则，重新运行，完成后独立复核。
