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
