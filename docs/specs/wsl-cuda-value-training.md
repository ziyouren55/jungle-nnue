# WSL 的 CPU / CUDA 价值网络训练

更新日期：2026-12-06。

使用已有的 F1 稀疏模型和当前行棋方胜、负、和三个输出。CPU 负责来源校验、组件分组、特征和采样顺序。一次更新将该批特征、标签和权重放到指定设备。GPU 设备不可用时，CUDA 入口报错。现有 CPU 实验和 KataGo 教师程序仍有独立入口。

## WSL 训练环境

在主仓库根目录运行以下命令。训练环境使用系统 Python 3.12 创建，旧 `.venv` 继续给已构建的 KataGo 教师使用。两者使用同一个 WSL 驱动，库安装到各自的目录。

```sh
/usr/bin/python3.12 -m venv --without-pip artifacts/envs/wsl-cuda-train
/usr/bin/python3 -m pip --isolated --python artifacts/envs/wsl-cuda-train install \
  --index-url https://download.pytorch.org/whl/cu128 'torch==2.11.0+cu128'
/usr/bin/python3 -m pip --isolated --python artifacts/envs/wsl-cuda-train install \
  --index-url https://pypi.org/simple 'numpy==2.5.5' 'pip==24.0'
```

本机已安装的完整依赖版本记录在 [WSL CUDA 训练依赖](../../configs/environments/wsl-cuda-cu128.requirements.txt)。复建已验收版本时，可将两次安装合成一次，使用官方 PyTorch CUDA 12.8 索引及 PyPI，按该文件安装。

在 GPU 可访问的 WSL 终端验证 CUDA。模型训练需要真实执行更新，单独看到 `nvidia-smi` 或 `True` 只能验证设备访问。

```sh
artifacts/envs/wsl-cuda-train/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
```

## 标签准备

先按 [BrainKing 训练材料准备说明](brainking-value-audit.md#从标签导出准备独立训练材料)生成 train/dev 文件和 `manifest.json`。训练入口按清单核对样本文件，读取目标并按分量计算权重。

## 训练和恢复

从包含训练代码和配置的干净冻结检出启动。`train_value.py` 接收标准教师 train/dev 清单，设备选择包括 `cpu` 和 `cuda:0`。验收配置使用 F1-H512、FP32、每批 256 条及整分量子集。开发集始终来自清单指定的独立分量。以下示例从已有验收检出的主仓库根目录开始。

```sh
training_python="$PWD/artifacts/envs/wsl-cuda-train/bin/python"
cd artifacts/worktrees/brainking-gpu-training
"$training_python" -B scripts/train_value.py \
  --config configs/training/f1-value-wsl-cuda-smoke-v1.json \
  --manifest artifacts/data/brainking-50k/2026-12-06/standalone-training-v1/manifest.json \
  --device cuda:0 --steps 512 --output artifacts/runs/wsl-cuda-value/example
```

`checkpoint.pt` 保存模型、Adam 状态、采样器和已完成步数。恢复使用 `--resume` 指向旧文件，保持配置、数据、设备和冻结代码一致，指定包含已完成步数的新目标和新输出目录。若只想用旧权重开始一个新训练任务，使用 `--warm-start`，该方式重新初始化优化器。每个运行还保存可由现有 `CPUModel` 读取的 `model.json`。独立 CPU 输出与在训模型的概率差检查使用 `1e-5`。

强化学习可以复用 `ValueLearner.train_batch`。它接受已编码局面、当前行棋方 W/L/D 和样本权重。未来由独立的自博弈与回放模块生成这些批次。若增加走法策略头，再扩充模型和损失。监督数据与自博弈样本各自保存来源、目标和角色。单卡可分时做监督更新、自博弈推理及教师标注。

## 本机验收

在 clean `3f622cc` 冻结检出中使用真实 BrainKing 教师标签。全部五万条按整分量分为训练44,970条和开发5,030条，游戏 ID、分量和棋盘镜像族均无交集。验收使用其中4,096训练条和512开发条。CPU 和 RTX 4070 Laptop CUDA 在同一初始权重、采样种子、每批256条、同512次更新下，训练阶段分别5.471秒和1.797秒，CUDA约快3.04倍。包含数据准备、验证、导出的完整命令分别11.443秒和8.131秒。CUDA 初始概率与 CPU 最大差8.94e−8，CUDA 导出的独立 CPU 复算最大差1.01e−7。256步恢复到512步的权重、Adam状态、采样状态和保存预测与连续512步完全一致。以上仅验证流程和速度。正式训练与自博弈留给后续独立实验。详见[机器证据](../experiments/2026-12-06-wsl-cuda-value-smoke.json)。
