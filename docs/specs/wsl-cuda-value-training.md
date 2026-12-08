# WSL 的 CPU / CUDA 价值网络训练

更新日期：2026-12-07。

使用 F1 稀疏模型或 [PT 关系粒度 v3](pikafish-relations-v3.md)模型，共同输出当前行棋方的胜、负、和概率。CPU 负责来源校验、分量分组、特征和采样顺序。一次更新将该批特征、标签和权重放到指定设备。GPU 设备不可用时，CUDA 入口报错。现有 CPU 实验和 KataGo 教师程序仍有独立入口。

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

`checkpoint.pt` 保存模型、Adam 状态、采样器和已完成步数。恢复使用 `--resume` 指向旧文件，保持配置、数据、设备和冻结代码一致，指定包含已完成步数的新目标和新输出目录。若只想用相同结构的旧权重开始一个新训练任务，使用 `--warm-start`，该方式重新初始化优化器。`model.json` 按模型家族导出，F1 使用 `CPUModel`，PT 使用 `RelationCPU`。独立 CPU 输出与在训模型的概率差检查使用 `1e-5`。

强化学习可以复用 `ValueLearner.train_batch`。它接受已编码局面、当前行棋方 W/L/D 和样本权重。未来由独立的自博弈与回放模块生成这些批次。若增加走法策略头，再扩充模型和损失。监督数据与自博弈样本各自保存来源、目标和角色。单卡可分时做监督更新、自博弈推理及教师标注。

## 本机验收

在 clean `3f622cc` 冻结检出中使用真实 BrainKing 教师标签。全部五万条按整分量分为训练44,970条和开发5,030条，游戏 ID、分量和棋盘镜像族均无交集。验收使用其中4,096训练条和512开发条。CPU 和 RTX 4070 Laptop CUDA 在同一初始权重、采样种子、每批256条、同512次更新下，训练阶段分别5.471秒和1.797秒，CUDA约快3.04倍。包含数据准备、验证、导出的完整命令分别11.443秒和8.131秒。CUDA 初始概率与 CPU 最大差8.94e−8，CUDA 导出的独立 CPU 复算最大差1.01e−7。256步恢复到512步的权重、Adam状态、采样状态和保存预测与连续512步完全一致。以上仅验证流程和速度。正式训练与自博弈留给后续独立实验。详见[机器证据](../experiments/2026-12-06-wsl-cuda-value-smoke.json)。

## BrainKing 三个 PT 模型试跑

三个试跑配置分别使用 PT-Terra-H128、PT-Terra-H512 和 PT-Dedup-H512，采用同一种子 1729、同一训练／开发分量子集、FP32、每批 64 条和 Adam 0.001。数据来自第二批标签合并之后的 BrainKing 清单。每次从该包的 94,970 训练条和 5,030 开发条中按整分量选择 4,096／512 条，用于验证 I/O、更新、恢复和导出。试跑权重只用于检验接口。

2026-12-07 在干净检出 `a1eaf2b` 完成三个模型各 128 步的 CPU 验收。便携模型复算最大误差 1.41e−7。两两换色的搜索烟测独立核验了 24 个实际半步、48 个主变半步及另三次优化搜索探针。普通 WSL 随后在 RTX 4070 Laptop GPU 上完成同一配置的三个 128 步 CUDA 试跑，三个便携模型复算最大误差 1.15e−7。PT-Terra-H128 分别在 CPU 和 CUDA 上通过 64→128 步恢复核对，权重、Adam、采样器和预测均与各自连续运行完全一致。各模型的 CUDA 导出还与本地 Linux Misty 完成换色短段和完整棋谱重放。训练产物保存在 `artifacts/runs/wsl-pt-value-pilot/2026-12-07-v1/`，Misty 核验见[原生接口说明](native-misty.md#linuxwsl-验收)。

从主仓库根目录执行下面的三模型 CUDA 试跑。示例引用本机为试跑准备的干净检出，重复试跑使用新的输出目录。

```sh
repo_root="$PWD"
training_python="$repo_root/artifacts/envs/wsl-cuda-train/bin/python"
manifest="$repo_root/artifacts/data/brainking-50k/2026-12-07/combined-training-100k-v1/manifest.json"
trial_output="$repo_root/artifacts/runs/wsl-pt-value-pilot/cuda-$(date +%Y%m%d-%H%M%S)"
(
  cd "$repo_root/artifacts/worktrees/brainking-pt-value-pilot" || exit
  for model in terra-h128 terra-h512 dedup-h512; do
    "$training_python" -B scripts/train_value.py \
      --config "configs/training/pt-$model-wsl-pilot-v1.json" \
      --manifest "$manifest" --device cuda:0 --steps 128 \
      --output "$trial_output/$model" || exit
  done
)
```

## BrainKing 与 NPZ 重启标签混合训练

WSL 对照读取 BrainKing 94,970 条训练样本、原有 5,030 条开发样本，以及从旧 12.63 GB 包提取并已完成 CUDA 教师评分的 100,000 条 NPZ 重启标签。`prepare_brainking_restart_training.py` 核对标签批次清单、固定教师和对局/关联分量身份，扫描 NPZ 与 BrainKing 观察图的棋盘镜像族重叠。若某个 NPZ 分量命中 BrainKing，就隔离整个 NPZ 分量。实际两域零重叠，开发文件与纯 BrainKing 版本逐字节一致。

在干净检出 `d3e44bc` 使用 `configs/training/pt-*-wsl-mixed-v1.json`。三个模型沿用纯 BrainKing 组的结构、种子、每批 64 条、24,576 次更新及 15 个开发检查点。每批 48 条 BrainKing 与 16 条 NPZ，各域内部按关联分量等权。该对照检验以四分之一 NPZ 更新替代同数 BrainKing 更新的效果，样本来源和配额一起改变。混合清单位于 `artifacts/data/brainking-npz-mixed/2026-12-07-v1/manifest.json`，训练和核验位于 `artifacts/runs/wsl-pt-value-mixed/20261207-mixed-v1/`。

三组于 2026-12-07 完成，三份选中权重已在同一 5,030 条开发集上独立复算。该目录下的 `verification.json` 绑定权重和开发集结果，`match-plan.json` 保存两份独立核验的新开局和 12 盘纯／混合同架构互战、96 盘 Misty 的正式赛程。`match-readiness.json` 保存四盘接口检查，均不计入正式成绩。正式 108 盘已经跑完并核验，结果见[项目状态](../status.md#2026-12-07-wsl-纯版与混合版正式对弈)和 `artifacts/runs/wsl-pt-match/20261207-v1/summary.json`。

正式互战前需要冻结全量训练配置、选点规则及三份最终权重和哈希，为本轮训练历史制作开局排除表，并为三种配对生成同开局换色的赛程。加入 Mac 旧模型作对照时，还需取得对应的便携权重文件并核对已记录哈希。加入 Misty 时，赛程需要绑定 Linux 原生二进制，并在正式开局上运行合法着对照。旧 Mac 实验的赛程绑定其数据、权重和二进制，新实验需要单独的赛程配置。

## BrainKing 三模型全量训练

本轮对照 PT-Terra-H128、PT-Terra-H512 和 PT-Dedup-H512。三个模型分别从头训练，使用同一份 BrainKing 94,970 条训练集和 5,030 条开发集、种子 1729、FP32、每批 64 条和 Adam 0.001。沿用 Mac 的 24,576 次更新和 15 个开发检查点。三个模型使用相同的行抽样顺序，按训练分量等权加权。开发集按分量等权计算交叉熵，选择最低且最早的预定检查点。固定开发标签下，这与按 KL 选择等价。`model.json` 按完整训练末点导出，`selected-model.json` 是对弈使用的开发选点权重。`result.json` 保留开发曲线、两个导出的身份和核验误差。续跑的 `checkpoint.pt` 保存已观察曲线、当前最优和末点优化器状态。

2026-12-07 三个模型均在 RTX 4070 上用全量输入完成至第 192 步的预检，评估并核对第 0、96、192 步及两份模型导出。三个模型峰值 CUDA 张量占用分别约 77、110、256 MiB。按实测训练段线性估算，三份 24,576 步训练串行共约 20 分钟，建议预留 30 分钟。预检产物在 `artifacts/runs/wsl-pt-value-full-preflight/2026-12-07-v1/`，正式运行从头初始化。

本机冻结检出为 `artifacts/worktrees/brainking-pt-value-full`（`b74a456`）。下面的命令依次启动三个全量配置。需要控制墙钟时，可在整个命令外使用 `timeout --signal=INT`。若被中断，从对应 `checkpoint.pt` 恢复到 24,576 步，恢复段使用新输出目录。

```sh
repo_root="$PWD"
training_python="$repo_root/artifacts/envs/wsl-cuda-train/bin/python"
manifest="$repo_root/artifacts/data/brainking-50k/2026-12-07/combined-training-100k-v1/manifest.json"
run_output="$repo_root/artifacts/runs/wsl-pt-value-full/$(date +%Y%m%d-%H%M%S)"
(
  cd "$repo_root/artifacts/worktrees/brainking-pt-value-full" || exit
  for model in terra-h128 terra-h512 dedup-h512; do
    "$training_python" -B scripts/train_value.py \
      --config "configs/training/pt-$model-wsl-full-v1.json" \
      --manifest "$manifest" --device cuda:0 --steps 24576 \
      --output "$run_output/$model" || exit
  done
)
```
