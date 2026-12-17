# V2-1 同权重实战筛查

实验日期：2026-12-17。更新日期：2026-12-17。

固定 PT-Terra-H512 M1，old 为冻结 SIMD v2，new 为[组合候选](v2-vector-results.md)。旧场测配置继承 v2-field.json，改开局种子 74180000、备用族 12。16 族各 16 半步开局，双方换色。主对照为 new 对 old，另各对 Misty-T100 与 Dandelion D10，合计 160 有效盘。原生均 100ms；D10 为每阶段 10 访问，三进程共享 GPU，不能视为等时。

屏蔽 C14 评估禁用集及其比赛、上轮 V2 场测轨迹。从第 9 半步起检查碰撞，任一盘碰撞则整族排除，依序补充。独立回放全部对局，核对模型、主变、教师请求与应答。按族重采样 20000 次，种子 74160，胜 1 和 0.5 负 0。主对照 95% 区间下沿超过 50% 才认为本次支持直接优势。两外部对手分别报告配对差，不合并。仅作开发筛查，不自动更换默认库。

仓库根目录执行 bash scripts/engine_v2_vector_field.sh，参数 start、status、pause、resume、verify。暂停保留完整局，同一干净提交下恢复。验证通过后运行 PYTHONPATH=src artifacts/envs/wsl-cuda-train/bin/python -B scripts/summarize_engine_v2.py --vector。
