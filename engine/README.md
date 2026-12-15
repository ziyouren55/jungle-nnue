# 引擎目录

更新日期：2026-12-16。

目前[引擎 E0/E1a](../docs/experiments/engine-search-v1/results.md)与[E1b 原生全量评价](../docs/experiments/engine-search-v1/e1b-results.md)已完成并归档主目录。`native/terra_f64.cpp` 提供常驻 Float64 评价，现有 Python 搜索和正式默认路径保持原版。[下一轮 E2a](../docs/experiments/engine-search-v1/tasks.md)建设整根原生搜索；增量和量化继续分轮验收。下方桥接与规则入口说明保留历史截点。

Python规则基准已建立于 [src/jungle_nnue/engine](../src/jungle_nnue/engine/)，完整状态、走子/撤销、日志与来源上下文见 [0015](../docs/decisions/0015-rules-search-baseline.md)。共同搜索与冻结模型接入已建立，24局预定诊断与独立复核已完成，实际状态见 [项目状态](../docs/status.md)。

本目录新增[teacher_bridge.cpp](teacher_bridge.cpp)，在不可变KataGomo源码上构建完整状态/两阶段NN和MCTS桥；原生加载/14状态验证已完成，见[0018](../docs/experiments/teacher-interface/results.md)。构建与运行由scripts/run_teacher_interface.py提供，目前仅Mac OpenCL已验证。它是外部教师适配器；本项目NNUE原生推理/搜索、量化与增量加速仍待实现。

规则与编码依据统一维护在 [docs/specs](../docs/specs/README.md)，避免两端各自定义不一致的棋子、坐标和特征语义。
