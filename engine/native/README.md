# 原生 NNUE 评价

更新日期：2026-12-16。

`terra_f64.cpp` 是项目自编的 C++17 全量 PT-Terra-H512 评价器，未复制第三方源码。模型和数值契约见[原生规范](../../docs/specs/native-terra.md)。Python 接口负责校验导出与模型身份，常驻 C ABI 负责双视角特征和前向；现有 Python 搜索继续调用评价函数。

Float64 标量实现已通过[E1b 实验验收](../../docs/experiments/engine-search-v1/e1b-results.md)，默认路径保持原版。下一轮 E2a 整根原生搜索，增量、SIMD 与量化按[引擎升级指南](../../docs/experiments/engine-search-v1/guide.md)逐轮安排。共享库和二进制模型写入 `artifacts/`，各平台重建。
