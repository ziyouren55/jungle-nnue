# 原生 NNUE 评价

更新日期：2026-12-15。

`terra_f64.cpp` 是项目自编的 C++17 全量 PT-Terra-H512 评价器，未复制第三方源码。模型和数值契约见[原生规范](../../docs/specs/native-terra.md)。Python 接口负责校验导出与模型身份，常驻 C ABI 负责双视角特征和前向；现有 Python 搜索继续调用评价函数。

本轮先验证 Float64 标量实现，默认路径不变。生产搜索、增量、SIMD 与量化按[引擎升级指南](../../docs/experiments/engine-search-v1/guide.md)逐轮安排。共享库和二进制模型写入 `artifacts/`，各平台重建。
