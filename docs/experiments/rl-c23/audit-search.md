# C23 搜索调用审计

2026-12-20

采集和内赛共用 src/jungle_nnue/c23/jobs.py 的 play → search → engine。以 playground_simd.py 的 frozen_binding、evaluator、make_searcher 绑定原 H0 和 engine-v23/hash.so。新末点只替换 evaluator 的模型输入。native_tt_hash.py 的构建继承 search_simd_direct_den_acc_f64.cpp 和 search_direct_den_acc_f64.cpp，启用累加器、历史启发、直接兽穴和完整键哈希。每手独立调用，单线程，TT 50000，无探索。实测搜索身份和示例保存在 preflight.json。

| 内容 | 核对位置和结论 |
|---|---|
| 评价 | engine/native/search_f64.cpp 的 visit 第 626–652 行。先裁决，再检查兽穴扩展。普通叶使用 jungle_terra_acc_evaluate，行棋方 W 减 L，第三项是 D。子局取反回根。 |
| 扩展 | 第 631–641、740 行，己方或对方有直接入穴威胁时允许最多两层真实着法，正常枚举合法应对。统计见 turns.den。当前路径未发现单独的吃子静止搜索和回吃延伸。其他选择性实验宏没有在该配置开启。 |
| 裁判 | src/jungle_nnue/engine/rules.py 第 108–120、154–181 行与 C++ adjudicate、push。入穴、400 总半步、200 无吃子、无路可走按原顺序。吃子重置，重复本身不判和。合法着使用原规则，含水陆、兽穴、陷阱、跳河。 |
| 特殊值 | 第 50、627、891–892 行，10000 减距离，按胜负取正负，证明分单独映射；终局和为 0。无完整层或未知界不作为样本。已验证一步入穴为 9999。 |
| 精度与隔离 | 第 801–824、860–892、1071 行。直接兽穴路径全窗口，Stop 后只保留最后完成层。每次 C ABI 创建 Search，根内 TT 与历史不跨判局。新局无外部历史或教师，完整历史留在真实轨迹供裁判、重放。 |

本轮不修改搜索。高级宏代码的存在不代表运行中启用。没有逐叶追踪，实际触发次数依据引擎返回的计数。
