# J30 复盘与测速工具

此包依赖你已提供的 J30-E-B6-replays-20261223.zip。两个压缩包各自解压到独立目录。下列命令均在含 games、source、verify.py 的棋谱包根目录执行。将下例的 KIT、PROJECT 改为工具目录和本机 jungle-nnue 仓库根目录的绝对路径。工具不会修改仓库、原始模型或输入棋谱。仅使用已有权重做固定节点搜索，未包含训练、对局、在线服务和部署入口。

## 1　核验棋谱和战术

环境为 WSL/Linux、Python 3.11+、g++。仅验证三份入穴证明无需编译器或 NumPy。

```bash
KIT=/path/to/J30-kit
PROJECT=/path/to/jungle-nnue
python3 -B verify.py
python3 -B "$KIT/verify_proof.py"
python3 -B "$KIT/scan.py"
```

- comparison.csv 记录三个共同局面的不同走法。value 按行棋方视角记录，expected_reply 是学生主变第二手，actual_reply 是 Misty 实战应着。不同历史可能影响 Misty。
- tactics.csv 列出实战着之后对手可以在 9 个半步以内强制入穴、同根另有走法避开该界限的 12 处。actor 指落子者，result_student 始终为学生结果。Misty 的分数单位为 cp，学生为 v。alternatives_outside_11 只列出没有在 11 半步内被对方强制入穴的合法着，空白代表所有走法都能被限步入穴。没有判定这些候选最终能否守和或取胜。
- scan.py 用临时目录编译 den.cpp，借用原生规则生成走法。攻击方只需找到一着，防守方穷尽全部应对，以无阻挡的最短入穴步数为下界剪枝。只认入穴获胜，其他终局一律结束该证明。先扫 3,262 个非前缀半步，再对 12 个候选复查 11 半步。默认要求输出与 CSV 完全一致。加 --print 只打印结果。
- proof.txt.gz 是 3 棵攻击策略树的紧凑记录。verify_proof.py 使用棋谱包内另行实现的 Python 规则检查攻击着合法性、枚举防守、核对每条终端路径。proof.cpp 是生成器源码。在工具目录外编译，采用与 scan.py 相同的原生头文件路径和链接选项，将 three.txt 作为标准输入，输出文本可作为 verify_proof.py 的可选位置参数。缩写 031E1 表示 151000031 的 E-2521，038B61 表示 151000038 的 B6-2521，098R2 表示 151000098 的 R-2522。

## 2　同一权重测四种搜索实现

本节另需 NumPy。先在没有其他重负载的机器上运行，记录 CPU、编译器、供电条件与可用核心，尽可能固定到一个物理核心。进程顺序运行，计时使用引擎内部时钟。目标为验证工程实现和同根速度，不检验棋力。

```bash
python3 -B "$KIT/run_real.py" "$PROJECT" --nodes 8192 --reps 5 --out real-search-8192.json
```

targets.json 由先前复审包的 evidence/models.json 提取，含 H0、B6 两线、E 两线的原生 model.json 相对路径和摘要。run_real.py 检查这五份清单，bench.py 再核对 weights.f64、relations.u32。若版本不同，先检查权重身份。若需单独测试，以下命令只验证权重与自带清单的一致性。使用不同输出文件名，避免覆盖。

```bash
python3 -B "$KIT/bench.py" --model "$PROJECT/artifacts/runs/rl-j30-night/20261222-v1/fit/E-2521/native/model.json" --nodes 21194 --reps 5 --out e2521-search-21194.json
```

如需复现实验性模拟，在另一时段单独执行以下命令。未给 --model 时只会用合成权重。模拟的详细运行记录在 controlled.json。

```bash
python3 -B "$KIT/bench.py" --nodes 8192 --reps 5 --out repeat-proxy.json
```

- A 为原始混合增量实现。B0 保留父帧回溯，所有视角调用 full。B 只重算需要评价的当前帧。C 将安全列和重算列分组，连续向量化后在进后层前还原列顺序，额外占用约 14.4 MiB/权重。该原型没有优化额外内存，不能直接替换生产库。
- 程序用清单中的构建参数，去掉 -shared 以链接命令行驱动。在系统临时目录生成四份程序。每次打乱模型内的版本顺序和根顺序，先热身两根，统计其后 20 根。20 根为十份 E 对局各自的 E/B6 首次分歧位置及第 40 或 41 半步学生位置。每根独立使用原搜索，深度上限 24，TT 容量 50,000，固定节点无时限。此处测搜索，不回放 Misty。
- backend_mask_spans 为 SIMD 后端、可增量列数及连续段数。times 是各版本每轮的总秒数，median_nps 为总节点数除以总秒数的中位数，speedup 相对 A。per_root 依次是轮次、版本、根、节点数、秒数。signatures 对照完成深度、逐深度分值和主变、节点、评价及部分缓存统计。任一版本不一致会退出。测试通过只覆盖所测根与预算。
- 合成权重来自同一组二进制定点随机数。只修改了首层第 59 行中部分数值，使不同数量的列触发严格重算。第 59 行对应正方鼠占自家巢穴 d9，规则禁止，镜像后也不可达。脚本要求四种掩码的搜索签名也一致。真实权重之间不作跨权重相等断言。
- 实际落地时再用独立保留的根、两个节点预算、实际并发复测，核对双视角首层、输出、镜像、撤销和搜索结果。不要将这 20 根用于训练或正式选模型。需要回传的最小内容为真实运行生成的 JSON 与 CPU、并发和错误摘要，无需传回权重。
