# J31 G1 双线 Mac M4 启动包交接

实验日期　2026-12-24

## 已验证的范围

在 WSL 原始工作区执行[外部任务入口](../../external-reviews/attachments/2026-12-24-j31-m4/00-START.md)。输入为 J30 G1 的两条 PT-Terra-H512 模型线，G1-2521 来自 R2-2421，G1-2522 来自 R2-2422。使用 LOCAL 双视角栈，首层 INT16、累加 INT32，后层保留 Float64。每手 8,192 节点，直接入穴延伸 2 半步，TT 50,000。没有改正式模型、搜索默认值或训练池。

主机核查了修改、未跟踪及忽略文件。12 份原生源码在 Git 内，10 份模型载荷及清单全部被忽略，7 个主机模块中有 3 个在打包当时未跟踪。29 项均与本地 J30 快照内容一致，12 个源码和 10 个模型文件均匹配外部冻结摘要。旧实验运行标识为 `401313e789470f6435b27719432f2ce1cf8920688167d0332b839bcd0cdd3e08`，隔离源码版本为 `cbad82409b95a72e8417f22eee227ca02ce028ee`。生成时未依赖 Mac 仓库或现有提交列表。

主机在隔离副本应用两层补丁，接入 ARM NEON 行操作分派。AVX2 和强制标量各核验 312 个根、8 组双视角首层和与 12 次诊断搜索。两个后端的差异表为空。4 盘基准棋谱共 1,055 次搜索的非计时字段与原始 LOCAL-1 对应记录一致，独立规则重演通过。

`go.py prepare` 已输出 TRANSFER TO MAC。实际 ZIP 重新解包至临时目录后，使用隔离 Python、禁用站点包、空白 HOME、无项目路径，重新编译标量程序并验证两个模型各一根的搜索签名。37 个清单成员加清单本身及两个队列文件，共 40 项。Mac 真机的系统、工具链、NEON 后端、数值和持续负载尚待实测。

## 只向设备所有者交付的文件

本机目录为 `artifacts/runs/rl-j31-m4/20261224-g1-a/`。仅将 `issue/G1-M4-start.zip` 发往自己的 Mac，5,642,017 字节，包含真实权重。不得把此 ZIP 放入 Git 或对外审阅包。内部 host 目录的中间压缩包缺少首批队列。身份与校验凭据见 issue/detached-check.json、host/release.json 和 dispatch-check.json。

|项目|SHA-256|
|---|---|
|启动包|7c19af39cda92f642c2f547c72fa1735e766a374494d3b09fdce01aaf461500c|
|发布清单|b0fe26af1eb6c364df3e82c8c311ea19078430a02ddb336e53d57288c016accc|
|候选队列|ba867aea9c6f0068f8b66ca2675d26b078caa6700e7af8859725943c7072d405|

首批种子 310401。核对本机未发现旧发单后预留 3104010001 至 3104010064 共 64 个开局族、512 个归一键。主机按历史保护集与 J30 完整轨迹重新生成清单，和压缩包逐项核对。脚本 scripts/j31/ledger.py 用单笔 SQLite 事务登记在批目录上级的 issues.sqlite3。首次新增 64，重复登记新增 0，异批同号或重复键会回滚。登记不代表已接收数据。

## 操作与回收

在 Mac 使用独立新目录，校验后解压并查看 G1-Mac/MAC.md。需要原生 arm64、Python 3.10 以上和 Apple 命令行开发工具，建议空余 5 GiB 以上。进入 G1-Mac 后运行一次，恢复也使用同一命令。

```bash
python3 -E -s -S -B start.py --out "$HOME/J31-M4-g1-a" --workers 2 4
```

按设备实际结果选择并发。先比较同一 16 个历史族的两档重放，再生成 64 个新候选族共 128 次尝试。Mac 回传 M4-return.zip 和终端 SHA-256。回到 WSL 后核对文件摘要，按[生产和回收说明](../../external-reviews/attachments/2026-12-24-j31-m4/01-PRODUCTION.md)在原目录执行。

```bash
export PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
PY="$PWD/artifacts/envs/wsl-cuda-train/bin/python"
RUN="$PWD/artifacts/runs/rl-j31-m4/20261224-g1-a"
"$PY" -B "$HOME/J31-M4-20261224/go.py" review --run "$RUN" --returned "$HOME/M4-return.zip"
```

回执到达后还需用 WSL 的 LOCAL 重搜候选前 8 族，验证准入、暂停恢复、重复回传和异常隔离。试产数据保持隔离。未来发新批次时，先补充本次 WSL 研究的预留和轨迹保护键，再登记新种子。不得重复派发本批。
