# BrainKing 候选采集器

更新日期：2026-12-07。

项目维护入口为 [collect_brainking.py](../scripts/collect_brainking.py)，逻辑位于 [data/brainking_collector.py](../src/jungle_nnue/data/brainking_collector.py)。首次迁入保存另一终端的1.2.0版本，2026-12-05整合Windows的玩家索引与直接下载改动为1.4.1。1.5.0新增 `collect`，在同一次运行内逐页发现并下载棋谱。当前版本1.5.1将 `collect` 的单次请求上限提高到3,000。

按用户2026-12-04的明确要求，1.4.1移除robots请求、解析和下载前检查，直接请求已发现的棋谱URL。请求间隔下限10秒、预算上限1000、HTTPS验证、HTTP错误停止和SQLite续跑保留。授权文件仍可选，提供时约束其请求预算和ID范围；普通下载无需该文件。新在线候选acquisition为online_download。现行包内文件按项目LF换行保存，旧运行证据中的附件哈希表示当时实际源码，不随迁移改写。

1.4.0新增公开Jungle评级分页、玩家ID及个人页种子导出、玩家／年份／对局参与证据、优先高产玩家的索引调度，以及计数匹配后的coverage_deferred与显式恢复。计数匹配只是覆盖启发，不是穷尽证明。原SQLite表和完成记录保留；新表按需创建，使用同一输出目录续跑。

来源为用户提供的 [2026-12-03 原始附件](external-reviews/attachments/2026-12-03-data-labeling/README.md)，作者与程序许可未注明。原件恢复为归档清单的 21,223 字节，SHA-256 为 `18f568ce3398cbe069a196f1ae28df29eb580fcb6fb65111c8fd31b885ed490e`。首次迁入的1.2.0维护版为 28,439 字节，SHA-256 为 `4092a79be0f98718052565ba3c9996637dd097b41005166a5c8254954dd9c7c2`。历史报告中的附件命令仍表示当时的入口；今后用薄脚本维护运行。

## 新设备与续跑

2026-12-05的 [20份来源抽查](experiments/2026-12-05-brainking-sample-inspection.md)确认现有结束提示遗漏协议和棋、另一种和棋表达及吃光棋子，且未保存胜负方；两个长局与项目400／200计步规则冲突。本次只保存证据与待办，没有修正解析器或启动标签生产，网站结束与项目棋盘终局仍须分开。

从主项目根目录运行，使用 Python 3.10 以上版本和标准库：

```sh
python3 -B scripts/collect_brainking.py --version
python3 -B scripts/collect_brainking.py --help
python3 -B scripts/collect_brainking.py --output artifacts/data/brainking status
```

已有采集任务须将示例输出路径替换成原先的输出目录；SQLite、raw、candidates、events 等都沿用该目录。跨设备续跑时，先结束原采集进程，再复制整个输出目录。不要同时运行多个进程写同一目录，也不要仅复制候选 JSONL 后当作采集数据库续跑。程序默认输出为 `brainking-data`，日常命令应显式指定 Git 忽略的 `artifacts/` 路径。

原命令的全局参数仍放在子命令之前，子命令参数保持原样，只替换脚本入口。状态和本地导入／索引延后命令不联网；discover与非dry-run的download保留HTTPS、HTTP错误处理及请求预算，现行版本不检查robots。

## 一条命令逐页发现和下载

```sh
python3 -B scripts/collect_brainking.py \
  --output artifacts/data/brainking-win --delay 10 --max-requests 2000 \
  collect
```

`collect` 先处理上次留下的待下载 ID，再逐页扫索引。每页新发现的 ID 写入 SQLite 后立即尝试下载，然后继续下一页。索引页、棋谱页和网络重试共用请求预算及间隔。终端中的 `[index]` 显示索引进度，`[game]` 显示已保存的棋谱。这批用完 2,000 次请求或无待处理任务时结束。用同一输出目录再次运行即可续跑。需要把暂缓的索引页也加入时，在 `collect` 后加 `--resume-coverage-deferred`。

在 Linux／WSL 可加 `timeout` 限制总耗时。按 10 秒间隔，2,000 次请求用满约 5 小时 33 分钟，外层计时覆盖重试等待。约 8 小时可把 `6h` 改为 `8h`、把 `2000` 改为 `2600`，用满约 7 小时 13 分钟。单独的 `discover`、`download` 等子命令仍最多接收 1,000 次请求的预算。提供授权文件时，还受其中的请求上限约束。

```sh
timeout --signal=INT 6h python3 -B scripts/collect_brainking.py \
  --output artifacts/data/brainking-win --delay 10 --max-requests 2000 \
  collect
```

## 已保存的改进与边界

Windows现有队列的下载命令为：

    python -B scripts/collect_brainking.py --output artifacts/data/brainking-win --delay 10 --max-requests 1000 download --limit 300

Ctrl+C后运行同一命令可续跑；持续循环时只需把先前PowerShell命令中的脚本路径替换为scripts/collect_brainking.py，输出目录保持不变。原始附件现在用于归档，后续运行以包内维护入口为准。

- 超时、连接中断及部分 TLS EOF 支持有界重试，默认两次，初始等待至少 60 秒；每次请求均计入预算。证书校验失败与 HTTP 拒绝、限流、重定向、服务器错误不自动重试。
- ratings与discover保留实际可见分页、玩家覆盖证据和player-first／fifo调度；coverage-first只延后匹配明确个人总数的候选页，resume-coverage-deferred恢复穷尽检查，不能以启发计数宣称来源已全部取得。
- `discover --defer-index-on-network-error` 可将耗尽重试的索引记为 deferred，至少冷却 300 秒，再处理一个待处理索引；本轮两页均失败就停止。`deferred_indexes.jsonl` 保存清单。
- `defer-index --index-url URL` 离线暂存已有未完成索引；`requeue-index --index-url URL` 将 deferred 恢复为 pending。已完成索引受状态检查保护。

本轮仅做离线核验：瞬态重试与请求计数、预算耗尽、证书失败即停、索引延后与持久化恢复，以及真实 CLI 的版本、帮助、状态入口。没有验证真实站点可达性或重新采集。

输出仍为 `candidate_game_v1`，不是已经符合项目规则的训练数据。来源起始状态、坐标、完整走法与终局须另行严格重放，监督标签由后续流程处理。原型仍存在解析失败时不保存成功 HTTP 原文、部分逐页失败可能返回退出码 0 的限制，见 [既有审查](experiments/2026-12-03-data-label-production-assessment.md)。这些限制未在清理任务中改写。
