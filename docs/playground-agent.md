# Agent直接操作棋盘

更新日期：2026-12-05。

棋盘的语义操作可以通过标准库CLI／JSON接口执行，不需要截图、DOM快照或浏览器点击。它与[人机页面](playground.md)共用同一服务、规则、模型和活动会话；页面布局、点击提示、浏览器刷新等交互仍需浏览器验收。接口规范见[精简棋盘协议](specs/playground-agent.md)。

## 启动和最小流程

在主项目目录启动服务；另一个终端运行CLI。已有旧服务需重启才能提供新接口。下面端口8767只是避开此前8765／8766的示例，可按实际启动端口修改。

```sh
.venv/bin/python scripts/play_jungle.py --port 8767
```

```sh
.venv/bin/python scripts/play_jungle_agent.py --url http://127.0.0.1:8767 options
.venv/bin/python scripts/play_jungle_agent.py --url http://127.0.0.1:8767 new --time-ms 1000
```

新局返回 `id`、`revision`、双方棋子、合法走法及 `view_url`。以下ID须替换为实际返回值；初始合法走法A3-A4是下方象前进一步。

`options`列出15个接入选项：四种结构的CUDA一万／十万长预算选点、两份旧R10、Misty四档和Dandelion。以实际返回ID作为`new --model`参数，例如`--model PT-H128-C100-L-seed1729`、`--model Misty-D4`、`--model Dandelion-V201-root64`。本机资产在开局时校验；外部对手忽略学生时间／层数参数，返回`search_mode=native`及自身固定limits。CLI每请求最多等75秒以容纳Dandelion启动、60秒请求和退出；超时后先读status。

```sh
.venv/bin/python scripts/play_jungle_agent.py --url http://127.0.0.1:8767 move --id SESSION_ID --revision 0 --move A3-A4 --reply
.venv/bin/python scripts/play_jungle_agent.py --url http://127.0.0.1:8767 status --id SESSION_ID
.venv/bin/python scripts/play_jungle_agent.py --url http://127.0.0.1:8767 export --id SESSION_ID --output artifacts/runs/playground/agent-export.json
```

`--reply`在落子成功后按该局预算调用AI，只输出最后精简状态；没有它则停在AI待走状态。可用 `ai --id ... --revision ...` 单独应手，或 `undo --id ... --revision ...` 悔棋。指定 `new --human-side -1 --reply` 让AI先手；`--depth 2`／`--depth 4`选择旧搜索。每次写入使用最新返回的revision，防止同一步重复执行。

若第一步已成功、AI失败，返回 `first_action_applied=true` 和请求AI前的状态；先status刷新，再决定是否ai，不能重发人类走法。写入请求超时同样不能根据超时推断未落子。

导出命令将完整历史／搜索细节写到文件，仅在终端输出路径、大小、SHA及步数；目标已存在会报错，使用新文件名。该记录仍是 `formal_experiment=false` 的交互材料，不成为正式训练或比赛数据。

## 回放与人类查看

```sh
.venv/bin/python scripts/play_jungle_agent.py --url http://127.0.0.1:8767 replays --limit 4
.venv/bin/python scripts/play_jungle_agent.py --url http://127.0.0.1:8767 replay --id REPLAY_ID --ply 38
.venv/bin/python scripts/play_jungle_agent.py --url http://127.0.0.1:8767 new --replay-id REPLAY_ID --replay-ply 38 --time-ms 1000
```

回放只取指定半步状态，不返回整个棋谱数组；列表可用offset／limit分页。当前正式回放源沿用Dandelion已完成棋谱，不能把任意本地文件名当作回放ID。接手仍保留完整历史和计步。

人类打开 `view_url` 即可看到同一活动会话。网页刷新读取URL中的会话，读取本身不会自动让AI走子；AI待走时可点按钮继续。CLI改变棋局后刷新同一URL即可更新，未增加后台轮询。会话在服务重启或32个活动会话淘汰后失效，重要棋局先导出；磁盘存档不等于当前页面具备导入恢复功能。

## 怎样减少上下文开销

默认每步只读取精简状态；完整导出用于本地程序分析或按需定位，不整份送入对话。棋盘坐标A9为0格，黑方为1／下方，动物按rat、cat、dog、wolf、leopard、tiger、lion、elephant对应等级1～8。精简输出保留计步、规则、合法走法、评分视角和实际搜索深度，不以省输出为由丢掉规则状态。

返回文本长度可实测，但字符／字节减少不是精确token减少，也不代表模型计算开销降低。CLI避免了浏览器快照与工具往返；必要的网页交互检查仍使用浏览器。

## 本机实际验收

2026-12-05在2161529干净隔离代码、8767服务完成17项真实CLI／HTTP检查：实际P一秒应手、同局完整／精简状态一致、旧revision拒绝、完整文件导出及禁止覆盖、悔棋、分页回放和接手。另用现有Chrome本机调试接口完成7项网页检查：同会话URL恢复、棋子与预算一致、刷新不自动AI落子、显式按钮才应手、接手历史与500毫秒档保留；无浏览器运行异常。本机未安装playwright-cli，因此没有为此次验证下载浏览器依赖。

同一短局第2／4／6半步，统一紧凑JSON编码的完整状态为2,688／2,726／2,551字节，精简状态为1,131／1,096／1,076字节，减少57.8%～59.8%。这个比例只针对实测响应，不外推精确token或长棋谱比例；还未计入浏览器快照。[轻量证据](experiments/2026-12-05-playground-agent-evidence.json)记录检查项、原结果哈希和长度。完整原记录及验收脚本保留在忽略的artifacts/runs/playground/agent-http-check/。
