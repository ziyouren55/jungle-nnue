# 精简Agent棋盘接口

更新日期：2026-12-05。

原生对手扩展：options.models含kind（student／native）和description；native会话search_mode=native，think_time_ms=null、depth=null，limits由对手固定。非终局human_wld=null；Misty搜索摘要可有score_cp／score_perspective（落子前行棋方），Dandelion的completed_depth／nodes／value可为null，不能当作零或概率。原生响应不提供完整PV，pv仅落子；resigned=true时棋盘未推进、结果以teacher_resignation单列，undo可撤销。接口版本及既有revision机制保持兼容。

## 状态与坐标

`jungle-agent-state-v1`为现有服务活动会话的响应投影，不是训练数据格式。`pieces.black/white`列出动物名:坐标；A9=索引0，D9=白穴，D1=黑穴，黑方side=1。走法为 `A3-A4`，CLI转为现有两整数Move，合法性仍由原规则服务判断，不在客户端猜测。

响应包括id／revision、model／human_side、turn／ply／no_capture／rules、搜索模式和limits、legal_moves、needs_ai、can_undo、result、last_move及human_wld。human_wld保持人类执子方视角及原浮点值；search.value仍是原搜索根行棋方W−L或规则终局距离分，不是胜率。

search只保留算法身份、完成深度、节点、实际秒数、分值、截止原因和PV；不返回完整迭代／TT细节、63格密集数组和所有历史。完整记录仍由服务保存，并可从原export读取。

## 请求

| 接口 | 内容 |
|---|---|
| GET /api/agent/options | 模型／搜索档位、坐标和动物说明 |
| GET /api/agent/state?id=... | 活动会话精简状态；不落子 |
| GET /api/state?id=... | 网页原格式完整活动状态；不落子 |
| POST /api/agent/new | 与原new相同参数，返回精简状态 |
| POST /api/agent/move／ai／undo | 与原接口相同参数、revision校验和合法性，返回精简状态 |
| GET /api/agent/replays?offset=0&limit=8 | 现有正式回放索引分页，limit为1～32 |
| GET /api/agent/replay?id=...&ply=16 | 指定半步棋盘／计步／合法着及最终结果，省略整局数组 |
| GET /api/export?id=... | 沿用完整原记录；CLI保存文件并输出收据 |

`jungle-agent-replay-v1`的result是选中状态的规则终局，final_result是原棋谱最终结果；二者不得混用。接口仍要求本机Host／Origin和JSON写入。原网页接口响应保持兼容。

## 写入和重试

move／ai／undo必须携带当前revision，旧revision返回409。CLI的move --reply或new --reply执行两个顺序请求，不是原子事务；首请求成功后AI失败不得假装整步未发生，返回first_action_applied／state_before_ai_request／refresh_status_before_retry。请求超时也可能已落子，重试前先读state。零完成搜索仍拒绝落子。

CLI只连接带端口的localhost／127.0.0.1 HTTP地址，禁用环境代理和跳转；标准库实现不依赖浏览器／Node。完整导出不覆盖已有文件，含formal_experiment=false边界。

网页URL的session参数只指向当前服务内活动会话；刷新恢复该会话，不自动发AI请求。不提供从任意文件／路径加载的接口，也未引入后台自动同步。
