# BrainKing离线标签导入与隔离

更新日期：2026-12-06。

## 输入与保留边界

入口为scripts/import_brainking_labels.py，配置schema为jungle-brainking-label-import-v1。输入ZIP唯一成员labeled-50000.jsonl逐行使用jungle-brainking-unassigned-label-v1，保留role=unassigned；每行包含local_component、position／position_sha256、request／request_key、teacher_spec／teacher_wld、provenance与response_sha256。local_component是供应方关联分量别名，不能要求它等于source_game_id。

源ZIP、成员、旧自然TRAIN／dev／C100、原教师身份清单和旧开局排除表都有文件绑定；读取原清单teacher_spec所绑定的身份文件，并与remote_binding.teacher_spec及每行身份严格比较。原生响应不在ZIP里，哈希字符串只保留声明，不能声称原文或原生评分执行已核验。

检查JSON、有限归一化W/L/D、完整规则状态、观测family及请求哈希，按每盘最长已保存前缀缓存重放，再验证每行历史与端点。学习目标使用teacher_wld；来源最终结果不替换教师目标。只有所选局面之前的历史被检查，未取得的整盘末段保持未知。

## 联合分组与保护

非公共历史棋盘镜像family、来源盘、供应local_component和封存NPZ canonical共同连接。训练图沿用公共前16半步例外，整联合分量传播保护。索引查询须同时检查families.protected和所属games.protected；family未直接标记不代表其所属盘可进入TRAIN。注册表按只读索引访问并核对既有seal／protection身份，不再次哈希14GB文件或扫描NPZ大包。

本次9163046盘的两个family关联受保护games，因此整盘13条隔离。原50,000条／3,982盘变为49,987条／3,981盘／3,728分量。旧注册表、开发集和独立确认角色均不改写。

比赛开局排除另沿用前8半步例外，加入所有已保存BrainKing历史，包括被隔离来源；它只生成新开局，不用于读取保留标签或重新定义训练图。

## 输出与训练接口

输出目录artifacts/data/brainking-labeled/v1不可覆盖已完成导入：

| 文件 | 内容与用途 |
|---|---|
| unassigned.jsonl | 原始50,000行，成员字节原样保留 |
| brainking.jsonl | 显式TRAIN标准行，schema=jungle-observation-wld-v1，dataset_schema=jungle-standard-teacher-row-v1 |
| quarantine.jsonl | 受保护分量原行与原因，不进入训练 |
| audit.json | 重放／重叠／隔离计数、封存身份和缺失证据边界 |
| manifest.json | 输入和输出绑定、splits.brainking、ready_for_exploratory_training |
| opening-exclusion.json | 比赛排除family；与训练图口径分开 |

标准行保留observation、target_wld、group_id、split=train、weight=1，以及来源完整position／request／teacher_spec／provenance。训练器只用SHA绑定的显式TRAIN行，按域内分量等权采样；不读取quarantine或原始unassigned作为训练池。ready_for_exploratory_training表示有明确证据边界的训练探索接入，不是整源／逐次教师真实性认证。

[来源审查](../experiments/brainking-terra/source-review.md)、[实际导入审计](../experiments/brainking-terra/import-audit.json)、[实验协议](../experiments/brainking-terra/protocol.md)记录本批事实；后续更多来源原文或尾部历史到达时须重新检查关联传播，使用新版本产物，不能静默扩充本批冻结数据。
