# 存储与引用

[项目首页](../README.md) · [数据库结构](../storage/schema.sql) · [任务执行入口](../runtime/execute.py)

SQLite 保存清单、对话、执行记录和成果信息。科研文件存放在工作目录中。一次 Task 执行期间，运行时用 `loaded` 复用已经加载的对象和原生函数返回值。

## 记录归属

| 范围 | 表 | 记录内容 |
|---|---|---|
| 全局 | `tools`、`resources` | 工具定义和公共资源。共享资源可通过 `object_id` 关联原对象 |
| 用户 | `users`、`conversations` | 用户及其对话 |
| 对话 | `messages`、`message_attachments`、`message_presentation` | 消息及按位置排列的对象引用，同一对象可重复出现。展示与下载顺序按消息保存 |
| 对话 | `tasks`、`task_messages` | 科研任务及相关消息，包括用户需求、补充说明、澄清和助手回复。同一对任务和消息只关联一次 |
| 任务 | `operations` | 每次调用的工具、顺序、参数、状态、起止时间和错误 |
| 对话 | `objects` | 上传对象和任务成果。上传对象的 `task_id` 为空，成果的 `task_id` 指向来源任务 |

业务实体使用 UUID 标识，时间以毫秒精度的 UTC 字符串记录。表、外键和索引以 [schema.sql](../storage/schema.sql) 为准。

## 用户消息与补参

[handle_message](../agent/__init__.py) 接收用户消息和已登记的附件 UUID。第一轮使用清单概览、上一轮交流和本次消息。任务仅发送 UUID、状态和一句话概览。选中任务后再提供关联消息和操作详情。固定工具和资源清单末尾设有缓存断点，变化的对话信息单独发送。后续可以继续请求详情、回答或返回本批待执行计划。只在本次调用中整理信息，不单独存储对话上下文。

- 新建、重跑或修改需求时，第一轮给出 `task_summary`。回复时可按实际进展更新 `tasks.summary`，不另调模型。缺少概览的历史任务暂用首条关联的用户需求。
- 在原任务内修改计划时，保留返回的待执行 Operation UUID。复制任务重跑时使用新的 Task 和 Operation UUID，重映射操作引用，原始输入对象和资源 UUID 保持不变。若后续操作引用原任务的中间成果，只复制到该处之前，后续根据新结果和旧计划继续规划。
- 缺少必填参数时返回 `task_id`、`message`、`missing`、`inputs`。每个缺项带有 `operation_id` 和参数名 `name`。优先使用 `choices`，否则按该项 `inputs` 中的对象 UUID 查找顶层 `inputs[对象 UUID].fields`。各组字段供选择，也可手填。字段来自与 LLM 详情相同的读取入口，新取得的属性写回 `objects.properties`。
- 用户要求自己选择时，LLM 将对应参数值设为 `{"ask":true}`，即使有默认值也先交给界面。这个标记仅用于整个参数，补参后由实际值替换。
- 用户仅提交选择时，传入 `task_id` 和 `answers={操作 UUID: {参数名: 实际值}}`。允许分次提交，补齐后直接执行。用户另有文字或附件时，连同选择一起交给 LLM 理解。
- 若需跨补参请求复用已经解析的数据，服务端可为同一待执行任务传入同一个 `preloaded` 字典。任务结束后释放，不在不同任务或用户间共享。
- 执行完一批操作，向同一个 `Plan` 提供实际输入、操作、成果和可用指标。模型可继续查询、执行下一批或回复。已完成的操作保留，下一批引用已登记的成果 UUID。
- 回复中的 `task_complete` 表示是否满足整个任务。回答完数据查询也能完成任务。正常澄清、仍有待执行操作或成功执行后模型调用失败时，任务保持待处理。操作失败时任务保持失败，已登记的成果保留。
- 结果消息的 `attachments` 包含全部成果。可选的 `downloads` 与 `display` 按指定顺序列出主要下载及直接展示的附件 UUID。二者可以重叠，其余附件由界面折叠。未返回的列表按空列表处理。

## 参数与引用

Operation 的 `parameters` 使用原生函数的参数名。省略参数与显式传入 `null`、`false`、`0` 或空集合含义不同。引用可出现在单个参数、列表或字典中，解析时保留顺序和重复项。

| 要取的值 | 参数中的写法 |
|---|---|
| 科研对象或公共资源 | `{"ref": "<对象或资源 UUID>"}` |
| 对象属性 | `{"ref": "<对象 UUID>", "field": "X"}` |
| 属性内的成员 | `{"ref": "<对象 UUID>", "field": "obsm", "key": "X_umap"}` |
| 上游函数的完整返回值 | `{"ref": "<Operation UUID>"}` |
| 返回值中的字典成员 | `{"ref": "<Operation UUID>", "key": "norm_factor"}` |
| 返回值中的第一个元素 | `{"ref": "<Operation UUID>", "key": 0}` |
| 上游操作的输出文件路径 | `{"ref": "<Operation UUID>", "parameter": "output_file"}` |
| 多个输出路径中的第一个 | `{"ref": "<Operation UUID>", "parameter": "file", "key": 0}` |

例如，`snapatac2.pp.make_fragment_file` 将片段写到 `output_file`，同时返回 QC 字典。下游使用同一个 Operation UUID 就能分别取得两者。

- 读取 QC 字典时只写 `ref`。
- 调用 `snapatac2.pp.import_fragments` 时，将它的 `fragment_file` 设为 `{"ref": "<上游 Operation UUID>", "parameter": "output_file"}`。

工具清单的 `outputs` 只描述原生接口，按需提供以下三项。

- `return` 描述原生返回值。例如 `normalize_total(copy=True)` 直接返回 AnnData，本批下游引用操作序号即可。`field` 只取真实属性，如 `obs`。
- `inplace` 按被更新的输入参数名组织。可选的 `when` 条件须全部满足，省略参数采用工具默认值，`"return": null` 表示本次没有返回值。例如 `calculate_qc_metrics(inplace=True)` 更新输入，后续沿用该输入的引用。
- `file` 记录原生文件及路径参数。原生文件与整个返回值相同时标记 `same_as_return`，避免重复写入。

同批引用序号在存入 Operation 前转为 UUID。跨批次复用成果时使用已登记的 Object UUID。

## 一次任务如何读写数据

### 准备与调用

1. [输入准备](../runtime/inputs.py) 复用规划阶段的记录，按需批量查询缺失的对象和资源。执行入口补齐缺失的工具详情。
2. 按计划顺序解析当前操作的参数。原生函数需要路径时直接传入路径，需要数据时按需读取并存入 `loaded`。对象成员在使用时从所属对象取得。
3. [输出路径安排](../runtime/output.py) 根据工具的 `outputs.file` 定义确定位置。`path_parameter` 指向原生函数的文件输出参数，`format` 可指定扩展名。使用 `out_dir` 的工具获得本次操作的输出目录。
4. [原生调用](../runtime/invoke.py) 成功后，`loaded[操作 UUID]` 保存原生返回值。若安排了输出路径，运行时将相对路径写回该操作的 `parameters`，与完成状态一起更新。输入引用保持原样。

下游操作直接读取已完成操作的参数或内存中的返回值。操作之间传递数据无需提前登记 Object。原生函数写文件和返回对象可以同时发生，两者各自按上述方式处理。

### 文件位置

[配置](../config.example.json) 中的 `data_root` 是运行数据根目录。`conversation_dir(data_root, conversation)` 返回对话目录 `data_root/workspaces/<user_id>/conversations/<conversation_id>/`。

| 内容 | 路径基准 | 相对路径 |
|---|---|---|
| 数据库 | `data_root` | `agent.sqlite` |
| 公共资源 | `data_root/resources/` | `resources.path` |
| 用户上传文件 | 对话目录 | `uploads/<文件名>` |
| 原生函数写出的文件 | 对话目录 | `outputs/<任务 UUID>/<执行 UUID>/<操作 UUID>/<文件名>` |
| 从内存保存的文件 | 对话目录 | `outputs/<任务 UUID>/<执行 UUID>/<来源 UUID>/<文件名>` |

`objects.path` 和操作中记录的输出路径都相对于对话目录。调用原生函数时使用绝对路径。每次执行使用新的执行 UUID，按需创建输出子目录。

### 成果登记与重跑

本批完成后，只保存实际返回值和清单声明原地更新的输入，再统一登记本批产生的文件。仅加载的输入不另存。连续原地更新同一对象只保存最终状态，`properties.source` 保留内存来源，`properties.modified_by` 记录最后更新它的操作 UUID。

- 同一个非标量对象按 Python 对象身份去重。普通字典、列表和元组整体保存为 JSON，包含独立科研对象的复合返回值按成员保存。
- 已写入本次输出目录的 backed 文件直接登记。纯文件输出工具返回的路径字典可供下游引用，无需再保存一份 JSON。
- MEME 输入沿用原对象或资源记录，解析出的 `PyDNAMotif` 供内存计算使用。只在界面展示且没有返回图形或生成文件的绘图不登记为下载成果。

`objects.properties.source` 用于在同一 Task 重跑时匹配成果。

| 来源 | 示例 |
|---|---|
| 完整内存对象 | `["<来源 UUID>"]` |
| 复合返回值中的成员 | `["<操作 UUID>", "norm_factor"]` |
| 原生文件 | `["<操作 UUID>", "file", "fragments.tsv.gz"]` |

重跑时，调用方通过 `previous_outputs` 传入已有成果。来源匹配的记录沿用原 Object UUID，新来源取得新 UUID。提交成功后，运行时只清理当前任务目录内已被替换且没有其他对象引用的旧文件。新 Task 独立登记自己的成果。

## 事务与失败处理

`create_agent()` 启动时调用 `initialize(data_root)`，创建缺少的表、索引和工作目录，保留已有记录。直接使用存储接口前也应先初始化。旧库在更新时一次性添加可空的 `tasks.summary TEXT` 列。清单导入单独进行。

`with connect(data_root) as db` 打开连接并启用外键。正常退出时提交待处理的写入，异常退出时回滚未提交的写入，最后关闭连接。每批操作执行共用一个连接。

| 提交时机 | 一起提交的内容 |
|---|---|
| 首个操作开始前 | Task 开始、首个 Operation 开始 |
| 相邻操作之间 | 上一步完成及其输出路径、下一步开始 |
| 最后一个操作完成后 | 最后一步完成及其输出路径 |
| 成果登记完成后 | Object 新增或更新。直接调用 runtime 时默认完成 Task，Agent 调用时等待后续决策 |
| 最终答复时 | 回复、附件和展示顺序一起写入，已满足的 Task 同步完成 |

原生计算和科研文件写入期间不保留未提交的数据库写入。操作解析、路径准备或原生调用失败时，记录错误并停止后续步骤。成功和失败共用一次成果登记，只处理已完成操作，排除失败操作的文件及其可能改写的内存对象和关联的 backed 文件。没有逐步快照，同一对象被改写前的内存状态不可恢复。先前批次已登记的成果可继续使用。

Agent 将已保存的成果和失败记录交给原有回复流程，任务保持 `failed`，不自动重试。直接调用 runtime 时，默认在登记后重新抛出原始异常。

成果保存或登记失败时，已完成的操作保留完成状态，未提交的登记回滚，先前已提交的成果仍可使用。SQLite 回滚不会撤销文件写入，本次目录中可能留下未登记的文件。

## 存储接口速查

### 用户、对话与消息

- [用户](../storage/users.py) 暴露的普通用户信息不包含密码哈希。登录验证使用 `get_user_by_username`。
- [对话](../storage/conversations.py) 通过 `get_conversation(db, user_id, conversation_id)` 确认归属。`list_conversations` 按最近消息时间倒序排列，无消息时使用创建时间。
- `append_message` 接受当前对话中的单个对象 ID 或有序 ID 列表。再次发送已有成果时沿用原 ID。
- `read_messages` 指定 `task_id` 时先筛选关联消息再分页。`offset` 从最新端起算，页内按时间正序返回，同一时间按插入顺序排列。

### 工具与资源

- [全局清单](../storage/catalog.py) 的 `list_tools`、`list_resources` 返回概览。`load_tools`、`load_resources` 接受单个或多个 UUID，返回以 UUID 为键的完整记录。
- `insert_tools`、`insert_resources` 批量登记并保留传入的 UUID。工具的 `parameters`、`outputs` 和资源的 `source`、`properties` 使用 Python 字典。

### 任务与操作

- [任务](../storage/tasks.py) 可通过 `create_task` 独立创建或关联消息。多轮补充使用 `add_task_messages`。`list_tasks` 可按状态和消息筛选。`get_task` 按对话和任务 ID 查询。
- [操作](../storage/operations.py) 通过 `create_operation` 指定位置，省略时追加到末尾。`list_operations` 按计划顺序返回。
- `update_task`、`update_operation` 直接更新并返回是否命中记录。`update_operation` 仅在传入 `parameters` 时序列化参数，无更新字段时直接返回 `False`。

### 科研对象

- [对象接口](../storage/objects.py) 中的 `create_object` 在插入时确认来源任务属于当前对话。找不到对应任务时抛出 `ValueError`。
- `list_objects` 返回对话中的对象概览，可用 `task_id` 筛选。`load_objects` 按 UUID 批量返回完整记录。
- `content` 可保存 JSON 值，也可引用能独立重新加载的对象成员，写法与操作参数相同。存储层只保存引用，成员由运行时解析。
- `update_object` 默认按顶层属性名更新 `properties`，传入 `replace_properties=True` 可整体替换。`shared` 的 `None`、`False`、`True` 分别表示未决定、拒绝和同意共享。

### 删除与关联

删除 Task 前先处理关联的 Operation 和 Object。删除 Task 会解除消息关联并保留消息。删除 Operation 不影响 Task 已登记的成果。删除 Object 会解除附件关联，并将相应公共资源的 `object_id` 置空。

数据库外键只处理表之间的关联。JSON 中的引用和实际文件由上层统一处理。
