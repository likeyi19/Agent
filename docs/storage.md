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
| 对话 | `objects` | 上传对象、文件集合和任务成果。上传对象和集合的 `task_id` 为空，成果的 `task_id` 指向来源任务 |

业务实体使用 UUID 标识，时间以毫秒精度的 UTC 字符串记录。表、外键和索引以 [schema.sql](../storage/schema.sql) 为准。

## FASTQ 文库

每个新文库是一条 `type=collection`、`format=fastq` 的对象记录。名称存于 `name`，`properties.members` 按选定顺序记录同一对话中的文件 UUID。多个文库可共享成员，创建新文库不会改写已有成员或复制文件。界面选择文库时把成员按顺序加入附件，规划和执行使用这些文件本身。旧文库仍按已有登记读取。

## 用户消息与补参

[handle_message](../agent/__init__.py) 接收用户消息和已登记的附件 UUID。每条自然语言请求从稳定的工具和资源索引、对话概览、上一轮交流和当前消息开始。消息的 `task_ids` 来自已有的 `task_messages` 关联，可为空或包含多个任务，供模型理解连续追问。任务概览包含 UUID、状态、摘要和已有的回复语言。选中任务后再提供关联消息和操作详情。模型可直接回答、查阅或提交操作。Responses 以原生函数调用返回 inspect 或 execute，按调用 ID 追加结果并保留模型输出。Chat Completions 通过 Plan 表达相同决策。请求结束即释放这段模型上下文。

- 首次决策用 `action` 表达当前需求。`new` 新建或重跑任务，`continue` 推进待处理任务，`ask` 回答问题，`present` 按要求再次交付已有成果。重跑时 `task_id` 指向原任务，独立问答时为空。查阅多个任务仍用 `tasks` 选择资料。
- 普通追问由模型选择任务。调用 `handle_message` 时只指定 `task_id` 而不传 `answers`，表示对该任务发起只读提问。Web 的“重新生成说明”使用此方式。首次请求已带上目标任务记录，可按需再查具体图表或数据。查阅时不写入或执行计划，答复保存时才把问答关联到原任务，不更新其状态、概览或语言。
- `tasks.reply_language` 保存自然语言请求确定的回复语言，结构化补参沿用它。初始化时为旧库添加此可空列，历史任务未记录时可依据相关消息回复。
- 新建、重跑或修改需求时，首次决策给出 `task_summary`。回复时可按实际进展更新 `tasks.summary`，不另调模型。缺少概览的历史任务暂用首条关联的用户需求。
- 在原任务内修改计划时，保留返回的待执行 Operation UUID。复制任务重跑时使用新的 Task 和 Operation UUID，重映射操作引用，原始输入对象和资源 UUID 保持不变。若后续操作引用原任务的中间成果，只复制到该处之前，后续根据新结果和旧计划继续规划。
- 缺少必填参数时返回 `task_id`、`message`、`missing`、`inputs`。每个缺项带有 `operation_id` 和参数名 `name`。优先使用 `choices`，否则按该项 `inputs` 中的对象 UUID 查找顶层 `inputs[对象 UUID].fields`。各组字段供选择，也可手填。字段来自与 LLM 详情相同的读取入口，新取得的属性写回 `objects.properties`。
- 首次提问和 Web 恢复会话共用 `missing_parameters` 与 `parameter_form`。前者根据待执行操作确定缺项，后者生成 `missing` 和 `inputs`。恢复时从已有属性读取字段，不另存表单。
- 用户要求自己选择时，LLM 将对应参数值设为 `{"ask":true}`，即使有默认值也先交给界面。这个标记仅用于整个参数，补参后由实际值替换。
- 用户仅提交选择时，传入 `task_id` 和 `answers={操作 UUID: {参数名: 实际值}}`。允许分次提交，补齐后直接执行。用户另有文字或附件时，连同选择一起交给 LLM 理解。
- 若需跨补参请求复用已经解析的数据，服务端可为同一待执行任务传入同一个 `preloaded` 字典。任务结束后释放，不在不同任务或用户间共享。
- 执行完一批操作，向当前模型会话追加操作、成果和可用指标。模型可继续查询、执行下一批或回复。已完成的操作保留，下一批引用已登记的成果 UUID。
- 回复中的 `task_complete` 表示是否满足整个任务。回答完数据查询也能完成任务。正常澄清、仍有待执行操作或成功执行后模型调用失败时，任务保持待处理。操作失败时任务保持失败，已登记的成果保留。
- 执行后交付结果的消息通过 `attachments` 关联全部成果。查阅用的 `outputs` 供模型选择证据，普通问答不附加成果，原有展示和下载顺序保持不变。明确要求再次交付时只关联本次选中的已有成果。可选的 `downloads` 与 `display` 按指定顺序列出主要下载及直接展示的附件 UUID。二者可以重叠，其余附件由界面折叠。未返回的列表按空列表处理。

## 函数发现与执行

[共享入口](../runtime/functions.py) 负责原生 Python 函数发现、签名、参数说明和位置参数绑定。项目函数和外部函数在查阅、编辑或执行时从 Python 签名展开参数。索引补充科研对象类型、说明、可选值与输入输出约定。必填状态和默认值跟随实际签名。不能表示为 JSON 的默认值仅展示提示，省略时由函数处理。无可读签名的 numpy.where 和 numpy.concatenate 保留显式位置参数约定。未登记的 Scanpy、SnapATAC2 和 epiScanpy 公开分析函数可通过 pp、tl、pl、metrics、get 按名查找。另支持 NumPy 一元和二元单输出 ufunc 及部分 Pandas 和 operator 运算。[工具索引](../catalog/tools.json) 是固定函数名和入口差异的唯一维护位置。带 id 的条目由初始化命令导入。普通无 id 条目只声明可查找的函数名，首次保存操作时在同一事务登记 UUID，已有同名身份直接复用。只查阅或提交失败均不新增工具记录。模型初始概览只包含与随代码发布的索引名称及 UUID 匹配的固定入口，以及 `available_names()` 提供的名称。历史操作仍可根据 UUID 读取工具详情。不同会话调用过的动态函数不会因此扩充概览。`native` 标识同时提供原生入口的固定函数，`native_only` 标识只适用于隔离进程的构造器等。`target` 用于保留已有菜单名与实际导入路径不同的少数接口。

模型会话记录本次已提供的消息和表格，查阅其他工具时无需重复发送。执行后只从本批已保存且仍在内存的表、向量和索引取值。按形状筛选最多 64 个元素的候选，空维度按 1 计。与显式查阅共用完整的 preview_csv，每批自动附带的 CSV 正文合计不超过 1,024 个字符。放不下时仅给结构，按需用 more.tables 查阅全文。自动附带不回读文件，也不把正文写入对象属性。重复判断只比较上一次请求与最近提交的有效批次，纠正操作 UUID 后可以重新提交。

Native 的独立进程保留模型、训练、R 和 CLI 等适配。Python 结果通过已有的 result.json 识别类型和文件，登记时无需重新加载矩阵。数组、稀疏矩阵、AnnData、Pandas 和 Polars 由同一个写入入口选择格式。Pandas Index 使用只包含索引列的 CSV，沿用已有 csv_schema 保存名称、层级和数据类型。读取时恢复 Index。普通分析表按原有 CSV 格式和类型信息保存，Native 的带类型表格沿用 HDF5。

## 参数与引用

操作级 `save` 默认 true，旧操作保留此前的行为。LLM 传 null 时沿用旧操作的值，新操作默认 true。显式 false 仅让本次返回值留在当前批次内存中，例如 Pandas 分组对象、临时掩码。后续同批操作照常用操作序号引用。临时标量可以在本次回答中使用，没有持久对象 ID。独立成果和后续批次需要复用的结果应保留。原地修改和原生写文件不受此字段影响，绘图工具自己的 `parameters.save` 与它独立。Scanpy 保存的图与返回的图能一一对应时，同图的多个 Axes 共用原生文件。Native 复用已有的 PNG 或 SVG，只补齐缺少的格式。AI 保留 PNG 供模型查看。未生成文件或返回多张不同的图时仍保留返回值导出。

操作的 `save_inputs` 列出执行后需保留的输入参数名，如 `["adata"]`。空列表不额外保存输入。操作的 `outputs` 指明输出路径参数，例如 `[{"parameter":"path_or_buf","directory":false}]`，对应文件名仍填在 `parameters` 中。目录设为 `directory=true`。这两个字段可省略，编辑时沿用原值，新操作沿用工具已有约定。已有工具的文件约定仍生效。复制重跑时保留选项，只重建本次的输出路径。

Operation 的 `parameters` 使用原生函数的参数名。省略参数与显式传入 `null`、`false`、`0` 或空集合含义不同。引用可出现在单个参数、列表或字典中，解析时保留顺序和重复项。

| 要取的值 | 参数中的写法 |
|---|---|
| 科研对象或公共资源 | `{"ref": "<对象或资源 UUID>"}` |
| 文件或资源路径 | `{"ref": "<对象或资源 UUID>", "as_path": true}` |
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

同批规划用从 1 开始的序号引用前序操作，保存计划时转换为操作 UUID。跨批只用已保存对象的 UUID。提交时发现无效引用会先返回错误，由模型修正，不执行这批操作。

工具清单的 `outputs` 只描述原生接口，按需提供以下三项。

- `return` 描述原生返回值。例如 `normalize_total(copy=True)` 直接返回 AnnData，本批下游引用操作序号即可。`field` 只取真实属性，如 `obs`。
- `inplace` 按被更新的输入参数名组织。可选的 `when` 条件须全部满足，省略参数采用工具默认值，`"return": null` 表示本次没有返回值。例如 `calculate_qc_metrics(inplace=True)` 更新输入，后续沿用该输入的引用。
- `file` 记录原生文件及路径参数。原生文件与整个返回值相同时标记 `same_as_return`，避免重复写入。

同批引用序号在存入 Operation 前转为 UUID。跨批次复用成果时使用已登记的 Object UUID。

## 一次任务如何读写数据

### 准备与调用

1. [输入准备](../runtime/inputs.py) 复用规划阶段的记录，按需批量查询缺失的对象和资源。执行入口补齐缺失的工具详情。
2. 按计划顺序解析当前操作的参数。原生函数需要路径时直接传入路径，需要数据时按需读取并存入 `loaded`。已在内存或同批需要完整对象、原地更新的成员从所属对象取得。其余常用 H5AD 成员按字段读取，索引、同一列和矩阵在批内复用。结构中的 `stored` 只表示稀疏存储项数量。
3. [输出路径安排](../runtime/output.py) 合并工具的 `outputs.file` 和操作的 `outputs` 安排位置。`path_parameter` 指向原生函数的文件输出参数，`format` 可指定扩展名。使用 `out_dir` 的工具获得本次操作的输出目录。
4. [原生调用](../runtime/invoke.py) 成功后，`loaded[操作 UUID]` 保存原生返回值。若安排了输出路径，运行时将相对路径写回该操作的 `parameters`，与完成状态一起更新。输入引用保持原样。

下游操作直接读取已完成操作的参数或内存中的返回值。操作之间传递数据无需提前登记 Object。原生函数写文件和返回对象可以同时发生，两者各自按上述方式处理。

### 文件位置

[配置](../config.example.json) 中的 `data_root` 是运行数据根目录。`conversation_dir(data_root, conversation)` 返回对话目录 `data_root/workspaces/<user_id>/conversations/<conversation_id>/`。

| 内容 | 路径基准 | 相对路径 |
|---|---|---|
| 数据库 | `data_root` | `agent.sqlite` |
| 公共资源 | `data_root/resources/` | `resources.path` |
| 用户上传文件 | 对话目录 | `uploads/<上传 UUID>/<文件名>`，目录上传保留内部路径 |
| 原生函数写出的文件 | 对话目录 | `outputs/<任务 UUID>/<执行 UUID>/<操作 UUID>/<文件名>` |
| 从内存保存的文件 | 对话目录 | `outputs/<任务 UUID>/<执行 UUID>/<来源 UUID>/<文件名>` |

`objects.path` 和操作中记录的输出路径都相对于对话目录。调用原生函数时使用绝对路径。每次执行使用新的执行 UUID，按需创建输出子目录。

### 成果登记与重跑

本批完成后，保存操作指定保留的返回值和清单声明原地更新的输入，再统一登记本批产生的文件。仅加载的输入不另存。连续原地更新同一对象只保存最终状态，`properties.source` 保留内存来源，`properties.modified_by` 记录最后更新它的操作 UUID。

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

Web 和 `create_agent()` 启动时调用 `initialize(data_root)`，创建缺少的表、索引和工作目录，保留已有记录。直接使用存储接口前也应先初始化。数据库结构初始化与清单导入分开。

`python -m scripts.initialize` 从仓库 `catalog/tools.json` 读取带 UUID 的工具定义，按 UUID 新增或更新。工具改参数时保留原 UUID，不删除清单之外的记录或重写历史操作。`web.native.call` 仍由 Native 首次调用时登记。可选的 `data_root/resources/resources.json` 只用于新增已有文件的独立资源，`path` 相对于 `data_root/resources/`。已有同 UUID 记录、共享对象和会话均保留。两类清单写入共用一次事务。

`with connect(data_root) as db` 打开连接并启用外键。正常退出时提交待处理的写入，异常退出时回滚未提交的写入，最后关闭连接。每批操作执行共用一个连接。

| 提交时机 | 一起提交的内容 |
|---|---|
| 首个操作开始前 | Task 开始、首个 Operation 开始 |
| 相邻操作之间 | 上一步完成及其输出路径、下一步开始 |
| 最后一个操作完成后 | 最后一步完成及其输出路径 |
| 成果登记完成后 | Object 新增或更新。直接调用 runtime 时默认完成 Task，Agent 调用时等待后续决策 |
| 最终答复时 | 回复、附件和展示顺序一起写入，已满足的 Task 同步完成 |

原生计算和科研文件写入期间不保留未提交的数据库写入。操作解析、路径准备或原生调用失败时，记录错误并停止后续步骤。成功、失败和取消共用成果登记。保留已完成操作的结果，排除中断操作可能改写的内存对象和关联的 backed 文件。中断操作仅登记其 `completed/` 下已完成的文件，跳过符号链接和 `.part` 临时文件。没有逐步快照，同一对象被改写前的内存状态不可恢复。先前批次已登记的成果可继续使用。

普通失败保留 `failed` 状态。Agent 将已保存的成果和失败记录交给回复流程，不自动重试。直接调用 runtime 时，默认在登记后重新抛出原始异常。

用户取消正在执行的操作时，运行时登记已完成的独立成果，标记 `canceled` 并向外传递取消信号。Web 到此结束请求，不再调用 LLM 总结此次取消。提前结束训练则由训练器在完整迭代处保存模型并正常返回。

EpiZoo 各训练器先将权重写入同目录的 `.part` 文件，写完后原子替换目标文件，再按原生配置清理旧断点。服务异常退出后，可通过 Web 补登记尚未入库的完整文件。已登记的 UUID 保留，已失败或取消的任务状态不变。

单项结果在转换或写入时遇到类型或数值表示错误，执行器标记对应操作导出失败，其他能够独立保存的成果照常登记。磁盘 I/O 或数据库登记失败时仍按事务回滚未提交的登记，先前已提交的成果保持可用。SQLite 回滚不会撤销文件写入，本次目录中可能留下未登记的文件。

## 存储接口速查

### 用户、对话与消息

- [用户](../storage/users.py) 暴露的普通用户信息不包含密码哈希。登录验证使用 `get_user_by_username`。
- [对话](../storage/conversations.py) 通过 `get_conversation(db, user_id, conversation_id)` 确认归属。`list_conversations` 按最近消息时间倒序排列，无消息时使用创建时间。
- `append_message` 接受当前对话中的单个对象 ID 或有序 ID 列表。再次发送已有成果时沿用原 ID。
- `read_messages` 指定 `task_id` 时先筛选关联消息再分页。`offset` 从最新端起算，页内按时间正序返回，同一时间按插入顺序排列。

已生成的多层表格在 `properties.csv_axes` 中保留行索引、列标题的层数。显式查阅图件时才向模型发送图片。静态图按文件读取，Plotly 图由 Kaleido 在内存中生成 PNG 预览，交互 HTML 仍作为原成果保留。

### 工具与资源

- [全局清单](../storage/catalog.py) 的 `list_tools`、`list_resources` 返回概览。`load_tools`、`load_resources` 接受单个或多个 UUID，返回以 UUID 为键的完整记录。
- `insert_tools`、`insert_resources` 批量登记并保留传入的 UUID。无可检查签名的原生函数可以用参数属性 `positional=true` 指定按清单顺序传入的位置参数。工具的 `parameters`、`outputs` 和资源的 `source`、`properties` 使用 Python 字典。

### 任务与操作

- [任务](../storage/tasks.py) 可通过 `create_task` 独立创建或关联消息。多轮补充使用 `add_task_messages`。`list_tasks` 可按状态和消息筛选。`get_task` 按对话和任务 ID 查询。
- [操作](../storage/operations.py) 通过 `create_operation` 指定位置，省略时追加到末尾。`list_operations` 按计划顺序返回。
- `update_task`、`update_operation` 直接更新并返回是否命中记录。`update_operation` 只序列化传入的 `parameters`、`save_inputs` 和 `outputs`，无更新字段时直接返回 `False`。

### 科研对象

- [对象接口](../storage/objects.py) 中的 `create_object` 在插入时确认来源任务属于当前对话。找不到对应任务时抛出 `ValueError`。
- `list_objects` 返回对话中的对象概览，可用 `task_id` 筛选。`load_objects` 按 UUID 批量返回完整记录。
- `content` 可保存 JSON 值，也可引用能独立重新加载的对象成员，写法与操作参数相同。存储层只保存引用，成员由运行时解析。
- `update_object` 默认按顶层属性名更新 `properties`，传入 `replace_properties=True` 可整体替换。`shared` 的 `None`、`False`、`True` 分别表示未决定、拒绝和同意共享。

### 删除与关联

删除 Task 前先处理关联的 Operation 和 Object。删除 Task 会解除消息关联并保留消息。删除 Operation 不影响 Task 已登记的成果。删除 Object 会解除附件关联，并将相应公共资源的 `object_id` 置空。

数据库外键只处理表之间的关联。JSON 中的引用和实际文件由上层统一处理。
