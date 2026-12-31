# Agent

Agent 是面向单细胞表观基因组研究的科研助手。目标是让研究人员通过自然语言或原生函数入口，组合使用科研工具、模型、上传数据和已有成果。

## Web 工作区

- **AI Research** 支持多轮科研对话。模型可直接回答、按需查阅资料或提交一批操作，看到实际结果后再决定是否继续。“重新生成说明”和输入问题共用这套对话流程。追问已有结果时保留原计划、主图和下载列表。只提交补参表单时直接继续待执行操作。
- **Native Functions** 由用户直接选择函数、输入与参数，无需模型凭据。Python 函数与 AI 共用签名解析、参数绑定和常用科研格式读写。隔离进程继续负责原生包调用，所有入口共用任务、操作和成果登记。
- 两个工作区各自维护对话。可以查看执行步骤、训练进度、结果与原文件，也可以继续使用已保存的成果。Python 调用仍可直接提交执行计划。

## 部署方式

同一套 Web 和科研执行器支持两种部署。在私有 `config.json` 中设置 `mode`，更改后重启服务。

- `local`（默认）供一人自部署，直接使用自己的 API 和运行主机上的文件。支持文件上传、下载和另存为。
- `online` 提供注册登录、按账号管理的对话和平台配置的模型。研究者通过网页上传和下载。当前适合可信团队内测，科研执行器仍使用服务进程权限，请勿直接开放到公网。

## 启动

已有环境和数据库时，在仓库根目录执行以下命令。

```bash
conda activate agent
python -m web
```

默认地址为 [http://127.0.0.1:8000](http://127.0.0.1:8000)。远程可用 [SSH 转发](web/README.md) 或[受控的 HTTPS 反向代理](docs/installation.md#通过域名访问)。Native Functions 无需模型凭据，AI Research 优先使用服务器本地 `config.json` 的 `openai_api_key`，留空时使用 `OPENAI_API_KEY`。请勿提交或分享含密钥的配置文件。

## 首次部署

使用 Linux 和 Python 3.11。在仓库根目录操作。在新环境中先安装 Web，体验会话、上传和文件选择。执行科研任务前请按[安装指南](docs/installation.md)准备对应环境。

```bash
python -m pip install -e .
# 首次初始化会生成配置。已有配置保持不变。
agent init
agent web
```

- [示例配置](config.example.json) 默认将数据放在仓库同级的 `agent-data/`。相对路径以配置文件所在目录为基准。初始化和启动均支持 `--config /path/to/config.json`。
- [工具清单](catalog/tools.json) 随源码发布。可选的 `resources/resources.json` 和资源实物放在数据根目录下，可按需准备。无需复制旧数据库、会话或备份。
- 更新代码后，工具定义变化或添加资源文件时再执行 `python -m scripts.initialize`。普通重启直接执行 `python -m web`。SQLite 保存已登记的工具身份和操作记录，Python 函数发现共用随源码发布的索引。

## 科研工具与模型交互

[工具索引](catalog/tools.json) 集中维护固定函数名、既有 UUID、科研说明、输入输出约定和专用入口。自研函数与外部包通过同一套 [Python 接口](runtime/functions.py) 从实际签名读取参数名、必填状态和默认值。仅无法读取签名的少数扩展保留显式参数约定。NumPy ufunc 优先使用原生签名。省略的尾部参数不传给函数，显式空值按传入值处理，只有后面还有位置实参时才补齐中间的默认值。支持的公开命名空间和 NumPy 运算仍按当前环境发现。查阅扩展函数只读，首次保存使用它的操作时才登记 UUID。登记仅用于操作引用，不会把新用过的函数追加到后续请求的工具概览。初始化无需导入所有科研包。

Web 将同名包和函数合并到一个菜单，补参、改参和 Native 共用参数编辑控件。模型构造、原生输入适配和输出文件等保留专门控件。两种工作区都在可取消的任务进程里执行。原生包入口另用 Bubblewrap 挂载选定输入并提供独立输出目录，R 和 CLI 沿用各自的运行环境。普通科研任务与 Agent 清单入口直接使用同一执行器。

[模型会话](llm/session.py) 将稳定说明和工具索引放在请求开头。补参时仍使用本次读取的原始概览，按需展开的函数说明留在详情中。自动提取的简介使用首段，参数帮助单独保留。OpenAI Responses 使用 `inspect` 和 `execute`，兼容 Chat Completions 的服务使用同一流程的结构化决策。一次需求内只追加实际调用和结果。已保存的小表、向量和索引可直接随执行结果提供给模型，大表和历史文件按需查阅。缓存命中和用量以服务端返回为准。

## 一项任务如何执行

一次科研任务（Task）由一组有序的操作（Operation）组成。每个操作调用一个原生函数。上传数据和任务保存的成果都登记为科研对象（Object）。

1. **准备输入**　复用规划阶段取得的工具、对象和资源记录，批量补齐缺失信息。
2. **按计划执行**　每个操作按需取得输入。同一批次内可以继续使用原地修改的对象、上游函数的返回值或上游写出的文件路径。
3. **保存成果**　每批操作结束时，统一登记需要保留的返回值、更新后的输入和原生输出文件。失败或取消时保留已完成的独立成果。后续任务可通过对象 UUID 直接复用成果。Pandas 索引可作为独立 CSV 下载和复用，GroupBy 用作同批临时对象。

[存储与引用说明](docs/storage.md) 介绍参数写法、输出目录、重复执行和失败时的数据状态。

## 运行环境

[pyproject.toml](pyproject.toml) 声明 Web 和可选科研、R 桥接依赖。完整模型环境先准备匹配的 PyTorch 和 FlashAttention，再安装 [requirements.txt](requirements.txt)，其中包含仓库内维护的 EpiAgent、EpiZoo、epiScanpy。R、命令行工具、参考数据与模型文件按实际任务准备。详见[安装指南](docs/installation.md)。

## 最小示例

下面的示例在临时目录中创建用户、对话和任务，随后读取与任务关联的消息。它只演示存储接口，无需准备工具清单或科研数据。

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from storage import conversations, tasks, users
from storage.database import connect, initialize

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    initialize(root)

    with connect(root) as db:
        user = users.create_user(db, "demo", "example-hash")
        chat = conversations.create_conversation(
            db, root, user["id"], "示例"
        )

        cid = chat["id"]

        message = conversations.append_message(
            db, cid, "user", "按样本绘制已有坐标"
        )

        task = tasks.create_task(db, cid, message["id"])

        print(conversations.read_messages(
            db, cid, task_id=task["id"]
        ))
```

输出是一条包含 `按样本绘制已有坐标` 的用户消息，附件列表为空。

## 本地验证

从仓库根目录运行测试。测试使用临时数据库和合成数据，无需连接正式数据库或加载模型权重。浏览器交互、真实模型规划和原生训练另在隔离环境验收。

```bash
conda run -n agent python -B -m unittest discover -s tests -v
```

## 代码导航

| 目录 | 职责 |
|---|---|
| `catalog/tools.json` | 随版本发布的工具定义 |
| `scripts/initialize.py` | 显式初始化和更新清单 |
| `agent/` | 对话流程和任务组织 |
| `llm/` | 模型会话、按需查阅和批量操作规划 |
| `runtime/` | 解析输入、调用原生函数、执行任务和整理成果 |
| `science/` | 自研科研功能和通用数据格式读写 |
| `storage/` | SQLite 表结构、清单和业务记录 |
| `third_party/` | 项目自行维护的外部科研包 |
| `web/` | 用户界面和交互服务 |
| `tests/` | 自动化测试 |
