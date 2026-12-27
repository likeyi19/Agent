# Agent

Agent 是面向单细胞表观基因组研究的科研助手。目标是让研究人员通过自然语言或原生函数入口，组合使用科研工具、模型、上传数据和已有成果。

当前可以用 Python 创建任务、按计划连续调用原生函数，并保存和复用科研成果。LLM 规划、对话流程和 Web 界面仍在开发中。

## 一项任务如何执行

一次科研任务（Task）由一组有序的操作（Operation）组成。每个操作调用一个原生函数。上传数据和任务保存的成果都登记为科研对象（Object）。

1. **准备输入**　复用规划阶段取得的工具、对象和资源记录，批量补齐缺失信息。
2. **按计划执行**　每个操作按需取得输入。同一任务内可以继续使用原地修改的对象、上游函数的返回值或上游写出的文件路径。
3. **保存成果**　所有操作完成后，保存内存中的科研对象，将它们与原生函数写出的文件一起登记。后续任务可通过对象 UUID 直接复用成果。

[存储与引用说明](docs/storage.md) 介绍参数写法、输出目录、重复执行和失败时的数据状态。

## 运行环境

项目使用 Python 3.11，主要科研依赖安装在 Conda 环境 `agent` 中。项目自行维护的外部包放在 `third_party/`。在已准备好依赖的环境中，从仓库根目录以 editable 模式安装以下三个包。

```bash
conda activate agent
python -m pip install \
    --no-deps \
    --no-build-isolation \
    -e ./third_party/epiagent \
    -e ./third_party/epizoo \
    -e ./third_party/episcanpy
```

其他科研包直接使用环境中安装的版本。

[配置示例](config.example.json) 中的 `data_root` 指向运行数据根目录。首次使用时，`initialize(data_root)` 创建 SQLite 数据库、缺少的表和索引，以及工作目录。新库的工具和资源清单为空。使用已有数据库时可直接读取原有清单。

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

从仓库根目录运行测试。测试使用临时数据库和合成数据，无需连接正式数据库或加载模型权重。

```bash
conda run -n agent python -B -m unittest discover -s tests -v
```

## 代码导航

| 目录 | 职责 |
|---|---|
| `agent/` | 对话流程和任务组织 |
| `llm/` | 需求理解、工具选择和任务规划 |
| `runtime/` | 解析输入、调用原生函数、执行任务和整理成果 |
| `science/` | 自研科研功能和通用数据格式读写 |
| `storage/` | SQLite 表结构、清单和业务记录 |
| `third_party/` | 项目自行维护的外部科研包 |
| `web/` | 用户界面和交互服务 |
| `tests/` | 自动化测试 |
