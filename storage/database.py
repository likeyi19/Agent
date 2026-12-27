"""数据库连接、初始化及通用数据处理。"""

import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4


def new_id():
    """生成唯一 ID。"""
    return uuid4().hex


def now():
    """获取当前 UTC 时间，精确到毫秒。"""
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


@contextmanager
def connect(data_root):
    """连接数据库，正常结束时提交，发生异常时回滚，最后关闭连接。"""
    with closing(sqlite3.connect(data_root / "agent.sqlite")) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")

        with db:
            yield db


def initialize(data_root):
    """初始化工作目录、数据库及数据表。"""
    (data_root / "workspaces").mkdir(parents=True, exist_ok=True)

    schema = Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")

    with connect(data_root) as db:
        db.executescript(schema)


def encode_json(value):
    """将 Python 数据转换为 JSON 字符串。"""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def decode_json(value):
    """将 JSON 字符串转换为 Python 数据。"""
    return json.loads(value) if value is not None else None