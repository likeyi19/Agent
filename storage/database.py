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


def ensure_operation_save(db):
    """保留旧操作的返回值、原地更新与文件保存行为。"""
    columns = {r[1] for r in db.execute("PRAGMA table_info(operations)")}
    if "save" not in columns:
        db.execute("ALTER TABLE operations ADD COLUMN save INTEGER NOT NULL DEFAULT 1")
    for name in ("save_inputs", "outputs", "execution", "purpose"):
        if name not in columns:
            db.execute(f"ALTER TABLE operations ADD COLUMN {name} TEXT")


def ensure_task_fields(db):
    existing = {row[1] for row in db.execute("PRAGMA table_info(tasks)")}
    for field in ("reply_language", "result_title", "result_summary"):
        if field not in existing:
            db.execute(f"ALTER TABLE tasks ADD COLUMN {field} TEXT")


def initialize(data_root):
    """初始化工作目录、数据库及数据表。"""
    (data_root / "workspaces").mkdir(parents=True, exist_ok=True)

    schema = Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")

    with connect(data_root) as db:
        db.executescript(schema)
        ensure_operation_save(db)
        ensure_task_fields(db)
        if "request" not in {r[1] for r in db.execute("PRAGMA table_info(messages)")}:
            db.execute("ALTER TABLE messages ADD COLUMN request TEXT")
        if "workspace" not in {r[1] for r in db.execute("PRAGMA table_info(conversations)")}:
            db.execute("ALTER TABLE conversations ADD COLUMN workspace TEXT NOT NULL DEFAULT 'research'")
            db.execute("UPDATE conversations SET workspace='native' WHERE title='Native Functions'")


def encode_json(value):
    """将 Python 数据转换为 JSON 字符串。"""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def decode_json(value):
    """将 JSON 字符串转换为 Python 数据。"""
    return json.loads(value) if value is not None else None