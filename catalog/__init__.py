"""唯一随源码发布的函数索引。只读数据，初始化不导入科研包。"""
from functools import cache
import json
from pathlib import Path


@cache
def tools():
    rows = json.loads(Path(__file__).with_name("tools.json").read_text(encoding="utf-8"))
    return {row["name"]: row for row in rows}


def registered():
    return [row for row in tools().values() if "id" in row]
