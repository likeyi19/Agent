"""在新服务器上准备数据库，或在工具定义变化后显式更新清单。"""

import argparse
import json

from catalog import registered
from storage.catalog import insert_resources, insert_tools
from storage.config import DEFAULT_CONFIG, load_config
from storage.database import connect, initialize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="配置文件路径")
    args = parser.parse_args()
    initialize_catalog(args.config)


def initialize_catalog(path):
    root = load_config(path)["data_root"]
    tools = registered()
    folder = root / "resources"
    manifest = folder / "resources.json"
    resources = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else []

    initialize(root)
    with connect(root) as db:
        insert_tools(db, tools, update=True)
        if resources:
            existing = {row[0] for row in db.execute("SELECT id FROM resources")}
            new = [r for r in resources if r["id"] not in existing]
            ready = [r for r in new if (folder / r["path"]).is_file()]
            insert_resources(db, ready)

    print(f"数据库 {root / 'agent.sqlite'}，工具定义 {len(tools)}")
    if resources:
        print(f"新增资源 {len(ready)}，缺少文件暂跳过 {len(new) - len(ready)}")


if __name__ == "__main__":
    main()
