"""各入口使用相同的配置路径和数据目录。"""

import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = (PROJECT if (PROJECT / "pyproject.toml").is_file() else Path.cwd()) / "config.json"


def load_config(path=DEFAULT_CONFIG):
    path = Path(path).expanduser().absolute()
    config = json.loads(path.read_text(encoding="utf-8"))
    root = Path(config["data_root"]).expanduser()
    config["data_root"] = (path.parent / root).resolve()
    return config
