"""各入口使用相同的配置路径和数据目录。"""

import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = (PROJECT if (PROJECT / "pyproject.toml").is_file() else Path.cwd()) / "config.json"


DEFAULT_MODEL = "gpt-6.2-sol"
LEVELS = ("low", "medium", "high", "xhigh", "max")
OPENAI_MODELS = {
    DEFAULT_MODEL: ("GPT-6.2 Sol", "medium", LEVELS),
    "gpt-6.2-astra": ("GPT-6.2 Astra", "high", LEVELS),
    "gpt-6.1-terra": ("GPT-6.1 Terra", "medium", ("none", *LEVELS)),
    "gpt-6-luna": ("GPT-6 Luna", "medium", ("none", *LEVELS)),
    "gpt-5.6-sol": ("GPT-5.6 Sol", "medium", ("none", *LEVELS)),
}


def model_options(model, effort):
    options = {"model": model}
    if effort:
        options["reasoning"] = {"effort": effort}
    return options


def load_config(path=DEFAULT_CONFIG):
    path = Path(path).expanduser().absolute()
    config = json.loads(path.read_text(encoding="utf-8"))
    root = Path(config["data_root"]).expanduser()
    config["data_root"] = (path.parent / root).resolve()
    return config
