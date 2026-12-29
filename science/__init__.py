"""让原生工具和模型入口使用项目自带的同一份模型实现。"""
from pathlib import Path
import sys

_vendor = Path(__file__).resolve().parents[1] / "third_party"
sys.path[:0] = [str(_vendor / package) for package in ("epiagent", "epizoo")]
