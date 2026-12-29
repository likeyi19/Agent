"""科研图件的字体与按需预览。"""

import json
from functools import cache


@cache
def configure_fonts():
    """保留现有字体顺序，为缺少的中文字形补充本机字体。"""
    from matplotlib import font_manager, rcParams

    families = rcParams["font.family"]
    fonts = sorted(font_manager.fontManager.ttflist,
                   key=lambda f: ("CJK SC" not in f.name, "CJK" not in f.name))
    for entry in fonts:
        try:
            font = font_manager.get_font(entry.fname)
        except (OSError, RuntimeError):
            continue
        if all(font.get_char_index(ord(ch)) for ch in "细胞类型样本"):
            if entry.name not in families:
                rcParams["font.family"] = [*families, entry.name]
            return entry.name


def _plotly_spec(path):
    """从 Plotly 自含 HTML 读取图的 data 和 layout，不执行 HTML 或脚本。"""
    text = path.read_text(encoding="utf-8")
    call = text.rsplit("Plotly.newPlot(", 1)[-1]
    decode = json.JSONDecoder().raw_decode
    _, pos = decode(call, len(call) - len(call.lstrip()))
    data, pos = decode(call, call.index("[", pos))
    layout, _ = decode(call, call.index("{", pos))
    return {"data": data, "layout": layout}


def figure_preview(obj, path, loaded):
    """返回可直接交给视觉模型的预览，预览本身不写文件。"""
    fmt = obj["format"].lower()
    if fmt in ("png", "jpg", "jpeg", "webp"):
        return ("jpeg" if fmt == "jpg" else fmt), path.read_bytes()
    if fmt == "html" and obj.get("task_id"):
        import plotly.io as pio

        figure = loaded.get(obj["id"])
        if figure is None:
            figure = _plotly_spec(path)
        return "png", pio.to_image(figure, format="png")
    raise ValueError(f"无法直接预览 {fmt}")
