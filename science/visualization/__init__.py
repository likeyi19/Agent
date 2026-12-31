"""科研图件的字体与按需预览。"""

import json
from functools import cache
from contextlib import contextmanager
import sys


@contextmanager
def figure_scope():
    """解除本次调用新画布与 pyplot 的关联，返回的 Figure/Axes 仍可保存或显式续画。"""
    plt = sys.modules.get("matplotlib.pyplot")
    before = set(plt.get_fignums()) if plt else set()
    try:
        yield
    finally:
        plt = sys.modules.get("matplotlib.pyplot")
        if plt:
            for number in set(plt.get_fignums()) - before:
                plt.close(number)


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


def space_legends(fig):
    """仅在同一行的外置图例碰到下一面板时，扩宽画布并保留原面板宽度。"""
    from matplotlib.figure import Figure
    if not isinstance(fig, Figure):
        return
    axes = fig.axes
    if len(axes) < 2 or not any(ax.get_legend() for ax in axes) or fig.get_layout_engine():
        return
    renderer = getattr(fig.canvas, "get_renderer", lambda: None)()
    if renderer is None:
        return
    # 带色条的面板嵌在子网格里，首个轴是绘图区。
    panels = {}
    for ax in axes:
        spec = ax.get_subplotspec()
        if spec is not None:
            panels.setdefault(spec.get_topmost_subplotspec(), ax)
    gap = 0
    for spec, ax in panels.items():
        legend = ax.get_legend()
        grid = spec.get_gridspec()
        if not legend or spec.colspan.stop == grid.ncols or not hasattr(grid, "update"):
            continue
        right = panels.get(grid[spec.rowspan.start, spec.colspan.stop])
        if right is None or not ax.get_visible() or not right.get_visible():
            continue
        edge = legend.get_window_extent(renderer).x1
        if edge > ax.bbox.x1:
            pad = renderer.points_to_pixels(6)
            left = right.get_tightbbox(renderer).x0
            if edge + pad <= left:
                continue
            # GridSpec.update 会按网格重设面板，扣除绘图函数自行缩进的空间。
            panel = spec.get_position(fig).width * fig.bbox.width
            need = edge - ax.bbox.x1 + pad + right.bbox.x0 - left - grid.get_subplot_params(fig).wspace * panel
            if need > gap:
                gap, layout, width = need, grid, panel
    if gap and width:
        params = layout.get_subplot_params(fig)
        extra = gap * (layout.ncols - 1) / (params.right - params.left)
        fig.set_figwidth(fig.get_figwidth() + extra / fig.dpi)
        layout.update(wspace=params.wspace + gap / width)


def space_plotly_legend(fig):
    """默认图例与连续色条共用右侧时，将图例移到下方。保留显式布局。"""
    layout = fig.layout
    legend = layout.legend
    if layout.showlegend is False or any(v is not None for v in
            (legend.x, legend.y, legend.orientation, legend.xanchor, legend.yanchor)):
        return
    if not any(getattr(t, "showlegend", False) for t in fig.data):
        return
    axis = layout.coloraxis
    if (axis.showscale is not False and axis.colorbar.x is None and axis.colorbar.y is None
            and axis.colorbar.orientation != "h" and any(
                getattr(getattr(t, "marker", None), "coloraxis", None) == "coloraxis"
                or getattr(t, "coloraxis", None) == "coloraxis" for t in fig.data)):
        legend.update(orientation="h", x=0, xanchor="left", y=-0.2, yanchor="top")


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


def panel_palette(adata, color):
    """多列离散着色共享标签到颜色的映射，保留已有配色。"""
    if not isinstance(color, (list, tuple)) or len(color) < 2:
        return None
    from scanpy.pl import palettes
    import pandas as pd

    labels = {}
    for key in color:
        if key not in adata.obs:
            continue
        series = adata.obs[key]
        if not isinstance(series.dtype, pd.CategoricalDtype) and not pd.api.types.is_string_dtype(series):
            continue
        cats = pd.Categorical(series).categories
        prior = adata.uns.get(f"{key}_colors", ())
        for i, name in enumerate(cats):
            if i < len(prior):
                labels[name] = prior[i]
            else:
                labels.setdefault(name, None)
    if labels and len(labels) <= len(palettes.default_102):
        pool = next(p for p in (palettes.default_20, palettes.default_28, palettes.default_102)
                    if len(p) >= len(labels))
        available = iter(c for c in pool if c not in labels.values())
        return {key: value if value is not None else next(available) for key, value in labels.items()}
    return None
