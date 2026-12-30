"""科研数据文件保存。"""

import json
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from plotly.basedatatypes import BaseFigure
from .portable import _json_value, instance, write_portable

from . import file_info


def _graph_attributes(data):
    """保存调控网络的节点或边属性。"""
    return {
        "attributes": json.dumps(
            vars(data),
            ensure_ascii=False,
            default=_json_value,
        )
    }


def write_data(data, path):
    """保存科研对象，返回文件路径、对象类型及存储格式。"""
    if data is None:
        return None

    if isinstance(data, Path):
        return file_info(data)

    if not isinstance(data, np.generic):
        saved = write_portable(data, path)
        if saved is not None:
            return saved

    if instance(data, "snapatac2", "AnnData"):
        path = path.with_suffix(".h5ad")
        data.write(path)
        return path, "AnnData", "h5ad"

    if instance(data, "snapatac2", "AnnDataSet"):
        path = path.with_suffix(".h5ad")
        data.to_adata(file=path).close()
        return path, "AnnData", "h5ad"

    if isinstance(data, np.ndarray) and data.dtype.hasobject:
        data = data.tolist()

    if isinstance(data, Axes):
        data = data.figure

    if isinstance(data, BaseFigure):
        from ..visualization import space_plotly_legend

        space_plotly_legend(data)
        path = path.with_suffix(".html")
        data.write_html(path)
        return path, "figure", "html"

    if hasattr(data, "savefig"):
        path = path.with_suffix(".png")
        data.savefig(path, bbox_inches="tight")
        return path, "figure", "png"

    if instance(data, "rustworkx", "PyDiGraph"):
        path = path.with_suffix(".json")

        import rustworkx as rx
        rx.node_link_json(
            data,
            path=str(path),
            node_attrs=_graph_attributes,
            edge_attrs=_graph_attributes,
        )

        return path, "PyDiGraph", "json"

    if isinstance(data, str):
        path = path.with_suffix(".txt")
        path.write_text(data, encoding="utf-8")
        return path, "string", "txt"

    if isinstance(data, np.generic):
        data = data.item()

    if isinstance(data, dict):
        data_type = "dict"

    elif isinstance(data, (list, tuple)):
        data_type = "array"

    elif isinstance(data, bool):
        data_type = "boolean"

    elif isinstance(data, int):
        data_type = "integer"

    elif isinstance(data, float):
        data_type = "number"

    else:
        data_type = type(data).__name__

    path = path.with_suffix(".json")

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            default=_json_value,
        )

    return path, data_type, "json"
