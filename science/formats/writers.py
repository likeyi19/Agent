"""科研数据文件保存。"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import rustworkx as rx
import snapatac2 as snap
from anndata import AnnData
from matplotlib.axes import Axes
from plotly.basedatatypes import BaseFigure
from scipy import sparse


def _json_value(value):
    """转换 JSON 中的 NumPy 标量。"""
    if isinstance(value, np.generic):
        return value.item()

    raise TypeError(
        f"Object of type {type(value).__name__} "
        "is not JSON serializable"
    )


def _graph_attributes(data):
    """保存调控网络的节点或边属性。"""
    return {
        "attributes": json.dumps(
            vars(data),
            ensure_ascii=False,
            default=_json_value,
        )
    }


def file_info(path, data_type=None):
    """取得已有科研文件的路径、类型及格式。"""
    path = Path(path)
    suffixes = path.suffixes

    if len(suffixes) >= 2 and suffixes[-1].lower() in (
        ".gz", ".bgz", ".bz2", ".xz", ".zst",
    ):
        format = "".join(suffixes[-2:]).lstrip(".").lower()

    else:
        format = path.suffix.lstrip(".").lower()

    if data_type is None or data_type == "file":
        if format == "h5ad":
            data_type = "AnnData"

        elif format in (
            "png", "jpg", "jpeg", "svg",
            "pdf", "tif", "tiff", "webp",
        ):
            data_type = "figure"

        else:
            data_type = "path"

    return path, data_type, format


def write_data(data, path):
    """保存科研对象，返回文件路径、对象类型及存储格式。"""
    if data is None:
        return None

    if isinstance(data, Path):
        return file_info(data)

    if isinstance(data, AnnData):
        path = path.with_suffix(".h5ad")
        data.write_h5ad(path)
        return path, "AnnData", "h5ad"

    if isinstance(data, snap.AnnData):
        path = path.with_suffix(".h5ad")
        data.write(path)
        return path, "AnnData", "h5ad"

    if isinstance(data, snap.AnnDataSet):
        path = path.with_suffix(".h5ad")
        data.to_adata(file=path).close()
        return path, "AnnData", "h5ad"

    if sparse.issparse(data):
        path = path.with_suffix(".npz")
        sparse.save_npz(path, data)
        return path, "matrix", "npz"

    if isinstance(data, np.ndarray):
        if data.dtype.hasobject:
            data = data.tolist()
        else:
            path = path.with_suffix(".npy")
            np.save(path, data)

            data_type = {
                1: "vector",
                2: "matrix",
            }.get(data.ndim, "array")

            return path, data_type, "npy"

    if isinstance(data, (pd.DataFrame, pd.Series)):
        path = path.with_suffix(".csv")
        data.to_csv(path)

        data_type = "vector" if isinstance(data, pd.Series) else "table"

        return path, data_type, "csv"

    if isinstance(data, (pl.DataFrame, pl.Series)):
        path = path.with_suffix(".parquet")

        if isinstance(data, pl.Series):
            data.to_frame().write_parquet(path)
            return path, "vector", "parquet"

        data.write_parquet(path)
        return path, "table", "parquet"

    if isinstance(data, Axes):
        data = data.figure

    if isinstance(data, BaseFigure):
        path = path.with_suffix(".html")
        data.write_html(path)
        return path, "figure", "html"

    if hasattr(data, "savefig"):
        path = path.with_suffix(".png")
        data.savefig(path)
        return path, "figure", "png"

    if isinstance(data, rx.PyDiGraph):
        path = path.with_suffix(".json")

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