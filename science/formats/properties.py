"""科研对象属性获取。"""

import h5py
import numpy as np
import pandas as pd

from scipy import sparse
from .portable import instance

from .h5ad import matrices
from .readers import read_data
from .tables import TABLE_ATTRIBUTES, csv_schema


ANNOTATIONS = (
    "obs",
    "var",
    "obsm",
    "varm",
    "obsp",
    "varp",
    "layers",
    "uns",
)

FIELD_GROUPS = (*ANNOTATIONS, "columns", "keys")


def get_properties(data, *, saved=False):
    """从已有内存对象获取科研属性。"""

    if instance(data, "anndata", "AnnData") or instance(data, "snapatac2", "AnnData"):
        properties = {
            "shape": list(data.shape),
        }

        if instance(data, "anndata", "AnnData") and not data.isbacked:
            properties["matrices"] = matrices(data)

        for name in ANNOTATIONS:
            value = getattr(data, name, None)

            if value is None:
                continue

            if name in ("obs", "var"):
                properties[name] = list(map(str, value.columns))
                if isinstance(value, pd.DataFrame):
                    properties[name + "_index"] = {"name": None if value.index.name is None else str(value.index.name),
                                                  "examples": list(map(str, value.index[:3]))}
            else:
                properties[name] = list(map(str, value.keys()))

        return properties

    if isinstance(data, pd.Index):
        props = {"shape": list(data.shape), "dtype": str(data.dtype)}
        if saved:
            props["csv_schema"] = csv_schema(pd.DataFrame(index=data))
        return props

    if isinstance(data, (pd.DataFrame, pd.Series)):
        # 只记录 CSV 不能从单层表头推断的轴层数。
        headers = data.columns.nlevels if isinstance(data, pd.DataFrame) else 1
        axes = [data.index.nlevels, headers]
        meta = {"csv_axes": axes} if axes != [1, 1] else {}
        if isinstance(data, pd.DataFrame):
            meta.update({k: data.attrs[k] for k in TABLE_ATTRIBUTES if k in data.attrs})
        if saved:
            meta["csv_schema"] = csv_schema(data)
        if isinstance(data, pd.Series):
            return {**meta, "shape": list(data.shape), "dtype": str(data.dtype)}
    else:
        meta = {}

    if isinstance(data, pd.DataFrame) or instance(data, "polars", "DataFrame"):
        return {
            **meta,
            "shape": list(data.shape),
            "columns": list(map(str, data.columns)),
            "dtypes": list(map(str, data.dtypes)),
        }

    if instance(data, "polars", "Series"):
        return {
            "shape": list(data.shape),
            "dtype": str(data.dtype),
        }

    if isinstance(data, np.ndarray) or sparse.issparse(data):
        return {
            "shape": list(data.shape),
            "dtype": str(data.dtype),
            "sparse": sparse.issparse(data),
        }

    if isinstance(data, dict):
        return {"keys": list(map(str, data))}

    if isinstance(data, (list, tuple)):
        return {"length": len(data)}

    return {}


def read_properties(path, format, data_type=None):
    """从支持轻量读取的科研文件中获取属性。"""

    format = format.lower()

    if format == "h5ad":
        import hdf5plugin  # 与成员读取共用压缩支持，索引本身也可能压缩。
        with h5py.File(path, "r") as file:
            properties = {"matrices": matrices(file)}

            def text(value):
                if isinstance(value, bytes):
                    return value.decode()
                return str(value)

            dimensions = []

            for name in ("obs", "var"):
                group = file[name]

                if isinstance(group, h5py.Dataset):
                    dimensions.append(group.shape[0])
                    properties[name] = list(group.dtype.names or ())
                    continue

                index = text(group.attrs.get("_index", "_index"))

                if index in group:
                    values = group[index]

                    if isinstance(values, h5py.Group):
                        dimensions.append(values["codes" if "codes" in values else "values"].shape[0])
                    else:
                        dimensions.append(values.shape[0])
                        # 仅在已打开的文件中读取普通索引的开头，不加载分类字典或整个轴。
                        properties[name + "_index"] = {
                            "name": None if index == "_index" else index,
                            "examples": [text(v) for v in values[:3]],
                        }

                columns = group.attrs.get("column-order")

                if columns is None:
                    columns = [
                        key for key in group.keys()
                        if key != index
                    ]

                properties[name] = list(map(text, columns))

            if len(dimensions) == 2:
                properties["shape"] = dimensions
            elif "X" in file:
                x = file["X"]
                shape = x.shape if isinstance(x, h5py.Dataset) else x.attrs.get("shape")
                if shape is not None:
                    properties["shape"] = list(map(int, shape))

            for name in ANNOTATIONS[2:]:
                entry = file.get(name)
                if isinstance(entry, h5py.Dataset):
                    properties[name] = list(entry.dtype.names or ())
                else:
                    properties[name] = list(entry) if entry is not None else []

            return properties

    if format == "npy":
        data = np.load(path, mmap_mode="r", allow_pickle=False)
        return get_properties(data)

    if format == "npz":
        with np.load(path, allow_pickle=False) as data:
            if "shape" in data and "format" in data:
                return {
                    "shape": data["shape"].tolist(),
                    "sparse": True,
                }

            return {"keys": data.files}

    if format == "csv":
        data = pd.read_csv(
            path,
            nrows=0,
            index_col=0 if data_type in ("table", "vector") else None,
        )

        return {
            "columns": list(map(str, data.columns)),
        }

    if format == "parquet":
        import polars as pl
        schema = pl.read_parquet_schema(path)

        return {
            "columns": list(schema),
            "dtypes": list(map(str, schema.values())),
        }

    return {}


def describe(obj, directory, loaded, *, content=False):
    """按需补充结构属性。只有显式查阅详情时才返回正文。"""
    known = obj["properties"]
    fmt = (obj["format"] or "").lower()
    ref = obj["id"]
    data_type = obj["type"]
    path = directory / obj["path"] if obj.get("path") else None
    value = obj.get("content")
    actual = {}

    if fmt == "h5ad" and all(k in known for k in (("shape", "matrices", *ANNOTATIONS) if content else ANNOTATIONS)):
        return {}, None
    if ref in loaded:
        value = loaded[ref]
        actual = get_properties(value)
        if fmt not in ("json", "txt") or data_type == "PyDiGraph":
            value = None
    elif path is None:
        actual = get_properties(value)
    elif fmt in ("json", "txt") and data_type != "PyDiGraph":
        # JSON 无独立文件头。查字典字段时只解析一次，执行时复用。
        need_keys = fmt == "json" and data_type in (None, "dict", "path") and "keys" not in known
        if content or (need_keys and "length" not in known):
            value = loaded[ref] = read_data(path, fmt, data_type)
            actual = get_properties(value)
    else:
        required = {
            "h5ad": ("shape", "matrices", *ANNOTATIONS),
            "npy": ("shape", "dtype", "sparse"),
            "npz": () if "keys" in known else ("shape", "sparse"),
            "csv": ("columns",),
            "parquet": ("columns", "dtypes"),
        }.get(fmt, ())
        if data_type == "vector" and "dtype" in known and fmt in ("csv", "parquet"):
            required = ()
        if not content:
            required = [name for name in required if name in FIELD_GROUPS]
        if any(name not in known for name in required):
            actual = read_properties(path, fmt, data_type)

    return {k: v for k, v in actual.items() if k not in known}, value if content else None


def result_value(value):
    """提供指标及保留全部行列和标签的表格。"""
    if instance(value, "polars", "Series"):
        value = value.to_frame()
    if instance(value, "polars", "DataFrame"):
        return {"shape": list(value.shape), "preview_csv": value.write_csv()}
    if isinstance(value, pd.Index):
        return {"shape": list(value.shape), "preview_csv": pd.DataFrame(index=value).to_csv(na_rep="<missing>")}
    if isinstance(value, np.ndarray) and value.ndim == 1:
        value = pd.Series(value)
    if isinstance(value, (pd.Series, pd.DataFrame)):
        table = value.to_frame() if isinstance(value, pd.Series) else value
        return {
            "shape": list(table.shape),
            "preview_csv": table.to_csv(na_rep="<missing>"),
        }
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {
            str(k): v.item() if isinstance(v, np.generic) else v
            for k, v in value.items()
            if isinstance(v, (str, int, float, bool, np.integer, np.floating, np.bool_))
        } or None
    return None
