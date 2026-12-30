"""内部 Pandas 结果仍只写一个标准 CSV。读回所需的类型和轴信息随对象保存。"""

import json

import numpy as np
import pandas as pd


TABLE_ATTRIBUTES = ("comparison_background",)


def _dtype(column):
    dtype = column.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        return {"categories": dtype.categories.tolist(), "ordered": dtype.ordered}
    if dtype == object and pd.api.types.infer_dtype(column) in ("boolean", "integer", "floating"):
        return None  # 交给 Pandas 推断数值，不把数值对象转成文本
    return str(dtype) if dtype.kind in "biufOU" else None


def csv_schema(data):
    vector = isinstance(data, pd.Series)
    frame = data.to_frame() if vector else data
    index = frame.index
    fields = [index.get_level_values(i) for i in range(index.nlevels)]
    fields.extend(col for _, col in frame.items())

    # 空字段默认读作缺失。纯文本列没有缺失时原样读取，混合时只记真实空串的位置。
    nullable, empty = [], {}
    for i, col in enumerate(fields):
        if col.dtype.kind in "OU":
            if not col.isna().any():
                continue
            literals = np.flatnonzero(col.isin([""]))
            if literals.size:
                empty[str(i)] = literals.tolist()
        nullable.append(i)

    columns = frame.columns
    schema = {
        "index": index.names, "columns": columns.tolist(), "names": columns.names,
        "dtypes": [_dtype(col) for col in fields], "nullable": nullable, "empty": empty,
        "unnamed": vector and data.name is None,
    }
    return json.loads(json.dumps(schema, default=str))


def read_table(path, schema, vector):
    # 索引先作为普通列按位置解析，避免 read_csv 再次推断数字条形码。
    index, names = schema["index"], schema["names"]
    types = {
        i: pd.CategoricalDtype(**dtype) if isinstance(dtype, dict) else dtype
        for i, dtype in enumerate(schema["dtypes"]) if dtype is not None
    }
    headers = len(names) + int(len(names) > 1 and any(n not in (None, "") for n in index))
    frame = pd.read_csv(
        path, skiprows=headers, header=None, names=range(len(schema["dtypes"])),
        dtype=types, keep_default_na=False, na_values={i: [""] for i in schema["nullable"]},
        float_precision="round_trip", skip_blank_lines=False,
    )
    for column, rows in schema["empty"].items():
        frame.iloc[rows, int(column)] = ""
    frame.set_index(list(range(len(index))), inplace=True)
    frame.index.names = index
    labels = schema["columns"]
    if len(names) > 1:
        frame.columns = pd.MultiIndex.from_tuples(list(map(tuple, labels)), names=names)
    else:
        frame.columns = pd.Index(labels, name=names[0])
    if vector:
        series = frame.iloc[:, 0].copy()
        if schema["unnamed"]:
            series.name = None
        return series
    return frame
