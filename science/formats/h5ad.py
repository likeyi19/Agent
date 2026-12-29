"""H5AD 结构与独立字段读取。由 AnnData 解码实际内容。"""

import h5py
import pandas as pd
from scipy import sparse


def matrix_info(value):
    """从内存对象或 HDF5 元数据取得结构，stored 不代表实际非零数。"""
    if value is None:
        return None
    if isinstance(value, h5py.Group):
        shape = value.attrs.get("shape")
        if shape is None:
            # obsm/varm 可以存储 DataFrame。
            index = value.attrs.get("_index")
            if index is None:
                return None
            return {"shape": [_length(value[index]), len(value.attrs["column-order"])],
                    "format": "DataFrame"}
        return {"shape": list(map(int, shape)), "dtype": str(value["data"].dtype),
                "format": value.attrs["encoding-type"].split("_")[0],
                "stored": len(value["data"])}
    info = {"shape": list(value.shape)}
    if isinstance(value, pd.DataFrame):
        return dict(info, format="DataFrame")
    if sparse.issparse(value) or getattr(value, "format", None) in ("csr", "csc"):
        stored = {"stored": int(value.nnz)} if sparse.issparse(value) else {}
        return dict(info, format=value.format, dtype=str(value.dtype), **stored)
    return dict(info, format="dense", dtype=str(value.dtype))


def _length(node):
    if isinstance(node, h5py.Dataset):
        return len(node)
    return len(node["codes" if "codes" in node else "values"])


def matrices(source):
    """对磁盘和内存提供相同的成员路径。"""
    disk = isinstance(source, h5py.Group)
    get = source.get if disk else lambda k: getattr(source, k, None)
    info = {"X": matrix_info(get("X"))}
    raw = get("raw")
    if raw is not None and not isinstance(raw, h5py.Dataset):
        info["raw/X"] = matrix_info(raw.get("X") if disk else raw.X)
    for field in ("layers", "obsm", "varm"):
        group = get(field)
        if group is not None and not isinstance(group, h5py.Dataset):
            for name, value in group.items():
                info[f"{field}/{name}"] = matrix_info(value)
    return info


def can_read_member(record, field, key):
    if not record or record.get("format") != "h5ad" or not record.get("path"):
        return False
    if field in ("obs_names", "var_names", "X"):
        return True
    if key is None:
        return field in ("obs", "var")
    return (field in ("obs", "var", "obsm", "varm", "obsp", "varp", "layers", "uns")
            and isinstance(key, str) and "/" not in key)


def read_member(path, field, key, cache):
    """同批复用已读表、列和索引，不读取其余矩阵。"""
    from anndata.io import read_elem
    import hdf5plugin

    if (field, key) in cache:
        return cache[field, key]
    if (field, None) in cache:
        return cache[field, None][key]

    with h5py.File(path, "r") as file:
        if field in ("obs_names", "var_names", "obs", "var"):
            axis = field.split("_")[0]
            table = file[axis]
            names = axis + "_names"
            if (field == axis and key is None) or isinstance(table, h5py.Dataset):
                frame = read_elem(table)
                cache[axis, None] = frame
                cache[names, None] = frame.index
                value = frame.index if field == names else frame
                return value if key is None else value[key]
            if (names, None) not in cache:
                index = table.attrs["_index"]
                cache[names, None] = pd.Index(read_elem(table[index]),
                                               name=None if index == "_index" else index)
            labels = cache[names, None]
            if field == names:
                return labels if key is None else labels[key]
            value = pd.Series(read_elem(table[key]), index=labels, name=key)
        elif field == "X":
            value = read_elem(file["X"]) if "X" in file else None
            cache[field, None] = value
            return value if key is None else value[key]
        else:
            group = file[field]
            value = read_elem(group[key]) if isinstance(group, h5py.Group) else read_elem(group)[key]
    cache[field, key] = value
    return value
