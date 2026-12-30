"""共享无损读写。按实际对象识别类型，不为处理普通表格导入全部科研包。"""
import json
import sys
from copy import copy


def _json_value(value):
    import numpy as np
    if isinstance(value, np.generic):
        return value.item()

    raise TypeError(
        f"Object of type {type(value).__name__} "
        "is not JSON serializable"
    )


def instance(value, module, name):
    return isinstance(value, getattr(sys.modules.get(module), name, ()))


def as_pandas(value):
    """只在需要 pandas 的接口转换 Polars 表或列。"""
    if instance(value, "polars", "DataFrame") or instance(value, "polars", "Series"):
        return value.to_pandas()
    return value


def matplotlib_figure(value):
    if 'matplotlib' not in sys.modules:
        return None
    from matplotlib.figure import Figure
    from matplotlib.axes import Axes
    return value if isinstance(value, Figure) else value.figure if isinstance(value, Axes) else None


def saved_plot(value, directory, save, formats=("png",)):
    """Scanpy 的一张图可返回多个 Axes。只在原文件与图能一一对应时复用。"""
    if not save:
        return None
    items = value if isinstance(value, (list, tuple)) else (value,)
    figures = {fig for item in items if (fig := matplotlib_figure(item)) is not None}
    if len(figures) != 1:
        return None
    suffix = save if isinstance(save, str) else ""
    paths = [p for p in directory.glob("*") if p.suffix[1:].lower() in formats
             and (p.name.endswith(suffix) or p.stem.endswith(suffix))
             and p.is_file() and not p.is_symlink()]
    if len(paths) == 1:
        return figures.pop(), paths[0]


def write_array(value, path):
    import numpy as np
    from scipy import sparse
    if sparse.issparse(value):
        path = path.with_suffix(".npz")
        sparse.save_npz(path, value)
        return path, "matrix", "npz"
    path = path.with_suffix(".npy")
    np.save(path, value, allow_pickle=False)
    return path, {1: "vector", 2: "matrix"}.get(value.ndim, "array"), "npy"


def write_anndata(value, path):
    """避免高层写入改变输入字符串列。仅在列表列需要编码时复制 obs。"""
    import h5py
    from anndata.io import write_elem
    columns = [k for k in value.obs.select_dtypes(include="object")
               if len(value.obs) and isinstance(value.obs[k].iloc[0], list)]
    if columns:
        data = copy(value)
        data.obs = value.obs.copy(deep=False)
        for k in columns:
            data.obs[k] = value.obs[k].map(lambda v: json.dumps(v, default=_json_value, separators=(",", ":")))
        value = data
    with h5py.File(path, "w") as handle:
        write_elem(handle, "/", value)
    return columns


def write_portable(value, path, *, native=None):
    """两种入口共用类型、文件名和读写约定。隔离进程额外返回预览需要的元数据。"""
    import numpy as np
    import pandas as pd
    from scipy import sparse
    if instance(value, "anndata", "AnnData"):
        path = path.with_suffix(".h5ad")
        columns = write_anndata(value, path)
        if columns and native is not None:
            native["json_list_columns"] = columns
        return path, "AnnData", "h5ad"
    if sparse.issparse(value) or isinstance(value, (np.ndarray, np.generic)) and not value.dtype.hasobject:
        return write_array(value, path)
    if isinstance(value, pd.Index):
        path = path.with_suffix(".csv")
        pd.DataFrame(index=value).to_csv(path)
        return path, "Index", "csv"
    if isinstance(value, (pd.DataFrame, pd.Series)):
        kind = "vector" if isinstance(value, pd.Series) else "table"
        if native is not None:
            import h5py
            from anndata.io import write_elem
            path = path.with_suffix(".h5")
            frame = value.to_frame(name="value") if kind == "vector" else value
            with h5py.File(path, "w") as handle:
                write_elem(handle, "value", frame)
            return path, kind, "h5"
        path = path.with_suffix(".csv")
        value.to_csv(path)
        return path, kind, "csv"
    if instance(value, "polars", "DataFrame") or instance(value, "polars", "Series"):
        vector = instance(value, "polars", "Series")
        frame = value.to_frame() if vector else value
        if native is not None:
            path = path.with_suffix(".arrow")
            frame.write_ipc(path)
        else:
            path = path.with_suffix(".parquet")
            frame.write_parquet(path)
        return path, "vector" if vector else "table", path.suffix[1:]


def native_files(folder):
    """Use the Native receipt, never reopen result matrices to infer their type."""
    receipt = folder / "result.json"
    if not receipt.is_file() or receipt.is_symlink():
        return {}
    result = json.loads(receipt.read_text(encoding="utf-8"))
    files = {}

    def visit(item):
        if isinstance(item, list):
            for child in item:
                visit(child)
        elif isinstance(item, dict):
            encoding = item.get("encoding")
            if item.get("object_type") and item.get("file"):
                props = {k:item[k] for k in ("shape", "dtype", "columns", "csv_schema") if k in item}
                if encoding in ("sparse", "numpy"):
                    props["sparse"] = encoding == "sparse"
                files[folder / "objects" / item["file"]] = item["object_type"], props
            for k in ("items", "key", "value", "signals", "adata"):
                if k in item and encoding != "json":
                    visit(item[k])

    visit(result.get("return_value"))
    for item in (result.get("modified_inputs") or {}).values():
        visit(item)
    return files
