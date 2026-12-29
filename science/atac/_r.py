"""Python 和 R 之间只交换本次计算需要的轴、矩阵和表格。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import anndata as ad
import numpy as np
import pandas as pd
from scipy import io, sparse
from .programs import run


def _read(path):
    frame = pd.read_csv(path, dtype={"_id": str}, keep_default_na=False, na_values=["__NA__"])
    if "_id" in frame:
        frame = frame.set_index("_id")
        frame.index.name = None
    return frame


def native(package, function, adata=None, layer=None, options=None, *, tables=None, matrices=None, **args):
    with TemporaryDirectory(prefix=package + "-") as folder:
        work = Path(folder)
        req = dict(package=package, fn=function, options=options or {}, **args)
        req["widths"] = {}
        for key, table in (tables or {}).items():
            table.to_csv(work / f"{key}.csv", index=False, na_rep="__NA__")
        signals = dict(matrices or {})
        if adata is not None:
            for name, axis in (("cells", adata.obs_names), ("features", adata.var_names)):
                pd.DataFrame({"id": axis}).to_csv(work / f"{name}.csv", index=False)
            signals["counts"] = adata.X if layer is None else adata.layers[layer]
        for name, matrix in signals.items():
            if sparse.issparse(matrix):
                io.mmwrite(work / f"{name}.mtx", matrix.T.astype(np.float64, copy=False), symmetry="general")
            else:
                np.asarray(matrix, dtype="<f8").tofile(work / f"{name}.bin")
                req["widths"][name] = matrix.shape[1]
        (work / "request.json").write_text(json.dumps(req, default=lambda x: x.tolist()))
        run("Rscript", ["--vanilla", Path(__file__).with_name("bridge.R").resolve()], work)
        outputs = {p.stem[4:]: _read(p) for p in work.glob("out-*.csv")}
        if (work / "x.mtx").exists() or (work / "x.bin").exists():

            def read_matrix(name):
                binary = work / f"{name}.bin"
                if binary.exists():
                    return np.fromfile(binary, dtype="<f8").reshape(len(obs), len(var))
                return sparse.csr_matrix(io.mmread(work / f"{name}.mtx").T)

            def axis(name):
                if name in outputs:
                    return outputs.pop(name)
                return getattr(adata, name).copy()

            obs = axis("obs")
            var = axis("var")
            outputs["adata"] = ad.AnnData(
                read_matrix("x"),
                obs=obs,
                var=var,
                layers={p.stem[6:]: read_matrix(p.stem) for p in work.glob("layer-*")},
            )
        if len(outputs) == 1:
            return next(iter(outputs.values()))
        return outputs or None
