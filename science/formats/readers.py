"""科研数据文件读取。"""

import json


def _graph_data(data_class, attributes):
    """恢复调控网络的节点或边对象。"""
    data = data_class()
    vars(data).update(json.loads(attributes["attributes"]))

    return data


def read_data(path, format, data_type=None):
    """根据实际存储格式读取科研数据。"""
    format = format.lower()

    if format == "h5ad":
        import anndata
        import hdf5plugin

        return anndata.read_h5ad(path)

    if format == "npy":
        import numpy as np

        return np.load(path)

    if format == "npz":
        from scipy import sparse

        return sparse.load_npz(path)

    if format == "csv":
        import pandas as pd

        data = pd.read_csv(
            path,
            index_col=0 if data_type in ("table", "vector") else None,
        )

        if data_type == "vector":
            return data.iloc[:, 0]

        return data

    if format == "parquet":
        import polars as pl

        data = pl.read_parquet(path)

        if data_type == "vector":
            return data.to_series()

        return data

    if format == "json" and data_type == "PyDiGraph":
        import rustworkx as rx
        from snapatac2.tools import LinkData, NodeData

        return rx.from_node_link_json_file(
            str(path),
            node_attrs=lambda attrs: _graph_data(NodeData, attrs),
            edge_attrs=lambda attrs: _graph_data(LinkData, attrs),
        )

    if format == "json":
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)

    if format == "meme":
        import snapatac2 as snap

        return snap.read_motifs(str(path))

    if format == "txt":
        return path.read_text(encoding="utf-8")

    raise ValueError(f"Unsupported data format: {format}")