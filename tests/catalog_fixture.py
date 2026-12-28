"""Runtime-facing fields for tools exercised here. Matches the v3 catalog."""

TOOLS = {
    "episcanpy.pl.histogram": {
        "parameters": {
            "adata": {"type": "AnnData", "required": True},
            "key": {"type": "string", "required": True},
            "save": {"type": ["path", "boolean", "null"], "default": None},
            "print_statistics": {"type": "boolean", "default": True},
        },
        "outputs": {
            "file": {"figure": {"type": "figure", "path_parameter": "save"}},
        },
    },
    "episcanpy.pp.binarize": {
        "parameters": {
            "adata": {"type": "AnnData", "required": True},
            "copy": {"type": "boolean", "default": False},
        },
        "outputs": {
            "return": {},
            "inplace": {"adata": {"when": {"copy": False}}},
        },
    },
    "episcanpy.pp.find_elbow": {
        "parameters": {
            "adata": {"type": "AnnData", "required": True},
            "save": {"type": ["path", "boolean", "null"], "default": None},
        },
        "outputs": {
            "return": {},
            "file": {"figure": {"type": "figure", "path_parameter": "save"}},
        },
    },
    "episcanpy.pp.imputation_met": {
        "parameters": {
            "adata": {"type": "AnnData", "required": True},
            "number_cell_covered": {"type": "integer", "default": 10},
            "copy": {"type": "boolean", "default": False},
            "save": {"type": ["path", "null"], "default": None},
        },
        "outputs": {
            "return": {},
            "inplace": {"adata": {}},
            "file": {"file": {"type": "file", "path_parameter": "save", "format": "h5ad", "same_as_return": True}},
        },
    },
    "scanpy.pp.normalize_total": {
        "parameters": {
            "adata": {"type": "AnnData", "required": True},
            "target_sum": {"type": ["number", "null"], "default": None},
            "copy": {"type": "boolean", "default": False},
            "inplace": {"type": "boolean", "default": True},
        },
        "outputs": {
            "return": {},
            "inplace": {"adata": {"when": {"inplace": True, "copy": False}}},
        },
    },
    "scanpy.pp.log1p": {
        "parameters": {
            "data": {"type": ["AnnData", "matrix"], "required": True},
            "copy": {"type": "boolean", "default": False},
        },
        "outputs": {
            "return": {},
            "inplace": {"data": {"when": {"copy": False, "return": None}}},
        },
    },
    "scanpy.pp.pca": {
        "parameters": {
            "data": {"type": ["AnnData", "matrix"], "required": True},
            "n_comps": {"type": ["integer", "null"], "default": None},
            "copy": {"type": "boolean", "default": False},
        },
        "outputs": {
            "return": {},
            "inplace": {"data": {"when": {"copy": False, "return": None}}},
        },
    },
    "scanpy.pl.dendrogram": {
        "parameters": {
            "adata": {"type": "AnnData", "required": True},
            "groupby": {"type": "string", "required": True},
            "show": {"type": ["boolean", "null"], "default": None},
        },
        "outputs": {
            "return": {},
        },
    },
    "snapatac2.ex.export_fragments": {
        "parameters": {
            "adata": {"type": ["AnnData", "AnnDataSet"], "required": True},
            "groupby": {"type": ["string", "array", "vector"], "required": True},
            "out_dir": {"type": "path", "default": "./"},
            "suffix": {"type": "string", "default": ".bed.zst"},
            "compression": {"type": ["string", "null"], "default": None},
        },
        "outputs": {
            "file": {"fragments": {"type": "file"}},
        },
    },
    "snapatac2.pl.valid_cells": {
        "parameters": {
            "values": {"type": ["vector", "array"], "required": True},
            "show": {"type": "boolean", "default": True},
            "out_file": {"type": ["path", "string", "null"], "default": None},
        },
        "outputs": {
            "return": {},
            "file": {"figure": {"type": "figure", "path_parameter": "out_file"}},
        },
    },
    "snapatac2.pp.import_fragments": {
        "parameters": {
            "fragment_file": {"type": ["path", "array"], "required": True},
            "file": {"type": ["path", "array", "null"], "default": None},
            "chrom_sizes": {"type": ["Genome", "dict"], "required": True},
            "min_num_fragments": {"type": "integer", "default": 200},
            "n_jobs": {"type": "integer", "default": 8},
        },
        "outputs": {
            "return": {},
            "file": {"adata": {"type": "AnnData", "path_parameter": "file"}},
        },
    },
    "snapatac2.pp.make_fragment_file": {
        "parameters": {
            "bam_file": {"type": "path", "required": True},
            "output_file": {"type": "path", "required": True},
            "barcode_tag": {"type": ["string", "null"], "default": None},
            "shift_left": {"type": "integer", "default": 4},
            "shift_right": {"type": "integer", "default": -5},
        },
        "outputs": {
            "return": {},
            "file": {"fragments": {"type": "file", "path_parameter": "output_file"}},
        },
    },
    "snapatac2.read_motifs": {
        "parameters": {
            "filename": {"type": ["path", "string"], "required": True},
        },
        "outputs": {
            "return": {},
        },
    },
    "snapatac2.tl.aggregate_X": {
        "parameters": {
            "adata": {"type": ["AnnData", "AnnDataSet"], "required": True},
            "groupby": {"type": ["string", "array", "vector", "null"], "default": None},
            "file": {"type": ["path", "null"], "default": None},
        },
        "outputs": {
            "return": {},
            "file": {"adata": {"type": "AnnData", "path_parameter": "file"}},
        },
    },
}
