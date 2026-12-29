"""离线 MSBio 计算和已有 Metascape 报告读取相互独立。"""

import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pandas as pd

from .programs import run, _flags


def msbio_targets(gene_file, out_dir, options=None, enrichment=None):
    """用已部署并许可的 MSBio 对基因列表运行转录因子靶基因富集（Metascape 类别 16）。"""
    default = Path(__file__).resolve().parents[3] / "agent-data" / "runtimes"
    root = Path(os.getenv("AGENT_RUNTIME_DIR", default)) / "msbio"
    image = os.getenv("AGENT_MSBIO_IMAGE", str(root / "msbio2.sif"))
    license_dir = os.getenv("AGENT_MSBIO_LICENSE_DIR", str(root / "license"))
    settings = dict(l_GO=True, S_go_category=[16], l_QC=True, S_qc_category=[16])
    settings.update(enrichment or {})
    with TemporaryDirectory() as tmp:
        home = Path(tmp) / "home"
        home.mkdir()
        data = Path(tmp) / "data"
        data.mkdir()
        name = "input" + Path(gene_file).suffix
        shutil.copyfile(gene_file, data / name)
        (data / "option.json").write_text(json.dumps({"enrichment": settings}))
        run(
            "apptainer",
            [
                "run",
                "--cleanenv",
                "--contain",
                "--home",
                home,
                "--writable-tmpfs",
                "--bind",
                f"{data}:/data",
                "--bind",
                f"{license_dir}:/license:ro",
                image,
                "/msbio/mylib/ms/smsbio2.sh",
                "-p",
                "-o",
                "/data/result",
                "--option",
                "/data/option.json",
                *_flags(options, "-"),
                "/data/" + name,
            ],
            tmp,
        )
        shutil.make_archive(str(Path(out_dir) / "metascape"), "zip", data / "result")


def metascape_targets(report):
    """从已有 Metascape ZIP 提取转录因子靶基因结果，保留原始各列表统计列和成员表。"""
    tables = {}
    with ZipFile(report) as archive:
        for member in archive.namelist():
            path = Path(member)
            if path.name not in {
                "GO_Transcription_Factor_Targets.csv",
                "QC_GO_AllLists.csv",
                "GO_AllLists.csv",
                "GO_membership.csv",
            }:
                continue
            with archive.open(member) as stream:
                frame = pd.read_csv(stream)
            if path.name != "GO_Transcription_Factor_Targets.csv":
                category = frame.get("Category", pd.Series(index=frame.index, dtype=str))
                number = frame.get("CategoryID", pd.Series(index=frame.index, dtype=float))
                frame = frame.loc[
                    category.eq("Transcription Factor Targets")
                    | pd.to_numeric(number, errors="coerce").eq(16)
                ]
            tables[path.stem] = frame
    return tables
