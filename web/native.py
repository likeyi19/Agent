"""Installed Native Functions. Only resolved object files cross the process boundary."""
from asyncio import CancelledError
from functools import lru_cache
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from runtime.functions import native_packages
from storage import catalog, objects
from storage.database import new_id

HERE = Path(__file__).resolve().parent
PACKAGES = {
    **dict.fromkeys(native_packages(), "Python"),
    **dict.fromkeys(("Signac", "chromVAR", "motifmatchr", "cicero", "ArchR", "monaLisa"), "R"),
    "MACS3": "CLI", "bedtools": "CLI",
}


R_ENV = {"Signac":"signac", "chromVAR":"chromvar", "motifmatchr":"chromvar",
         "cicero":"cicero", "ArchR":"archr", "monaLisa":"archr"}


def executable(package):
    runtime = R_ENV.get(package, package.lower())
    name = "Rscript" if package in R_ENV else runtime
    key = "AGENT_" + package.upper() + ("_RSCRIPT" if package in R_ENV else "_EXECUTABLE")
    root = Path(os.environ["AGENT_RUNTIME_DIR"])
    local = root / runtime / "env/bin" / name
    path = os.environ.get(key) or (str(local) if local.is_file() else shutil.which(name) or name)
    # agent/bin/Rscript 可链接到另一个 Conda 环境。执行和只读挂载使用同一路径。
    return str(Path(path).resolve()) if package in R_ENV and Path(path).is_file() else path


def command(package):
    language = PACKAGES[package]
    if language == "R":
        return [executable(package), "--vanilla", str(HERE / "native.R")]
    python = sys.executable
    if package == "MACS3":
        runner = Path(executable(package)).with_name("python")
        if runner.is_file():
            python = str(runner)
    return [python, "-I", str(HERE / ("native_cli.py" if language == "CLI" else "native_python.py"))]


def launch(package, stage, args, paths=()):
    cmd = command(package)
    # Python、R 和 CLI 共用工作目录及可复用对象目录。
    (stage / "work").mkdir(exist_ok=True)
    if args[0] != "--discover":
        (stage / "objects").mkdir()
    env = dict(PATH=os.environ["PATH"], HOME="/tmp/home", LANG="C.UTF-8",
               MPLBACKEND="Agg", NUMBA_CACHE_DIR="/tmp/numba", TMPDIR="/tmp",
               PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1")
    for name in ("CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH"):
        if name in os.environ:
            env[name] = os.environ[name]
    sandbox = ["bwrap", "--die-with-parent", "--unshare-all", "--proc", "/proc",
               "--dev", "/dev", "--tmpfs", "/tmp", "--dir", "/tmp/home", "--dir", "/dev/shm"]
    readonly = ["/usr", "/bin", "/lib", "/lib64", "/sbin", "/etc/ld.so.cache", "/etc/fonts",
                "/etc/passwd", "/etc/group", "/etc/localtime", "/sys", sys.prefix, HERE,
                HERE.parent / "catalog", HERE.parent / "science", HERE.parent / "third_party", HERE.parent / "storage", HERE.parent / "runtime"]
    if PACKAGES[package] == "R":
        # Debian 系统的 /usr/bin/which 通过 alternatives 链接，R 启动时会调用它。
        readonly.extend([Path(cmd[0]).parent.parent, "/etc/R", "/etc/alternatives"])
    if PACKAGES[package] == "CLI":
        readonly.extend([Path(cmd[0]).parent.parent, executable(package)])
    for path in dict.fromkeys(map(Path, readonly)):
        if path.is_absolute() and path.exists() and str(path) != "/":
            sandbox.extend(["--ro-bind", str(path), str(path)])
    for dev in Path("/dev").glob("nvidia*"):
        sandbox.extend(["--dev-bind", str(dev), str(dev)])
    sandbox.extend(["--bind", str(stage), str(stage), "--chdir", str(stage / "work")])
    for src, target in paths:
        sandbox.extend(["--ro-bind", str(src), str(target)])
    log = stage / ".log"
    with log.open("wb") as output:
        result = subprocess.run([*sandbox, *cmd, *map(str, args)], env=env, stdout=output, stderr=output)
    if result.returncode:
        error = stage / "error.json"
        if error.exists():
            raise RuntimeError(json.loads(error.read_text())["message"])
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 3000))
            raise RuntimeError(stream.read().decode(errors="replace") or f"{package}: {result.returncode}")


@lru_cache(maxsize=None)
def discover(package):
    with TemporaryDirectory() as tmp:
        stage = Path(tmp).resolve()
        result = stage / "functions.json"
        launch(package, stage, ["--discover", executable(package) if PACKAGES[package] == "CLI" else package, "*", result])
        return json.loads(result.read_text())


def prepare(db, cid, request):
    """Keep the invocation and its UUID references in the existing operation record."""
    key = catalog.ensure_tool(db, "web.native.call", summary="Native Functions",
                              parameters={"files":{"type":"path"}, "request":{}, "out_dir":{"type":"path"}})
    files = {}
    def collect(value):
        if isinstance(value, list):
            for item in value:
                collect(item)
        elif isinstance(value, dict):
            for field, item in value.items():
                if field in ("resource_id", "model_resource_id", "ontology_resource", "annotation_resource") and item:
                    files[item] = {"ref": item}
                else:
                    collect(item)
    collect(request["inputs"])
    # A genome with an index must be mounted next to it for native FASTA readers.
    resources = catalog.load_resources(db, list(files))
    for row in resources.values():
        props = row["properties"]
        if props.get("fasta_index_id"):
            files[props["fasta_index_id"]] = {"ref": props["fasta_index_id"]}
        if props.get("model"):
            request.setdefault("model_names", {})[row["id"]] = props["model"]
    inputs = objects.load_objects(db, cid, list(files.keys() - resources.keys()))
    for item in request["inputs"].values():
        obj = inputs.get(item.get("resource_id"))
        if item.get("adapter") == "saved":
            if not obj or obj["type"] == "path":
                item["adapter"] = "file"
            else:
                item.update(data_type=obj["type"], format=obj["format"])
        if obj and item.get("adapter") in ("dataframe", "saved") and obj["properties"].get("csv_schema"):
            item.update(data_type=obj["type"], csv_schema=obj["properties"]["csv_schema"])
    return key, {"files": files, "request": request}, inputs, resources


def relative(name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(name)
    return path


def r_input(binding, path, stage):
    adapter = binding["adapter"]
    if adapter == "dataframe":
        return dict(adapter="r_dataframe", path=str(path), separator=binding.get("separator", ","))
    if adapter in ("r_matrix", "matrix", "sparse", "numpy", "column"):
        import numpy as np
        from scipy.io import mmwrite
        from scipy.sparse import coo_matrix
        if adapter == "r_matrix":
            import anndata
            adata = anndata.read_h5ad(path)
            value = adata.X
            rows, cols = list(adata.obs_names), list(adata.var_names)
            if binding.get("orientation") == "transpose":
                value, rows, cols = value.T, cols, rows
            binding.update(row_names=rows, column_names=cols)
        elif adapter == "numpy":
            value = np.load(path, allow_pickle=False)
            if value.ndim == 1:
                return dict(adapter="vector", value=value.tolist())
        elif adapter == "sparse":
            from scipy.sparse import load_npz
            if binding.get("format") != "npz":
                return dict(adapter="r_matrix", path=str(path))
            value = load_npz(path)
        else:
            import pandas as pd
            table = pd.read_csv(path, sep=binding.get("separator", ","))
            if adapter == "column":
                return dict(adapter="vector", value=table[binding["column"]].tolist())
            value = table.to_numpy()
        target = stage / (new_id() + ".mtx")
        mmwrite(target, coo_matrix(value))
        binding.update(adapter="r_matrix", path=str(target), dense=adapter in ("numpy", "matrix"))
    return binding


def call(request, files, out_dir):
    package = request["package"]
    language = PACKAGES[package]
    stage = Path(out_dir)
    work = stage / "work"
    mounts = []
    with TemporaryDirectory(dir=stage) as temp:
        scratch = Path(temp)
        def mount(key, dest=None):
            source = Path(files[key])
            dest = dest or scratch / relative(key) / source.name
            if (source, dest) not in mounts:
                mounts.append((source, dest))
            return str(dest)

        def bind(item):
            mode = item.get("adapter", "")
            if mode == "array" and language == "R":
                import numpy as np
                from scipy.io import mmwrite
                from scipy.sparse import coo_matrix
                array = np.asarray(json.loads(item["json"]))
                if array.ndim == 1:
                    return dict(adapter="vector", json=item["json"])
                target = scratch / (new_id()+".mtx")
                mmwrite(target, coo_matrix(array))
                return dict(adapter="r_matrix", path=str(target), dense=True)
            if mode == "directory":
                base = scratch / new_id()
                base.mkdir()
                for member in item["members"]:
                    target = base / relative(member["relative_path"])
                    if member.get("empty"):
                        target.parent.mkdir(exist_ok=True, parents=True)
                        target.touch()
                    else:
                        mount(member["resource_id"], target)
                return dict(adapter="value", value=str(base))
            if mode == "files":
                return dict(adapter="value", value=[mount(m["resource_id"]) for m in item["members"]])
            if mode == "goea_study":
                item.update(ontology=mount(item["ontology_resource"]), annotation=mount(item["annotation_resource"]))
            key = item.get("resource_id") or item.get("model_resource_id")
            if key:
                if mode == "library_genome":
                    source = Path(files[key])
                    ref = [dict(path=mount(key))]
                    for k, path in files.items():
                        if path == str(source) + ".fai":
                            ref.append(dict(path=mount(k, scratch / key / Path(path).name)))
                    return dict(adapter=mode, reference=ref)
                path = mount(key)
                if mode == "file":
                    if item.get("history"):
                        mount(item["history"]["resource_id"], Path(path).with_name("training.csv"))
                    return dict(adapter="value", value=path)
                item.update(path=path, model_name=request.get("model_names", {}).get(key))
                if language == "R":
                    return r_input(item, files[key], scratch)
            if mode in ("cell_loader", "model", "weights"):
                item["package"] = package
            if mode == "weights":
                item["adapter"] = "model"
            if mode == "library_state_dict":
                item["adapter"] = "state_dict"
            if mode in ("trainer", "sequence_trainer"):
                item.update(annotation="AnnotationTrainer" in request["function"],
                            posttraining="PostTrainer" in request["function"], cancer="CancerTrainer" in request["function"])
            for field in ("loader", "val_loader", "model", "group_embeddings"):
                if isinstance(item.get(field), dict):
                    item[field] = bind(item[field])
            return item

        request["inputs"] = {key: bind(item) for key, item in request["inputs"].items()}
        request["stage"] = str(stage)
        if language == "CLI":
            request["executable"] = executable(package)
        for key, value in request["outputs"].items():
            directory = isinstance(value, dict)
            path = work / relative(value["directory"] if directory else value)
            (path if directory else path.parent).mkdir(parents=True, exist_ok=True)
            request["parameters"][key] = str(path)
        payload = scratch / "request.json"
        payload.write_text(json.dumps(request))
        try:
            launch(package, stage, [payload], mounts)
        except (CancelledError, Exception) as error:
            # 隔离进程可能直接退出，来不及执行训练器的收尾逻辑。
            summary = stage / "completed/training_summary.json"
            if summary.is_file():
                from science.models.history import finalize_interrupted
                finalize_interrupted(summary, "canceled" if isinstance(error, CancelledError) else "failed")
            raise
        finally:
            for name in (".log", "execution.json", "preview.json", "error.json", "stderr.txt", "stdout.txt"):
                (stage / name).unlink(missing_ok=True)
