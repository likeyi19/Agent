#!/usr/bin/env bash
# Build the compatible Python interface with the upstream Leiden convergence fix.
set -euo pipefail

if python -c 'import igraph as g; raise SystemExit((g.__version__, g.__igraph_version__) != ("0.11.9", "0.10.17"))'; then
    echo 'Python igraph 0.11.9 / C igraph 0.10.17 已安装。'
    exit 0
fi

work=$(mktemp -d "${TMPDIR:-/tmp}/agent-igraph.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
cd "$work"
curl -fsSL --retry 3 https://files.pythonhosted.org/packages/source/i/igraph/igraph-0.11.9.tar.gz | tar -xz
curl -fsSL --retry 3 https://github.com/igraph/igraph/releases/download/0.10.17/igraph-0.10.17.tar.gz | tar -xz
mv igraph-0.11.9/vendor/source/igraph original-core
mv igraph-0.10.17 igraph-0.11.9/vendor/source/igraph
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
export IGRAPH_CMAKE_EXTRA_ARGS="-DIGRAPH_ENABLE_LTO=OFF"
python -m pip wheel --no-deps --wheel-dir wheels ./igraph-0.11.9
python -m pip install --no-deps --target probe wheels/*.whl
PYTHONPATH="$work/probe" python - <<'PY'
import signal
import igraph as ig

print("Python igraph", ig.__version__, "/ C igraph", ig.__igraph_version__)
if ig.__igraph_version__ != "0.10.17":
    raise SystemExit("新构建未使用 C igraph 0.10.17，保留当前安装。")
# On a complete graph the initial singleton partition is already stable at high resolution.
signal.alarm(10)
graph = ig.Graph.Full(12)
groups = graph.community_leiden(objective_function="modularity", resolution=1.5, n_iterations=-1)
signal.alarm(0)
if len(groups) != graph.vcount():
    raise SystemExit("Leiden 收敛检查失败，保留当前安装。")
print("Leiden 收敛检查通过。")
PY
python -m pip install --no-deps --force-reinstall wheels/*.whl
python -c 'import igraph as g; print("Python igraph", g.__version__, "/ C igraph", g.__igraph_version__); raise SystemExit(g.__igraph_version__ != "0.10.17")'
