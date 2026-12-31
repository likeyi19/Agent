# 在 Linux 上安装 Agent 科研环境

适用于 Linux x86-64、Bash 和 Conda。日常只激活 Python 3.11 环境 `agent`。使用 R 工具时，另建同级的 `agent-r` 环境。

| 要做的事 | 安装范围 |
|---|---|
| 先体验 Web、会话和文件上传 | 获取源码，安装并启动 Web |
| 使用 AI Research 或基础分析工具 | 增加第 1 节的基础分析环境。AI Research 还需要模型凭据 |
| 使用 EpiAgent、EpiZoo 或 epiScanpy | 第 1 节选择完整模型环境，按第 4 节准备所需资源 |
| 使用 R 包或命令行程序 | 根据任务补充第 2、3 节 |
| 可信团队内测 | 补装 Online 依赖并配置访问方式 |

## 获取源码

```bash
git clone --depth 1 https://github.com/likeyi19/Agent.git
cd Agent
```

已有仓库直接进入项目目录，后续用 `git pull --ff-only` 更新。以下命令从仓库根目录执行。

## 安装并启动 Web

```bash
conda create -n agent -c conda-forge python=3.11 pip wheel
conda activate agent
python -m pip install -e .
agent init
```

`agent init` 在缺少配置时生成私有的 `config.json`，初始化数据库并登记工具。默认数据目录为仓库同级的 `agent-data/`。如需自定义目录，在首次初始化前复制并修改[示例配置](../config.example.json)。相对路径以配置文件所在目录为准。初始化和启动可指定同一个 `--config /path/to/config.json`。

- **AI Research** 在启动前配置服务端私有文件中的 `openai_api_key`，留空时读取服务进程的 `OPENAI_API_KEY`。请仅授予本人读写权限，勿提交或分享含密钥的文件。
- **Native Functions** 无需模型凭据。两种入口都需要安装所调用工具的依赖。
- **Online** 先运行 `python -m pip install -e '.[online]'`，将私有配置中的 `mode` 设为 `online`。默认的 `local` 模式仅供本人使用。

可以先启动 Web 查看界面，也可以完成所需安装后再启动。

```bash
agent web
```

打开 [http://127.0.0.1:8000](http://127.0.0.1:8000)。服务在前台运行。继续安装依赖或更新清单前，先结束运行中的任务，再按 Ctrl+C 停止服务。

## 通过域名访问

本机访问和 SSH 转发无需修改配置。若已有受限网络中的 HTTPS 入口，可将同机反向代理指向 `http://127.0.0.1:8000`，在私有 `config.json` 中加入浏览器访问的域名。团队内测按上节安装 Online 依赖，将以下两项合并到已有配置，保留数据目录和凭据。

```json
{
  "mode": "online",
  "allowed_hosts": ["agent.example.org"]
}
```

- 可列出多个完整主机名，只填写实际域名，省略协议、端口和路径，不使用通配符。未配置或列表为空时沿用默认本机访问设置。
- 代理应保留浏览器的 `Host`（含非默认端口）和 `Origin`，并根据外部协议设置 `X-Forwarded-Proto`。HTTPS 入口应传入 `https`。如果修改了 Web 端口，同步调整代理目标。
- 重启 Web 后，从该域名打开首页，登录并新建对话。仅修改域名无需重新初始化数据库。

`allowed_hosts` 只校验请求中的主机名。Web 仍监听本机，域名解析、证书和访问权限由部署环境管理。Local 模式可读写服务账号有权访问的文件，仅供本人使用。Online 模式仍应限制为可信用户访问，详见 [Web 使用说明](../web/README.md)。

## 1. Python 科研环境

激活 `agent`，安装仍包含 `pkg_resources` 的 setuptools 80.9.0，供 Louvain 0.8.2 使用。下面两种安装方式任选一种，完成后都执行本节末尾的聚类依赖安装和检查。

```bash
conda activate agent
python -m pip install setuptools==80.9.0
```

### 基础分析

包括 OpenAI 客户端、AnnData、Scanpy、SnapATAC2、scIB、MACS3 等，完整依赖见 [pyproject.toml](../pyproject.toml)。

```bash
python -m pip install -e '.[science]'
```

### 完整模型环境

[requirements.txt](../requirements.txt) 已包含基础分析、torch-geometric 和仓库内的 EpiAgent、EpiZoo（含序列和归因分析）、epiScanpy。先安装匹配的 PyTorch 和 FlashAttention。

以下组合用于支持 FlashAttention 的 NVIDIA GPU，需兼容 CUDA 12.8 的驱动。

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python - <<'PY'
import torch
print(torch.__version__, torch.version.cuda, torch.compiled_with_cxx11_abi())
print("CUDA available", torch.cuda.is_available())
PY
```

确认输出为 `2.7.1+cu128 12.8 True` 且 CUDA 可用。下方 wheel 对应 CPython 3.11、CUDA 12、PyTorch 2.7 和 C++11 ABI 为 True 的 Linux x86-64 环境。其他组合请对照 [PyTorch 版本表](https://pytorch.org/get-started/previous-versions/)和 [FlashAttention 发布页](https://github.com/Dao-AILab/flash-attention/releases/tag/v2.8.3) 选择。

```bash
python -m pip install 'https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.7cxx11abiTRUE-cp311-cp311-linux_x86_64.whl'
python -m pip install -r requirements.txt
python - <<'PY'
import torch, flash_attn, episcanpy, epiagent.model, epizoo.models.epizoo
from flash_attn import flash_attn_func
q = torch.randn(1, 128, 4, 64, device="cuda", dtype=torch.float16, requires_grad=True)
flash_attn_func(q, q, q).sum().backward()
torch.cuda.synchronize()
print(torch.cuda.get_device_name(), flash_attn.__version__)
PY
```

### 安装并检查聚类依赖（两种环境共用）

准备 curl、tar、make、CMake 和 C/C++ 编译器。运行仓库脚本，用 C igraph 0.10.17 构建 Python igraph 0.11.9，修复 [Leiden 自动收敛的停止条件问题](https://igraph.org/2025/09/19/igraph-0.10.17-c.html)。脚本会先验证新构建再替换，已有目标版本时直接返回。

```bash
bash scripts/install_igraph.sh
python -m pip check
python - <<'PY'
import scanpy, snapatac2, scib, igraph, leidenalg, louvain
print(igraph.__version__, igraph.__igraph_version__)  # 0.11.9 0.10.17
PY
```

重新安装默认 igraph wheel 后，再运行上述脚本和检查。

## 2. 共享 R 环境

### 安装 R 和基础依赖

使用 R 4.5.3 和 [Bioconductor 3.22](https://bioconductor.org/install/)。将 R 编译器与 Python 模型环境分开。文件、XML、网络和绘图依赖优先使用 Conda 预编译包，同时准备后续源码编译需要的开发文件。

```bash
conda create -n agent-r --override-channels -c conda-forge -c bioconda \
  r-base=4.5.3 r-biocmanager r-remotes r-matrix r-jsonlite r-vgam \
  r-seuratobject r-signac=1.16.0 r-fs r-xml2 r-xml r-png r-sass r-httpuv \
  r-systemfonts r-textshaping r-ragg \
  make c-compiler cxx-compiler fortran-compiler pkg-config \
  libxml2-devel libcurl openssl libuv zlib liblzma-devel
conda activate agent-r
```

### 安装科研包

在 Bash 中执行下列命令，使用当前环境的库。仅为 chromVAR 和 motifmatchr 的安装临时启用 C++17，避免改动用户的全局 R 编译配置。

```bash
PKG_CONFIG_PATH="$CONDA_PREFIX/lib/pkgconfig:$CONDA_PREFIX/share/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}" \
Rscript --vanilla - <<'RS'
options(repos = c(CRAN = "https://cloud.r-project.org"), timeout = 1200)
BiocManager::install(version = "3.22", ask = FALSE, update = FALSE)
bioc <- c("GenomicRanges", "Rsamtools", "TFBSTools", "SummarizedExperiment",
          "Biobase", "Biostrings", "monaLisa", "edgeR", "cicero", "monocle")
BiocManager::install(bioc, ask = FALSE, update = FALSE)

flags <- tempfile("Makevars-")
writeLines("CXX11STD = -std=gnu++17", flags)
Sys.setenv(R_MAKEVARS_USER = flags)
BiocManager::install(c("chromVAR", "motifmatchr"), ask = FALSE, update = FALSE)
Sys.unsetenv("R_MAKEVARS_USER")

options(repos = BiocManager::repositories())
needed <- setdiff(c("devtools", "Seurat"), rownames(installed.packages()))
if (length(needed)) install.packages(needed, dependencies = NA)
repos <- c(
  "GreenleafLab/chromVARmotifs@38bed559c1f4770b6c91c80bf3f8ea965da26076",
  "immunogenomics/presto@b5df6ee6097eb62522f2e557aa93ac21bab2d05f",
  "GreenleafLab/ArchR@v1.0.3",
  "theislab/kBET@afc5f431bcbefd73267acc066a0f2e4eaa10a355"
)
for (repo in repos) remotes::install_github(repo, upgrade = "never", dependencies = NA)

packages <- c(bioc, "chromVAR", "motifmatchr", "chromVARmotifs", "presto",
              "Seurat", "Signac", "ArchR", "kBET", "systemfonts", "textshaping", "ragg")
for (p in packages) {
  loadNamespace(p)
  cat(p, as.character(packageVersion(p)), "\n")
}
RS
```

### 在 Python 环境中调用 R

切回 `agent`。以下相对链接适用于两个环境位于同一父目录的情况，首次创建即可。`R RHOME` 应指向 `agent-r/lib/R`。

```bash
conda activate agent
ln -s ../../agent-r/bin/R "$CONDA_PREFIX/bin/R"
ln -s ../../agent-r/bin/Rscript "$CONDA_PREFIX/bin/Rscript"
R RHOME
R_HOME="$(R RHOME)" python -m pip install -e '.[r]'
python -m pip check
python - <<'PY'
import rpy2.robjects as ro
import anndata2ri
print(ro.r("R.home()")[0])
ro.r('loadNamespace("kBET")')
assert ro.r("sum(1:100)")[0] == 5050
print("Python → R OK")
PY
```

`.[r]` 使用 rpy2 3.5.17 和 anndata2ri 1.3.2，兼容 [scIB 1.1.7 的 kBET 接口](https://github.com/theislab/scib/blob/v1.1.7/scib/metrics/kbet.py)。

## 3. 命令行工具和可选运行环境

在 `agent` 中按需安装，PATH 中已有兼容程序可直接复用。源码编译需要 make、C/C++ 编译器和 zlib 开发文件。以下命令在独立临时目录中构建，完成后自动返回仓库目录。

### Chromap

使用[官方 v0.3.2](https://github.com/haowenz/chromap/releases/tag/v0.3.2) 源码，版本输出为 `0.3.2-r518`。参考序列和匹配的索引按第 4 节另行准备。

```bash
(
  set -e
  build=$(mktemp -d)
  build=$(realpath "$build")
  cd "$build"
  git clone --branch v0.3.2 --depth 1 https://github.com/haowenz/chromap.git
  cd chromap
  make
  install -m755 chromap "$CONDA_PREFIX/bin/chromap"
  chromap --version
  cd "$CONDA_PREFIX"
  rm -rf -- "$build"
)
```

### MEME Suite

按[官方安装说明](https://meme-suite.org/meme/doc/install.html)在最终安装位置编译 MEME Suite 5.5.9。保留安装生成的 HTML 模板、样式表、Perl 模块和辅助程序。

```bash
conda install -n agent --freeze-installed --override-channels -c conda-forge -c bioconda \
  ghostscript imagemagick zlib perl=5.32.1 \
  perl-xml-parser perl-xml-simple perl-html-parser perl-html-template \
  perl-html-tree perl-json perl-log-log4perl perl-math-cdf perl-file-which \
  perl-yaml perl-cgi perl-sys-info perl-module-build
```

先检查必需的 Perl 模块，再编译并运行测试。`iupac2meme` 默认位于版本对应的 `libexec` 目录，给它创建相对链接后，激活 `agent` 即可直接调用。

```bash
(
  set -e
  build=$(mktemp -d)
  build=$(realpath "$build")
  cd "$build"
  curl -fLO https://meme-suite.org/meme/meme-software/5.5.9/meme-5.5.9.tar.gz
  tar -xzf meme-5.5.9.tar.gz
  cd meme-5.5.9
  (cd scripts && perl dependencies.pl)
  ./configure --prefix="$CONDA_PREFIX" --enable-build-libxml2 \
    --enable-build-libxslt --with-perl="$CONDA_PREFIX/bin/perl"
  make
  make test
  make install
  cd "$CONDA_PREFIX/bin"
  if [ ! -x ./iupac2meme ]; then
    test -x ../libexec/meme-5.5.9/iupac2meme
    ln -s ../libexec/meme-5.5.9/iupac2meme iupac2meme
  fi
  meme -version
  for tool in sea xstreme tomtom fimo iupac2meme; do
    command -v "$tool"
  done
  rm -rf -- "$build"
)
```

使用 SEA 时，可用小型 FASTA、对照序列和 MEME 格式的基序库运行 `sea --p primary.fa --n control.fa --m motifs.meme --oc sea-out`，确认 `sea.tsv` 含预期记录且 `sea.html` 内嵌数据可解析。

### 其他工具

MACS3 3.0.4 随 Python 科研依赖安装。[bedtools](https://bedtools.readthedocs.io/en/latest/content/installation.html) 可使用系统包或 Conda。按需从 [UCSC](https://hgdownload.soe.ucsc.edu/admin/exe/linux.x86_64/) 获取 liftOver，转换链文件单独准备。

```bash
conda install -n agent --freeze-installed -c conda-forge -c bioconda bedtools=2.30.0
curl -fL https://hgdownload.soe.ucsc.edu/admin/exe/linux.x86_64/liftOver -o "$CONDA_PREFIX/bin/liftOver"
chmod 755 "$CONDA_PREFIX/bin/liftOver"
macs3 --version
bedtools --version
command -v liftOver
python -m pip check
```

- **Native Functions 的隔离包入口**需要 Linux Bubblewrap（`bwrap`）及可用的命名空间。通过发行版包管理器安装 `bubblewrap`。普通清单函数可直接使用科研执行器。
- **离线 MSBio** 需要 [Apptainer](https://apptainer.org/docs/admin/main/installation.html) 和从 [Metascape](https://metascape.org/gp/Content/MenuPages/faq.html?v=version1069) 取得的授权镜像与许可。默认放在 `data_root/runtimes/msbio/` 下的 `msbio2.sif` 和 `license/`，也可用 `AGENT_MSBIO_IMAGE` 和 `AGENT_MSBIO_LICENSE_DIR` 指定。读取已有报告无需安装 MSBio。

## 4. 科研资源与后续更新

### 准备资源

安装软件和登记工具不会下载科研资源。按任务准备参考序列、注释、索引、数据库、模型权重和配套词表。核对来源、许可、物种、组装版本和特征顺序。

| 内容 | 位置 | 来源 |
|---|---|---|
| 工具定义 | 仓库内的 [catalog/tools.json](../catalog/tools.json) | 随代码发布 |
| 资源清单（可选） | `data_root/resources/resources.json` | 随所需资源单独部署 |
| 资源文件 | `data_root/resources/` 下清单的相对路径 | 从已有资源库复制或按发布方说明准备 |
| 数据库和工作目录 | `data_root/agent.sqlite`、`data_root/workspaces/` | 初始化时自动创建 |

新部署复用已有资源库时，只需复制清单及所需文件，保留目录结构、UUID 和资源间引用。无需迁移原服务的配置、数据库和用户会话。自行编写清单时使用 JSON 数组，字段见 [insert_resources](../storage/catalog.py)，独立资源的 `object_id` 留空。

### 登记资源并启动

如果尚未初始化、工具定义有更新或新增了资源，在 Web 停止的状态下执行以下命令。使用自定义配置时，两条命令都加上相同的 `--config` 参数。

```bash
conda activate agent
agent init
agent web
```

`agent init` 更新工具定义，仅登记文件已就绪的新资源，保留已有资源记录。根据输出核对新增数和缺少文件数，补齐缺少的文件后再次初始化即可。已有数据库的普通启动只需 `agent web`。仅更新文档无需初始化或重启。
