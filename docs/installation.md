# 在 Linux 上安装 Agent 科研环境

面向 Linux x86-64，Python 使用 3.11。编译外部工具使用独立临时目录。已有配置请保留。下列版本来自已用环境，空白服务器的完整安装仍待验证。

## 获取源码

首次部署时，在准备存放项目的目录中执行浅克隆，获取默认分支的最新版本。

```bash
git clone --depth 1 https://github.com/likeyi19/Agent.git
cd Agent
```

已有仓库可直接进入项目目录。后续更新时，在仓库根目录执行 `git pull --ff-only`。下文的 Python 命令均在仓库根目录执行。

## 最短启动路径

已有 `agent` 环境可跳过创建环境。先查看界面、新建会话和上传普通文件，只需执行以下命令。

```bash
conda create -n agent -c conda-forge python=3.11 pip setuptools wheel
conda activate agent
python -m pip install -e .
# 默认在仓库同级创建 agent-data。自定义目录可先复制并修改示例配置。
agent init
agent web
```

本机访问 [http://127.0.0.1:8000](http://127.0.0.1:8000)。远程访问见 [Web 使用说明](../web/README.md)。`agent init` 在配置缺失时生成仅本人可读写的文件。已有配置继续使用，不覆盖凭据。两条命令都接受 `--config /path/to/config.json`。原来的 `python -m scripts.initialize` 和 `python -m web` 入口继续可用。前端使用仓库中的静态文件。

## 通过域名访问

本机访问和 SSH 转发无需修改配置。若已有受限网络中的 HTTPS 入口，可将同机反向代理指向 `http://127.0.0.1:8000`，在私有 `config.json` 中加入浏览器访问的域名。团队内测先运行 `python -m pip install -e '.[online]'`，再设置以下两项，保留已有数据目录和凭据。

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

## 按用途准备依赖

| 范围 | 安装方式 |
|---|---|
| Online 注册和登录 | `python -m pip install -e '.[online]'`，已有 Web 环境仅需补装 `argon2-cffi>=23.1` |
| Web 和普通文件上传 | `python -m pip install -e .` |
| AI 规划、科研执行器和基础分析 | `python -m pip install -e '.[science]'`，安装后按第 1 节运行 `bash scripts/install_igraph.sh`。AI 优先使用本地配置的 `openai_api_key`，留空时读取 `OPENAI_API_KEY` |
| 完整 Python 模型环境 | 第 1 节，`requirements.txt` 已包含 Web 和基础分析 |
| R 和外部程序 | 按需参照第 2、3 节。额外的包名入口需要 Linux Bubblewrap |
| 工具和资源 | 第 4 节。登记工具不会自动安装依赖或下载数据 |

下文将 Python 放在 `agent`，共享 R 库放在同级 `agent-r`，日常只激活 `agent`。

## 1. Python 和 GPU

`third_party/epizoo` 要求 Python 3.11，并指定 NumPy、pandas、SciPy、AnnData、Scanpy 和 transformers 的版本。让 pip 从仓库中的包元数据解析这些约束。EpiAgent 和 EpiZoo 在构建相应模型组件时再导入 FlashAttention。查看签名和使用独立预处理函数仍需安装对应的 Python 依赖。完整模型功能需要支持 FlashAttention 的 NVIDIA GPU 和兼容 CUDA 12.8 的驱动。

```bash
conda activate agent
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.compiled_with_cxx11_abi())'
```

本机使用 PyTorch 2.7.1+cu128，C++11 ABI 为 True。下方 [FlashAttention 2.8.3](https://github.com/Dao-AILab/flash-attention/releases/tag/v2.8.3) 的 wheel 对应这个组合和 CPython 3.11。其他组合应从[PyTorch 版本表](https://pytorch.org/get-started/previous-versions/)和发布页重新选择。预编译 wheel 自带所需 CUDA 运行库。若从源码编译 FlashAttention，另需匹配的 CUDA Toolkit、编译器、Ninja 和 packaging，先安装 torch，再执行 `python -m pip install --no-build-isolation flash-attn==2.8.3`。

```bash
python -m pip install 'https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.7cxx11abiTRUE-cp311-cp311-linux_x86_64.whl'
python -m pip install -r requirements.txt
bash scripts/install_igraph.sh
python -m pip check
```

三个可编辑包分别为 EpiAgent 0.0.3、EpiZoo 0.1.0 和 epiScanpy 0.4.0。保留仓库里的实现。项目依赖和静态文件由 `pyproject.toml` 声明。`requirements.txt` 组合项目与三个本地包。当前组合使用 AnnData 0.12.19、Scanpy 1.11.5 和 NumPy 2.4.6。SnapATAC2 2.9 要求 NumPy 2 和 MACS3 3.0 系列。`scikit-image`、`scib` 和聚类后端供工具清单直接调用。

包管理器还会安装 pandas、SciPy、scikit-learn、h5py、pysam、polars、rustworkx、matplotlib、UMAP、statsmodels、POT、faiss-cpu 等依赖。EpiZoo 的 `sequence` 和 `interpret` 分别支持序列与归因分析。已有环境缺包时，在仓库根目录激活 `agent`，运行 `python -m pip install -e './third_party/epizoo[sequence,interpret]'`。SEAM 分词器沿用仓库的 `third_party/epizoo/config/SEAM_config`。若 Louvain 遇到 `pkg_resources` 缺失，可选用本机兼容的 setuptools 80.9.0。

### Leiden 聚类依赖

[上游修复说明](https://igraph.org/2025/09/19/igraph-0.10.17-c.html)记录了 C igraph 0.10.16 在 `n_iterations < 0` 时的停止条件错误。使用该版本的 Leiden 可能提前结束，也可能一直运行。仅看 Python 包版本无法确认修复是否生效。

全新部署按上面的命令安装。已有环境请先停止 Web，激活 `agent`，再从仓库根目录运行以下命令。

```bash
bash scripts/install_igraph.sh
python -m pip check
```

脚本从 PyPI 和 GitHub 获取官方源码，用 C igraph 0.10.17 构建 Python igraph 0.11.9。需要 curl、tar、make、C 和 C++ 编译器以及可用的 Python 构建环境。pip 在临时环境安装构建依赖。脚本先测试新构建的 Leiden 自动收敛行为，通过后才替换当前 Python 环境中的 igraph，保留原有 leidenalg 和 louvain。已是目标组合时直接返回。若重装了默认 igraph wheel，请重新运行脚本。

确认脚本和依赖检查成功后按原方式启动 Web。无需更新数据库或工具清单。旧结果保留原计算值，需更新的分析从首次受影响的 Leiden 聚类及其下游重新计算。

## 2. 共享 R 环境

使用 R 4.5 与 [Bioconductor 3.22](https://bioconductor.org/install/) 配套。Conda 的 R 4.5.3 构建要求 GCC 和 G++ 14 或更新版本，CUDA 12.8 的 nvcc 包要求 GCC 低于 14。分别在两个环境中配置编译器。以下 R 包安装命令使用 Conda Forge、CRAN、Bioconductor 和官方 GitHub 仓库。

```bash
conda create -n agent-r -c conda-forge -c bioconda r-base=4.5.3 r-biocmanager \
  r-remotes r-matrix r-jsonlite r-vgam r-seuratobject r-signac=1.16.0 \
  make cxx-compiler fortran-compiler
conda activate agent-r
R --vanilla
```

在 R 中执行以下命令。`Signac`、`Matrix`、`jsonlite`、`VGAM`、`SeuratObject` 已在上一步安装。`cicero` 使用 Monocle 2。`HSMMSingleCell` 是 Monocle 的依赖，`limma`、`locfit`、`statmod` 支持 edgeR。包管理器可自动安装这些依赖。ArchR 需要 `chromVARmotifs`、`presto` 和 Seurat 等包。

```r
BiocManager::install(version = "3.22", ask = FALSE, update = FALSE)
BiocManager::install(c("GenomicRanges", "Rsamtools", "TFBSTools",
  "SummarizedExperiment", "Biobase", "Biostrings", "chromVAR",
  "motifmatchr", "monaLisa", "edgeR", "cicero", "monocle"),
  ask = FALSE, update = FALSE)
remotes::install_github("GreenleafLab/chromVARmotifs@38bed559c1f4770b6c91c80bf3f8ea965da26076",
  upgrade = "never", dependencies = NA)
remotes::install_github("immunogenomics/presto@b5df6ee6097eb62522f2e557aa93ac21bab2d05f",
  upgrade = "never", dependencies = NA)
remotes::install_github("GreenleafLab/ArchR@v1.0.3", upgrade = "never", dependencies = NA)
remotes::install_github("theislab/kBET@afc5f431bcbefd73267acc066a0f2e4eaa10a355",
  upgrade = "never", dependencies = NA)
```

本机使用 ArchR 1.0.3、Signac 1.16.0、chromVAR 和 motifmatchr 1.32.0、monaLisa 1.16.0、Cicero 1.28.3、Monocle 2.38.0、edgeR 4.8.2 和 [kBET 0.99.6](https://github.com/theislab/kBET)。若从源码编译 R 包，还需匹配的 C/C++、Fortran、BLAS/LAPACK、XML、curl、SSL、压缩和图形库开发文件。用 `agent-r` 的工具链编译。

退出 R，切换回 `agent`。两个环境位于同一父目录时，创建相对链接即可。`R RHOME` 应返回 `agent-r` 的 R 主目录。

```bash
conda activate agent
ln -s ../../agent-r/bin/R "$CONDA_PREFIX/bin/R"
ln -s ../../agent-r/bin/Rscript "$CONDA_PREFIX/bin/Rscript"
R RHOME
Rscript --vanilla -e 'library(kBET); print(packageVersion("kBET"))'
R_HOME="$(R RHOME)" python -m pip install -e '.[r]'
python -c 'import rpy2.robjects as ro; print(ro.r("R.home()"))'
```

[scIB 1.1.7 的 kBET](https://github.com/theislab/scib/blob/v1.1.7/scib/metrics/kbet.py) 调用 `anndata2ri.activate()`，因此保留这组兼容版本。编译 rpy2 时需要 R 头文件、共享库和 C 编译器。运行时本机通过 `R RHOME` 自动找到 R。若系统加载器找不到 `libR.so`，先检查 `R CMD config --ldflags` 和共享库依赖，必要时只在启动该进程时加入 `$(R RHOME)/lib`。无需全局修改库搜索路径。

工具清单中 `embed` 为可选字符串或空值，默认 `null`。使用嵌入表示时显式传入 `obsm` 的键。使用已有邻接图时按原生函数要求提供图和批次、细胞类型标签。

## 3. 原生工具

在 `agent` 中安装以下工具。已有系统命令可直接复用。编译需要 make、C/C++ 编译器和 zlib 开发文件，建议用系统包管理器准备。以下源码编译步骤分别从临时目录开始。

### Chromap

使用[官方 v0.3.2](https://github.com/haowenz/chromap/releases/tag/v0.3.2) 的原始源码。其版本输出为 `0.3.2-r518`。上游 Makefile 使用 C++11、OpenMP、SSE4.1 和 zlib。

```bash
git clone --branch v0.3.2 --depth 1 https://github.com/haowenz/chromap.git
cd chromap
make
install -m755 chromap "$CONDA_PREFIX/bin/chromap"
chromap --version
```

双端条码 BED 输出的重复组支持数按原生规则在 255 饱和。保留该列的原始含义和数值。已有与参考序列匹配的索引可直接使用。只在缺少索引时执行 `chromap --build-index --ref genome.fa --output genome.chromap`。记录参考版本、参数及生成索引的工具版本。

### MEME Suite

用[官方 5.5.9 源码](https://meme-suite.org/meme/meme-software/5.5.9/meme-5.5.9.tar.gz)在最终安装位置编译。该版本的 Bioconda 构建曾产生无法解析的 SEA HTML。优先使用官方发布包和[安装说明](https://meme-suite.org/meme/doc/install.html)。先准备 Perl、Python、Ghostscript、ImageMagick、XML 和压缩库的构建依赖。下例使用 Conda 安装 Perl 模块。

```bash
conda install -n agent -c conda-forge -c bioconda perl=5.32.1 \
  perl-xml-parser perl-xml-simple perl-html-parser perl-html-template \
  perl-html-tree perl-json perl-log-log4perl perl-math-cdf perl-file-which \
  perl-yaml perl-cgi perl-sys-info perl-module-build
curl -fLO https://meme-suite.org/meme/meme-software/5.5.9/meme-5.5.9.tar.gz
tar -xzf meme-5.5.9.tar.gz
cd meme-5.5.9
./configure --prefix="$CONDA_PREFIX" --enable-build-libxml2 \
  --enable-build-libxslt --with-perl="$CONDA_PREFIX/bin/perl"
make
make test
make install
```

归因候选还需同一套 MEME 的 `iupac2meme`。若安装在 `$CONDA_PREFIX/opt/meme`，将其 bin 目录加入 PATH 或为该程序建立与 Tomtom 相同的链接。

保留安装生成的辅助程序、模板、Perl 模块和数据文件。SEA、XSTREME、Tomtom 需要 HTML 模板，FIMO 使用 CISML 样式表。不要移动已编译的安装目录。用小型 FASTA、对照序列和 MEME 格式的基序库检验 `sea --p primary.fa --n control.fa --m motifs.meme --oc sea-out`，检查 HTML 内嵌数据能否解析，以及 TSV 是否含预期的基序记录。

### 其他命令与许可软件

- MACS3 3.0.4 已随 Python 依赖安装。[bedtools](https://bedtools.readthedocs.io/en/latest/content/installation.html) 可用系统包或 `conda install -n agent -c bioconda bedtools=2.30.0`。从 [UCSC Linux 工具目录](https://hgdownload.soe.ucsc.edu/admin/exe/linux.x86_64/)获取 `liftOver`，赋予执行权限并放入 PATH。本机使用 Kent 483，转换链文件按物种和组装版本另行提供。
- 仅运行离线 MSBio 时需要 [Apptainer](https://apptainer.org/docs/admin/main/installation.html)。选择适合发行版的[官方软件包](https://github.com/apptainer/apptainer/releases/tag/v1.5.5)，例如用 `apt install ./<软件包>.deb` 安装。确认主机支持容器启动、目录挂载和可写临时层。
- 从 [Metascape](https://metascape.org/gp/Content/MenuPages/faq.html?v=version1069) 单独取得获许可的 MSBio 镜像和许可文件。当前接口调用镜像内的 `/msbio/mylib/ms/smsbio2.sh`，将许可目录只读挂载到 `/license`。默认在 `data_root/runtimes/msbio/` 下放置 `msbio2.sif` 和 `license/`，限制访问权限。其他位置可用 `AGENT_MSBIO_IMAGE` 和 `AGENT_MSBIO_LICENSE_DIR` 指定。其他科研工具及已有 Metascape 报告的读取无需 MSBio。

## 4. 数据与工具清单

### 目录与配置

复制 `config.example.json` 为 `config.json`，按需修改 `data_root`、模型和推理强度。支持绝对路径、`~/` 和相对配置文件目录的路径。例如配置文件为 `/srv/Agent/config.json` 时，`../agent-data` 指向 `/srv/agent-data`。初始化、Web 和 `create_agent(config_path)` 共用路径解析。

| 内容 | 位置 |
|---|---|
| 工具定义 | 仓库 `catalog/tools.json` |
| 独立资源清单（可选） | `data_root/resources/resources.json` |
| 科研文件 | `data_root/resources/` 下按清单相对路径存放 |
| 额外运行环境 | `data_root/runtimes/`，可用 `AGENT_RUNTIME_DIR` 指定绝对目录，每个服务进程使用一份配置 |
| 数据库和工作目录 | `data_root/agent.sqlite` 和 `data_root/workspaces/`，首次初始化自动创建 |

使用密钥时，将其填写在服务端私有配置文件中，执行 `chmod 600 config.json`。请勿将含密钥的文件提交、同步或分享。各自部署的用户可以通过 `--config` 选择自己的配置文件。Local 单人使用。Online 的账号、文件和部署边界见 [Web 使用说明](../web/README.md)。

### 首次安装与后续更新

```bash
python -m scripts.initialize
python -m web
```

独立配置示例为 `python -m scripts.initialize --config /srv/conf/agent.json` 和 `python -m web --config /srv/conf/agent.json`。服务只监听 `127.0.0.1`，可用 `--port` 修改端口。

- 工具随代码发布。更新定义时保留 UUID，重新执行初始化。初始化只导入工具索引中已有 UUID 的定义。自研和外部 Python 函数在查阅或执行时读取当前安装版本的接口。从旧版完整参数清单升级时，运行一次上述初始化命令以清除重复的参数默认值和必填标记，已有任务和成果保留。动态函数首次保存到操作时才需要 UUID。索引中的 Native 专用入口由原生进程读取。初始化同时为旧操作表补齐可空的 `save_inputs` 和 `outputs` 两列。相同名称与不同 UUID 冲突时清单事务回滚。未列出的旧记录不会被自动删除。
- 可以不提供资源清单。已有独立导出文件时，将旧的 `deployment/catalog/resources.json` 复制到目标数据目录的 `resources/resources.json`。清单为 JSON 数组，字段与 [insert_resources](../storage/catalog.py) 一致，保留 UUID 和资源间引用，`object_id` 为空。只登记文件已就绪的新条目，缺少文件的条目会跳过，补齐后再次执行初始化即可。已有资源不会被覆盖。仅检查新增文件是否存在，无需读取文件内容或计算哈希。
- 已有服务继续读取 SQLite，普通重启和界面更新无需重新导入。更新工具或补充资源时先结束任务并停服，再运行初始化。配置、会话和用户共享的文件不会被写入代码仓库。
- 如果新机器需要保留原有会话，停服后将数据库、`workspaces/` 和所用资源文件作为整体迁移，并重新准备适合目标机器的运行环境。只复制清单无法还原会话或模型文件。

在数据根目录的 `resources/` 下按任务准备参考基因组和注释、条码白名单、索引、转换链、基序矩阵、基因关系和模型资源。可从 [UCSC](https://hgdownload.soe.ucsc.edu/)、[GENCODE](https://www.gencodegenes.org/)、[JASPAR](https://jaspar.elixir.no/)、[Gene Ontology](https://geneontology.org/) 和 [NCBI Gene](https://www.ncbi.nlm.nih.gov/gene/) 获取相应发布版本。模型权重和词表由发布方另行提供，需核对许可、物种、组装版本和特征顺序。记录资源来源、版本及相对路径。安装软件本身不会生成这些资源。

## 5. 环境核对

按已安装的功能选择命令。额外的 Python、R 和命令行包入口需要可用的 `bwrap`。PATH 中的 `Rscript` 可以是指向 `agent-r` 的软链接。也可单独设置 `AGENT_<包名大写>_RSCRIPT`。

```bash
conda activate agent
command -v bwrap R Rscript chromap sea xstreme tomtom fimo macs3 bedtools liftOver
python -m pip check
python -c 'import igraph as g; print(g.__version__, g.__igraph_version__)'  # 0.11.9 0.10.17
python -c 'import torch, flash_attn, scanpy, snapatac2, episcanpy, epiagent, epizoo, scib, anndata2ri; print(torch.cuda.is_available())'
Rscript --vanilla -e 'for (p in c("ArchR","Signac","chromVAR","motifmatchr","monaLisa","cicero","monocle","edgeR","kBET")) stopifnot(requireNamespace(p, quietly=TRUE))'
```
