"""按原生参数调用独立程序。运行时负责输出目录和文件收集。"""

import subprocess


def run(name, args, directory):
    subprocess.run([name, *map(str, args)], cwd=directory, check=True)


def _flags(options, prefix="--"):
    args = []
    for flag, value in (options or {}).items():
        if value is None or value is False:
            continue
        args.append(flag if flag.startswith("-") else prefix + flag)
        if value is not True:
            args.extend(value if isinstance(value, list) else [value])
    return args


def chromap_index(reference, out_dir, options=None):
    """Chromap 从 FASTA 建索引。已有配套索引可直接用于比对。"""
    run(
        "chromap",
        ["--build-index", "--ref", reference, *_flags(options), "--output", "reference.chromap"],
        out_dir,
    )


def chromap_map(reference, index, read1, read2, out_dir, barcode=None, whitelist=None, options=None):
    """Chromap 双端 FASTQ 比对，输出 BED fragments。多 lane 按相同顺序传文件列表。"""

    def lanes(paths):
        return ",".join(paths) if isinstance(paths, list) else paths

    args = ["--BED", "--ref", reference, "--index", index, "--read1", lanes(read1), "--read2", lanes(read2)]
    if barcode:
        args += ["--barcode", lanes(barcode)]
    if whitelist:
        args += ["--barcode-whitelist", whitelist]
    run("chromap", [*args, *_flags(options), "--output", "fragments.bed"], out_dir)


def macs3_callpeak(treatment, out_dir, control=None, options=None):
    """MACS3 callpeak 直接对文件调用峰。10x 片段用 -f FRAG，按目的选择 --max-count、-g、-q 等。"""
    args = _flags({"-t": treatment, "-c": control})
    run("macs3", ["callpeak", *args, *_flags(options), "--outdir", "."], out_dir)


def macs3_bdgdiff(treatment, control, treatment2, control2, out_dir, options=None):
    """MACS3 bdgdiff 比较两组 treatment/control bedGraph，输出两组特有与共有区域。"""
    args = ["--t1", treatment, "--c1", control, "--t2", treatment2, "--c2", control2]
    run("macs3", ["bdgdiff", *args, *_flags(options), "--outdir", ".", "--o-prefix", "diff"], out_dir)


def macs3_cmbreps(tracks, out_dir, options=None):
    """MACS3 cmbreps 合并重复的 bedGraph 轨迹。"""
    run("macs3", ["cmbreps", "-i", *tracks, *_flags(options), "-o", "combined.bdg"], out_dir)


def macs3_bdgcmp(treatment, control, out_dir, options=None):
    """MACS3 bdgcmp 对 treatment 与 control 轨迹作原生比较，可设置 -m 方法。"""
    run(
        "macs3",
        ["bdgcmp", "-t", treatment, "-c", control, *_flags(options), "--o-prefix", "compare"],
        out_dir,
    )


def macs3_pileup(track, out_dir, options=None):
    """MACS3 pileup 生成堆叠信号。"""
    run("macs3", ["pileup", "-i", track, *_flags(options), "-o", "result.bdg"], out_dir)


def macs3_filterdup(track, out_dir, options=None):
    """MACS3 filterdup 过滤重复片段。"""
    run("macs3", ["filterdup", "-i", track, *_flags(options), "-o", "result.bed"], out_dir)


def macs3_bdgopt(track, out_dir, options=None):
    """MACS3 bdgopt 按 -m 与 -p 变换 bedGraph。"""
    run("macs3", ["bdgopt", "-i", track, *_flags(options), "-o", "result.bdg"], out_dir)


def macs3_bdgpeakcall(track, out_dir, options=None):
    """MACS3 bdgpeakcall 从 bedGraph 调用窄峰。"""
    run("macs3", ["bdgpeakcall", "-i", track, *_flags(options), "-o", "result.narrowPeak"], out_dir)


def macs3_bdgbroadcall(track, out_dir, options=None):
    """MACS3 bdgbroadcall 从 bedGraph 调用宽峰。"""
    run("macs3", ["bdgbroadcall", "-i", track, *_flags(options), "-o", "result.broadPeak"], out_dir)


def sea(sequences, motifs, out_dir, negative=None, options=None):
    """MEME Suite SEA 用 FASTA 和 MEME motif 库进行已知基序富集。"""
    run(
        "sea",
        [*_flags({"p": sequences, "m": motifs, "n": negative}), *_flags(options), "--oc", "sea"],
        out_dir,
    )


def xstreme(sequences, out_dir, motifs=None, negative=None, options=None):
    """MEME Suite XSTREME 从 FASTA 发现并富集基序，可提供对照和已知库。"""
    run(
        "xstreme",
        [*_flags({"p": sequences, "m": motifs, "n": negative}), *_flags(options), "--oc", "xstreme"],
        out_dir,
    )


def tomtom(query_motifs, motifs, out_dir, options=None):
    """MEME Suite Tomtom 将查询 motif 与目标 MEME 库比较。"""
    run("tomtom", [*_flags(options, "-"), "-oc", "tomtom", query_motifs, motifs], out_dir)


def fimo(sequences, motifs, out_dir, options=None):
    """MEME Suite FIMO 扫描 FASTA 上的已知基序位置。"""
    run("fimo", [*_flags(options), "--oc", "fimo", motifs, sequences], out_dir)
