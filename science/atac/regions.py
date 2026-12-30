"""BED 坐标、序列及基因注释。"""

import csv
import gzip
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import unquote
import pandas as pd

from science.formats.portable import as_pandas
from .programs import run

COORD = ["chrom", "start", "end"]


def _accession(name):
    # UCSC 序列名中的 GenBank accession 与版本号；不丢弃版本、猜测前缀或拼接坐标。
    match = re.fullmatch(r"chr[^_]+_([A-Z]{1,4}[0-9]+)v([0-9]+)(?:_.*)?", name)
    return ".".join(match.groups()) if match else name


def chrom_sizes(fai, *, contigs=None):
    """按输入的参考序列名返回长度。仅接受唯一的同版本 accession 别名。"""
    with open(fai) as stream:
        sizes = {parts[0]: int(parts[1]) for line in stream if (parts := line.split())}
    if contigs is None:
        return sizes
    names = contigs.index if isinstance(contigs, pd.DataFrame) else contigs
    observed = set(map(str, names))
    if not observed.issubset(sizes):
        def unique_keys(sequences):
            keys = {}
            for name in sequences:
                key = _accession(name)
                keys[key] = None if key in keys else name
            return keys

        reference = unique_keys(sizes)
        rename = {}
        for key, name in unique_keys(observed).items():
            original = reference.get(key)
            if original and name and name not in sizes and original not in observed:
                rename[original] = name
        if rename:
            sizes = {rename.get(k, k): n for k, n in sizes.items()}
    return sizes


def intervals(regions, columns=None, one_based=False, *, as_strings=False):
    """将 BED、坐标表或区间名转换为 0 基半开区间表或 chr:start-end 列表。"""
    if isinstance(regions, (str, Path)):
        regions = pd.read_csv(regions, sep="\t", comment="#", header=None, dtype={0: str})
    regions = as_pandas(regions)
    if isinstance(regions, pd.DataFrame):
        source = columns or (COORD if set(COORD) <= set(regions) else list(regions.columns[:3]))
        table = regions.rename(columns=dict(zip(source, COORD)), copy=False)
        table.columns = table.columns.map(str)
    else:
        names = pd.Series(list(regions), dtype="str")
        table = names.str.extract(r"^(.+)[:_-](\d+)[_-](\d+)$")
        table.columns = COORD
        table["region"] = names
    table["chrom"] = table.chrom.astype(str)
    table["start"] = table.start.astype("int64") - int(one_based)
    table["end"] = table.end.astype("int64")
    if as_strings:
        return [f"{chrom}:{start}-{end}" for chrom, start, end in zip(table.chrom, table.start, table.end)]
    return table


def check_region_bounds(regions, references, columns=None, one_based=False):
    """一次解析坐标，逐索引核对序列名与边界。不推断组装版本或过滤区间。"""
    data = intervals(regions, columns, one_based)
    if data.empty or not references:
        raise ValueError("需要待检查区间和至少一个参考索引。")
    invalid = (data.start < 0) | (data.end <= data.start)
    contigs = data.chrom.unique()
    rows = []
    for name, fai in references.items():
        sizes = chrom_sizes(fai, contigs=contigs)
        lengths = data.chrom.map(sizes)
        unknown = lengths.isna()
        over = data.end > lengths
        rows.append(dict(reference=name, n_regions=len(data), n_contigs=len(contigs),
                         unknown_contigs=data.chrom[unknown].nunique(), unknown_regions=int(unknown.sum()),
                         invalid_regions=int(invalid.sum()), beyond_end=int(over.sum()),
                         in_bounds=int((~(unknown | invalid | over)).sum()),
                         max_excess=max(0, (data.end[over] - lengths[over]).max()) if over.any() else 0))
    return pd.DataFrame(rows)


def lift_over(regions, chain, options=None):
    """UCSC liftOver 按链方向转换 BED 坐标，保留原行号、附加列和未映射记录。"""
    data = intervals(regions).reset_index(drop=True)
    with TemporaryDirectory() as directory:
        work = Path(directory)
        data[COORD].assign(row=data.index).to_csv(work / "in.bed", sep="\t", index=False, header=False)
        args = [
            "-" + k.lstrip("-") + ("" if v is True else "=" + str(v))
            for k, v in (options or {}).items()
            if v is not False and v is not None
        ]
        run("liftOver", [*args, "in.bed", chain, "out.bed", "unmapped.bed"], work)
        cols = [*COORD, "source_row"]
        file = work / "out.bed"
        mapped = pd.read_csv(file, sep="\t", names=cols, header=None, dtype={"chrom": str, "source_row": int})
        original = data.rename(columns={c: "source_" + c for c in COORD})
        return {
            "mapped": mapped.join(original, on="source_row"),
            "unmapped": data.loc[~data.index.isin(mapped.source_row)],
        }


def region_fasta(regions, reference, out_dir, fai=None, *, window_size=None,strand_column=None):
    """按输入顺序提取参考序列，保留来源坐标和实际取序列的窗口。"""
    import pysam

    data=intervals(regions).reset_index(drop=True)
    if window_size is not None:
        midpoint=(data.start+data.end)//2
        data["source_start"],data["source_end"]=data.start,data.end
        data["start"]=midpoint-window_size//2
        data["end"]=data.start+window_size
        if ((data.start>data.source_start)|(data.end<data.source_end)).any():
            raise ValueError("The extraction window must contain the complete source interval.")
    complement=str.maketrans("ACGTRYKMSWBDHVNacgtrykmswbdhvn","TGCAYRMKSWVHDBNtgcayrmkswvhdbn")
    with (pysam.FastaFile(reference,filepath_index=fai) as genome,
          (Path(out_dir)/"regions.fa").open("w") as out):
        for i,(chrom,start,end) in enumerate(data[COORD].itertuples(index=False,name=None)):
            sequence=genome.fetch(chrom,start,end)
            if len(sequence)!=end-start:
                raise ValueError(f"Reference does not cover {chrom}:{start}-{end}")
            if strand_column and data.at[i,strand_column]=="-":
                sequence=sequence.translate(complement)[::-1]
            out.write(f">{chrom}:{start}-{end}|{i}\n{sequence}\n")
    if window_size is not None or strand_column:
        data["fasta_id"]=data.chrom+":"+data.start.astype(str)+"-"+data.end.astype(str)+"|"+data.index.astype(str)
        return data


def overlap(regions, other, options=None):
    """用 PyRanges.join 匹配两组相交的区间，返回成对记录。"""
    import pyranges as pr

    def ranges(value):
        return pr.PyRanges(intervals(value).rename(columns=dict(zip(COORD, ["Chromosome", "Start", "End"]))))

    return ranges(regions).join(ranges(other), **(options or {})).df


def annotate_regions(regions, annotation, promoter=None):
    """区间中点对应最近 TSS（保留并列）；指定 promoter 碱基数则匹配转录方向上游窗口。"""
    data = intervals(regions).reset_index(drop=True)
    with TemporaryDirectory() as directory:
        hits = pd.DataFrame(
            _annotate_members(data, annotation, directory, promoter=promoter),
            columns=["source_row", "chrom", "midpoint", "window_start", "window_end", *GENE_FIELDS],
        )
    return hits.join(data.drop(columns="chrom"), on="source_row", rsuffix="_input")


GENE_FIELDS = [
    "gene_id",
    "gene_name",
    "transcript_id",
    "strand",
    "tss",
    "distance_bp",
    "ensembl_gene_id",
    "ncbi_gene_id",
    "annotation_chrom",
]


def open_text(path):
    with open(path, "rb") as stream:
        compressed = stream.read(2) == b"\x1f\x8b"
    return (
        gzip.open(path, "rt", encoding="utf-8", newline="")
        if compressed
        else open(path, encoding="utf-8", newline="")
    )


def _attributes(text):
    if re.match(r"[^;=\s]+=", text):
        return {
            key: unquote(value)
            for item in text.split(";")
            if "=" in item
            for key, value in [item.split("=", 1)]
        }
    return dict(re.findall(r'(\S+)\s+"([^"]*)"', text))


def _stable(identifier):
    prefix, dot, version = identifier.rpartition(".")
    return prefix if dot and version.isdecimal() else identifier


def gene_identifiers(gene_id, xrefs):
    ensembl = _stable(gene_id)
    if not re.fullmatch(r"ENS[A-Z]*G[0-9]+", ensembl):
        ensembl = ""
    ncbi = next((xref.removeprefix("GeneID:") for xref in xrefs.split(",") if xref.startswith("GeneID:")), "")
    return ensembl, ncbi


def transcript_starts(path):
    """Yield transcript TSSs with a gene-feature fallback for gene-only annotations."""
    genes, transcripts = {}, []
    with open_text(path) as stream:
        for line in stream:
            if line.startswith("##FASTA"):
                break
            if line.startswith("#") or not line.strip():
                continue
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 9:
                raise ValueError("Expected a nine-column GTF or GFF gene annotation.")
            chrom, _, kind, start, end, _, strand, _, attributes = fields
            kind = kind.lower()
            if strand not in ("+", "-") or not (
                kind in ("gene", "pseudogene", "transcript", "mrna")
                or kind.endswith(("rna", "_gene", "_transcript"))
            ):
                continue
            attrs = _attributes(attributes)
            tss = int(start if strand == "+" else end) - 1
            if tss < 0 or int(end) < int(start):
                raise ValueError("Invalid one-based coordinates in the gene annotation.")
            if kind in ("gene", "pseudogene") or kind.endswith("_gene"):
                gene_id = attrs.get("ID") or attrs.get("gene_id")
                if gene_id:
                    genes[gene_id] = (chrom, tss, strand, attrs)
            else:
                for parent in (attrs.get("Parent") or attrs.get("gene_id", "")).split(","):
                    if parent:
                        transcripts.append((parent, chrom, tss, strand, attrs))
    represented = {row[0] for row in transcripts}
    entries = transcripts + [
        (key, chrom, tss, strand, attrs)
        for key, (chrom, tss, strand, attrs) in genes.items()
        if key not in represented
    ]
    seen = set()
    for parent, chrom, tss, strand, attrs in entries:
        gene_attrs = genes[parent][3] if parent in genes else {}
        gene_id = attrs.get("gene_id") or gene_attrs.get("gene_id") or parent.removeprefix("gene:")
        name = attrs.get("gene_name") or gene_attrs.get("gene_name") or gene_attrs.get("Name", "")
        transcript = (
            attrs.get("transcript_id") or attrs.get("ID", "").removeprefix("transcript:")
            if parent in represented
            else ""
        )
        xrefs = gene_attrs.get("Dbxref") or attrs.get("Dbxref", "")
        ensembl, ncbi = gene_identifiers(gene_id, xrefs)
        row = chrom, tss, strand, gene_id, name, transcript, ensembl, ncbi
        if row not in seen:
            seen.add(row)
            yield row


def _annotate_members(members, annotation, directory, *, promoter):
    """Run one interval batch per species, retaining all member–TSS hits."""
    directory = Path(directory)
    loci = [
        (chrom, mid, mid + 1, pos)
        for pos, (chrom, start, end) in enumerate(members[COORD].itertuples(index=False, name=None))
        for mid in [(start + end) // 2]
    ]
    if not loci:
        return
    contigs = {row[0] for row in loci}
    # An assembly-bound annotation may use Ensembl's bare chromosome names.
    from collections import defaultdict

    aliases = defaultdict(set)

    def alias(chrom):
        name = chrom.removeprefix("chr")
        return "MT" if name in ("M", "MT") else name

    for chrom in contigs:
        aliases[alias(chrom)].add(chrom)
    starts = list(transcript_starts(annotation))
    annotated = {row[0] for row in starts}
    annotation_aliases = defaultdict(set)
    for chrom in annotated:
        annotation_aliases[alias(chrom)].add(chrom)
    annotation_rows = []
    for chrom, tss, strand, gene, name, transcript, ensembl, ncbi in starts:
        if chrom in contigs:
            locus_chrom = chrom
        else:
            key = alias(chrom)
            matching = aliases[key] - annotated
            if len(annotation_aliases[key]) != 1 or len(matching) != 1:
                continue
            (locus_chrom,) = matching
        if promoter:
            start, end = (max(0, tss - promoter), tss) if strand == "+" else (tss + 1, tss + promoter + 1)
        else:
            start, end = tss, tss + 1
        if start < end:
            annotation_rows.append(
                (
                    locus_chrom,
                    start,
                    end,
                    gene,
                    name or ".",
                    transcript or ".",
                    strand,
                    tss,
                    ensembl or ".",
                    ncbi or ".",
                    chrom,
                )
            )
    if not annotation_rows:
        return
    a, b, output = (directory / name for name in ("midpoints.bed", "tss.bed", "hits.tsv"))
    for path, rows in ((a, loci), (b, annotation_rows)):
        with path.open("w") as stream:
            csv.writer(stream, delimiter="\t", lineterminator="\n").writerows(sorted(rows))
    args = ["intersect", "-sorted", "-wa", "-wb"] if promoter else ["closest", "-d", "-t", "all"]
    with output.open("w") as stream:
        subprocess.run(["bedtools", *args, "-a", str(a), "-b", str(b)], stdout=stream, check=True)
    with output.open() as stream:
        for row in csv.reader(stream, delimiter="\t"):
            if row[4] in ("none", "."):
                continue
            gene, name, transcript, strand, tss, ensembl, ncbi, annotation_chrom = row[7:15]
            yield (
                int(row[3]),
                row[0],
                int(row[1]),
                int(row[5]),
                int(row[6]),
                gene,
                "" if name == "." else name,
                "" if transcript == "." else transcript,
                strand,
                int(tss),
                abs(int(row[1]) - int(tss)),
                "" if ensembl == "." else ensembl,
                "" if ncbi == "." else ncbi,
                annotation_chrom,
            )
