"""将研究者指定的基因或区间对应到模型词表。"""

import gzip
import re

import pandas as pd

from science.atac.regions import COORD, intervals
from .ccre import _vocabulary


def gene_names(labels, hgnc=None):
    labels = list(dict.fromkeys(labels))
    if hgnc is None:
        return {x: x for x in labels}, {}
    table = pd.read_csv(hgnc, sep="\t", dtype=str, keep_default_na=False)
    ids = dict(zip(table.symbol, table.hgnc_id))
    names = {x: x for x in labels if x in ids}
    missing = set(labels) - names.keys()
    if missing:
        hits = {x: set() for x in missing}
        for row in table.itertuples(index=False):
            for field in ("alias_symbol", "prev_symbol", "hgnc_id", "ensembl_gene_id", "entrez_id"):
                for value in getattr(row, field, "").split("|"):
                    if value and value in hits:
                        hits[value].add(row.symbol)
        for x, found in hits.items():
            if len(found) != 1:
                raise ValueError(f"Ambiguous or unknown gene {x}: {sorted(found)}")
            names[x] = found.pop()
    return names, {s: ids[s] for s in names.values()}


def transcripts(annotation, symbols):
    if ".gtf" not in str(annotation).lower():
        return pd.read_csv(
            annotation, sep="\t", usecols=["name", "name2", "chrom", "strand", "txStart", "txEnd"]
        )
    records = []
    opener = gzip.open if str(annotation).endswith(".gz") else open
    with opener(annotation, "rt") as stream:
        for line in stream:
            if line.startswith("#"):
                continue
            row = line.split("\t")
            if row[2] != "transcript":
                continue
            info = dict(re.findall(r'(gene_name|transcript_id) "([^"]+)"', row[8]))
            if info.get("gene_name") in symbols:
                records.append(
                    (info["transcript_id"], info["gene_name"], row[0], row[6], int(row[3]) - 1, int(row[4]))
                )
    return pd.DataFrame(records, columns=["name", "name2", "chrom", "strand", "txStart", "txEnd"])


def resolve_ccre_targets(
    vocabulary, *, targets=None, regions=None, genes=None, hgnc=None, annotation=None, window=2000
):
    bed, names = _vocabulary(vocabulary)
    records = []
    for target in () if targets is None else targets:
        records.append(dict(target=target, token_id=names.get_loc(target) + 4))
    if hasattr(regions, "columns"):
        regions = intervals(regions)[COORD].itertuples(index=False, name=None)
    for region in [] if regions is None else regions:
        if isinstance(region, str):
            chrom, left, right = re.fullmatch(r"(.+):(\d+)-(\d+)", region).groups()
        else:
            chrom, left, right = region
        for pos in bed.index[(bed.chrom == chrom) & (bed.start < int(right)) & (bed.end > int(left))]:
            records.append(dict(target=names[pos], token_id=pos + 4, region=f"{chrom}:{left}-{right}"))
    if genes is not None:
        resolved, ids = gene_names(genes, hgnc)
        frame = transcripts(annotation, set(resolved.values()))
        for supplied, symbol in resolved.items():
            for tx in frame[frame.name2 == symbol].itertuples(index=False):
                tss = tx.txStart if tx.strand == "+" else tx.txEnd - 1
                start, end = (max(0, tss - window), tss + 1) if tx.strand == "+" else (tss, tss + window + 1)
                for pos in bed.index[(bed.chrom == tx.chrom) & (bed.start < end) & (bed.end > start)]:
                    distance = max(bed.at[pos, "start"] - tss, tss - bed.at[pos, "end"] + 1, 0)
                    records.append(
                        dict(
                            target=names[pos],
                            token_id=pos + 4,
                            gene_input=supplied,
                            symbol=symbol,
                            hgnc_id=ids.get(symbol),
                            transcript=tx.name,
                            strand=tx.strand,
                            tss=tss,
                            window_start=start,
                            window_end=end,
                            upstream_distance=distance,
                        )
                    )
    return pd.DataFrame(records) if records else pd.DataFrame(columns=["target", "token_id"])
