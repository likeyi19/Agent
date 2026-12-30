"""流式检查片段文件，不修改原数据或创建索引。"""

from collections import Counter
from pathlib import Path
import pandas as pd
from .regions import chrom_sizes, open_text


def inspect_scATAC_fragments(source, *, index=None, references=None):
    max_end = {}
    widths, barcodes, contigs, support = Counter(), Counter(), Counter(), Counter()
    with open_text(source) as stream:
        compressed = hasattr(stream.buffer, "fileobj")
        for line in stream:
            if line.startswith("#") or not line.strip():
                continue
            row = line.rstrip("\r\n").split("\t")
            chrom, start, end, barcode = row[:4]
            start, end = int(start), int(end)
            if start < 0 or end <= start:
                raise ValueError(f"Invalid fragment interval {chrom}:{start}-{end}")
            weight = int(row[4]) if len(row) > 4 else 1
            widths[len(row)] += 1
            barcodes[barcode] += 1
            contigs[chrom] += 1
            if end > max_end.get(chrom, 0):
                max_end[chrom] = end
            support[chrom] += weight
    status = "not_supplied"
    if index:
        import pysam

        with pysam.TabixFile(str(source), index=str(index)) as tabix:
            status = "contigs_match" if set(contigs) == set(tabix.contigs) else "contigs_differ"
    summary = dict(
        source_size_bytes=Path(source).stat().st_size,
        encoding="gzip" if compressed else "text",
        columns=next(iter(widths)) if len(widths) == 1 else sorted(widths),
        n_records_observed=sum(widths.values()),
        sum_support_observed=sum(support.values()),
        n_distinct_barcodes_observed=len(barcodes),
        n_contigs_observed=len(contigs),
        reached_eof=True,
        index_status=status,
    )
    # 直接复用本次扫描。候选兼容性是证据，不替用户选择版本。
    for label, fai in (references or {}).items():
        sizes = chrom_sizes(fai, contigs=contigs)
        missing = contigs.keys() - sizes.keys()
        outside = [k for k in contigs if k in sizes and max_end[k] > sizes[k]]
        prefix = f"reference[{label}]."
        summary[prefix + "unmatched_contigs"] = len(missing)
        summary[prefix + "unmatched_records"] = sum(contigs[k] for k in missing)
        summary[prefix + "out_of_bounds_contigs"] = len(outside)
        if outside:
            k = max(outside, key=lambda k: max_end[k] - sizes[k])
            summary[prefix + "largest_overrun"] = f"{k}: {max_end[k]} > {sizes[k]}"
    return dict(
        summary=summary,
        barcodes=pd.Series(barcodes, name="records").rename_axis("barcode").to_frame(),
        contigs=pd.DataFrame(dict(records=contigs, support=support, max_end=max_end)).rename_axis("contig"),
    )
