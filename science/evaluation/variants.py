"""在已有评分上独立做分层筛选、基因注释、富集和跨结果比较。"""

from collections import Counter, defaultdict
import math
import pandas as pd


def _interval(row):
    if row.get("pos") is None or not row.get("chrom"):
        return None
    return (
        row.get("resolved_chrom") or row["chrom"],
        int(row["pos"]) - 1,
        int(row.get("maf_end") or row["pos"]),
    )


def _gene_assign(rows, annotation, census, human, historical):
    from epizoo.inference.variant_prioritization import (
        CGC_V103_GENCODE_V49_SYMBOLS,
        HUMAN_MAIN_CHROMOSOMES,
        nearest_genes,
        read_cgc_tier1,
    )

    intervals = sorted({row["interval"] for row in rows if row["interval"] is not None})
    genes = {}
    if annotation:
        # Match standard GENCODE main chromosome names to genomic contig aliases.
        queries = [
            (chrom if chrom.startswith("chr") else "chr" + chrom, start, end) if human else (chrom, start, end)
            for chrom, start, end in intervals
        ]
        genes = dict(
            zip(
                intervals,
                nearest_genes(queries, annotation, chromosomes=HUMAN_MAIN_CHROMOSOMES if human else None),
            )
        )
    members = defaultdict(dict)
    if census:
        aliases = CGC_V103_GENCODE_V49_SYMBOLS if historical else None
        for member in read_cgc_tier1(census, symbol_aliases=aliases):
            members[member["gene_name"]][member["source_symbol"]] = member["source_gene_id"]
    for row in rows:
        gene = genes.get(row["interval"]) or {}
        symbol = gene.get("gene_name")
        row.update(
            gene_id=gene.get("gene_id"),
            gene_name=symbol,
            distance=gene.get("distance"),
            nearest_ties=gene.get("ties", []),
            is_tier1=symbol in members if census else None,
            cosmic_symbols=sorted(members.get(symbol, ())),
            cosmic_gene_ids=sorted({gene_id for gene_id in members.get(symbol, {}).values() if gene_id}),
        )
    return members


def _test_rows(rows, threshold, members):
    from epizoo.inference.variant_prioritization import driver_gene_enrichment

    result = driver_gene_enrichment(
        [row["high_impact"] for row in rows], [row["gene_name"] for row in rows], members
    )
    odds = result["odds_ratio"]
    result["odds_ratio"] = odds if math.isfinite(odds) else "Infinity" if math.isinf(odds) else None
    return dict(
        result,
        threshold=threshold,
        background="remaining evaluated mutation–cCRE rows",
        alternative="two-sided",
        n_background=len(rows) - sum(row["high_impact"] for row in rows),
    )


def _candidate_genes(rows):
    selected = {}
    for row in rows:
        if row["high_impact"] and row["gene_id"]:
            key = (row["result"], row["population"], row["selection_cancer"], row["gene_id"])
            gene = selected.setdefault(
                key,
                {
                    field: row[field]
                    for field in (
                        "result",
                        "population",
                        "selection_cancer",
                        "gene_id",
                        "gene_name",
                        "is_tier1",
                        "cosmic_symbols",
                        "cosmic_gene_ids",
                    )
                },
            )
            gene["n_high_impact_mutations"] = gene.get("n_high_impact_mutations", 0) + 1
    return list(selected.values())


def prioritize_variants(
    scores,
    *,
    top_fraction=0.025,
    stratify_mutation_cancer=False,
    annotation=None,
    census=None,
    human=True,
    cgc_v103_gencode_v49=False,
    result="A",
):
    from epizoo.inference.variant_prioritization import select_high_impact, aggregate_driver_hit_loa

    if census and not annotation:
        raise ValueError("Tier 1 enrichment requires gene assignment from a GTF.")
    groups = defaultdict(list)
    all_rows = scores.astype(object).where(scores.notna(), None).to_dict("records")
    for row in all_rows:
        cancer = row.get("cancer_type")
        group = (cancer or "") if stratify_mutation_cancer else None
        row.update(result=result, mutation_cancer=cancer, selection_cancer=group, interval=_interval(row))
        groups[row["population"], group].append(row)
    members = _gene_assign(all_rows, annotation, census, human, cgc_v103_gencode_v49)
    summaries, tests = [], []
    for (population, cancer), rows in groups.items():
        selected = select_high_impact([row["directional_loa"] for row in rows], top_fraction)
        threshold = selected["threshold"]
        for row, high in zip(rows, selected["high_impact"]):
            row.update(threshold=threshold, high_impact=high)
        scope = dict(result=result, population=population, selection_cancer=cancer)
        summaries.append(
            dict(
                scope,
                threshold=threshold,
                n_evaluated=len(rows),
                n_high_impact=sum(selected["high_impact"]),
                n_unmapped=sum(row["gene_id"] is None for row in rows) if annotation else None,
                n_ambiguous=sum(len(row["nearest_ties"]) > 1 for row in rows),
            )
        )
        if census:

            tests.append(dict(scope, **_test_rows(rows, threshold, members)))
    for row in all_rows:
        row.pop("interval")
    out = dict(evaluated=pd.DataFrame(all_rows), summary=pd.DataFrame(summaries))
    if annotation:
        out["candidates"] = pd.DataFrame(_candidate_genes(all_rows))
    if census:
        hits = [r for r in all_rows if r["high_impact"] and r["is_tier1"]]
        out.update(enrichment=pd.DataFrame(tests), driver_scores=pd.DataFrame(aggregate_driver_hit_loa(hits)))
    return out


def _comparison_groups(table):
    grouped = defaultdict(list)
    for row in table.astype(object).where(table.notna(), None).to_dict("records"):
        interval = _interval(row)
        sequences = None if interval else (row.get("ref_sequence"), row.get("alt_sequence"))
        row["biological_key"] = (
            row.get("species"),
            row.get("source_assembly"),
            interval,
            row.get("ref"),
            row.get("alt"),
            row.get("reference_ccre") or row["ccre"],
            row.get("sample"),
            row.get("cancer_type"),
            row.get("variant_classification"),
            sequences,
        )
        grouped[row["population"], row.get("selection_cancer") or None].append(row)
    return grouped


def compare_variant_candidates(first_table, second_table, *, common_input=False):
    from epizoo.inference.variant_prioritization import compare_candidate_hits

    grouped = {"A": _comparison_groups(first_table), "B": _comparison_groups(second_table)}
    annotated = all("gene_id" in t and t.gene_id.notna().any() for t in [first_table, second_table])
    with_drivers = all("is_tier1" in t and t.is_tier1.notna().any() for t in [first_table, second_table])
    comparisons, mutations, genes = [], [], []
    for population_key in sorted(set(grouped["A"]) | set(grouped["B"]), key=str):
        pop, cancer = population_key
        rows = [grouped[label].get(population_key, ()) for label in ("A", "B")]
        duplicate_keys = {
            key for branch in rows for key, n in Counter(r["biological_key"] for r in branch).items() if n > 1
        }
        indexed = []
        for side, branch in enumerate(rows):
            by_key = {}
            for i, row in enumerate(branch):
                key = row["biological_key"]
                suffix = None
                if common_input:
                    suffix = row["input_index"]
                elif key in duplicate_keys or (key[2] is None and not row.get("ref_sequence")):
                    # 不同来源的重复记录或缺少序列的直接输入不可按行号猜配。
                    suffix = (side, i)
                by_key[key, suffix] = row
            indexed.append(by_key)
        first, second = indexed
        comparable = set(first) & set(second)
        context = dict(population=pop, selection_cancer=cancer)
        both_evaluated = bool(first and second)
        complete = both_evaluated and len(first) == len(second) == len(comparable)
        coverage = (
            "complete"
            if complete
            else "partial" if comparable else "disjoint" if both_evaluated else "missing_operand"
        )
        comparison = dict(
            context,
            evaluation_coverage=coverage,
            evaluated_a=len(first),
            evaluated_b=len(second),
            evaluated_shared=len(comparable),
            high_impact_shared=(
                sum(first[k]["high_impact"] and second[k]["high_impact"] for k in comparable)
                if both_evaluated
                else None
            ),
        )
        for key in sorted(set(first) | set(second), key=str):
            a_row, b_row = first.get(key), second.get(key)
            row = a_row or b_row
            detail = dict(
                context,
                evaluated_a=a_row is not None,
                evaluated_b=b_row is not None,
                chrom=row.get("resolved_chrom") or row.get("chrom"),
                pos=row.get("pos"),
                ref=row.get("ref"),
                alt=row.get("alt"),
                ccre=row.get("ccre"),
                sample=row.get("sample"),
                gene_name=row.get("gene_name"),
            )
            for side, item in zip(("a", "b"), (a_row, b_row)):
                for field in ("match", "input_index", "high_impact", "directional_loa"):
                    detail[f"{field}_{side}"] = item.get(field) if item else None
            mutations.append(detail)
        for side, branch, other in zip(("a", "b"), indexed, indexed[::-1]):
            comparison[f"high_impact_{side}_only_among_shared"] = sum(
                branch[k]["high_impact"] and not other[k]["high_impact"] for k in comparable
            )
            comparison[f"high_impact_{side}_unpaired"] = sum(
                branch[k]["high_impact"] for k in set(branch) - comparable
            )
        if annotated:
            for driver_only in [False, True] if with_drivers else [False]:
                hits = [
                    [
                        r
                        for r in branch
                        if r["high_impact"] and r["gene_id"] and (not driver_only or r["is_tier1"])
                    ]
                    for branch in rows
                ]
                names = {row["gene_id"]: row["gene_name"] for branch in hits for row in branch}
                scope = "tier1" if driver_only else "all"
                result = compare_candidate_hits(
                    *(
                        [row["gene_id"] for row in branch] if evaluated else None
                        for branch, evaluated in zip(hits, indexed)
                    ),
                    complete_coverage=complete,
                )
                comparison.update({scope + "_" + key: val for key, val in result["counts"].items()})
                genes.extend(
                    dict(
                        context,
                        **row,
                        scope=scope,
                        evaluation_coverage=coverage,
                        gene_name=names[row["gene_id"]],
                    )
                    for row in result["memberships"]
                )
        comparisons.append(comparison)

    return dict(summary=pd.DataFrame(comparisons), mutations=pd.DataFrame(mutations), genes=pd.DataFrame(genes))
