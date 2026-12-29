"""基因标识、GO 富集和本地 GWAS Catalog。"""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import shutil
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd

from .regions import intervals, open_text


def gene_ids(genes, gene_info):
    """用 NCBI gene_info 映射 GeneID、符号、别名和 Ensembl ID，保留歧义与未匹配输入。"""
    supplied = pd.Series(list(genes), name="query", dtype=str)
    targets = set(supplied) - {"-", ""}
    hits = []
    for batch in pd.read_csv(
        gene_info,
        sep="\t",
        dtype=str,
        keep_default_na=False,
        chunksize=50000,
        usecols=["GeneID", "Symbol", "Synonyms", "dbXrefs"],
    ):
        for gene, symbol, synonyms, refs in batch[["GeneID", "Symbol", "Synonyms", "dbXrefs"]].itertuples(
            index=False, name=None
        ):
            keys = {
                gene,
                symbol,
                *synonyms.split("|"),
                *(v.removeprefix("Ensembl:") for v in refs.split("|")),
            }
            for key in targets.intersection(keys):
                hits.append((key, gene, symbol, key in (gene, symbol)))
    matches = pd.DataFrame(hits, columns=["query", "gene_id", "symbol", "direct"])
    direct = matches.direct.eq(True)
    matches = matches[direct | ~matches["query"].isin(matches.loc[direct, "query"])]
    return supplied.to_frame().merge(matches, on="query", how="left")


def go_associations(gene2go, ontology):
    from goatools.obo_parser import GODag
    from goatools.anno.genetogo_reader import Gene2GoReader

    dag = GODag(ontology)
    with open_text(gene2go) as stream:
        header = next(stream).rstrip().split("\t")
        first = next(stream).split("\t")
    if "GO_ID" in header:
        taxon = int(first[0])
        with TemporaryDirectory() as directory:
            path = Path(gene2go)
            if path.suffix == ".gz":
                path = Path(directory) / "gene2go.tsv"
                with open_text(gene2go) as src, path.open("w") as out:
                    shutil.copyfileobj(src, out)
            assc = Gene2GoReader(str(path), taxids=[taxon]).get_ns2assc(taxid=taxon)
    else:
        assc = {}
        short = {"biological_process": "BP", "molecular_function": "MF", "cellular_component": "CC"}
        for gene, go in pd.read_csv(gene2go, sep="\t")[["gene_id", "go_id"]].itertuples(
            index=False, name=None
        ):
            if go in dag:
                assc.setdefault(short[dag[go].namespace], {}).setdefault(int(gene), set()).add(go)
    for ns, by_gene in assc.items():
        assc[ns] = {
            gene: valid
            for gene, terms in by_gene.items()
            if (valid := {dag[t].id for t in terms if t in dag})
        }
    return dag, assc


def go_enrichment(
    genes, gene2go, ontology, background=None, namespaces=("BP",), propagate_counts=True, alpha=0.05
):
    """GOATOOLS 对一组或多组 NCBI Gene ID 做 GO 富集，按组和本体分支校正 BH，报告命中基因。"""
    from goatools.goea.go_enrichment_ns import GOEnrichmentStudyNS

    dag, assc = go_associations(gene2go, ontology)
    if isinstance(namespaces, str):
        namespaces = [namespaces]
    population = set(map(int, background)) if background is not None else set().union(*assc.values())
    assc = {ns: {gene: terms for gene, terms in assc[ns].items() if gene in population} for ns in namespaces}
    native = GOEnrichmentStudyNS(
        sorted(population),
        assc,
        dag,
        propagate_counts=propagate_counts,
        alpha=alpha,
        methods=["fdr_bh"],
        algorithm="classic",
        alternative="two-sided",
    )
    rows = []
    groups = genes if isinstance(genes, dict) else {"study": genes}
    for label, values in groups.items():
        selected = set(map(int, values))
        included = selected & population
        excluded = len(selected) - len(included)
        for term in native.run_study(sorted(included), name=str(label)):
            sc, sn = term.ratio_in_study
            pc, pn = term.ratio_in_pop
            rows.append(
                dict(
                    group=label,
                    namespace=term.NS,
                    go_id=term.GO,
                    name=term.name,
                    study_count=sc,
                    study_n=sn,
                    population_count=pc,
                    population_n=pn,
                    excluded=excluded,
                    fold_enrichment=term.fold_enrichment,
                    raw_p_value=term.p_uncorrected,
                    adjusted_p_value=term.p_fdr_bh,
                    significant=term.p_fdr_bh <= alpha,
                    genes="|".join(map(str, sorted(term.study_items))),
                )
            )
    return pd.DataFrame(rows)


def _catalog(catalog):
    return closing(sqlite3.connect(Path(catalog).resolve().as_uri() + "?mode=ro", uri=True))


def gwas_traits(catalog, query="", exact=False):
    """按名称、同义词或标识查询本地 GWAS Catalog，返回性状 ID 和关联统计。"""
    match = "normalized=?" if exact else "instr(normalized,?)>0"
    with _catalog(catalog) as db:
        return pd.read_sql_query(
            f"""SELECT id,label,uri,association_count,study_count,locus_count
            FROM trait WHERE id=? OR id IN (SELECT trait_id FROM name WHERE {match})
            ORDER BY label COLLATE NOCASE,id""",
            db,
            params=(query, query.strip().casefold()),
        )


def gwas_loci(catalog, traits, descendants=False, cutoff=None):
    """提取 GWAS Catalog 的定位关联，按查询性状保留关联 ID、变异、p 值和 BED 单碱基区间。"""
    frames = []
    with _catalog(catalog) as db:
        for trait in [traits] if isinstance(traits, str) else traits:
            ids = [trait]
            if descendants:
                ids.extend(r[0] for r in db.execute("SELECT child FROM ancestry WHERE parent=?", (trait,)))
            sql = """SELECT id AS association_id,variant_id,pvalue,contig AS chrom,start,start+1 AS end
               FROM association WHERE contig IS NOT NULL AND start IS NOT NULL AND id IN
               (SELECT association_id FROM association_trait WHERE trait_id IN (SELECT value FROM json_each(?)))"""
            params = [json.dumps(ids)]
            if cutoff is not None:
                sql += " AND pvalue<=?"
                params.append(cutoff)
            df = pd.read_sql_query(sql, db, params=params)
            df["trait"] = trait
            df["chrom"] = (
                df.chrom.astype(str)
                .str.replace(r"^(?:chr)?(\d+|X|Y|M|MT)$", r"chr\1", regex=True)
                .replace("chrMT", "chrM")
            )
            frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _hits(data, sites):
    # 半开区间上，已开始且尚未结束的位点至少有一个就记为命中。
    hits = np.zeros(len(data), bool)
    starts, ends = data.start.to_numpy(), data.end.to_numpy()
    for chrom, positions in data.groupby("chrom", observed=True).indices.items():
        if chrom in sites:
            left, right = sites[chrom]
            hits[positions] = np.searchsorted(left, ends[positions], side="left") > np.searchsorted(
                right, starts[positions], side="right"
            )
    return hits


def gwas_enrichment(
    regions, background, loci, group=None, trait="trait", unit=None, permutations=1000, seed=0
):
    """以原始区间为单位计算 GWAS 位点富集。超几何无放回抽样、加一经验 p 值和跨比较 BH 校正。"""
    from statsmodels.stats.multitest import multipletests

    target = intervals(regions)
    population = intervals(background)
    table = intervals(loci)
    rng = np.random.default_rng(seed)
    rows = []

    def counts(data, hits):
        if unit is None:
            return len(data), int(hits.sum())
        return data[unit].nunique(), data.loc[hits, unit].nunique()

    groups = target.groupby(group, observed=True).indices if group else {"all": np.arange(len(target))}
    for name, sites in table.groupby(trait, observed=True) if trait else [("all", table)]:
        # 同一性状的位点只排一次，目标组和背景共用。
        bounds = {
            chrom: (np.sort(part.start), np.sort(part.end))
            for chrom, part in sites.groupby("chrom", observed=True)
        }
        N, K = counts(population, _hits(population, bounds))
        hits = _hits(target, bounds)
        for label, positions in groups.items():
            if unit is None:
                n, O = len(positions), int(hits[positions].sum())
            else:
                n, O = counts(target.iloc[positions], hits[positions])
            record = dict(
                group=label,
                trait=name,
                N=N,
                K=K,
                n=n,
                O=O,
                B=permutations,
                expected=np.nan,
                fold_enrichment=np.nan,
                empirical_p=np.nan,
            )
            if 0 < n <= N:
                draws = rng.hypergeometric(K, N - K, n, size=permutations)
                expected = draws.mean()
                record.update(
                    expected=expected,
                    fold_enrichment=O / expected if expected else np.inf if O else np.nan,
                    empirical_p=(1 + np.count_nonzero(draws >= O)) / (permutations + 1),
                )
            rows.append(record)
    result = pd.DataFrame(rows)
    if len(result):
        valid = result.empirical_p.notna()
        result["bh_p"] = np.nan
        if valid.any():
            result.loc[valid, "bh_p"] = multipletests(result.loc[valid, "empirical_p"], method="fdr_bh")[1]
    return result
