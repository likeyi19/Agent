"""ICTA S0-M4。按完整基因轴计算深度，全体细胞共用同一份稀疏标准化表示。"""

import gzip
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal

import numpy as np
from scipy import sparse

from .decision import TOP_K, Candidate, decide, relative_gap
from .reference import Vocabulary, accession, resolve_axis, split_ids

TIE_ATOL = 1e-12


@dataclass
class Activity:
    increments: sparse.csr_matrix
    offset: np.ndarray

    def mean(self, positions):
        return np.asarray(self.increments[positions].sum(axis=0)).ravel() / len(positions) + self.offset


def sparse_activity(matrix, features, block_rows=256):
    """分块归一化，按全体细胞计算各基因的样本标准差和零值偏移。"""
    n, _ = matrix.shape
    blocks = []
    for start in range(0, n, block_rows):
        stop = min(start + block_rows, n)
        raw = sparse.csr_matrix(matrix[start:stop], dtype=np.float64)
        if not np.isfinite(raw.data).all() or np.any(raw.data < 0):
            raise ValueError("Gene Activity requires finite and nonnegative counts")
        depth = np.asarray(raw.sum(axis=1)).ravel()
        if not np.isfinite(depth).all():
            raise ValueError("Gene Activity row sums overflowed")
        factor = np.divide(10_000.0, depth, out=np.zeros_like(depth), where=depth > 0)
        part = raw[:, features].multiply(factor[:, None]).tocsr()
        part.sum_duplicates()
        part.eliminate_zeros()
        np.log1p(part.data, out=part.data)
        blocks.append(part)
    stacked = sparse.vstack(blocks, format="csr")
    del blocks
    normalized = stacked.tocsc()
    del stacked
    offset = np.zeros(len(features))
    for j in range(len(features)):
        v = normalized.data[normalized.indptr[j] : normalized.indptr[j + 1]]
        mu = v.sum() / n
        if not len(v) or (len(v) == n and np.all(v == v[0])):
            v[:] = 0.0
            continue
        sd = np.sqrt((np.square(v - mu).sum() + (n - len(v)) * mu**2) / max(n - 1, 1))
        if sd > 0:
            offset[j] = -mu / sd
            v[:] = np.minimum((v - mu) / sd, 10.0) - offset[j]
        else:
            v[:] = 0.0
    normalized.eliminate_zeros()
    return Activity(normalized.tocsr(), offset)


def rank_scores(values, candidates):
    """Competition ranks, tying each band to its highest score."""
    finite = [i for i in range(len(candidates)) if np.isfinite(values[i])]
    ordered = sorted(finite, key=lambda i: (-values[i], candidates[i]))
    ranks = np.zeros(len(candidates), dtype=int)
    anchor = -np.inf
    rank = 0
    for position, i in enumerate(ordered, 1):
        if anchor - values[i] > TIE_ATOL or position == 1:
            rank, anchor = position, values[i]
        ranks[i] = rank
    return ranks, ordered


def projection_matrix(records, columns, n_candidates):
    measured = tuple(sorted({r[0] for r in records}))
    weights = 1 + np.log(np.maximum(1, np.array([r[3] for r in records], dtype=float)))
    norms = np.sqrt(np.bincount(columns, weights=weights**2, minlength=n_candidates))
    coeffs = sparse.csr_matrix(
        (weights / norms[columns], (np.searchsorted(measured, [r[0] for r in records]), columns)),
        shape=(len(measured), n_candidates),
    )
    return measured, coeffs, norms


def projection(reference, features, declared_ids, vocabulary=None):
    resolved = resolve_axis(features, vocabulary or Vocabulary(reference.species_genes), declared_ids)
    ids = tuple(sorted(reference.candidates))
    frequencies = Counter(gene for markers in reference.support.values() for gene in markers)
    records, columns = [], []
    for j, identity in enumerate(ids):
        by_feature = defaultdict(list)
        support = reference.support[identity]
        for gene in sorted(support):
            if gene in resolved.selected:
                by_feature[resolved.selected[gene]].append(gene)
        for col, genes in sorted(by_feature.items()):
            # Phase 7B's frozen representative chooses the least frequent marker,
            # breaking ties by ID. Frequency does not enter the S0 score.
            gene = min(genes, key=lambda key: (frequencies[key], key))
            physical, publications = support[gene]
            records.append((col, gene, physical, publications, genes))
            columns.append(j)
    measured, coeffs, norms = projection_matrix(records, columns, len(ids))
    evidence = dict(
        features=list(features),
        candidate_ids=list(ids),
        records=records,
        candidate_columns=columns,
        candidate_norms=norms.tolist(),
        resolved=resolved.selected,
        competing=resolved.competing,
    )
    return ids, measured, coeffs, norms > 0, evidence


def feature_ids(var):
    """Use explicit accessions where supplied, plus exact feature IDs."""
    columns = ("gene_id", "gene_ids", "ensembl_id", "ensembl_gene_id", "hgnc_id", "mgi_id", "ncbi_gene_id")
    rows = []
    present = [c for c in columns if c in var]
    if not present:
        return [(feature,) for feature in var.index]
    for feature, values in zip(var.index, var[present].itertuples(index=False, name=None), strict=True):
        rows.append(
            (
                feature,
                *(
                    token if name != "ncbi_gene_id" or ":" in token else "NCBIGene:" + token
                    for name, value in zip(present, values, strict=True)
                    if isinstance(value, str)
                    for token in split_ids(value)
                ),
            )
        )
    return rows


def native_feature_ids(path, names, vocabulary):
    """Recover accession declarations from an exact SnapATAC2 transcript axis."""
    if path is None or not str(path).removesuffix(".gz").lower().endswith(".gtf"):
        return None

    source = gzip.open if str(path).endswith(".gz") else open
    pattern = re.compile(rb'(?:^|[; \t]+)(gene_id|gene_name|hgnc_id) "([^"]+)"')
    by_name = {}
    with source(path, "rb") as stream:
        for line in stream:
            if b"\ttranscript\t" not in line:
                continue
            tags = dict(pattern.findall(line))
            if b"gene_name" not in tags or b"gene_id" not in tags:
                continue
            name, gene = (tags[k].decode() for k in (b"gene_name", b"gene_id"))
            hgnc = tags.get(b"hgnc_id", b"").decode()
            loci = by_name.setdefault(name, {})
            if hgnc or gene not in loci:
                loci[gene] = hgnc

    if tuple(by_name) != tuple(names):
        return None
    declared = []
    for name, loci in by_name.items():
        ids = []
        for gene, hgnc in loci.items():
            stable = accession(gene)
            if hgnc in vocabulary.names:
                ids.append(hgnc)
            else:
                ids.append(stable)
                if stable not in vocabulary.by_id and re.fullmatch(r"ENS[A-Z]*G\d+(?:_PAR_Y)?", stable):
                    key = "Ensembl:" + stable
                    vocabulary.by_id[stable].add(key)
                    vocabulary.names[key] = name
                    vocabulary.symbol[name].add(key)
        declared.append(tuple(ids))
    return declared


class DatasetScores:
    def __init__(self, activity, reference, gene_annotation=None):
        self.mappings, self.ontology = reference.candidates, reference.ontology
        var = activity.var
        vocabulary = Vocabulary(reference.species_genes)
        declared = native_feature_ids(gene_annotation, var.index, vocabulary)
        self.ids, measured, self.coefficients, self.scoreable, self.projection = projection(
            reference, tuple(var.index), feature_ids(var) if declared is None else declared, vocabulary
        )
        self.candidate_indexes = {key: j for j, key in enumerate(self.ids)}
        self.projection["declaration_source"] = (
            "bound_gtf_transcript_axis" if declared is not None else "activity_feature_axis"
        )
        self.activity = sparse_activity(activity.X, measured)

    def group(self, label, groupby, positions):
        values = self.activity.mean(positions) @ self.coefficients
        values[~self.scoreable] = np.nan
        ranks, order = rank_scores(values, self.ids)
        candidates = (
            Candidate(self.ids[j], Decimal(str(values[j])), int(ranks[j])) for j in order if ranks[j] <= TOP_K
        )
        call = decide(candidates, self.mappings, self.ontology)
        return dict(
            cluster=label,
            groupby=groupby,
            n=len(positions),
            decision=self.decision(call),
            ranking=[[self.ids[j], int(ranks[j]), float(values[j])] for j in order],
        )

    def identity(self, candidate):
        if candidate is None:
            return None
        mapping = self.mappings[candidate.identity]
        return dict(
            id=candidate.identity,
            cell_name=mapping.name,
            concept=mapping.cl,
            mapping=mapping.relation,
            score=float(candidate.score),
            rank=candidate.rank,
        )

    def decision(self, call):
        result = dict(
            original=self.identity(call.original),
            final=self.identity(call.final),
            reason=call.reason,
            leaders=list(call.leaders),
            pairs=[],
        )
        graph = self.ontology
        for pair in call.pairs:
            result["pairs"].append(
                dict(
                    competitor=self.identity(pair.competitor),
                    ancestor=self.identity(pair.parent),
                    relative_gap=str(relative_gap(call.original, pair.competitor)),
                    reason=pair.reason,
                    common=list(pair.common),
                    representations=[self.identity(c) for c in pair.representations],
                )
            )
        if call.selected is not None:
            pair = call.selected
            anchor = result["final"]["concept"]
            result.update(
                selected=result["pairs"][call.pairs.index(pair)],
                original_path=list(graph.path(result["original"]["concept"], anchor)),
                competitor_path=list(graph.path(self.mappings[pair.competitor.identity].cl, anchor)),
            )
        return result

    def preferences(self, positions, own, other):
        cols = (self.candidate_indexes[own], self.candidate_indexes[other])
        weights = self.coefficients[:, cols]
        offset = self.activity.offset @ weights
        wins = ties = losses = 0
        for start in range(0, len(positions), 256):
            block = self.activity.increments[positions[start : start + 256]] @ weights
            values = block.toarray() + offset
            delta = values[:, 0] - values[:, 1]
            wins += int(np.count_nonzero(delta > TIE_ATOL))
            losses += int(np.count_nonzero(delta < -TIE_ATOL))
            ties += int(np.count_nonzero(np.abs(delta) <= TIE_ATOL))
        return dict(support=wins / len(positions), support_n=wins, ties=ties, opposite_n=losses)
