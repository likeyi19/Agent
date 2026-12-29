"""按物种和组织读取 Marker Reference。沿用 phase6b-v2 的组织范围映射。"""

import csv
import json
import re
import sqlite3
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from .decision import Mapping, Ontology

ALL = "ALL"


@cache
def _vocabulary():
    return json.loads(Path(__file__).with_name("scope_mappings.json").read_text(encoding="utf-8"))


def _name(value):
    return " ".join(str(value).casefold().split())


def _species(value, names):
    key = _name(value)
    if key.isdecimal():
        key = "ncbitaxon:" + key
    return names.get(key)


def _scope(db, species, tissue):
    names = {}
    for key, name in db.execute("SELECT species_id, species_name FROM species"):
        names[_name(key)] = names[_name(name)] = key
    for alias, ids in _vocabulary()["species_aliases"].items():
        if len(ids) == 1 and _name(ids[0]) in names:
            names[alias] = ids[0]
    for alias, name in (("人类", "human"), ("小鼠", "mouse")):
        if name in names:
            names[alias] = names[name]
    taxon = _species(species, names)
    if not taxon:
        raise ValueError(f"Marker Reference 中未找到物种 {species}")
    if tissue is None or _name(tissue) in {
        "all",
        "all tissues",
        "unknown",
        "unknown tissue",
        "unsure",
        "not sure",
        "i'm not sure",
        "i’m not sure",
        "no tissue restriction",
        "unrestricted",
        "未知",
        "组织未知",
        "不确定",
        "不知道组织",
        "全部组织",
        "所有组织",
        "不限组织",
        "不限制组织范围",
    }:
        return taxon, ALL

    tissues = dict(db.execute("SELECT tissue_id, tissue_name FROM tissues"))
    key = _name(tissue)
    prefixes = [
        alias
        for alias, value in names.items()
        if value == taxon
        and (key.startswith(alias + " ") or (alias in ("人类", "小鼠") and key.startswith(alias)))
    ]
    options = [key]
    if prefixes:
        options.append(key[len(max(prefixes, key=len)) :].strip())
    for term in options:
        term = (
            {"心脏": "heart", "房室结": "atrioventricular node"}.get(term, term).replace("uberon_", "uberon:")
        )
        exact = [k for k, v in tissues.items() if term in (_name(k), _name(v))]
        groups = exact or _vocabulary()["tissue_groups"].get(term, ())
        if len(groups) == 1 and groups[0] in tissues:
            return taxon, groups[0]
    raise ValueError(f"组织 {tissue} 未唯一对应参考范围，请指定组织或 ALL。可用范围：{tissues}")


@dataclass(frozen=True)
class Gene:
    key: str
    symbol: str
    ids: tuple = ()
    aliases: tuple = ()
    previous: tuple = ()


def split_ids(value):
    return tuple(value.split("|")) if value else ()


def accession(value):
    """Remove Ensembl version digits while preserving distinct PAR loci."""
    return re.sub(r"^(ENS[A-Z]*G\d+)\.\d+(?=$|_PAR_Y$)", r"\1", value)


class Vocabulary:
    """Exact names and declared accessions from one canonical species."""

    def __init__(self, genes):
        self.by_id = defaultdict(set)
        self.symbol = defaultdict(set)
        self.alias = defaultdict(set)
        self.previous = defaultdict(set)
        self.names = {}
        for gene in genes:
            self.names.setdefault(gene.key, gene.symbol)
            for key in (gene.key, *gene.ids):
                self.by_id[accession(key)].add(gene.key)
            self.symbol[gene.symbol].add(gene.key)
            for name in gene.aliases:
                self.alias[name].add(gene.key)
            for name in gene.previous:
                self.previous[name].add(gene.key)

    def match_name(self, name):
        exact = self.symbol.get(name, set())
        if exact:
            return {key: "canonical_symbol" for key in exact}
        aliases = self.alias.get(name, set())
        previous = self.previous.get(name, set())
        return {
            key: (
                "alias_and_previous"
                if key in aliases and key in previous
                else "alias" if key in aliases else "previous_symbol"
            )
            for key in aliases | previous
        }

    def match(self, name, declared_ids):
        exact = {key for token in declared_ids for key in self.by_id.get(accession(token), ())}
        return {key: "authoritative_id" for key in exact} if exact else self.match_name(name)


@dataclass
class Resolution:
    selected: dict
    competing: dict


def resolve_axis(features, vocabulary, declared_ids=None):
    """Select a unique best representation per identity; audit equal-priority columns."""
    if declared_ids is None:
        declared_ids = [()] * len(features)
    if len(declared_ids) != len(features):
        raise ValueError("Declared IDs must align one-to-one with the feature axis")
    priority = {
        "authoritative_id": 0,
        "canonical_symbol": 1,
        "alias": 2,
        "previous_symbol": 2,
        "alias_and_previous": 2,
    }
    hits = [vocabulary.match(name, ids) for name, ids in zip(features, declared_ids)]
    representations = defaultdict(list)
    for position, matches in enumerate(hits):
        for key, method in matches.items():
            # For multiple equally declared columns, prefer the canonical-name column.
            representations[key].append(
                ((priority[method], features[position] != vocabulary.names[key]), position)
            )
    selected, competing = {}, {}
    for key, options in representations.items():
        best = min(rank for rank, _ in options)
        winners = tuple(position for rank, position in options if rank == best)
        if len(winners) == 1:
            selected[key] = winners[0]
        if len(options) > 1:
            competing[key] = (tuple(position for _, position in options), winners)
    return Resolution(selected, competing)


@dataclass
class Reference:
    candidates: dict
    support: dict
    species_genes: list
    ontology: Ontology


def approved_genes(path):
    with Path(path).open(newline="") as stream:
        return [
            Gene(
                r["hgnc_id"],
                r["symbol"],
                (
                    *split_ids(r["ensembl_gene_id"]),
                    *((f"NCBIGene:{r['entrez_id']}",) if r["entrez_id"] else ()),
                ),
                split_ids(r["alias_symbol"]),
                split_ids(r["prev_symbol"]),
            )
            for r in csv.DictReader(stream, delimiter="\t")
            if r["status"] == "Approved"
        ]


def load_reference(path, species, tissue, *, approved_hgnc=None):
    """Load Phase 6B marker_support with the accepted load_support_scope semantics."""
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        species, tissue = _scope(db, species, tissue)
        support = defaultdict(dict)
        query = """SELECT cell_type_id, gene_id, record_count, reference_count
                   FROM marker_support WHERE species_id = ? AND scope_key = ?
                   ORDER BY cell_type_id, gene_id"""
        for cell, gene, nr, npub in db.execute(query, (species, tissue)):
            support[cell][gene] = (nr, npub)
        candidates = {
            cell: (name, cl, relation)
            for cell, name, cl, relation in db.execute(
                """SELECT c.cell_type_id, c.cell_type_name, c.cl_id, c.cl_relation
               FROM json_each(?) ids CROSS JOIN cell_types c ON c.cell_type_id = ids.value""",
                (json.dumps(sorted(support)),),
            )
        }
        records = db.execute(
            """SELECT gene_id, gene_symbol, ncbi_gene_id, ensembl_gene_ids, hgnc_id, mgi_id,
                      uniprot_ids, gene_aliases, previous_symbols
               FROM genes WHERE gene_tax_id = ? ORDER BY gene_id""",
            (species.split(":")[-1],),
        )
        genes = [
            Gene(
                g,
                symbol,
                (
                    g,
                    *((f"NCBIGene:{ncbi}",) if ncbi else ()),
                    *split_ids(ensembl),
                    *split_ids(hgnc),
                    *split_ids(mgi),
                    *split_ids(uniprot),
                ),
                tuple(json.loads(alias)),
                tuple(json.loads(previous)),
            )
            for g, symbol, ncbi, ensembl, hgnc, mgi, uniprot, alias, previous in records
        ]
        ontology = read_ontology(db)
    if approved_hgnc is not None and species == "NCBITaxon:9606":
        genes.extend(approved_genes(approved_hgnc))
    return (
        species,
        tissue,
        Reference(
            {k: Mapping(name, cl or "", relation) for k, (name, cl, relation) in candidates.items()},
            dict(support),
            genes,
            ontology,
        ),
    )


def read_ontology(db):
    terms = dict(db.execute("SELECT cl_id, cl_name FROM cl_terms"))
    edges = list(db.execute("SELECT child_cl_id, parent_cl_id FROM cl_hierarchy"))
    return Ontology(terms, edges)
