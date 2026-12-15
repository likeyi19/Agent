"""Phase 6B marker support, Phase 7 gene resolution and Phase 8A S0-M4."""
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
from dataclasses import dataclass
from decimal import Decimal
import csv
import gzip
from pathlib import Path
import json
import os
import re
import sqlite3
from time import perf_counter, process_time

import h5py
import numpy as np
from anndata.io import read_elem, sparse_dataset
from scipy import sparse

from agent.tools._file_identity import snapshots, unchanged
from .identity_decision import Candidate, Mapping, Ontology, decide, relative_gap

KIND = "unified_marker_reference"
HGNC_KIND = "approved_hgnc"
SCHEMA = 2
ALL = "ALL"
METHOD = "S0-M4 / D3 Top-5 5% / B-Q3-70"
EVIDENCE = "s0-m4-d3.v1"
TIE_ATOL = 1e-12
REQUIRED_COLUMNS = {
    "species": {"species_id", "species_name"},
    "tissues": {"tissue_id", "tissue_name"},
    "marker_support": {"species_id", "scope_key", "cell_type_id", "gene_id",
                       "record_count", "reference_count"},
    "cell_types": {"cell_type_id", "cell_type_name", "cl_id", "cl_relation"},
    "genes": {"gene_tax_id", "gene_id", "gene_symbol", "ncbi_gene_id", "ensembl_gene_ids",
              "hgnc_id", "mgi_id", "uniprot_ids", "gene_aliases", "previous_symbols"},
    "cl_terms": {"cl_id", "cl_name"},
    "cl_hierarchy": {"child_cl_id", "parent_cl_id"},
}
HGNC_COLUMNS = {"hgnc_id", "symbol", "ensembl_gene_id", "entrez_id", "alias_symbol",
                "prev_symbol", "status"}


def resource_files(resource, *, kind=KIND):
    from agent.tools.data.scatac_reference import _path_text, _sha
    if kind == HGNC_KIND:
        if not isinstance(resource, dict) or set(resource) != {"approved_hgnc"}:
            raise ValueError("Expected one approved HGNC vocabulary")
        roles = ("approved_hgnc",)
    elif (kind != KIND or not isinstance(resource, dict) or set(resource) != {"database", "approved_hgnc", "schema_version"}
            or type(resource["schema_version"]) is not int or resource["schema_version"] != SCHEMA):
        raise ValueError("Expected unified marker database schema 2")
    else:
        roles = ("database", "approved_hgnc")
    pins = {}
    for role in roles:
        pin = resource[role]
        if not isinstance(pin, dict) or set(pin) != {"path", "sha256"}:
            raise ValueError(f"Expected an exact file identity for {role}")
        _path_text(pin["path"])
        _sha(pin["sha256"])
        pins[pin["path"]] = pin["sha256"]
    if len(pins) != len(roles):
        raise ValueError("The marker database and approved HGNC vocabulary require distinct files")
    return pins


def pinned_files(entry):
    """Match the resource roles to the library's immutable file closure."""
    pins = resource_files(entry["resource"], kind=entry["kind"])
    files = entry["files"]
    if (len(files) != len(pins)
            or {row["path"]: row["sha256"] for row in files} != pins
            or any(set(row) != {"path", "sha256", "size_bytes"}
                   or type(row["size_bytes"]) is not int or row["size_bytes"] <= 0 for row in files)):
        raise ValueError("Annotation resource file pins differ from its descriptor")
    return files


def verify_schema(db):
    if (db.execute("PRAGMA user_version").fetchone() != (SCHEMA,)
            or db.execute("PRAGMA application_id").fetchone() != (0x41474D52,)):
        raise ValueError("Incompatible unified marker database")
    tables = {name for name, in db.execute("SELECT name FROM sqlite_schema WHERE type = 'table'")}
    for table, required in REQUIRED_COLUMNS.items():
        columns = {name for name, in db.execute("SELECT name FROM pragma_table_info(?)", (table,))}
        if table not in tables or not required <= columns:
            raise ValueError(f"Incompatible unified marker database table {table}")


def qualify(resource, *, kind=KIND):
    resource_files(resource, kind=kind)
    if kind == KIND:
        with read_only(resource["database"]["path"]) as db:
            verify_schema(db)
    with Path(resource["approved_hgnc"]["path"]).open(newline="") as stream:
        header = csv.DictReader(stream, delimiter="\t").fieldnames or ()
        if len(set(header)) != len(header) or not HGNC_COLUMNS <= set(header):
            raise ValueError("Incompatible approved HGNC vocabulary columns")
    if kind == HGNC_KIND:
        genes = approved_genes(resource["approved_hgnc"]["path"])
        if not genes or any(not gene.key or not gene.symbol for gene in genes):
            raise ValueError("Expected approved HGNC identities and symbols")


def installed(library, resource_id=None, *, use_default=True):
    """Resolve an exact selection or the configured deployment default."""
    if resource_id is None and use_default:
        resource_id = os.environ.get("AGENT_UNIFIED_MARKER_REFERENCE_ID")
    if resource_id is None and not use_default:
        raise ValueError("An exact managed unified marker reference is required")
    entries = [entry for entry in library.entries() if entry["kind"] == KIND
               and (resource_id is None or entry["id"] == resource_id)]
    if not entries:
        raise ValueError("The selected managed unified marker reference is unavailable"
                         if resource_id is not None else "No managed unified marker reference is registered")
    if len(entries) != 1:
        raise ValueError("Multiple managed unified marker references are registered. "
                         "Select an exact resource ID or configure AGENT_UNIFIED_MARKER_REFERENCE_ID.")
    entry, = entries
    resource_files(entry["resource"])
    return entry


def options(resource):
    path = resource["database"]["path"]
    before = snapshots([path])
    with read_only(path) as db:
        verify_schema(db)
        species = dict(db.execute("SELECT species_id, species_name FROM species ORDER BY species_name, species_id"))
        tissues = dict(db.execute("SELECT tissue_id, tissue_name FROM tissues ORDER BY tissue_name, tissue_id"))
    unchanged(before)
    return species, tissues


def canonical(value, choices):
    if not isinstance(value, str):
        return None
    cleaned = value.strip().casefold()
    matches = [key for key, label in choices.items() if cleaned in (key.casefold(), label.casefold())]
    return matches[0] if len(matches) == 1 else None


def species_scope(value, choices):
    from agent.tools.data.scatac_reference import canonical_species
    selected = canonical_species(value) or canonical(value, choices)
    return selected if selected in choices else None


def unrestricted_tissue(value):
    from agent.tools.data.scatac_reference import identity_text
    return isinstance(value, str) and identity_text(value) in {
        'all', 'all tissues', 'unknown', 'unknown tissue', 'unsure', 'not sure', "i'm not sure", 'i’m not sure',
        'no tissue restriction', 'unrestricted', '未知', '组织未知', '不确定', '不知道组织',
        '全部组织', '所有组织', '不限组织', '不限制组织范围',
    }


def tissue_scope(value, choices, *, species=None):
    """Resolve an exact scope or reviewed anatomy against the selected reference."""
    from agent.tools.data.scatac_reference import identity_text, standardized_scope_mappings, without_species_prefix
    if unrestricted_tissue(value):
        return ALL
    if not isinstance(value, str):
        return None

    def exact(anatomy):
        selected = canonical(anatomy, choices)
        if selected is not None:
            return selected
        key = identity_text(anatomy)
        if key.startswith('uberon_'):
            key = 'uberon:' + key.removeprefix('uberon_')
        key = {'心脏': 'heart', '房室结': 'atrioventricular node'}.get(key, key)
        groups = standardized_scope_mappings()['tissue_groups'].get(key, ())
        return groups[0] if len(groups) == 1 and groups[0] in choices else None

    selected = exact(value)
    if selected is not None:
        return selected
    anatomy = without_species_prefix(value, species)
    return exact(anatomy) if anatomy is not None else None


@contextmanager
def read_only(path):
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro&immutable=1",
                                 uri=True)) as db:
        db.execute("PRAGMA query_only = ON")
        yield db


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
        return {key: ("alias_and_previous" if key in aliases and key in previous
                      else "alias" if key in aliases else "previous_symbol")
                for key in aliases | previous}

    def match(self, name, declared_ids):
        exact = {key for token in declared_ids for key in self.by_id.get(accession(token), ())}
        return {key: "authoritative_id" for key in exact} if exact else self.match_name(name)


@dataclass
class Resolution:
    hits: list
    name_hits: list
    selected: dict
    competing: dict


def resolve_axis(features, vocabulary, declared_ids=None):
    """Select a unique best representation per identity; audit equal-priority columns."""
    if declared_ids is None:
        declared_ids = [()] * len(features)
    if len(declared_ids) != len(features):
        raise ValueError("Declared IDs must align one-to-one with the feature axis")
    priority = {"authoritative_id": 0, "canonical_symbol": 1,
                "alias": 2, "previous_symbol": 2, "alias_and_previous": 2}
    hits = [vocabulary.match(name, ids) for name, ids in zip(features, declared_ids)]
    name_hits = [vocabulary.match_name(name) for name in features]
    representations = defaultdict(list)
    for position, matches in enumerate(hits):
        for key, method in matches.items():
            # For multiple equally declared columns, prefer the canonical-name column.
            representations[key].append(((priority[method], features[position] != vocabulary.names[key]), position))
    selected, competing = {}, {}
    for key, options in representations.items():
        best = min(rank for rank, _ in options)
        winners = tuple(position for rank, position in options if rank == best)
        if len(winners) == 1:
            selected[key] = winners[0]
        if len(options) > 1:
            competing[key] = (tuple(position for _, position in options), winners)
    return Resolution(hits, name_hits, selected, competing)


@dataclass
class Reference:
    candidates: dict
    support: dict
    species_genes: list
    ontology: Ontology


def approved_genes(path):
    with Path(path).open(newline='') as stream:
        return [Gene(r['hgnc_id'], r['symbol'],
                (*split_ids(r['ensembl_gene_id']), *((f"NCBIGene:{r['entrez_id']}",) if r['entrez_id'] else ())),
                split_ids(r['alias_symbol']), split_ids(r['prev_symbol']))
                for r in csv.DictReader(stream, delimiter='\t') if r['status'] == 'Approved']


def load_reference(path, species, tissue, *, approved_hgnc=None):
    """Load Phase 6B marker_support with the accepted load_support_scope semantics."""
    if not species or not tissue:
        raise ValueError("Supply canonical species and tissue scope")
    with read_only(path) as db:
        verify_schema(db)
        if not db.execute("SELECT 1 FROM species WHERE species_id = ?", (species,)).fetchone():
            raise ValueError(f"Unknown canonical species {species}")
        if tissue != ALL and not db.execute("SELECT 1 FROM tissues WHERE tissue_id = ?",
                                                 (tissue,)).fetchone():
            raise ValueError(f"Unknown canonical tissue {tissue}")
        support = defaultdict(dict)
        query = """SELECT cell_type_id, gene_id, record_count, reference_count
                   FROM marker_support WHERE species_id = ? AND scope_key = ?
                   ORDER BY cell_type_id, gene_id"""
        for cell, gene, nr, npub in db.execute(query, (species, tissue)):
            support[cell][gene] = (nr, npub)
        candidates = {cell: (name, cl, relation) for cell, name, cl, relation in db.execute(
            """SELECT c.cell_type_id, c.cell_type_name, c.cl_id, c.cl_relation
               FROM json_each(?) ids CROSS JOIN cell_types c ON c.cell_type_id = ids.value""",
            (json.dumps(sorted(support)),))}
        records = db.execute(
            """SELECT gene_id, gene_symbol, ncbi_gene_id, ensembl_gene_ids, hgnc_id, mgi_id,
                      uniprot_ids, gene_aliases, previous_symbols
               FROM genes WHERE gene_tax_id = ? ORDER BY gene_id""", (species.split(":")[-1],))
        genes = [Gene(g, symbol, (g, *((f"NCBIGene:{ncbi}",) if ncbi else ()),
                                  *split_ids(ensembl), *split_ids(hgnc), *split_ids(mgi), *split_ids(uniprot)),
                      tuple(json.loads(alias)), tuple(json.loads(previous)))
                 for g, symbol, ncbi, ensembl, hgnc, mgi, uniprot, alias, previous in records]
        ontology = read_ontology(db)
    if approved_hgnc is not None and species == 'NCBITaxon:9606':
        genes.extend(approved_genes(approved_hgnc))
    return Reference({k: Mapping(name, cl or "", relation) for k, (name, cl, relation) in candidates.items()},
                     dict(support), genes, ontology)


def read_ontology(db):
    terms = dict(db.execute("SELECT cl_id, cl_name FROM cl_terms"))
    edges = list(db.execute("SELECT child_cl_id, parent_cl_id FROM cl_hierarchy"))
    return Ontology(terms, edges)


@dataclass
class Activity:
    increments: sparse.csr_matrix
    offset: np.ndarray
    depth: np.ndarray
    features: tuple

    def means(self, groups):
        averages = []
        for positions in groups:
            indices = np.asarray(positions)
            if (indices.ndim != 1 or not len(indices) or not np.issubdtype(indices.dtype, np.integer)
                    or np.any((indices < 0) | (indices >= self.increments.shape[0]))):
                raise ValueError("Each group must contain valid integer cell positions")
            indices = np.sort(indices)
            if np.any(np.diff(indices) == 0):
                raise ValueError("A group must contain distinct cells")
            averages.append(np.asarray(self.increments[indices].sum(axis=0)).ravel() / len(indices) + self.offset)
        return np.asarray(averages).reshape(len(averages), len(self.features))


def sparse_activity(matrix, features, block_rows=256):
    """Use Phase 7 arithmetic with direct CSR stacking before one CSC conversion."""
    n, _ = matrix.shape
    depths = np.empty(n)
    blocks = []
    for start in range(0, n, block_rows):
        stop = min(start + block_rows, n)
        raw = sparse.csr_matrix(matrix[start:stop], dtype=np.float64)
        if not np.isfinite(raw.data).all() or np.any(raw.data < 0):
            raise ValueError("Gene Activity requires finite and nonnegative counts")
        depth = np.asarray(raw.sum(axis=1)).ravel()
        depths[start:stop] = depth
        if not np.isfinite(depth).all():
            raise ValueError("Gene Activity row sums overflowed")
        factor = np.divide(10_000., depth, out=np.zeros_like(depth), where=depth > 0)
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
        v = normalized.data[normalized.indptr[j]:normalized.indptr[j + 1]]
        mu = v.sum() / n
        if not len(v) or (len(v) == n and np.all(v == v[0])):
            v[:] = 0.
            continue
        sd = np.sqrt((np.square(v - mu).sum() + (n - len(v)) * mu**2) / max(n - 1, 1))
        if sd > 0:
            offset[j] = -mu / sd
            v[:] = np.minimum((v - mu) / sd, 10.) - offset[j]
        else:
            v[:] = 0.
    normalized.eliminate_zeros()
    return Activity(normalized.tocsr(), offset, depths, features)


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
    measured = tuple(sorted({r[0] for r in records}))
    weights = 1 + np.log(np.maximum(1, np.array([r[3] for r in records], dtype=float)))
    norms = np.sqrt(np.bincount(columns, weights=weights ** 2, minlength=len(ids)))
    coeffs = sparse.csr_matrix((weights / norms[columns],
        (np.searchsorted(measured, [r[0] for r in records]), columns)), shape=(len(measured), len(ids)))
    evidence = dict(features=list(features), candidate_ids=list(ids), records=records, candidate_columns=columns,
                    candidate_norms=norms.tolist(), resolved=resolved.selected, competing=resolved.competing)
    return ids, measured, coeffs, norms > 0, evidence


def feature_ids(var):
    """Use explicit accessions where supplied, plus exact feature IDs."""
    columns = ('gene_id', 'gene_ids', 'ensembl_id', 'ensembl_gene_id', 'hgnc_id', 'mgi_id', 'ncbi_gene_id')
    rows = []
    present = [c for c in columns if c in var]
    if not present:
        return [(feature,) for feature in var.index]
    for feature, values in zip(var.index, var[present].itertuples(index=False, name=None), strict=True):
        rows.append((feature, *(token if name != 'ncbi_gene_id' or ':' in token else 'NCBIGene:' + token
            for name, value in zip(present, values, strict=True) if isinstance(value, str) for token in split_ids(value))))
    return rows


def native_feature_ids(path, names, vocabulary):
    """Recover accession declarations from an exact SnapATAC2 transcript axis."""
    if path is None or not str(path).removesuffix('.gz').lower().endswith('.gtf'):
        return None
    before = snapshots([path])
    source = gzip.open if str(path).endswith('.gz') else open
    pattern = re.compile(rb'(?:^|[; \t]+)(gene_id|gene_name|hgnc_id) "([^"]+)"')
    by_name = {}
    with source(path, 'rb') as stream:
        for line in stream:
            if b'\ttranscript\t' not in line:
                continue
            tags = dict(pattern.findall(line))
            if b'gene_name' not in tags or b'gene_id' not in tags:
                continue
            name, gene = (tags[k].decode() for k in (b'gene_name', b'gene_id'))
            hgnc = tags.get(b'hgnc_id', b'').decode()
            loci = by_name.setdefault(name, {})
            if hgnc or gene not in loci:
                loci[gene] = hgnc
    unchanged(before)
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
                if stable not in vocabulary.by_id and re.fullmatch(r'ENS[A-Z]*G\d+(?:_PAR_Y)?', stable):
                    key = 'Ensembl:' + stable
                    vocabulary.by_id[stable].add(key)
                    vocabulary.names[key] = name
                    vocabulary.symbol[name].add(key)
        declared.append(tuple(ids))
    return declared


class DatasetScores:
    """Sparse whole-dataset preparation. Extract only sibling score columns."""
    def __init__(self, path, cells, reference, *, gene_annotation=None, progress=lambda **details: None):
        self.mappings, self.ontology = reference.candidates, reference.ontology
        before = snapshots([path])
        # Register the same optional HDF5 filters supported by native matrices.
        try:
            import hdf5plugin  # noqa: F401
        except ImportError:
            pass
        with h5py.File(path, 'r') as handle:
            obs = handle['obs']
            if read_elem(obs[obs.attrs['_index']]).tolist() != list(cells):
                raise ValueError('Gene Activity differs from the original ordered cells')
            var = read_elem(handle['var'])
            started, cpu = perf_counter(), process_time()
            vocabulary = Vocabulary(reference.species_genes)
            declared = native_feature_ids(gene_annotation, var.index, vocabulary)
            self.ids, measured, self.coefficients, self.scoreable, self.projection = projection(
                reference, tuple(var.index), feature_ids(var) if declared is None else declared, vocabulary)
            self.candidate_indexes = {key: j for j, key in enumerate(self.ids)}
            self.projection['declaration_source'] = 'bound_gtf_transcript_axis' if declared is not None else 'activity_feature_axis'
            progress(gene_projection_seconds=perf_counter()-started, gene_projection_cpu_seconds=process_time()-cpu)
            started, cpu = perf_counter(), process_time()
            node = handle['X']
            self.activity = sparse_activity(sparse_dataset(node) if isinstance(node, h5py.Group) else node, measured)
            progress(activity_preparation_seconds=perf_counter()-started, activity_preparation_cpu_seconds=process_time()-cpu)
        unchanged(before)

    def group(self, label, groupby, positions):
        values = (self.activity.means([positions]) @ self.coefficients)[0]
        values[~self.scoreable] = np.nan
        ranks, order = rank_scores(values, self.ids)
        candidates = (Candidate(self.ids[j], Decimal(str(values[j])), int(ranks[j]))
                      for j in order if ranks[j] <= 5)
        call = decide(candidates, self.mappings, self.ontology)
        return dict(cluster=label, groupby=groupby, n=len(positions), decision=self.decision(call),
            ranking=[[self.ids[j], int(ranks[j]), float(values[j])] for j in order])

    def identity(self, candidate):
        if candidate is None:
            return None
        mapping = self.mappings[candidate.identity]
        return dict(id=candidate.identity, cell_name=mapping.name, concept=mapping.cl,
                    mapping=mapping.relation, score=float(candidate.score), rank=candidate.rank)

    def decision(self, call):
        result = dict(original=self.identity(call.original), final=self.identity(call.final), reason=call.reason,
                      leaders=list(call.leaders), pairs=[])
        graph = self.ontology
        for pair in call.pairs:
            result['pairs'].append(dict(competitor=self.identity(pair.competitor), ancestor=self.identity(pair.parent),
                relative_gap=str(relative_gap(call.original, pair.competitor)), reason=pair.reason,
                common=list(pair.common), representations=[self.identity(c) for c in pair.representations]))
        if call.selected is not None:
            pair = call.selected
            anchor = result['final']['concept']
            result.update(selected=result['pairs'][call.pairs.index(pair)],
                original_path=list(graph.path(result['original']['concept'], anchor)),
                competitor_path=list(graph.path(self.mappings[pair.competitor.identity].cl, anchor)))
        return result

    def preferences(self, positions, own, other):
        cols = (self.candidate_indexes[own], self.candidate_indexes[other])
        weights = self.coefficients[:, cols]
        offset = self.activity.offset @ weights
        wins = ties = losses = 0
        for start in range(0, len(positions), 256):
            block = self.activity.increments[positions[start:start + 256]] @ weights
            values = block.toarray() + offset
            delta = values[:, 0] - values[:, 1]
            wins += int(np.count_nonzero(delta > TIE_ATOL))
            losses += int(np.count_nonzero(delta < -TIE_ATOL))
            ties += int(np.count_nonzero(np.abs(delta) <= TIE_ATOL))
        return dict(support=wins / len(positions), support_n=wins, ties=ties, opposite_n=losses)


def branch_annotation(row):
    decision = row['decision']
    final = decision['final']
    return dict(cluster=row['cluster'], groupby=row['groupby'], status='assigned' if final else 'unresolved',
        preferred=[final] if final else [], reasons=[decision['reason']],
        concept=final['concept'] if final else '', resolution=decision['reason'])


def reportable_identity(annotation):
    final = annotation['preferred'][0] if annotation and annotation['preferred'] else None
    return dict(label=final['cell_name'] if final else 'Unknown', identity=final['id'] if final else None,
        concept=final['concept'] if final else '', mapping=final['mapping'] if final else None,
        relation='observed' if final else 'unresolved', inherited=False)


def observed_cell_names(library, labels):
    """Find exact standard names and unambiguous source aliases for observed labels."""
    return {key: dict(cell_ontology_id=row['cell_ontology_id'], name=row['name'])
            for key, row in observed_cell_identities(installed(library), labels).items()}


def observed_cell_identities(entry, labels):
    """Read exact identity and the qualified CL anchor without loading Marker scores."""
    database = entry['resource']['database']
    from agent.tools._file_identity import checked_file
    from agent.tools.data.scatac_reference import identity_text

    path = checked_file(database['path'], database['sha256'])
    wanted = {label: identity_text(label) for label in labels}
    with read_only(path) as db:
        db.create_function('identity_text', 1, lambda value: identity_text(value) if value else None)
        rows = db.execute("""
            WITH wanted AS (SELECT value AS label FROM json_each(?)),
            matches AS (
              SELECT w.label, t.cl_id AS identity, t.cl_id, t.cl_name, 'equivalent' AS relation FROM wanted w JOIN cl_terms t
                ON identity_text(t.cl_name) = w.label OR identity_text(t.cl_id) = w.label
              UNION
              SELECT w.label, coalesce(t.cl_id, c.cell_type_id), c.cl_id, coalesce(t.cl_name, c.cell_type_name), c.cl_relation
                FROM wanted w JOIN cell_types c ON identity_text(c.cell_type_name) = w.label
                  OR identity_text(c.cell_type_id) = w.label
                LEFT JOIN cl_terms t ON t.cl_id = c.cl_id AND c.cl_relation = 'equivalent'
              UNION
              SELECT w.label, coalesce(t.cl_id, c.cell_type_id), c.cl_id, coalesce(t.cl_name, c.cell_type_name), c.cl_relation
                FROM wanted w JOIN (SELECT DISTINCT original_cell_name, cell_type_id
                                    FROM marker_evidence) m ON identity_text(m.original_cell_name) = w.label
                JOIN cell_types c ON c.cell_type_id = m.cell_type_id
                LEFT JOIN cl_terms t ON t.cl_id = c.cl_id AND c.cl_relation = 'equivalent'
            )
            SELECT label, max(identity), max(cl_id), max(cl_name), max(relation) FROM matches
              GROUP BY label HAVING count(DISTINCT identity) = 1
            """, (json.dumps(sorted(set(wanted.values()))),)).fetchall()
    checked_file(path, database['sha256'])
    matches = {key: dict(identity=identity, cell_ontology_id=cl_id if relation == 'equivalent' else None,
                         anchor=cl_id, relation=relation, name=name)
               for key, identity, cl_id, name, relation in rows}
    return {label: matches[key] for label, key in wanted.items() if key in matches}
