"""Exact directed cosine top-K, count-matched random pairs and gene evidence."""
from collections import Counter, defaultdict
import csv
import gzip
from importlib.metadata import version
from itertools import product
import json
import math
import tempfile

from agent.tools._cancellation import cancellation_checkpoint

DIRECTIONS = {'anchor_to_partner': (('anchor', 'partner'),),
              'partner_to_anchor': (('partner', 'anchor'),),
              'bidirectional': (('anchor', 'partner'), ('partner', 'anchor'))}
STATUSES = ('supported', 'no_recorded_relationship', 'unresolved', 'not_requested')
IDENTITY_FIELDS = ('joint_token', 'original_index', 'region', 'species', 'assembly')
PAIR_FIELDS = ['cluster', 'direction', 'rank', 'cosine_similarity',
    *(role + '_' + field for role in ('query', 'candidate') for field in IDENTITY_FIELDS),
    'gene_evidence', 'query_gene_ids', 'candidate_gene_ids', 'supporting_gene_relationships']


def _unit(values):
    import faiss
    import numpy as np
    values = np.ascontiguousarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError('Cosine pairing requires finite cCRE embeddings.')
    faiss.normalize_L2(values)
    return values


def pair_batches(embeddings, query_rows, candidate_rows, k, random):
    """Index candidates once, batch queries and preserve native FAISS tie ordering."""
    import faiss
    import numpy as np

    if type(k) is not int or k < 1:
        raise ValueError('Choose a positive integer top K.')
    effective = min(k, len(candidate_rows))
    if not effective or not len(query_rows):
        return
    index = faiss.IndexFlatIP(embeddings.shape[1])
    batch_size = 4096
    for start in range(0, len(candidate_rows), batch_size):
        index.add(_unit(embeddings[candidate_rows[start:start + batch_size]]))
    for start in range(0, len(query_rows), batch_size):
        cancellation_checkpoint()
        query = _unit(embeddings[query_rows[start:start + batch_size]])
        scores, best = index.search(query, effective)
        background = np.stack([random.choice(index.ntotal, effective, replace=False) for _ in query])
        background_scores = np.empty(background.shape, dtype=np.float32)
        # Score random pairs for comparison without allocating a batch × K × dimension array.
        for rank in range(effective):
            neighbors = index.reconstruct_batch(background[:, rank])
            background_scores[:, rank] = np.einsum('ij,ij->i', query, neighbors)
        yield start, (best, scores), (background, background_scores)


def _selection(requested, available):
    if requested == 'all':
        return list(available)
    if isinstance(requested, str):
        requested = [cluster.strip() for cluster in requested.split(',')]
    if not requested or not all(isinstance(cluster, str) and cluster in available for cluster in requested):
        raise ValueError('Select one or more actual landscape cluster IDs, or all clusters.')
    return list(dict.fromkeys(requested))


def _annotate(root, role, members, resource):
    from . import ccre_annotations as genomic

    evidence = defaultdict(list)
    with gzip.open(root / (role + '-nearest-tss.tsv.gz'), 'wt', newline='') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow([*IDENTITY_FIELDS, 'chrom', 'midpoint', 'tss_start', 'tss_end', *genomic.GENE_FIELDS])
        with tempfile.TemporaryDirectory(dir=root) as directory:
            for index, *hit in genomic.annotate_members(members, resource['file']['path'], directory, promoter=False):
                row = members.loc[index]
                writer.writerow([*(row[key] for key in IDENTITY_FIELDS), *hit])
                evidence[row.joint_token].append(dict(zip(genomic.GENE_FIELDS, hit[4:], strict=True)))
        for row in members.itertuples():
            if row.joint_token not in evidence:
                writer.writerow([*(getattr(row, key) for key in IDENTITY_FIELDS), *([''] * (4 + len(genomic.GENE_FIELDS)))])
    return evidence


def _gene_sets(records, namespace, mappings):
    field = {'ensembl_gene': 'ensembl_gene_id', 'ncbi_gene': 'ncbi_gene_id',
             'annotation_gene': 'gene_id'}[namespace]
    gene_sets = {}
    for token, nearest in records.items():
        id_map = {row['gene_id']: set(mappings.get(row['gene_id'], ())) or
                  ({row[field]} if row[field] else set()) for row in nearest}
        gene_sets[token] = (tuple(sorted(set().union(*id_map.values()))), all(id_map.values()), id_map)
    return gene_sets


def _relationships(root, members, resources, lineage):
    from agent.tools.data.gene_relationships import read
    from .sequence_reference import genome_species_names

    annotations = {role: _annotate(root, role, members[role], resources[role]) for role in ('anchor', 'partner')}
    if 'relationship' not in resources:
        genes = {role: _gene_sets(records, 'annotation_gene', {}) for role, records in annotations.items()}
        return annotations, genes, None
    metadata, pairs, mappings = read(resources['relationship']['file']['path'])
    anchor_names = genome_species_names(lineage['species']['anchor']['identity'])
    order = ('a', 'b') if metadata['species_a'] in anchor_names else ('b', 'a')
    if order == ('b', 'a'):
        pairs = {(right, left) for left, right in pairs}
    genes = {role: _gene_sets(annotations[role], metadata['namespace_' + side], mappings[side])
             for role, side in zip(('anchor', 'partner'), order, strict=True)}
    return annotations, genes, pairs


def relationship_evidence(left, right, pairs, query_role):
    query_ids, query_resolved, _ = left
    candidate_ids, candidate_resolved, _ = right
    if pairs is None:
        return 'not_requested', ()
    support = tuple((a, b) for a, b in product(query_ids, candidate_ids)
                    if ((a, b) if query_role == 'anchor' else (b, a)) in pairs)
    if support:
        return 'supported', support
    return ('no_recorded_relationship' if query_resolved and candidate_resolved else 'unresolved'), ()


def fisher(candidate, background):
    from scipy.stats import fisher_exact

    table = [[counts['supported'], counts['no_recorded_relationship']]
             for counts in (candidate, background)]
    exact = fisher_exact(table, alternative='greater')
    odds = float(exact.statistic)
    pvalue = float(exact.pvalue)
    return dict(table=table, odds_ratio=('Infinity' if math.isinf(odds) else odds if math.isfinite(odds) else None),
                p_value=pvalue if math.isfinite(pvalue) else None, alternative='greater',
                denominators=[sum(row) for row in table])


def _comparison(cluster, query_role, eligible, values, offset, opts, random,
                genes, relations, writers, supported_genes):
    import numpy as np

    candidate_role = 'partner' if query_role == 'anchor' else 'anchor'
    selected = [eligible[role].loc[eligible[role].cluster.eq(cluster)] for role in (query_role, candidate_role)]
    query, candidate = [list(table[list(IDENTITY_FIELDS)].itertuples(index=False, name=None)) for table in selected]
    query_rows, candidate_rows = [table.joint_token.to_numpy() - offset for table in selected]
    direction = query_role + '_to_' + candidate_role
    counts = {method: Counter({key: 0 for key in STATUSES}) for method in writers}
    edges = np.linspace(-1, 1, 41)
    histogram = {method: np.zeros(len(edges) - 1, dtype=np.int64) for method in writers}
    score_stats = {method: dict(total=0.0, minimum=None, maximum=None, count=0) for method in writers}
    for start, best, background in pair_batches(values, query_rows, candidate_rows, opts['k'], random):
        for method, (positions, scores) in zip(writers, (best, background), strict=True):
            histogram[method] += np.histogram(np.clip(scores, -1, 1), bins=edges)[0]
            stats = score_stats[method]
            stats['total'] += float(scores.sum(dtype=np.float64))
            stats['count'] += scores.size
            minimum, maximum = float(scores.min()), float(scores.max())
            stats['minimum'] = minimum if stats['minimum'] is None else min(minimum, stats['minimum'])
            stats['maximum'] = maximum if stats['maximum'] is None else max(maximum, stats['maximum'])
            for row, (indexes, similarities) in enumerate(zip(positions, scores, strict=True), start):
                left = query[row]
                qgenes = genes.get(query_role, {}).get(left[0], ((), False, {}))
                for rank, (index, score) in enumerate(zip(indexes, similarities, strict=True), 1):
                    right = candidate[index]
                    cgenes = genes.get(candidate_role, {}).get(right[0], ((), False, {}))
                    status, support = relationship_evidence(qgenes, cgenes, relations, query_role)
                    counts[method][status] += 1
                    writers[method].writerow([cluster, direction, rank, float(score), *left, *right, status,
                        *(json.dumps(value, ensure_ascii=False) for value in (qgenes[0], cgenes[0], support))])
                    if support and method == 'embedding':
                        for role, gene_records, column in ((query_role, qgenes, 0), (candidate_role, cgenes, 1)):
                            ids = {pair[column] for pair in support}
                            supported_genes[role].update((cluster, direction, raw, resolved)
                                for raw, normalized in gene_records[2].items() for resolved in ids & normalized)
    def summarize(method):
        total = sum(counts[method].values())
        matched = counts[method]['supported']
        resolved = matched + counts[method]['no_recorded_relationship']
        stats = score_stats[method]
        return dict(total_pairs=total, resolved_pairs=resolved if opts['homology_analysis'] else None,
                    gene_evidence=dict(counts[method]), homologous_fraction=matched / resolved if resolved else None,
                    cosine=dict(mean=stats['total'] / stats['count'] if total else None,
                                minimum=stats['minimum'], maximum=stats['maximum'],
                                histogram=histogram[method].tolist()))
    return dict(cluster=cluster, direction=direction, query_tokens=len(query), candidate_tokens=len(candidate),
        effective_k=min(opts['k'], len(candidate)), embedding=summarize('embedding'), random=summarize('random'),
        status='paired' if query and candidate else 'no_cross_species_pairs',
        fisher=fisher(counts['embedding'], counts['random']) if opts['homology_analysis'] else None)


def macro(value, lineage, pins, resources, root, opts):
    from contextlib import ExitStack
    import h5py
    import numpy as np
    import pandas as pd
    from . import ccre_annotations as genomic, ccre_evolution as evo, ccre_figures as figures

    available = [row['cluster'] for row in value['result']['summary']['clusters']]
    clusters = _selection(opts['clusters'], available)
    with h5py.File(pins['ccre-embeddings.h5ad']['path'], 'r') as handle:
        embeddings = handle['obsm'][evo.REPRESENTATION][...]
    eligible = {}
    for role in evo.ROLES:
        data = pd.read_csv(pins[role + '-cluster-members.tsv.gz']['path'], sep='\t', dtype={'cluster': str})
        eligible[role] = data.loc[data.cluster.isin(clusters) & data.category.eq(role + '_specific')]
    genes, relations, annotations = {}, None, {}
    software = {'faiss-cpu': version('faiss-cpu'), 'numpy': version('numpy')}
    if opts['gene_association']:
        paired_clusters = set(eligible['anchor'].cluster) & set(eligible['partner'].cluster)
        members = {role: frame.loc[frame.cluster.isin(paired_clusters)] for role, frame in eligible.items()}
        annotations, genes, relations = _relationships(root, members, resources, lineage)
        software['bedtools'] = genomic.bedtools_version()
    if opts['homology_analysis']:
        software['scipy'] = version('scipy')
    random = np.random.default_rng(opts['seed'])
    supported_genes = {role: set() for role in evo.ROLES}
    with ExitStack() as stack:
        writers = {}
        for method, name in (('embedding', 'candidate-pairs.tsv.gz'), ('random', 'random-pairs.tsv.gz')):
            stream = stack.enter_context(gzip.open(root / name, 'wt', newline=''))
            writers[method] = csv.writer(stream, delimiter='\t')
            writers[method].writerow(PAIR_FIELDS)
        comparisons = [_comparison(cluster, query, eligible, embeddings, lineage['token_offset'], opts,
                                   random, genes, relations, writers, supported_genes)
                       for cluster in clusters for query, _ in DIRECTIONS[opts['direction']]]
    if opts['homology_analysis']:
        for role in evo.ROLES:
            with gzip.open(root / (role + '-homologous-genes.tsv.gz'), 'wt', newline='') as stream:
                writer = csv.writer(stream, delimiter='\t')
                writer.writerow(['species', 'assembly', 'cluster', 'direction', 'annotation_gene_id', 'relationship_gene_id'])
                writer.writerows((lineage['species'][role]['species'], lineage['species'][role]['assembly'], *row)
                                 for row in sorted(supported_genes[role]))
    figures.macro(root, comparisons, lineage, opts)
    return dict(clusters=clusters, comparisons=comparisons, software=software, representation=evo.REPRESENTATION,
        search='FAISS IndexFlatIP, exact exhaustive float32 cosine over L2-normalized cCRE identity vectors',
        zero_vector='FAISS leaves norms of zero unchanged; their inner-product scores are zero',
        random_background='Seeded NumPy default_rng, same query, cluster, direction, candidate pool and effective K; '
                          'without replacement within each query; may repeat across queries or include embedding pairs.',
        nearest_tss=genomic.CLOSEST_POLICY if opts['gene_association'] else None,
        gene_association_counts={role: dict(paired_population_tokens=len(members[role]), matched_tokens=len(annotations[role]))
                                 for role in annotations},
        homology_denominator='Pairs with either a supported relationship or fully identifiable nearest genes without a recorded relationship.',
        interpretation='The Fisher comparison is descriptive when pairs reuse cCREs or genes. Positional gene associations '
                       'and enrichment support putative functional analogy; experimental validation is needed.')
