"""Descriptive cluster evidence and refinement of an accepted cCRE landscape."""
import csv
from importlib.metadata import version
import gzip
from pathlib import Path
import resource

from . import ccre_evolution as evo
from .cluster_mapping import identity, regroup


def grouping(manifest):
    return manifest['result']['summary'].get('grouping_field', 'louvain')


def embeddings(manifest):
    return manifest['provenance'].get('embeddings', manifest['provenance']['parent'])


def evidence(landscape_path, landscape_sha256):
    import anndata as ad
    import h5py
    import numpy as np
    from scipy import sparse

    path, sha = landscape_path, landscape_sha256
    value = evo._published_source(evo.MERGE, path, sha)
    inherited = embeddings(value)
    parent = evo.OWNERS[evo.EXTRACT].load(inherited['path'], inherited['sha256'])[0]
    landscape = evo._pins(value, ('ccre-landscape.h5ad',))['ccre-landscape.h5ad']
    matrix = evo._pins(parent, ('ccre-embeddings.h5ad',))['ccre-embeddings.h5ad']
    _, before = evo._exact_sources(path, sha, [landscape, matrix, inherited])
    data = ad.read_h5ad(landscape['path'])
    field = grouping(value)
    labels = [row['cluster'] for row in value['result']['summary']['clusters']]
    codes = data.obs[field].cat.set_categories(labels).cat.codes.to_numpy()
    if np.any(codes < 0):
        raise ValueError('Accepted cluster summaries and assignments disagree.')
    count = np.bincount(codes, minlength=len(labels))
    indicator = sparse.csr_matrix((np.ones(len(codes)), (np.arange(len(codes)), codes)),
                                  shape=(len(codes), len(labels)))
    with h5py.File(matrix['path'], 'r') as file:
        x = file['obsm'][evo.REPRESENTATION]
        if not np.array_equal(file['obs/joint_token'][:], data.obs.joint_token.to_numpy()):
            raise ValueError('Accepted landscape and embedding row identities disagree.')
        sums = np.zeros((len(labels), x.shape[1]))
        sum_sq = np.zeros(len(labels))
        for start in range(0, len(codes), 16384):
            stop = min(start + 16384, len(codes))
            rows = x[start:stop].astype(np.float64)
            sums += indicator[start:stop].T @ rows
            sum_sq += np.bincount(codes[start:stop], weights=np.einsum('ij,ij->i', rows, rows),
                                  minlength=len(labels))
    centroids = sums / count[:, None]
    norms = np.linalg.norm(centroids, axis=1)
    radius = np.sqrt(np.maximum(0, sum_sq / count - norms ** 2))
    edges = (indicator.T @ data.obsp['connectivities'] @ indicator).toarray()
    degree = edges.sum(axis=1)
    xy = data.obsm['X_umap']
    umap_centroids = (indicator.T @ xy) / count[:, None]
    umap_radius = np.sqrt(np.maximum(0, (indicator.T @ np.einsum('ij,ij->i', xy, xy)) / count
                                 - np.einsum('ij,ij->i', umap_centroids, umap_centroids)))
    groups = [dict(row, centroid_norm=float(norms[i]), embedding_rms_radius=float(radius[i]),
                   umap_centroid=umap_centroids[i].tolist(), umap_rms_radius=float(umap_radius[i]))
              for i, row in enumerate(value['result']['summary']['clusters'])]
    pairs = []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            pairs.append(dict(id=f'P{i+1}-{j+1}', groups=[labels[i], labels[j]],
                centroid_cosine=float(centroids[i] @ centroids[j] / (norms[i] * norms[j])) if norms[i] and norms[j] else None,
                centroid_distance=float(np.linalg.norm(centroids[i] - centroids[j])),
                graph_weight=float(edges[i, j]),
                normalized_graph_weight=float(edges[i, j] / np.sqrt(degree[i] * degree[j])) if degree[i] and degree[j] else 0.,
                umap_centroid_distance=float(np.linalg.norm(umap_centroids[i] - umap_centroids[j]))))
    evo.unchanged(before)
    return dict(grouping_field=field, groups=groups, pairs=pairs, source=dict(path=str(path), sha256=sha))


def model_evidence(measurements):
    """Bound pair detail without classifying pairs or choosing merges."""
    pairs = measurements['pairs']
    if len(pairs) <= 120:
        return {k: v for k, v in measurements.items() if k != 'source'}
    strongest = sorted(pairs, key=lambda row: -row['normalized_graph_weight'])[:60]
    closest = sorted(pairs, key=lambda row: row['centroid_distance'])[:60]
    selected = {row['id'] for row in (*strongest, *closest)}
    return dict(grouping_field=measurements['grouping_field'], groups=measurements['groups'],
                pairs=[row for row in pairs if row['id'] in selected],
                pair_selection='Union of 60 highest normalized graph weights and 60 smallest centroid distances')


def _rewrite_members(source, target, token_groups):
    with gzip.open(source, 'rt', newline='') as old, gzip.open(target, 'wt', newline='') as new:
        reader = csv.DictReader(old, delimiter='\t')
        writer = csv.DictWriter(new, reader.fieldnames, delimiter='\t', lineterminator='\n')
        writer.writeheader()
        count = 0
        for row in reader:
            row['cluster'] = token_groups[int(row['joint_token'])]
            writer.writerow(row)
            count += 1
    return count


def merge(manifest, lineage, pins, _resources, root, options):
    import anndata as ad
    from . import ccre_figures

    data = ad.read_h5ad(pins['ccre-landscape.h5ad']['path'])
    source_field = grouping(manifest)
    mapping = options['mapping']
    if identity(mapping):
        raise ValueError('The selected grouping is already identical to this mapping.')
    depth = manifest['result']['summary'].get('refinement_depth', 0) + 1
    field = f'ccre_refined_{depth}'
    data.obs[field] = regroup(data.obs[source_field], mapping)
    token_groups = dict(zip(data.obs.joint_token, data.obs[field], strict=True))
    members = {}
    for name, pin in pins.items():
        if name.endswith('.tsv.gz'):
            members[name] = _rewrite_members(pin['path'], root / name, token_groups)
    hits = (data.obs.loc[data.obs.promoter_proximal_shared, 'joint_token']
            if options['promoter_analysis'] else None)
    composition = evo.cluster_composition(data.obs, hits, grouping=field)
    data.write_h5ad(root / 'ccre-landscape.h5ad')
    ccre_figures.landscape(root, data, lineage, composition, grouping=field)
    ccre_figures.compare_groupings(root, data, field)
    review = options['proposal']
    if review is not None:
        evo.write(root / 'cluster-evidence.json', review['evidence'])
    return dict(clusters=composition, grouping_field=field, source_grouping_field=source_field,
                refinement_depth=depth, source_cluster_count=len(mapping), member_counts=members,
                mapping=mapping, proposal_edited=None if review is None else mapping != review['mapping'],
                clustering=dict(method='explicit categorical grouping mapping',
                    source_grouping=source_field, original_louvain='louvain',
                    software=dict(anndata=version('anndata')),
                    process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024))
