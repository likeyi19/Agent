"""Comparison and directional label transfer on joint EpiZooX embeddings."""
from collections import Counter
from pathlib import Path
import gzip
import csv
import inspect
import re
import time

from agent.tools._file_identity import pins, snapshots, unchanged
from agent.tools.data.authority_context import current
from .sequence_prediction import write

COMPARE = 'compare_cross_species_cells'
TRANSFER = 'transfer_cross_species_cell_labels'
DIRECTIONS = {'anchor_to_partner':[('anchor','partner')], 'partner_to_anchor':[('partner','anchor')],
              'bidirectional':[('anchor','partner'),('partner','anchor')]}
KINDS = {COMPARE:'cross_species_comparison', TRANSFER:'cross_species_label_transfer'}
FIGURES = {
    COMPARE:{f'{rep}-{color}.png':f'{rep.title()} UMAP by {color}' for rep in ('raw','harmony') for color in ('species','labels')},
    TRANSFER:{role+'-confusion.png':role.title()+' query label confusion matrix' for role in ('anchor','partner')},
}


FIGURES[COMPARE].update({f'raw-harmony-{color}.png':f'Raw and Harmony UMAP by {color}'
                        for color in ('species','labels')})


def prepare(tool, args, context):
    from agent.orchestration.scientific_inputs import ScientificInputRequirement, ScientificInputRequired
    if tool == TRANSFER:
        for role, _ in DIRECTIONS[args.get('direction','anchor_to_partner')]:
            if not args.get(role+'_label'):
                raise ScientificInputRequired(ScientificInputRequirement(role+'_label',role+'_label','scalar',
                    messages=('Select the original '+role+' reference label column.',)), bindings=args)
    return args


def centered_unit(values):
    import numpy as np
    from sklearn.preprocessing import normalize
    values = np.asarray(values, dtype=np.float64)
    return np.ascontiguousarray(normalize(values - values.mean(axis=0), copy=False), dtype=np.float32)


def labeled_positions(labels):
    import numpy as np
    import pandas as pd
    return np.flatnonzero([pd.notna(v) and bool(str(v).strip()) for v in labels])


def vote_neighbors(x, y, labels, k):
    """Exact inner product on centered unit vectors. Equal votes follow the nearest supporter."""
    import faiss
    import numpy as np
    if type(k) is not int or k < 1:
        raise ValueError('Choose a positive integer K.')
    positions = labeled_positions(labels)
    if not len(positions):
        raise ValueError('The selected reference column has no usable labels.')
    labels = np.asarray(labels)
    index = faiss.IndexFlatIP(x.shape[1])
    index.add(x[positions])
    effective = min(k, index.ntotal)
    scores, indices = index.search(y, effective)
    neighbors = positions[indices]
    predictions, agreement = [], []
    for i in range(len(y)):
        order = np.lexsort((neighbors[i], -scores[i]))
        neighbors[i], scores[i] = neighbors[i,order], scores[i,order]
        votes = Counter(labels[neighbors[i]])
        winner = max(votes, key=votes.get)
        predictions.append(str(winner))
        agreement.append(votes[winner]/effective)
    return predictions, agreement, neighbors, scores, len(positions)


def compare(data, root, options, colors):
    import numpy as np
    mode = options['representation']
    if mode not in ('raw','harmony','both'):
        raise ValueError('Select raw, harmony or both representations.')
    reps = ('raw','harmony') if mode=='both' else (mode,)
    project = options['project']
    if project and data.n_obs < 3:
        raise ValueError('Joint UMAP needs at least three cells.')
    for rep in reps:
        values = data.obsm['X_epizoo']
        if rep == 'harmony':
            import harmonypy
            # Harmony's small-population default can round to zero or one cluster.
            clusters = max(2, min(round(data.n_obs/30),100))
            aligned = harmonypy.run_harmony(values.T, data.obs, 'epizoo_species', nclust=clusters,
                                            random_state=options['seed'], verbose=False)
            values = np.asarray(aligned.Z_corr.T, dtype=np.float32)
            if values.shape != data.obsm['X_epizoo'].shape or not np.isfinite(values).all():
                raise ValueError('Harmony returned an invalid corrected representation.')
            data.obsm['X_epizoo_harmony'] = values
        if not project:
            continue
        from umap import UMAP
        xy = UMAP(n_neighbors=min(15,data.n_obs-1), init='random', random_state=options['seed']).fit_transform(values)
        data.obsm['X_umap_'+rep] = xy
    paired = len(reps) == 2 and project
    if project:
        from matplotlib.figure import Figure
        from matplotlib import colormaps
        from agent.report.annotation_visualization import label_umap
        from agent.tools.models.scientific_figures import save
        for key, labels in colors.items():
            categories = sorted({v for v in labels if v is not None})
            color_map = None
            if len(categories) <= 10:
                color_map = dict(zip(categories, colormaps['tab10'].colors))
                color_map[None] = '#aaa'
            by = 'species' if key == 'species' else 'annotation'
            for rep in reps:
                fig = Figure(figsize=(7,5))
                label_umap(fig,data.obsm['X_umap_'+rep],labels,labels,rep.title()+' UMAP by '+by,palette=color_map)
                save(fig,root,rep+'-'+key+'.png')
            if paired:
                fig = Figure(figsize=(10,4.3))
                fig.suptitle(f'Cross-species embeddings by {by}  ·  {data.n_obs:,} cells')
                label_umap(fig,data.obsm['X_umap_raw'],labels,labels,'Raw EpiZoo',
                           adjacent=(data.obsm['X_umap_harmony'],'Species-adjusted Harmony'),palette=color_map)
                save(fig,root,'raw-harmony-'+key+'.png')
    return dict(representations=list(reps),paired_umap=paired,colorings=list(colors),batch_covariate='epizoo_species', umap=project, seed=options['seed'])


def transfer(data, groups, root, options):
    import numpy as np
    import pandas as pd
    vectors = {role: centered_unit(item.obsm['X_epizoo']) for role, item in groups.items()}
    results = {}
    with gzip.open(root/'neighbors.tsv.gz','wt') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(('reference_role','query_cell','rank','reference_cell','reference_label','cosine_similarity'))
        data.obs['epizoo_prediction'] = pd.Series(index=data.obs_names,dtype='object')
        data.obs['epizoo_neighbor_agreement'] = np.nan
        for ref, query in DIRECTIONS[options['direction']]:
            reference, target = groups[ref], groups[query]
            labels = reference.obs[options[ref+'_label']].to_numpy()
            predictions, agreement, neighbors, scores, usable = vote_neighbors(vectors[ref], vectors[query], labels, options['k'])
            for cell, indices, similarities in zip(target.obs_names, neighbors, scores, strict=True):
                writer.writerows((ref,cell,rank,reference.obs_names[j],labels[j],float(score))
                                 for rank,(j,score) in enumerate(zip(indices,similarities),1))
            data.obs.loc[target.obs_names,'epizoo_prediction'] = predictions
            data.obs.loc[target.obs_names,'epizoo_neighbor_agreement'] = agreement
            row = dict(reference_cells=len(labels), usable_labeled_reference_cells=usable, query_cells=len(predictions),effective_k=neighbors.shape[1])
            results[ref+'_to_'+query] = row
    return dict(directions=results, k=options['k'],representation='X_epizoo',
        centering='independent species means', normalizing='L2', similarity='cosine',
        agreement='winning vote fraction', tie_break='Among the returned K neighbors, tied votes follow the closest supporter; equal supporter similarities use the original reference row order.')


def execute(tool, args, identity):
    import anndata as ad
    import pandas as pd
    from . import cell_representation as rep
    owner = rep.OWNERS[tool]
    bound = inspect.signature(getattr(rep,tool)).bind(**args)
    bound.apply_defaults()
    opts = bound.arguments
    root = Path(opts['output_dir'])
    root.mkdir(exist_ok=True, parents=True)
    if any(root.iterdir()):
        raise ValueError('Select an empty result directory.')
    start = time.monotonic()
    sources = [Path(opts[k+'_path']) for k in ('anchor','partner')]
    import h5py
    import numpy as np
    from anndata.io import read_elem
    from .peak_h5ad import dataset_species, metadata_item, inspect as inspect_storage
    from .sequence_reference import assembly_labels_match
    from .native_publication import accepted_sources
    from agent.tools.data.scatac_reference import species_match
    before = snapshots(sources)
    source_files = pins(before)
    identities = {pin['path']: pin['sha256'] for pin in source_files}
    groups, lineage, colors, models = {}, {}, [], []
    for role, path in zip(('anchor','partner'), sources, strict=True):
        with h5py.File(path) as handle:
            inspect_storage(handle, require_matrix=False, metadata_paths=('obs','obsm/X_epizoo','uns/representation'),
                            storage_only=True)
            prov = read_elem(handle['uns/representation'])
            if (prov.get('vocabulary_kind') != 'joint' or prov.get('dataset_role') != role
                    or not prov.get('species') or not prov.get('assembly')):
                raise ValueError('Select a joint-model embedding for the '+role+' role.')
            species = dataset_species(handle)
            assembly = metadata_item(handle, 'uns/assembly')
            if assembly is not None:
                inspect_storage(handle, require_matrix=False, metadata_paths=('uns/assembly',))
            if (species and not species_match(species, prov['species']) or assembly is not None
                    and not assembly_labels_match((read_elem(assembly), prov['assembly']))):
                raise ValueError('Conflicting joint embedding species or assembly.')
            item = ad.AnnData(obs=read_elem(handle['obs']), obsm={'X_epizoo':read_elem(handle['obsm/X_epizoo'])})
        lineage[role] = {k:prov[k] for k in ('species','assembly','df_sha256','df_source') if k in prov}
        lineage[role]['source_sha256'] = prov.get('source_sha256') or identities[str(path)]
        if not prov.get('joint_members_sha256'):
            history = accepted_sources(path, rep.OWNERS[rep.EMBED].CONTRACT) or {}
            membership = {sha for name, sha in history.items() if Path(name).name == 'joint-members.tsv.gz'}
            if membership:
                prov['joint_members_sha256'], = membership
        models.append(prov)
        values = item.obsm['X_epizoo']
        if (not item.n_obs or values.ndim != 2 or not values.shape[1] or not np.isfinite(values).all()
                or prov.get('embedding_dim', values.shape[1]) != values.shape[1]
                or groups and values.shape[1] != groups['anchor'].obsm['X_epizoo'].shape[1]):
            raise ValueError('Expected aligned finite raw joint embeddings.')
        col = opts.get(role+'_label')
        if tool == COMPARE and opts['project'] and col is None and 'cell_type' in item.obs:
            col = 'cell_type'
        if col and col not in item.obs:
            raise ValueError('Unknown '+role+' annotation column: '+col)
        if tool == COMPARE and opts['project']:
            labels = item.obs[col] if col else [None]*item.n_obs
            colors.extend(None if pd.isna(v) else str(v) for v in labels)
        reserved = ('original_cell', 'source_sha256', 'species', 'assembly', 'role', 'prediction', 'neighbor_agreement')
        renamed = {}
        for suffix in reserved:
            name = 'epizoo_' + suffix
            if name in item.obs:
                preserved = 'source_' + name
                while preserved in item.obs or preserved in renamed.values():
                    preserved = 'source_' + preserved
                renamed[name] = preserved
        if renamed:
            item.obs.rename(columns=renamed, inplace=True)
            lineage[role]['source_column_renames'] = renamed
            if col in renamed:
                opts[role+'_label'] = renamed[col]
        item.obs['epizoo_original_cell'] = item.obs_names
        item.obs['epizoo_source_sha256'] = lineage[role]['source_sha256']
        item.obs['epizoo_species'] = prov['species']
        item.obs['epizoo_assembly'] = prov['assembly']
        item.obs['epizoo_role'] = role
        item.obs_names = [f"{lineage[role]['source_sha256']}:{i}:{x}" for i,x in enumerate(item.obs_names)]
        groups[role] = item
    anchor, partner = models
    checkpoint = anchor.get('checkpoint_sha256')
    members = anchor.get('joint_members_sha256')
    other = partner.get('joint_members_sha256')
    parent = anchor.get('parent_manifest_sha256')
    if parent != partner.get('parent_manifest_sha256'):
        parent = None
    space = members if members and other else parent
    if (checkpoint != partner.get('checkpoint_sha256') or members and other and members != other
            or not all(re.fullmatch('[0-9a-f]{64}', key or '') for key in (checkpoint, space))):
        raise ValueError('Select the same joint checkpoint and ordered token membership.')
    data = ad.concat(groups.values(), join='outer')
    if not data.obs_names.is_unique:
        raise ValueError('Ambiguous joint cell identities.')
    if tool == COMPARE:
        palette = {'species':data.obs.epizoo_species.tolist()} if opts['project'] else {}
        if any(v is not None for v in colors):
            palette['labels'] = colors
        info = compare(data,root,opts,palette)
    else:
        info = transfer(data,groups,root,opts)
    common = dict(checkpoint_sha256=checkpoint,populations=lineage)
    if members and other:
        common['joint_members_sha256'] = members
    info.update(common)
    data.uns['joint_model'] = common
    if parent:
        info['parent_manifest_sha256'] = parent
        common['manifest_sha256'] = parent
    data.write_h5ad(root/'cells.h5ad')
    write(root/'metrics.json', info)
    names = sorted(p.name for p in root.iterdir())
    manifest = dict(arguments=args, contract=owner.CONTRACT, profile=owner.publication.profile,
        output_files=names, files=pins(root/n for n in names), sources=source_files,
        native_completion='succeeded', execution_identity=identity, provenance=info,
        result=dict(status='success',method='epizoo',species=', '.join(data.obs.epizoo_species.unique()),
                    n_cells=data.n_obs,runtime_seconds=time.monotonic()-start))
    unchanged(before)
    path = root/'manifest.json'
    sha = write(path,manifest)
    if current() is not None:
        current().register_execution(owner.KIND,root,identity)
    return owner.publication.verify_publication(path,expected_sha256=sha)
