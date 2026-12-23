"""Comparison and directional label transfer on accepted joint EpiZooX embeddings."""
from collections import Counter
from pathlib import Path
import gzip
import csv
import inspect
import time

from agent.tools._file_identity import pins, snapshots, unchanged
from agent.tools.data.authority_context import current
from .sequence_prediction import write

COMPARE = 'compare_cross_species_cells'
TRANSFER = 'transfer_cross_species_cell_labels'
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
        direction = args.get('direction','anchor_to_partner')
        for role in ('anchor','partner'):
            if direction in ('bidirectional', role+'_to_'+('partner' if role=='anchor' else 'anchor')) and not args.get(role+'_label'):
                raise ScientificInputRequired(ScientificInputRequirement(role+'_label',role+'_label','scalar',
                    messages=('Select the original '+role+' reference label column.',)), bindings=args)
    return args


def centered_unit(values):
    import numpy as np
    from sklearn.preprocessing import normalize
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
        raise ValueError('Expected a nonempty finite cell embedding matrix.')
    return np.ascontiguousarray(normalize(values - values.mean(axis=0)), dtype=np.float32)


def labeled_positions(labels):
    import numpy as np
    import pandas as pd
    return np.flatnonzero([pd.notna(v) and bool(str(v).strip()) for v in labels])


def vote_neighbors(reference, query, labels, k):
    """Exact inner product on centered unit vectors. Equal votes follow the nearest supporter."""
    import faiss
    import numpy as np
    if type(k) is not int or k < 1:
        raise ValueError('Choose a positive integer K.')
    x, y = centered_unit(reference), centered_unit(query)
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
    return predictions, agreement, neighbors, scores


def compare(data, root, options, colors):
    import numpy as np
    from matplotlib.figure import Figure
    from matplotlib import colormaps
    from umap import UMAP
    from agent.report.annotation_visualization import label_umap
    from agent.tools.models.scientific_figures import save
    mode = options['representation']
    if mode not in ('raw','harmony','both'):
        raise ValueError('Select raw, harmony or both representations.')
    reps = ('raw','harmony') if mode=='both' else (mode,)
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
        if data.n_obs < 3:
            continue
        xy = UMAP(n_neighbors=min(15,data.n_obs-1), init='random', random_state=options['seed']).fit_transform(values)
        data.obsm['X_umap_'+rep] = xy
    paired = len(reps) == 2 and data.n_obs >= 3
    if data.n_obs >= 3:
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
    return dict(representations=list(reps),paired_umap=paired,colorings=list(colors),batch_covariate='epizoo_species', umap=data.n_obs>=3, seed=options['seed'])


def transfer(data, groups, root, options):
    from sklearn.metrics import classification_report
    from .prediction_evaluation import evaluate
    import numpy as np
    import pandas as pd
    directions = {'anchor_to_partner':[('anchor','partner')], 'partner_to_anchor':[('partner','anchor')],
                  'bidirectional':[('anchor','partner'),('partner','anchor')]}
    results = {}
    with gzip.open(root/'neighbors.tsv.gz','wt') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(('reference_role','query_cell','rank','reference_cell','reference_label','cosine_similarity'))
        data.obs['epizoo_prediction'] = pd.Series(index=data.obs_names,dtype='object')
        data.obs['epizoo_neighbor_agreement'] = np.nan
        for ref, query in directions[options['direction']]:
            reference, target = groups[ref], groups[query]
            labels = reference.obs[options[ref+'_label']].to_numpy()
            predictions, agreement, neighbors, scores = vote_neighbors(reference.obsm['X_epizoo'],
                target.obsm['X_epizoo'], labels, options['k'])
            for cell, indices, similarities in zip(target.obs_names, neighbors, scores, strict=True):
                writer.writerows((ref,cell,rank,reference.obs_names[j],labels[j],float(score))
                                 for rank,(j,score) in enumerate(zip(indices,similarities),1))
            data.obs.loc[target.obs_names,'epizoo_prediction'] = predictions
            data.obs.loc[target.obs_names,'epizoo_neighbor_agreement'] = agreement
            row = dict(reference_cells=len(labels), usable_labeled_reference_cells=len(labeled_positions(labels)), query_cells=len(predictions),effective_k=neighbors.shape[1])
            truth_column = options[query+'_label']
            if truth_column:
                truth = target.obs[truth_column]
                valid = truth.notna() & truth.astype(str).str.strip().ne('')
                if valid.any():
                    checked = data[target.obs_names[valid],:].copy()
                    checked.obs['truth'] = truth[valid].astype(str)
                    predicted = checked.obs.epizoo_prediction.astype(str)
                    correspondence = (options.get('label_correspondence') or {}).get(ref+'_to_'+query, {})
                    checked.obs['evaluation_label'] = predicted.map(lambda v:correspondence.get(v,v))
                    row['evaluation'] = evaluate(checked,checked,dict(evaluation='classification',reference_label='truth',
                        prediction_label='evaluation_label'))
                    # The evaluation owner compares two views of the labeled query rows.
                    row['evaluation'].pop('reference_cells')
                    from agent.tools.models.scientific_figures import confusion
                    ref_name = reference.obs.epizoo_species.iloc[0] if 'epizoo_species' in reference.obs else ref
                    query_name = target.obs.epizoo_species.iloc[0] if 'epizoo_species' in target.obs else query
                    confusion(checked.obs.truth, checked.obs.evaluation_label, root,
                              name=query+'-confusion.png', transfer_title=f'{ref_name} → {query_name}',
                              effective_k=row['effective_k'])
                    row['per_class'] = classification_report(checked.obs.truth,checked.obs.evaluation_label,
                        output_dict=True,zero_division=0)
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
    manifests = [p.with_name('manifest.json') for p in sources]
    before = snapshots([*sources,*manifests])
    source_files = pins(before)
    identities = {pin['path']: pin['sha256'] for pin in source_files}
    groups, model_ids, lineage, colors = {}, set(), {}, []
    for role,path,manifest_path in zip(('anchor','partner'),sources,manifests, strict=True):
        publication = rep.OWNERS[rep.EMBED].publication
        manifest, pin = publication.load(manifest_path, identities[str(manifest_path)])
        result = publication.result(manifest,manifest_path,pin)
        if (result['analysis_path'] != str(path) or result['analysis_sha256'] != identities[str(path)]):
            raise ValueError('Select the exact published joint embedding.')
        prov = manifest['provenance']
        if prov.get('vocabulary_kind') != 'joint' or prov.get('dataset_role') != role:
            raise ValueError('Select a joint-model embedding for the '+role+' role.')
        model_ids.add((prov.get('parent_manifest_sha256'),prov.get('joint_members_sha256'),prov['checkpoint_sha256']))
        item = ad.read_h5ad(path)
        lineage[role] = {k:prov[k] for k in ('species','assembly','source_sha256','df_sha256','df_source') if k in prov}
        col = opts.get(role+'_label')
        if tool == COMPARE and col is None and 'cell_type' in item.obs:
            col = 'cell_type'
        if col and col not in item.obs:
            raise ValueError('Unknown '+role+' annotation column: '+col)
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
        item.obs['epizoo_source_sha256'] = prov['source_sha256']
        item.obs['epizoo_species'] = prov['species']
        item.obs['epizoo_assembly'] = prov['assembly']
        item.obs['epizoo_role'] = role
        item.obs_names = [prov['source_sha256']+':'+str(i)+':'+x for i,x in enumerate(item.obs_names)]
        groups[role] = item
    if len(model_ids)!=1:
        raise ValueError('The two embeddings must come from the same accepted joint model.')
    data = ad.concat(groups.values(), join='outer')
    palette = {'species':data.obs.epizoo_species.tolist()}
    if any(v is not None for v in colors):
        palette['labels'] = colors
    info = compare(data,root,opts,palette) if tool==COMPARE else transfer(data,groups,root,opts)
    parent, members, checkpoint = model_ids.pop()
    common = dict(checkpoint_sha256=checkpoint,populations=lineage)
    if members:
        common['joint_members_sha256'] = members
    info.update(**common)
    data.uns['joint_model'] = dict(common)
    if parent:
        info['parent_manifest_sha256'] = parent
        data.uns['joint_model']['manifest_sha256'] = parent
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
