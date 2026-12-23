"""cCRE identity parameters, regulatory landscapes and directed macro-cCRE evidence."""
from functools import partial
import gzip
import inspect
from importlib.metadata import version
from pathlib import Path
import shutil
import time
from types import SimpleNamespace
import warnings

from agent.schemas.orchestration import _serialize
from agent.schemas.verification_authority import digest
from agent.tools._file_identity import pins as file_pins, snapshots, unchanged
from .native_publication import NativePublication
from .sequence_prediction import library, write

EXTRACT = 'extract_ccre_embeddings'
LANDSCAPE = 'analyze_ccre_evolution'
MERGE = 'merge_clusters'
REVIEW = 'describe_ccre_cluster_evidence'
MACRO = 'identify_macro_ccres'
KINDS = {EXTRACT: 'ccre_identity_embeddings', LANDSCAPE: 'ccre_regulatory_landscape',
         MACRO: 'macro_ccre_candidates', MERGE: 'ccre_refined_landscape'}
ROLES = ('anchor', 'partner')
CATEGORIES = ('shared', 'anchor_specific', 'partner_specific')
REPRESENTATION = 'X_ccre_identity'
PARENT = {EXTRACT: 'trained_model', LANDSCAPE: 'embeddings', MACRO: 'landscape', MERGE: 'landscape'}
REPORT = 'metrics.json'
ANALYSIS_CHOICES = ('promoter_analysis', 'gene_association', 'homology_analysis')


def included(value):
    return value is True or value == 'include'


FACT_FIELDS = {
    EXTRACT: ('species', 'n_tokens', 'category_counts', 'embedding_dimensions', 'token_offset'),
    LANDSCAPE: ('species', 'n_tokens', 'landscape_clusters', 'n_clusters', 'landscape_method'),
    MERGE: ('species', 'n_tokens', 'landscape_clusters', 'n_clusters', 'landscape_method'),
    MACRO: ('species', 'n_tokens', 'pair_comparisons', 'n_comparisons', 'pairing_method'),
}

def facts(tool, result):
    summary = result['summary']
    values = {field: result[field] for field in ('species', 'n_tokens')}
    if tool == EXTRACT:
        return {**values, **{field: summary[field] for field in FACT_FIELDS[tool][2:]}}
    if tool in (LANDSCAPE, MERGE):
        return dict(values, landscape_clusters=summary['clusters'], n_clusters=len(summary['clusters']),
                    landscape_method=summary['clustering'])
    comparisons = []
    for row in summary['comparisons']:
        result = {k: v for k, v in row.items() if k not in ('embedding', 'random')}
        for method in ('embedding', 'random'):
            data = row[method]
            result[method] = dict(data, cosine={k: v for k, v in data['cosine'].items() if k != 'histogram'})
        comparisons.append(result)
    return dict(values, pair_comparisons=comparisons, n_comparisons=len(comparisons), pairing_method=summary['search'])

FIGURES = {
    EXTRACT: {},
    LANDSCAPE: {
        'ccre-umap.png': 'cCRE UMAP by Louvain cluster and joint category',
        'composition.png': 'Joint cCRE counts and proportions by Louvain cluster',
        'promoter.png': 'Promoter-proximal shared cCRE fractions',
    },
    MACRO: {
        'cosine.png': 'Cosine similarity in embedding and random pairs',
        'homology.png': 'Homologous gene relationships in embedding and random pairs',
    },
}
FILES = {
    EXTRACT: {
        'ccre-embeddings.h5ad': 'cCRE token identity embeddings (H5AD)',
        'joint-members.tsv.gz': 'Complete original cCRE membership by joint token',
        'anchor.bed': 'Effective anchor vocabulary in original order',
        'vocabulary.bed': 'Effective partner vocabulary in original order',
    },
    LANDSCAPE: {
        'ccre-landscape.h5ad': 'Joint cCRE Louvain assignments and UMAP (H5AD)',
        **{role + '-cluster-members.tsv.gz': role.title() + ' cCRE intervals by cluster' for role in ROLES},
        'promoter-hits.tsv.gz': 'Shared cCRE member promoter intersections',
    },
    MACRO: {
        'candidate-pairs.tsv.gz': 'Complete directed cosine top-K candidate pairs',
        'random-pairs.tsv.gz': 'Complete directed random background pairs',
        **{role + '-nearest-tss.tsv.gz': role.title() + ' nearest transcript start evidence' for role in ROLES},
        **{role + '-homologous-genes.tsv.gz': role.title() + ' genes supporting candidate pairs' for role in ROLES},
    },
}

FIGURES[MERGE] = dict(FIGURES[LANDSCAPE], **{
    'ccre-umap.png': 'Refined cCRE grouping and joint category on the original UMAP',
    'composition.png': 'Joint cCRE counts and proportions by refined group',
    'grouping-comparison.png': 'Original Louvain and refined grouping on the same UMAP',
})
FILES[MERGE] = dict(FILES[LANDSCAPE], **{
    'ccre-landscape.h5ad': 'Original Louvain and refined cCRE assignments with UMAP (H5AD)',
    'cluster-evidence.json': 'Pairwise evidence reviewed in the refinement proposal',
})


def merge_clusters(landscape_path, landscape_sha256, output_dir, *, mapping, proposal=None):
    return isolated(MERGE, locals())


def analyze_ccre_evolution(embeddings_path, embeddings_sha256, output_dir, *, n_neighbors=15,
        metric='euclidean', resolution=1.0, seed=0, umap_dimensions=2, promoter_analysis=False,
        anchor_annotation_id=None, partner_annotation_id=None):
    return isolated(LANDSCAPE, locals())


def extract_ccre_embeddings(trained_model_path=None, trained_model_sha256=None, *, output_dir,
        weights_path=None, weights_sha256=None, model_config_path=None, model_config_sha256=None,
        joint_members_path=None, joint_members_sha256=None, anchor_vocabulary_path=None,
        anchor_vocabulary_sha256=None, model_vocabulary_path=None, model_vocabulary_sha256=None):
    return isolated(EXTRACT, locals())


def identify_macro_ccres(landscape_path, landscape_sha256, output_dir, *, clusters=None,
        direction='anchor_to_partner', k=5, seed=0, gene_association='omit', homology_analysis='omit',
        anchor_annotation_id=None, partner_annotation_id=None, gene_relationship_id=None):
    return isolated(MACRO, locals())


def isolated(tool, values, execution_identity=None):
    from .cell_representation import execute
    return execute(tool, values, execution_identity)


def _files(tool, value):
    options = value['parameters']
    files = set(FILES[tool]) | set(FIGURES[tool]) | {REPORT}
    if tool == MERGE and options.get('proposal') is None:
        files.remove('cluster-evidence.json')
    if tool in (LANDSCAPE, MERGE) and not options['promoter_analysis']:
        files -= {'promoter.png', 'promoter-hits.tsv.gz'}
    elif tool == MACRO:
        if not options['gene_association']:
            files -= {role + '-nearest-tss.tsv.gz' for role in ROLES}
        if not options['homology_analysis']:
            files -= {'homology.png', *(role + '-homologous-genes.tsv.gz' for role in ROLES)}
    return files


def _media(name):
    return {'.h5ad': 'application/x-hdf5', '.png': 'image/png', '.gz': 'application/gzip',
            '.json': 'application/json', '.bed': 'text/plain'}[Path(name).suffix]


def _owner(tool, kind):
    publication = NativePublication(tool=tool, kind=kind, contract=kind + '.v1',
        profile=digest([kind, 'EpiZoo-Evo joint cCRE analysis v1']),
        verifier={'id': 'agent.' + kind, 'compatibility_version': '1'}, files=partial(_files, tool),
        arguments=_serialize, outputs={'metrics': REPORT})
    delivery = {name: (label, _media(name)) for name, label in
                (FILES[tool] | FIGURES[tool] | {REPORT: 'Scientific parameters, results and provenance'}).items()}
    return SimpleNamespace(TOOL=tool, CONTRACT=publication.contract, VERIFIER=publication.verifier,
        publication=publication, load=publication.load, result=publication.result, arguments=_serialize,
        execute=partial(isolated, tool), verify_result=publication.verify_result, DELIVERY_FILES=delivery,
        FIGURES=tuple((name, Path(name).stem) for name in FIGURES[tool]),
        RESULT_FIELDS=dict(status=(str,), n_tokens=(int,), species=(str,), runtime_seconds=(float,),
            summary=(dict,), manifest_path=(str,), manifest_sha256=(str,),
            metrics_path=(str,), metrics_sha256=(str,)))


OWNERS = {tool: _owner(tool, kind) for tool, kind in KINDS.items()}


def posttrained(path, sha):
    from .cell_representation import OWNERS as models
    from .species_model import POSTTRAIN
    owner = models[POSTTRAIN]
    value, _ = owner.load(path, sha)
    if (value['training'].get('model_state') != 'posttrained'
            or value['training'].get('vocabulary_kind') != 'joint'):
        raise ValueError('Select a post-trained joint EpiZooX model.')
    return value


def _species_axes(model):
    return {role: {k: model[role][k] for k in ('identity', 'species', 'assembly', 'n_features')
                   if k in model[role]} for role in ROLES}


def model_lineage(value, path, sha):
    train = value['training']
    files = {Path(row['path']).name: row for row in value['files']}
    return dict(model_manifest_path=str(path), model_manifest_sha256=sha,
        checkpoint_sha256=files['model.pth']['sha256'], joint_members_sha256=files['joint-members.tsv.gz']['sha256'],
        anchor_vocabulary_sha256=files['anchor.bed']['sha256'], partner_vocabulary_sha256=files['vocabulary.bed']['sha256'],
        mapping_sha256=files.get('mapping.tsv', {}).get('sha256'), species=_species_axes(train),
        architecture=train['architecture'], token_offset=train['token_offset'], n_tokens=train['n_features'])


def _source_manifest(args, tool):
    prefix = PARENT[tool]
    return args[prefix + '_path'], args[prefix + '_sha256']


def _published_source(tool, path, sha):
    if tool == EXTRACT:
        return posttrained(path, sha)
    from .sequence_prediction import read
    ancestor = EXTRACT if tool == LANDSCAPE else LANDSCAPE
    if tool in (MACRO, MERGE):
        from agent.tools.data.authority_context import current
        context = current()
        manifest = context.read_manifest(path, sha, read) if context is not None else read(path, sha)
        if manifest['contract'] == OWNERS[MERGE].CONTRACT:
            ancestor = MERGE
    return OWNERS[ancestor].load(path, sha)[0]


def _pins(value, names):
    by_name = {Path(row['path']).name: row for row in value['files']}
    return {name: by_name[name] for name in names}


def _exact_sources(path, sha, pins):
    locators = {row['path']: row['sha256'] for row in pins}
    locators[str(path)] = sha
    before = snapshots(locators)
    closure = file_pins(locators)
    if any(locators[row['path']] != row['sha256'] for row in closure):
        raise ValueError('Scientific files differ from the selected exact upstream result.')
    unchanged(before)
    return closure, before


def _members(path):
    from .model_inputs import compressed_table
    return compressed_table(path, sep='\t', dtype={'role': 'category', 'category': 'category',
        'original_index': 'int64', 'joint_token': 'int64', 'region': str})


def extract(lineage, pins, root):
    import anndata as ad
    from epizoo.models.epizoo_x import EpiZooXConfig
    import numpy as np
    import pandas as pd

    from agent.tools.models.weights import state_dict
    weight = state_dict(pins['model.pth']['path'])['ccre_emb.weight']
    config = lineage['architecture']
    cfg = EpiZooXConfig(vocab_size=config.get('vocab_size', weight.shape[0]),
                        emb_dim=config.get('emb_dim', weight.shape[1]),
                        ccre_offset=config.get('ccre_offset', EpiZooXConfig.ccre_offset))
    offset, count = cfg.ccre_offset, cfg.signal_vocab_size
    if (offset, count) != (lineage.setdefault('token_offset',offset), lineage.setdefault('n_tokens',count)):
        raise ValueError('Model configuration and joint vocabulary disagree.')
    if tuple(weight.shape) != (cfg.vocab_size, cfg.emb_dim):
        raise ValueError('The learned cCRE parameter table differs from the selected model configuration.')
    embeddings = weight[offset:].detach().numpy()
    members = _members(pins['joint-members.tsv.gz']['path'])
    if 'model_config_sha256' in lineage:
        from agent.tools.data.model_ccre_matrix import _vocabulary
        from .joint_cells import check_member_axis
        for role, file in [('anchor', 'anchor.bed'), ('partner', 'vocabulary.bed')]:
            check_member_axis(members, role, _vocabulary(pins[file]['path'])[1])
    tokens = np.arange(offset, cfg.vocab_size, dtype=np.int64)
    unique = members.drop_duplicates('joint_token')
    if (not np.array_equal(unique.joint_token, tokens)
            or not members.category.isin(CATEGORIES).all()
            or not members.role.isin(ROLES).all()
            or not members.category.eq(unique.set_index('joint_token').category.reindex(members.joint_token).to_numpy()).all()):
        raise ValueError('Joint member categories or token IDs differ from parameter row order.')
    obs = pd.DataFrame(dict(joint_token=tokens, category=unique.category.array), index=tokens.astype(str))
    data = ad.AnnData(obs=obs, obsm={REPRESENTATION: embeddings},
        uns=dict(entity_type='ccre_token', representation=REPRESENTATION,
            **{k:lineage[k] for k in ('model_manifest_sha256','model_config_sha256') if k in lineage}, checkpoint_sha256=lineage['checkpoint_sha256'],
            species={role: {key: lineage['species'][role][key] for key in ('species', 'assembly')} for role in ROLES}))
    data.write_h5ad(root / 'ccre-embeddings.h5ad')
    for name in ('joint-members.tsv.gz', 'anchor.bed', 'vocabulary.bed'):
        shutil.copyfile(pins[name]['path'], root / name)
    return dict(embedding_dimensions=cfg.emb_dim, token_offset=offset, embedding_dtype=str(embeddings.dtype),
        original_members=len(members), category_counts={key: int((obs.category == key).sum()) for key in CATEGORIES},
        representation='ccre_emb.weight',
        software={name: version(name) for name in ('epizoo', 'torch', 'anndata')})


def native_landscape(data, opts):
    import os
    import scanpy as sc

    if data.n_obs < 2:
        raise ValueError('Building a cCRE neighborhood graph requires at least two tokens.')
    neighbors = min(opts['n_neighbors'], data.n_obs)
    # Scanpy's qualified auto transformer selects the exact small-input backend or PyNNDescent.
    exact = data.n_obs < (8192 if opts['metric'] == 'euclidean' else 4096)
    jobs = int(os.environ.get('NUMBA_NUM_THREADS', '1'))
    previous_jobs = sc.settings.n_jobs
    try:
        sc.settings.n_jobs = jobs
        sc.pp.neighbors(data, n_neighbors=neighbors, use_rep=REPRESENTATION, metric=opts['metric'],
            random_state=opts['seed'])
    finally:
        sc.settings.n_jobs = previous_jobs
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='.*tl.louvain.*deprecated.*', category=FutureWarning)
        sc.tl.louvain(data, resolution=opts['resolution'], random_state=opts['seed'], flavor='vtraag')
    init = 'random' if data.n_obs <= opts['umap_dimensions'] + 1 else 'spectral'
    sc.tl.umap(data, n_components=opts['umap_dimensions'], random_state=opts['seed'], init_pos=init)
    software = {package: version(package) for package in
                ('scanpy', 'louvain', 'igraph', 'pynndescent', 'umap-learn', 'scikit-learn')}
    return dict(software=software, representation=REPRESENTATION, effective_neighbors=neighbors,
        graph=dict(method='scanpy.pp.neighbors', connectivities='umap', sparse=True,
                   transformer='sklearn brute' if exact else 'PyNNDescent', n_jobs=jobs),
        clustering=dict(method='scanpy.tl.louvain', flavor='vtraag', directed=True, use_weights=False),
        umap=dict(method='scanpy.tl.umap', init=init, min_dist=0.5, spread=1.0))


def _write_table(path, rows):
    with gzip.open(path, 'wt', newline='') as stream:
        rows.to_csv(stream, sep='\t', index=False)


def cluster_composition(obs, promoter_tokens=None, *, grouping='louvain'):
    grouped = obs.groupby(grouping, observed=True, sort=True)
    hits = set() if promoter_tokens is None else set(promoter_tokens)
    composition = []
    for label, rows in grouped:
        total = len(rows)
        counts = {category: int((rows.category == category).sum()) for category in CATEGORIES}
        row = dict(cluster=str(label), tokens=total, category_counts=counts,
                   category_fractions={category: count / total for category, count in counts.items()})
        if promoter_tokens is not None:
            shared = counts['shared']
            overlap = int(rows.joint_token.isin(hits).sum())
            row.update(promoter_shared_tokens=overlap, shared_tokens=shared,
                       fraction_of_shared=overlap / shared if shared else None,
                       fraction_of_all=overlap / total)
        composition.append(row)
    return composition


def landscape(_parent, lineage, pins, resources, root, opts):
    import anndata as ad
    import csv
    import tempfile
    from . import ccre_annotations as genomic, ccre_figures as figures

    data = ad.read_h5ad(pins['ccre-embeddings.h5ad']['path'])
    settings = native_landscape(data, opts)
    del data.obsm[REPRESENTATION]
    # Scientific outputs retain sparse graph, cluster and visualization coordinates.
    members = _members(pins['joint-members.tsv.gz']['path'])
    members['cluster'] = data.obs.set_index('joint_token').louvain.reindex(members.joint_token).to_numpy()
    for role in ROLES:
        rows = members.loc[members.role == role].copy()
        fields = rows.region.str.extract(r'^(.+):([0-9]+)-([0-9]+)$')
        rows[['chrom', 'start', 'end']] = fields
        rows['species'] = lineage['species'][role]['species']
        rows['assembly'] = lineage['species'][role]['assembly']
        _write_table(root / (role + '-cluster-members.tsv.gz'), rows)
    promoter_tokens = None
    if opts['promoter_analysis']:
        promoter_tokens = set()
        settings['software']['bedtools'] = genomic.bedtools_version()
        with gzip.open(root / 'promoter-hits.tsv.gz', 'wt', newline='') as stream:
            writer = csv.writer(stream, delimiter='\t')
            writer.writerow(['role', 'species', 'assembly', 'original_index', 'region', 'joint_token', 'cluster',
                'chrom', 'midpoint', 'promoter_start', 'promoter_end', *genomic.GENE_FIELDS])
            for role in ROLES:
                shared = members.loc[(members.role == role) & (members.category == 'shared')]
                with tempfile.TemporaryDirectory(dir=root) as directory:
                    for index, *hit in genomic.annotate_members(shared, resources[role]['file']['path'], directory, promoter=True):
                        row = members.loc[index]
                        promoter_tokens.add(row.joint_token)
                        writer.writerow([role, lineage['species'][role]['species'], lineage['species'][role]['assembly'],
                            row.original_index, row.region, row.joint_token, row.cluster, *hit])
        data.obs['promoter_proximal_shared'] = data.obs.joint_token.isin(promoter_tokens)
        settings['promoter'] = dict(upstream_bp=genomic.PROMOTER_BP, tss='strand-aware annotated transcript 5 prime base',
            overlap='midpoint in any original shared-token member promoter',
            denominators=dict(fraction_of_shared='shared tokens in cluster', fraction_of_all='all tokens in cluster'))
    composition = cluster_composition(data.obs, promoter_tokens)
    data.write_h5ad(root / 'ccre-landscape.h5ad')
    figures.landscape(root, data, lineage, composition)
    return dict(settings, clusters=composition)


def _resource_rows(opts, species):
    if not (opts.get('promoter_analysis') or opts.get('gene_association') or opts.get('homology_analysis')):
        return {}
    catalog = library()
    result = {}
    for key in [*ROLES, *(['relationship'] if opts.get('homology_analysis') else [])]:
        arg = 'gene_relationship_id' if key == 'relationship' else key + '_annotation_id'
        row = catalog.get(opts[arg])
        if not _matches_resource(row, key, species):
            raise ValueError('Selected resource differs from the inherited species or assembly: ' + arg)
        result[key] = row
    return result


def species_names(record):
    from .sequence_reference import genome_species_names
    return genome_species_names(record['identity']) if record.get('identity') else {record['species']}


def _matches_resource(row, key, species):
    from agent.tools.data.gene_relationships import KIND

    resource = row['resource']
    if key == 'relationship':
        return row['kind'] == KIND and any(
            all(resource['species_' + side] in species_names(species[role])
                for side, role in zip(('a', 'b'), order)) for order in (ROLES, ROLES[::-1]))
    return (row['kind'] == 'gene_annotation' and resource['assembly'] == species[key]['assembly']
            and resource['species'] in species_names(species[key]))


def execute(tool, args, identity):
    from .ccre_pairs import macro
    from . import ccre_refinement

    start = time.monotonic()
    scope = inspect.signature(globals()[tool]).bind(**args)
    scope.apply_defaults()
    opts = dict(scope.arguments)
    root = Path(opts.pop('output_dir'))
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError('Select an empty scientific result directory.')
    external = opts.get('weights_path')
    if external:
        from . import species_model, model_inputs
        config = model_inputs.configuration(opts)
        pins = species_model.model_files(opts, config)
        path, sha = opts['model_config_path'], opts['model_config_sha256']
        lineage = dict(model_config_sha256=sha, checkpoint_sha256=opts['weights_sha256'],
            joint_members_sha256=opts['joint_members_sha256'],anchor_vocabulary_sha256=opts['anchor_vocabulary_sha256'],
            partner_vocabulary_sha256=opts['model_vocabulary_sha256'],architecture=config['architecture'],
            species=_species_axes(config))
        opts.clear()
    else:
        path, sha = _source_manifest(opts, tool)
        value = _published_source(tool, path, sha)
        lineage = model_lineage(value, path, sha) if tool == EXTRACT else value['provenance']['model']
    for suffix in ('_path', '_sha256'):
        opts.pop(PARENT[tool] + suffix,None)
    for key in ANALYSIS_CHOICES:
        if key in opts:
            if opts[key] not in (True, False, 'include', 'omit'):
                raise ValueError(f'Select include or omit for {key}.')
            opts[key] = included(opts[key])
    if tool == MACRO:
        opts['gene_association'] |= opts['homology_analysis']
    resource_rows = _resource_rows(opts, lineage['species'])
    if tool == MERGE:
        opts['promoter_analysis'] = value['parameters']['promoter_analysis']
        proposal = opts['proposal']
        if proposal is not None and (proposal['evidence']['source'] != dict(path=str(path), sha256=sha)
                or proposal['evidence']['grouping_field'] != ccre_refinement.grouping(value)):
            raise ValueError('Proposal evidence differs from the selected accepted grouping.')
    if not external:
        pins = _pins(value, {
            EXTRACT: ('model.pth', 'joint-members.tsv.gz', 'anchor.bed', 'vocabulary.bed'),
            LANDSCAPE: ('ccre-embeddings.h5ad', 'joint-members.tsv.gz'),
            MACRO: ('ccre-landscape.h5ad', *(role + '-cluster-members.tsv.gz' for role in ROLES)),
            MERGE: ('ccre-landscape.h5ad', *(role + '-cluster-members.tsv.gz' for role in ROLES),
                    *(['promoter-hits.tsv.gz'] if opts.get('promoter_analysis') else [])),
        }[tool])
    extra = [pin for row in resource_rows.values() for pin in row['files']]
    if tool in (MACRO, MERGE):
        inherited = ccre_refinement.embeddings(value)
        embeddings, embedding_sha = inherited['path'], inherited['sha256']
        embedding_manifest = OWNERS[EXTRACT].load(embeddings, embedding_sha)[0]
        if embedding_manifest['provenance']['model'] != lineage:
            raise ValueError('Landscape and cCRE embeddings do not share the exact model identity.')
        if tool == MACRO:
            pins.update(_pins(embedding_manifest, ('ccre-embeddings.h5ad',)))
        extra.append(dict(path=embeddings, sha256=embedding_sha))
    sources, before = _exact_sources(path, sha, [*pins.values(), *extra])
    resources = {key: row['resource'] for key, row in resource_rows.items()}
    if tool == EXTRACT:
        summary = extract(lineage, pins, root)
    else:
        operation = {LANDSCAPE: landscape, MACRO: macro, MERGE: ccre_refinement.merge}[tool]
        summary = operation(value, lineage, pins, resources, root, opts)
    unchanged(before)
    provenance = dict(model=lineage, parent=dict(path=str(path), sha256=sha),
        resources={key: dict(id=row['id'], label=row['label'], version=row['version'],
                             provenance=row['provenance'], resource=row['resource'])
                   for key, row in resource_rows.items()})
    if tool == MERGE:
        provenance.update(embeddings=inherited, resources=value['provenance'].get('resources', {}))
    if tool == MACRO and value['contract'] == OWNERS[MERGE].CONTRACT:
        provenance.update(embeddings=inherited, grouping_field=ccre_refinement.grouping(value))
    write(root / REPORT, dict(entity_type='ccre_token', provenance=provenance, parameters=opts, results=summary))
    owner = OWNERS[tool]
    manifest = dict(arguments=args, parameters=opts, provenance=provenance, sources=sources,
        execution_identity=identity, contract=owner.CONTRACT, profile=owner.publication.profile,
        native_completion='succeeded', result=dict(status='success', n_tokens=lineage['n_tokens'],
            species=' and '.join(lineage['species'][role]['species'] for role in ROLES),
            runtime_seconds=time.monotonic() - start, summary=summary))
    manifest['files'] = file_pins(root / name for name in _files(tool, manifest))
    path = root / 'manifest.json'
    sha = write(path, manifest)
    return owner.result(manifest, path, sha)


def _preparation_source(context, tool, args):
    from agent.schemas import PriorOutputRef, StepOutputRef
    prefix = PARENT[tool]
    path, sha = (args.get(prefix + key) for key in ('_path', '_sha256'))
    if isinstance(path, StepOutputRef):
        name, parent_args = context.selected[path.step_id]
        if tool == EXTRACT:
            return None, None
        return None, _preparation_source(context, name, parent_args)[1]
    if path is None or sha is None:
        return None, None
    if isinstance(path, PriorOutputRef):
        source = context.existing(path)
        path, sha = source.path, source.sha256
    value = _published_source(tool, path, sha)
    lineage = model_lineage(value, path, sha) if tool == EXTRACT else value['provenance']['model']
    return value, lineage


def prepare(tool, args, context):
    from agent.orchestration.scientific_inputs import ScientificDiagnostic, ScientificInputRequired, ScientificInputRequirement
    from .ccre_pairs import _selection

    args = dict(args)
    parent = {EXTRACT: 'model', LANDSCAPE: 'embeddings', MACRO: 'landscape', MERGE: 'landscape'}[tool]
    if tool == EXTRACT and args.get('weights_path'):
        from .species_model import require_axes
        from .model_inputs import configuration
        require_axes(args, configuration(args), context, extract=True)
        return args
    args = context.accepted_input(parent, args)
    try:
        value, lineage = _preparation_source(context, tool, args)
    except (ValueError, OSError, KeyError) as exc:
        raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED',
            'Select the exact compatible accepted ' + parent + ' publication.') from exc
    if tool == MERGE:
        from .cluster_mapping import identity, validate
        if value is None or 'mapping' not in args:
            raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED',
                'Confirm the structured mapping for an accepted cCRE landscape.')
        try:
            validate([row['cluster'] for row in value['result']['summary']['clusters']], args['mapping'])
            if identity(args['mapping']):
                raise ValueError('The selected grouping already has this mapping.')
        except ValueError as exc:
            raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', str(exc)) from exc
    if tool == MACRO:
        if args.get('clusters') is None:
            if value is None:
                raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED',
                    'Publish the regulatory landscape first to select its actual groups, or explicitly select all clusters.')
            summary = value['result']['summary']
            clusters = summary['clusters']
            labels = []
            for row in clusters:
                counts = row['category_counts']
                labels.append(dict(value=row['cluster'], label=f"Cluster {row['cluster']} · {row['tokens']:,} tokens · "
                    f"{counts['shared']:,} shared · {counts['anchor_specific']:,} {lineage['species']['anchor']['species']} specific · "
                    f"{counts['partner_specific']:,} {lineage['species']['partner']['species']} specific"))
            raise ScientificInputRequired(ScientificInputRequirement('clusters', 'clusters', 'scalar',
                applicability={'multiple_selection': labels, 'select_all': False,
                               'grouping_field': summary.get('grouping_field', 'louvain')},
                messages=('Select one or more groups from the accepted cCRE landscape.',)), bindings=args)
        if value is not None:
            try:
                _selection(args['clusters'], [row['cluster'] for row in value['result']['summary']['clusters']])
            except ValueError as exc:
                raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', str(exc)) from exc
    if lineage is None or not any(included(args.get(key)) for key in ANALYSIS_CHOICES):
        return args
    inherited = {} if value is None else value['provenance'].get('resources', {})
    for answer in context.answers.values():
        args.update(answer.get('parameter_change', {}))
    if not any(included(args.get(key)) for key in ANALYSIS_CHOICES):
        return args
    catalog = library().entries()
    for role in (*ROLES, *(['relationship'] if included(args.get('homology_analysis')) else [])):
        field = 'gene_relationship_id' if role == 'relationship' else role + '_annotation_id'
        options = [entry for entry in catalog if _matches_resource(entry, role, lineage['species'])]
        if field not in args and role in inherited:
            args[field] = inherited[role]['id']
        if not options:
            if role == 'relationship':
                details = dict(kind='gene_relationship', species=lineage['species']['anchor']['species'],
                               partner_species=lineage['species']['partner']['species'])
                message = 'Upload a versioned gene relationship TSV for ' + details['species'] + ' and ' + details['partner_species'] + '.'
            else:
                species = lineage['species'][role]
                details = dict(kind='gene_annotation', species=species['species'], assembly=species['assembly'])
                message = f"Upload a reusable GTF or GFF for {details['species']} ({details['assembly']})."
            if tool == LANDSCAPE:
                skip = dict(handle='composition_only', label='Continue with clustering and composition',
                            parameter_change={'promoter_analysis': False})
            else:
                skip = dict(handle='pairs_only', label='Continue with cCRE pairing',
                            parameter_change={'gene_association': 'omit', 'homology_analysis': 'omit'})
            raise ScientificInputRequired(ScientificInputRequirement(field, field, 'resource',
                applicability={'reference_upload': details}, messages=(message,), offers=(skip,)), bindings=args)
        if args.get(field) is None and len(options) == 1:
            args[field] = options[0]['id']
        if args.get(field) not in {row['id'] for row in options}:
            offers = tuple(dict(handle=row['id'], value=row['id'], argument=field,
                                label=row['label'] + ' · ' + row['version']) for row in options)
            raise ScientificInputRequired(ScientificInputRequirement(field, field, 'resource',
                offers=offers, messages=('Select a compatible versioned scientific resource.',)), bindings=args)
    return args
