"""Evaluate fixed cell predictions against an explicitly selected reference."""
from pathlib import Path

from agent.schemas.orchestration import _serialize
from agent.schemas.verification_authority import digest
from agent.tools._file_identity import file_closure, snapshots, unchanged
from agent.tools._native_process import call
from agent.tools.data.authority_context import current
from .native_publication import NativePublication
from .sequence_prediction import write

TOOL = 'evaluate_cell_predictions'
KIND = 'cell_prediction_evaluation'
CONTRACT = KIND+'.v1'
VERIFIER = dict(id='agent.'+KIND, compatibility_version='1')
DELIVERY_FILES = {'metrics.json': ('Evaluation metrics and coverage','application/json')}
DELIVERY_FILES['correlations.png'] = ('Pearson correlation distributions', 'image/png')
PT_FIGURES = {
    'pt-means.png': 'Predicted and measured mean accessibility at measured DA cCREs',
    'pt-direction.png': 'Direction accuracy by measured accessibility change',
    'pt-changes.png': 'Measured and predicted accessibility changes',
}
DELIVERY_FILES.update({name: (title, 'image/png') for name, title in PT_FIGURES.items()})
DELIVERY_FILES['pt-da.tsv.gz'] = ('Measured and predicted changes by cCRE', 'application/gzip')
CLASSIFICATION_TABLES = {
    'per-class.tsv': 'Per-class classification metrics',
    'confusion-counts.tsv': 'Confusion matrix counts',
    'confusion-reference-normalized.tsv': 'Reference-normalized confusion matrix',
}
CLASSIFICATION_FIGURES = {
    'confusion.png': 'Classification confusion matrix',
    'confusion-reference-normalized.png': 'Reference-normalized confusion matrix',
    'per-class.png': 'Per-class precision, recall and F1',
    'composition.png': 'Reference and predicted label composition',
    'sankey.png': 'Aligned categorical label flows',
    'umap-comparison.png': 'Reference and predicted labels on shared UMAP coordinates',
}
FIGURES = (
    ('confusion.png', 'classification_confusion'),
    ('confusion-reference-normalized.png', 'classification_confusion_normalized'),
    ('per-class.png', 'classification_per_class'),
    ('composition.png', 'classification_composition'),
    ('sankey.png', 'categorical_sankey'),
    ('umap-comparison.png', 'classification_umap'),
    ('correlations.png', 'imputation_correlations'),
    *((name, Path(name).stem) for name in PT_FIGURES),
)
SANKEY_FILES = ('sankey.png', 'sankey.tsv', 'sankey.json')
CLASSIFICATION_PROFILE = digest([KIND, 4])
DELIVERY_FILES.update({name: (title, 'image/png') for name, title in CLASSIFICATION_FIGURES.items()})
DELIVERY_FILES.update({name: (title, 'text/tab-separated-values; charset=utf-8')
    for name, title in {**CLASSIFICATION_TABLES, **{'standardized-' + name: 'Standardized ' + title
        for name, title in CLASSIFICATION_TABLES.items()}, 'cell-comparison.tsv': 'Cell-aligned label comparison',
        'label-mappings.tsv': 'Scoped biological identity mappings', 'sankey.tsv': 'Exact categorical flow counts'}.items()})
DELIVERY_FILES['sankey.json'] = ('Ordered stages and categorical flow evidence', 'application/json')
DELIVERY_FILES['sankey.svg'] = ('Label correspondence (vector figure)', 'image/svg+xml')


def evaluation_files(value):
    if value['result']['evaluation'] == 'perturbation_response':
        if value['has_measured_da']:
            return ('metrics.json', 'pt-da.tsv.gz', *PT_FIGURES)
        return ('metrics.json',)
    if value['profile']==digest([KIND,1]):
        return ('metrics.json',)
    vector = ('sankey.svg',) if any(Path(pin['path']).name == 'sankey.svg' for pin in value.get('files', ())) else ()
    if value['result']['evaluation'] == 'label_correspondence':
        return ('metrics.json', *SANKEY_FILES, *vector)
    if value['result']['evaluation'] == 'classification' and value['profile'] in (CLASSIFICATION_PROFILE, digest([KIND, 3])):
        args = value['arguments']
        files = ['metrics.json', *CLASSIFICATION_TABLES, 'cell-comparison.tsv',
                 'confusion.png', 'confusion-reference-normalized.png', 'per-class.png']
        if args.get('classification_mode', 'original') != 'original':
            files += ['label-mappings.tsv', *('standardized-' + name for name in CLASSIFICATION_TABLES)]
        if value['profile'] == CLASSIFICATION_PROFILE:
            files += ['composition.png', *SANKEY_FILES, *vector]
            if value['has_umap']:
                files.append('umap-comparison.png')
        else:
            files.extend(_historical_classification_figures(args))
        return tuple(files)
    return ('metrics.json','confusion.png' if value['result']['evaluation']=='classification' else 'correlations.png')


def _historical_classification_figures(args):
    # Profile 3 recorded explicit figure selections. Preserve its saved closure.
    selected = args.get('classification_figure')
    figures = args.get('classification_figures', ())
    extra = {'composition': ('composition.png',), 'sankey': SANKEY_FILES, 'umap': ('umap-comparison.png',)}
    if isinstance(figures, str):
        figures = () if selected and figures not in extra else (figures,)
    return tuple(name for figure in dict.fromkeys((*figures, *([selected] if selected else [])))
                 for name in extra[figure])


FACT_FIELDS = ('evaluation','n_cells')
RESULT_FIELDS = dict(status=(str,), evaluation=(str,), n_cells=(int,), manifest_path=(str,), manifest_sha256=(str,),
                     metrics_path=(str,), metrics_sha256=(str,))
publication = NativePublication(tool=TOOL,kind=KIND,contract=CONTRACT,profile=CLASSIFICATION_PROFILE,
    historical_profiles=tuple(digest([KIND, version]) for version in (1, 2, 3)),
    verifier=VERIFIER, files=evaluation_files, arguments=_serialize,outputs={'metrics':'metrics.json'})
arguments, load, result, verify_result = _serialize, publication.load, publication.result, publication.verify_result


def prepare_operation(arguments, context):
    if arguments.get('evaluation') == 'classification' and arguments.get('input_path') is not None:
        from .annotation_evaluation import resolve_fields
        return resolve_fields(arguments, context)
    if arguments.get('evaluation') == 'label_correspondence' and 'label_stages' in arguments:
        from .categorical_flow import prepare_stages
        return prepare_stages(arguments, context)
    # PT derives preprocessing from the prediction in prepare_pt_reference.
    # Imputation still requires independent provenance for measured native TF-IDF.
    if arguments.get('evaluation') in ('imputation', 'perturbation_response') and arguments.get('reference_model_resource_id'):
        from .cell_representation import researcher_resource
        if researcher_resource(arguments, 'reference_model_resource_id', context) is None:
            arguments = dict(arguments)
            del arguments['reference_model_resource_id']
    if arguments.get('evaluation') != 'perturbation_response':
        return arguments
    from agent.orchestration.scientific_inputs import ScientificInputRequirement, ScientificInputRequired
    import h5py
    from anndata.io import read_elem
    from agent.tools._file_identity import checked_file

    source = context.existing(arguments.get('reference_path'))
    column = arguments.get('reference_label')
    choices = ()
    if source is not None:
        checked_file(source.path, source.sha256)
        with h5py.File(source.path) as handle:
            obs = handle['obs']
            if column in tuple(obs.attrs['column-order']):
                labels = read_elem(obs[column])
                choices = tuple(sorted({v for v in labels if isinstance(v, str) and v.strip()}))
            else:
                column = None
                choices = tuple(obs.attrs['column-order'])
        checked_file(source.path, source.sha256)
    if not column:
        raise ScientificInputRequired(ScientificInputRequirement('reference_label', 'reference_label',
            'scalar', choices=choices, messages=('Select the measured condition column.',)), bindings=arguments)
    if not arguments.get('control_label') or choices and arguments['control_label'] not in choices:
        raise ScientificInputRequired(ScientificInputRequirement('control_label', 'control_label',
            'scalar', choices=choices, messages=('Select the measured control condition.',)), bindings=arguments)
    from .cell_representation import _prepare_measurement
    result = _prepare_measurement(arguments, context, dict(arguments), native_tfidf=True,
                                  input_key='reference_path', measurement_key='reference_matrix_semantics')
    if source is not None and not result.get('reference_assembly'):
        with h5py.File(source.path) as handle:
            if 'uns/assembly' not in handle:
                raise ScientificInputRequired(ScientificInputRequirement('reference_assembly', 'reference_assembly',
                    'scalar', choices=('hg38',), messages=('Identify the assembly of the measured reference.',)),
                    bindings=result)
    return result


def evaluate_cell_predictions(input_path, reference_path=None, *, output_dir, evaluation, reference_label=None,
                              prediction_label=None, reference_model_resource_id=None, control_label=None,
                              context_column=None, reference_matrix_semantics=None, reference_assembly=None,
                              classification_mode=None, label_mappings=None, incompatible_pairs=None,
                              prediction_cell_id_column=None, reference_cell_id_column=None,
                              prediction_status_column=None, reference_status_column=None,
                              prediction_abstentions=None, reference_abstentions=None,
                              prediction_abstention_statuses=None, reference_abstention_statuses=None,
                              umap_slot=None, coordinates_path=None, label_stages=None, stage_sources=None):
    values = locals().copy()
    return execute({key: value for key, value in values.items() if value is not None})


def execute(values, execution_identity=None):
    args = _serialize(values)
    return call('cell_prediction_evaluation',dict(values=args,execution_identity=execution_identity),
                lambda: _execute(args,execution_identity))


def evaluate(predicted, reference, args, *, figure_dir=None):
    if args['evaluation'] == 'perturbation_response':
        from .response_evaluation import evaluate_populations
        return evaluate_populations(predicted, reference, args, figure_dir)
    import numpy as np
    from epizoo.metrics.correlations import compute_imputation_correlations, get_matrix, rowwise_pearson
    from .categorical import matching_positions
    rows = matching_positions(predicted.obs_names, reference.obs_names)
    label = args.get('reference_label')
    coverage = dict(n_cells=predicted.n_obs, reference_cells=reference.n_obs)
    if args['evaluation'] == 'classification':
        from .annotation_evaluation import evaluate_frames
        return evaluate_frames(dict(prediction=predicted.obs, reference=reference.obs.iloc[rows]),
            dict(prediction=None, reference=None), args, reference.n_obs, figure_dir)[0]
    if args['evaluation'] != 'imputation':
        raise ValueError('Choose classification or imputation evaluation')
    provenance = predicted.uns.get('imputation',{})
    if predicted.uns.get('matrix_semantics') != 'imputed_tfidf' or not provenance.get('model_resource'):
        raise ValueError('Select a reconstructed TF-IDF result with model provenance')
    # A reference-specific declaration can identify the exact preprocessing resource.
    # Any contradictory recorded declaration prevails over a supplied claim.
    recorded = reference.uns.get('model_resource')
    explicit = args.get('reference_model_resource_id')
    if (recorded and explicit and recorded != explicit or
            (recorded or explicit) != provenance['model_resource'] or
            reference.uns.get('matrix_semantics') != 'native_tfidf' or
            reference.uns.get('assembly',provenance['assembly']) != provenance['assembly']):
        raise ValueError('Select reference native TF-IDF with matching model preprocessing and assembly')
    coverage_features = reference.n_vars
    cols = matching_positions(predicted.var_names, reference.var_names, axis='feature')
    reference = reference[rows,cols]
    if label:
        if not all(isinstance(v,str) and v.strip() for v in reference.obs[label]):
            raise ValueError('Cell type profiles require complete cell type labels')
        metrics = compute_imputation_correlations(reference,predicted,cell_type_key=label,return_summary=False)
    else:
        actual, estimated = get_matrix(reference), get_matrix(predicted)
        metrics = dict(cell_corr=rowwise_pearson(actual,estimated),feature_corr=rowwise_pearson(actual.T,estimated.T))
    if figure_dir is not None:
        from agent.tools.models.scientific_figures import correlations
        correlations(metrics,figure_dir)
    def summary(values):
        defined = values[np.isfinite(values)]
        return dict(evaluated=int(values.size), defined=int(defined.size), undefined=int(values.size-defined.size),
                    mean=float(defined.mean()) if defined.size else None, median=float(np.median(defined)) if defined.size else None)
    return dict(coverage,n_features=predicted.n_vars,reference_features=coverage_features,
                **{key:summary(values) for key,values in metrics.items()})


def prepare_pt_reference(predicted, reference, args, checksum, catalog):
    import anndata as ad
    import numpy as np
    from scipy import sparse
    from epiagent.preprocessing import global_TFIDF
    from agent.tools._file_identity import checked_file
    from agent.tools.data.model_ccre_matrix import MEASUREMENTS, measured_input

    recorded = reference.uns.get('matrix_semantics')
    declared = args.get('reference_matrix_semantics')
    if recorded == 'unspecified_retained_measurement':
        recorded = None
    if recorded and declared and recorded != declared:
        raise ValueError('Declared measurement conflicts with the reference')
    measurement = recorded or declared
    assembly = reference.uns.get('assembly', args.get('reference_assembly'))
    if assembly != 'hg38' or args.get('reference_assembly', assembly) != assembly:
        raise ValueError('PT reference assembly must match hg38')
    resource_id = predicted.uns.get('pt_prediction', {}).get('model_resource')
    explicit = args.get('reference_model_resource_id')
    if explicit and resource_id and explicit != resource_id:
        raise ValueError('Selected preprocessing resource differs from prediction')
    if measurement == 'native_tfidf':
        reference.uns.update(matrix_semantics=measurement, assembly=assembly)
        return reference, dict(route='supplied_native_tfidf', source_sha256=checksum), {}
    if measurement is not None and measurement not in MEASUREMENTS:
        raise ValueError('Select measured accessibility or native TF-IDF')
    entry = catalog.get(resource_id or explicit)
    resource = entry['resource']
    if entry['kind'] != 'representation_model' or (resource['method'], resource['species']) != ('epiagent', 'human'):
        raise ValueError('Raw PT evaluation requires human EpiAgent preprocessing')
    bindings = {role: resource['files'][role] for role in ('frequency', 'vocabulary')}
    pins = {}
    for role, item in bindings.items():
        if item['sha256'] != predicted.uns.get(role+'_sha256'):
            raise ValueError(f'Prediction and reference preprocessing differ for {role}')
        checked_file(item['path'], item['sha256'])
        pins[item['path']] = item['sha256']
    matrix, route, path, pin = measured_input(args['reference_path'], checksum, bindings['vocabulary'],
        context=current(), assembly=assembly, reference_assembly=resource['assembly'], declared_measurement=measurement,
        in_memory_counts=True)
    counts = sparse.csr_matrix(matrix.X, dtype=np.float32)
    if not np.isfinite(counts.data).all() or (counts.data < 0).any():
        raise ValueError('Measured accessibility must be finite and nonnegative')
    full = global_TFIDF(ad.AnnData(counts, obs=matrix.obs, var=matrix.var),
                        np.load(bindings['frequency']['path'], allow_pickle=False))
    full.X = full.X.tocsr()
    full.uns.update(assembly=assembly, matrix_semantics='native_tfidf',
                    **{role+'_sha256': item['sha256'] for role, item in bindings.items()})
    provenance = dict(route=route, transform='epiagent.preprocessing.global_TFIDF',
        canonical_features=full.n_vars, source_sha256=checksum, measured_source_sha256=pin,
        model_resource=entry['id'])
    measurement = 'fragment_counts' if route == 'fragment_overlap_counts' else measurement
    if measurement is not None:
        provenance['input_measurement'] = measurement
    return full, provenance, {**pins, path: pin}


def _execute(args, execution_identity):
    root = Path(args['output_dir'])
    root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):
        raise ValueError('Evaluation requires an empty result directory')
    classification = args['evaluation'] == 'classification'
    paths = {args['input_path'], args.get('reference_path') or args['input_path']}
    correspondence = args['evaluation'] == 'label_correspondence'
    stages = args.get('stage_sources', {}) if correspondence else {}
    paths.update(source['path'] for source in stages.values())
    if classification and args.get('coordinates_path'):
        paths.add(args['coordinates_path'])
    before = snapshots(paths)
    sources = file_closure(paths)
    if stages:
        checksums = {pin['path']: pin['sha256'] for pin in sources}
        if any(checksums[source['path']] != source['sha256'] for source in stages.values()):
            raise ValueError('Selected categorical stage source changed.')
    backed = 'r' if args['evaluation'] == 'perturbation_response' else None
    if classification:
        from .annotation_evaluation import aligned_observations, evaluate_frames, resolve_fields
        resolved = resolve_fields(args)
        data, roles, reference_cells = aligned_observations(resolved)
        scores, resource = evaluate_frames(data, roles, resolved, reference_cells, root,
            source_pins={pin['path']: pin for pin in sources})
        if resource is not None and resource['path'] not in paths:
            pinned = file_closure([resource['path']])
            if pinned[0]['sha256'] != resource['sha256']:
                raise ValueError('Evaluation identity reference changed')
            sources = sorted([*sources, *pinned], key=lambda row: row['path'])
        n_cells = scores['n_cells']
    elif correspondence:
        from .categorical_flow import aligned_sankey
        flow = aligned_sankey(args, sources, root)
        n_cells = flow['n_cells']
        scores = dict(n_cells=n_cells, n_stages=len(flow['stages']))
    else:
        scores, n_cells, sources = _evaluate_matrices(args, root, sources, paths, backed)
    write(root/'metrics.json',scores)
    output = dict(status='success',evaluation=args['evaluation'],n_cells=n_cells)
    manifest = dict(arguments=args,result=output,sources=sources,files=file_closure(root.iterdir()),
        contract=CONTRACT,profile=publication.profile,execution_identity=execution_identity,native_completion='succeeded')
    if classification:
        manifest['has_umap'] = 'umap' in scores
    if backed:
        manifest['has_measured_da'] = (root/'pt-da.tsv.gz').exists()
    unchanged(before)
    path = root/'manifest.json'
    checksum = write(path,manifest)
    if current() is not None:
        current().register_execution(KIND,root,execution_identity)
    return publication.verify_publication(path,expected_sha256=checksum)


def _evaluate_matrices(args, root, sources, paths, backed):
    import anndata as ad
    from contextlib import ExitStack
    with ExitStack() as files:
        predicted = ad.read_h5ad(args['input_path'], backed=backed)
        if backed:
            files.callback(predicted.file.close)
        reference = ad.read_h5ad(args['reference_path'], backed=backed)
        if backed:
            files.callback(reference.file.close)
        if backed:
            from .perturbation_panel import hgnc_resource, vocabulary
            from .sequence_prediction import library
            from .response_evaluation import evaluate_populations
            catalog = library()
            hgnc = hgnc_resource(catalog)
            expected = predicted.uns.get('pt_prediction', {}).get('hgnc_sha256')
            if expected and expected != hgnc['sha256']:
                raise ValueError('Prediction and measured gene vocabularies differ')
            checksum = next(row['sha256'] for row in sources if row['path'] == args['reference_path'])
            reference, preparation, pins = prepare_pt_reference(predicted, reference, args, checksum, catalog)
            pins[hgnc['path']] = hgnc['sha256']
            scores = evaluate_populations(predicted, reference, args, root, vocab=vocabulary(hgnc['path']))
            sources = sorted([*sources, *file_closure(set(pins) - paths)], key=lambda row: row['path'])
            if any(row['path'] in pins and pins[row['path']] != row['sha256'] for row in sources):
                raise ValueError('PT evaluation resource changed')
            scores.update(reference_preparation=preparation, hgnc_sha256=hgnc['sha256'],
                          vocabulary_sha256=reference.uns['vocabulary_sha256'],
                          frequency_sha256=reference.uns['frequency_sha256'])
        else:
            scores = evaluate(predicted, reference, args, figure_dir=root)
        return scores, predicted.n_obs, sources
