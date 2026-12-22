"""Evaluate fixed cell predictions against an explicitly selected reference."""
from pathlib import Path

from agent.schemas.orchestration import _serialize
from agent.schemas.verification_authority import digest
from agent.tools._file_identity import pins as file_pins, snapshots, unchanged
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
CORRELATION_TITLES = {
    'cell_corr': 'Cell-wise Pearson correlations',
    'feature_corr': 'cCRE-wise Pearson correlations',
    'cell_type_corr': 'Pearson correlations with measured cell-type means',
}
for metric, title in CORRELATION_TITLES.items():
    name = metric.replace('_', '-')
    DELIVERY_FILES[name + '.tsv'] = (title + ' detail', 'text/tab-separated-values; charset=utf-8')
    DELIVERY_FILES[name + '.png'] = (title, 'image/png')
    DELIVERY_FILES[name + '.svg'] = (title + ' (vector figure)', 'image/svg+xml')

# Display order shared by historical inline and independent evaluations.
RESPONSE_FIT_TITLES = {
    'r2_all': 'Mean accessibility · fitted R² · all cCREs',
    'r2_top1000': 'Mean accessibility · fitted R² · top 1,000 DA cCREs',
    'change_r2_all': 'Mean change · fitted R² · all cCREs',
    'change_r2_top1000': 'Mean change · fitted R² · top 1,000 DA cCREs',
    'wasserstein_top1000': 'Wasserstein distance · top 1,000 DA cCREs',
}
OSP_FIGURES = {
    'osp-fitting.png': 'Fitted mean accessibility across cCREs',
    'osp-change-fitting.png': 'Fitted accessibility change relative to measured resting cells',
    'osp-direction.png': 'Direction accuracy at measured differential cCREs',
    'osp-states.png': 'Joint UMAP of Query resting and predicted cells with measured stimulated cells',
}
DELIVERY_FILES.update({name: (title, 'image/png') for name, title in OSP_FIGURES.items()})
DELIVERY_FILES['da_ccres.tsv.gz'] = ('Measured differential cCREs and predicted changes', 'application/gzip')
PT_ORIGINAL_FIGURES = {
    'pt-means.png': 'Predicted and measured mean accessibility at measured DA cCREs',
    'pt-direction.png': 'Direction accuracy by measured accessibility change',
    'pt-changes.png': 'Measured and predicted accessibility changes',
}
PT_FIGURES = {
    **PT_ORIGINAL_FIGURES,
    'pt-pcc.png': 'Pearson correlation per perturbation on the top 1,000 measured DA cCREs',
    'pt-direction-boxplots.png': 'Direction accuracy across perturbations by requested cCRE count',
}
DELIVERY_FILES.update({name: (title, 'image/png') for name, title in PT_FIGURES.items()})
DELIVERY_FILES['pt-comparisons.tsv'] = ('Population PCC and directional hits by perturbation', 'text/tab-separated-values')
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
    *((metric.replace('_', '-') + '.png', metric) for metric in CORRELATION_TITLES),
    *((name, Path(name).stem) for name in (*PT_FIGURES, *OSP_FIGURES)),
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
        if value.get('response_model') == 'OSP':
            files = ['metrics.json', 'osp-fitting.png', 'osp-change-fitting.png']
            if value['has_measured_da']:
                files.append('da_ccres.tsv.gz')
            if value['has_direction']:
                files.append('osp-direction.png')
            if value['has_states']:
                files.append('osp-states.png')
            return tuple(files)
        figures = PT_FIGURES if value.get('has_comparisons') else PT_ORIGINAL_FIGURES
        return ('metrics.json', *(('pt-comparisons.tsv',) if value.get('has_comparisons') else ()),
                *(('pt-da.tsv.gz', *figures) if value['has_measured_da'] else ()))
    if value['result']['evaluation'] == 'imputation' and 'imputation_metrics' in value:
        metrics = tuple(value['imputation_metrics'])
        if metrics not in (tuple(CORRELATION_TITLES)[:2], tuple(CORRELATION_TITLES)):
            raise ValueError('Invalid imputation metric publication')
        return ('metrics.json', *(metric.replace('_', '-') + suffix
                  for metric in metrics for suffix in ('.tsv', '.png', '.svg')))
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
    if arguments.get('evaluation') in ('imputation', 'perturbation_response') and arguments.get('reference_model_resource_id'):
        from .cell_representation import researcher_resource
        if researcher_resource(arguments, 'reference_model_resource_id', context) is None:
            arguments = dict(arguments)
            del arguments['reference_model_resource_id']
    if arguments.get('evaluation') == 'imputation':
        import h5py
        from anndata.io import read_elem
        from agent.tools._file_identity import checked_file
        from agent.orchestration.scientific_inputs import ScientificInputRequirement, ScientificInputRequired
        from .cell_representation import _prepare_measurement
        from .peak_h5ad import inspect, metadata_item

        source = context.existing(arguments.get('reference_path'))
        predicted = context.existing(arguments.get('input_path'))
        if source is None or predicted is None:
            return arguments
        path = checked_file(source.path, source.sha256)
        result = dict(arguments)
        with h5py.File(checked_file(predicted.path, predicted.sha256), 'r') as handle:
            keys = tuple('uns/imputation/' + name for name in ('source_sha256', 'model_resource', 'assembly'))
            keys = tuple(name for name in keys if metadata_item(handle, name) is not None)
            inspect(handle, require_matrix=False, metadata_paths=keys)
            provenance = {name.rsplit('/', 1)[-1]: read_elem(handle[name]) for name in keys}
        checked_file(predicted.path, predicted.sha256)
        if source.sha256 != provenance.get('source_sha256'):
            result = _prepare_measurement(arguments, context, result, native_tfidf=True,
                input_key='reference_path', measurement_key='reference_matrix_semantics')
            with h5py.File(path, 'r') as handle:
                assembly = metadata_item(handle, 'uns/assembly')
                resource = metadata_item(handle, 'uns/model_resource')
                supplied_tfidf = (result.get('reference_matrix_semantics') == 'native_tfidf'
                                  and resource is not None and read_elem(resource) == provenance.get('model_resource'))
            if assembly is None and not supplied_tfidf and not result.get('reference_assembly'):
                declared = context.coordinate_context(arguments['reference_path']).get('assembly')
                if declared:
                    result['reference_assembly'] = declared
                elif expected := provenance.get('assembly'):
                    raise ScientificInputRequired(ScientificInputRequirement('reference_assembly', 'reference_assembly',
                        'scalar', choices=(expected,), messages=('Identify the assembly of the measured reference.',)),
                        bindings=result)
        label = _reference_label(path, arguments.get('reference_label'), context=context, arguments=result)
        checked_file(path, source.sha256)
        return dict(result, reference_label=label) if label else result
    if arguments.get('evaluation') != 'perturbation_response':
        return arguments
    return prepare_response_reference(arguments, context)


def prepare_response_reference(arguments, context, *, projection=False):
    from agent.orchestration.scientific_inputs import ScientificInputRequirement, ScientificInputRequired
    import h5py
    from anndata.io import read_elem

    source = context.existing(arguments.get('reference_path'))
    arguments = dict(arguments)
    osp = _prepare_response_contrast(arguments, context, source, projection=projection)
    column = arguments.get('reference_label')
    choices = ()
    if source is not None:
        before = snapshots([source.path])
        with h5py.File(source.path) as handle:
            obs = handle['obs']
            if column in tuple(obs.attrs['column-order']):
                if osp or not projection:
                    labels = read_elem(obs[column])
                    choices = tuple(sorted({v for v in labels if isinstance(v, str) and v.strip()}))
            else:
                column = None
                choices = tuple(obs.attrs['column-order'])
        unchanged(before)
    if not column:
        raise ScientificInputRequired(ScientificInputRequirement('reference_label', 'reference_label',
            'scalar', choices=choices, messages=('Select the measured condition column.',)), bindings=arguments)
    roles = [] if projection else [('control_label', 'control')]
    if osp:
        roles.append(('stimulated_label', 'stimulated'))
    missing = [ScientificInputRequirement(key, key, 'scalar', choices=choices,
                messages=(f'Select the measured {role} condition.',))
               for key, role in roles if not arguments.get(key) or choices and arguments[key] not in choices]
    if osp and not projection and not missing and arguments['control_label'] == arguments['stimulated_label']:
        missing.append(ScientificInputRequirement('stimulated_label', 'stimulated_label', 'scalar',
            choices=tuple(value for value in choices if value != arguments['control_label']),
            messages=('Select a stimulated condition distinct from the resting condition.',)))
    if missing:
        raise ScientificInputRequired(*missing, bindings=arguments)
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


def _prepare_response_contrast(arguments, context, source, *, projection=False):
    """Inherit a contrast only when the measured operand is the original Query."""
    import h5py
    from anndata.io import read_elem
    from agent.tools._file_identity import checked_file
    from .cell_representation import DEFAULT_OT_ITERATIONS, OSP_PREDICT, OSP_MEASUREMENT
    from .peak_h5ad import metadata_item, inspect
    from agent.schemas import PriorOutputRef, StepOutputRef
    operand = arguments.get('input_path')
    original = False
    osp = False
    if isinstance(operand, StepOutputRef) and operand.step_id in context.selected:
        producer, declaration = context.selected[operand.step_id]
        osp = producer == OSP_PREDICT
        original = osp and declaration.get('input_path') == arguments.get('reference_path')
        if original:
            from .cell_representation import MODEL_SOURCE, OWNERS
            training = {}
            model = declaration.get('trained_model_path')
            if isinstance(model, StepOutputRef):
                training = context.selected[model.step_id][1]
            elif model is not None:
                selected = context.existing(model)
                if selected:
                    training = OWNERS[MODEL_SOURCE[producer]].load(selected.path, selected.sha256)[0]['training']
            declaration = dict(declaration, input_measurement=declaration.get('matrix_semantics'),
                condition_column=declaration.get('condition_column') or training.get('condition_column'),
                **{'query_'+key: declaration.get('query_'+key) or training.get(key)
                   for key in ('resting_label','stimulated_label')})
    elif isinstance(operand, PriorOutputRef):
        from .cell_representation import PT_PREDICT, OWNERS
        from agent.orchestration.prior_outputs import validate_binding
        if operand.binding.tool_name == PT_PREDICT and source and context.observe_existing:
            prediction = validate_binding(operand.binding, registry=context.registry)
            saved, _ = OWNERS[PT_PREDICT].load(prediction.result['manifest_path'],
                                                operand.binding.manifest_sha256)
            info = saved['provenance']
            if info['source_sha256'] == source.sha256:
                arguments.setdefault('reference_assembly', info['assembly'])
                if info.get('input_measurement'):
                    arguments.setdefault('reference_matrix_semantics', info['input_measurement'])
                if info.get('condition_column') and info.get('control_label'):
                    if arguments.setdefault('reference_label', info['condition_column']) == info['condition_column'] and not projection:
                        arguments.setdefault('control_label', info['control_label'])
        osp = operand.binding.tool_name == OSP_PREDICT
        if osp and context.observe_existing:
            # The verified manifest already owns this metadata. Avoid scanning
            # the full decoder matrix again just to ask about the contrast.
            from .cell_representation import OWNERS
            prediction = validate_binding(operand.binding, registry=context.registry)
            manifest = prediction.result['manifest_path']
            saved, _ = OWNERS[OSP_PREDICT].load(manifest, operand.binding.manifest_sha256)
            declaration = saved['provenance']
            original = source is not None and source.sha256 == declaration['source_sha256']
    elif operand is not None and (prediction := context.existing(operand)):
        with h5py.File(checked_file(prediction.path, prediction.sha256)) as h:
            key = 'uns/matrix_semantics'
            if metadata_item(h, key) is not None:
                inspect(h, require_matrix=False, metadata_paths=(key,))
                osp = read_elem(h[key]) == OSP_MEASUREMENT
            if osp:
                fields = ('source_sha256', 'input_measurement', 'assembly', 'condition_column',
                          'query_resting_label', 'query_stimulated_label')
                keys = {k: 'uns/osp_prediction/' + k for k in fields}
                keys = {k: v for k, v in keys.items() if metadata_item(h, v) is not None}
                inspect(h, require_matrix=False, metadata_paths=tuple(keys.values()))
                declaration = {k: read_elem(h[v]) for k, v in keys.items()}
                original = source is not None and source.sha256 == declaration['source_sha256']
        checked_file(prediction.path, prediction.sha256)
    if osp:
        if not projection:
            arguments.setdefault('ot_max_iterations', DEFAULT_OT_ITERATIONS)
        if original:
            for key, field in (('reference_label','condition_column'), ('reference_assembly','assembly'),
                               ('reference_matrix_semantics','input_measurement')):
                if declaration.get(field):
                    arguments.setdefault(key, declaration[field])
            if arguments.get('reference_label') == declaration.get('condition_column'):
                for role, key in [('resting','control_label'), ('stimulated','stimulated_label')]:
                    if projection and role == 'resting':
                        continue
                    if value := declaration.get('query_'+role+'_label'):
                        arguments.setdefault(key, value)
    return osp


def _reference_label(path, requested, *, context=None, arguments=None):
    import h5py
    from .categorical import cell_label_fields, fields, has_field, selected_observations

    if requested and has_field(path, requested):
        return requested
    names = fields(path)
    suitable = cell_label_fields(path, names)
    with h5py.File(path, 'r') as handle:
        frame = selected_observations(handle, suitable)
    options = tuple(name for name in suitable
                    if any(isinstance(value, str) and value.strip() for value in frame[name]))
    if requested is None and len(options) <= 1:
        return next(iter(options), None)
    if context is None:
        raise ValueError('Select the measured reference cell-type field.')
    from agent.orchestration.scientific_inputs import ScientificInputRequirement, ScientificInputRequired
    raise ScientificInputRequired(ScientificInputRequirement('reference_label', 'reference_label',
        'scalar', choices=options or tuple(names), dependencies=('source:bytes',),
        messages=('Select the measured reference cell-type field.',)), bindings=arguments)


def evaluate_cell_predictions(input_path, reference_path=None, *, output_dir, evaluation, reference_label=None,
                              prediction_label=None, prediction_method=None, reference_model_resource_id=None, control_label=None,
                              stimulated_label=None, ot_max_iterations=None, visualize_states=None,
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
    reference = reference[rows, cols]
    if label and all(isinstance(value, str) and value.strip() for value in reference.obs[label]):
        metrics = compute_imputation_correlations(reference, predicted, cell_type_key=label, return_summary=False)
    else:
        actual, estimated = get_matrix(reference), get_matrix(predicted)
        metrics = dict(cell_corr=rowwise_pearson(actual, estimated),
                       feature_corr=rowwise_pearson(actual.T, estimated.T))
        if label:
            from epizoo.metrics.correlations import compute_cell_type_correlation
            labels = reference.obs[label].to_numpy()
            labeled = np.asarray([isinstance(value, str) and bool(value.strip()) for value in labels])
            if labeled.any():
                values = np.full(predicted.n_obs, np.nan, dtype=np.float32)
                values[labeled] = compute_cell_type_correlation(
                    x_true=actual[labeled], x_imputed=estimated[labeled], cell_types=labels[labeled])
                metrics['cell_type_corr'] = values
    if figure_dir is not None:
        from agent.tools.models.scientific_figures import correlations
        import pandas as pd
        correlations(metrics, figure_dir, CORRELATION_TITLES)
        for metric, values in metrics.items():
            feature = metric == 'feature_corr'
            identity = 'ccre_id' if feature else 'cell_id'
            frame = pd.DataFrame({identity: predicted.var_names if feature else predicted.obs_names,
                                  'pearson_r': values})
            if metric == 'cell_type_corr':
                frame['reference_cell_type'] = reference.obs[label].to_numpy()
            frame.to_csv(figure_dir / (metric.replace('_', '-') + '.tsv'), sep='\t', index=False, na_rep='NA')

    def summary(values):
        defined = values[np.isfinite(values)]
        quantiles = np.quantile(defined, [0, .25, .5, .75, 1]).tolist() if defined.size else [None] * 5
        return dict(evaluated=int(values.size), defined=int(defined.size), undefined=int(values.size-defined.size),
                    mean=float(defined.mean(dtype=np.float64)) if defined.size else None,
                    **dict(zip(('min', 'q1', 'median', 'q3', 'max'), quantiles)))

    return dict(coverage, n_features=predicted.n_vars, reference_features=coverage_features,
                **{key: summary(values) for key, values in metrics.items()})


def prepare_pt_reference(predicted, reference, args, checksum, catalog):
    return _prepare_native_reference(predicted, reference, args, checksum, catalog, pt=True)


def _prepare_native_reference(predicted, reference, args, checksum, catalog, *, pt=False):
    import anndata as ad
    import numpy as np
    from scipy import sparse
    from agent.tools._file_identity import checked_file
    from agent.tools.data.model_ccre_matrix import MEASUREMENTS, measured_input

    from .cell_representation import OSP_MEASUREMENT
    osp = predicted.uns.get('matrix_semantics') == OSP_MEASUREMENT
    provenance = predicted.uns.get('osp_prediction' if osp else 'pt_prediction' if pt else 'imputation', {})
    original = not pt and checksum == provenance.get('source_sha256')
    resource_id = provenance.get('model_resource')
    explicit = args.get('reference_model_resource_id')
    if explicit and resource_id and explicit != resource_id:
        raise ValueError('Selected preprocessing resource differs from prediction')
    recorded = reference.uns.get('matrix_semantics')
    declared = args.get('reference_matrix_semantics')
    if recorded == 'unspecified_retained_measurement':
        recorded = None
    if recorded and declared and recorded != declared:
        raise ValueError('Declared measurement conflicts with the reference')
    measurement = recorded or declared or (provenance.get('input_measurement') if original else None)
    expected_assembly = 'hg38' if pt else provenance.get('assembly')
    assembly = reference.uns.get('assembly', args.get('reference_assembly'))
    if assembly is None and (original or not pt and measurement == 'native_tfidf'
                             and reference.uns.get('model_resource') == resource_id):
        assembly = expected_assembly
    if not assembly or assembly != expected_assembly or args.get('reference_assembly', assembly) != assembly:
        raise ValueError('Measured reference assembly must match the prediction')
    if pt and measurement == 'native_tfidf':
        reference.uns.update(matrix_semantics=measurement, assembly=assembly)
        return reference, dict(route='supplied_native_tfidf', source_sha256=checksum), {}
    if measurement is not None and measurement not in (*MEASUREMENTS, 'native_tfidf'):
        raise ValueError('Select measured accessibility or native TF-IDF')

    entry = catalog.get(resource_id or explicit)
    resource = entry['resource']
    method, species = ('epiagent', 'human') if pt else (provenance.get('method'), provenance.get('species'))
    if (entry['kind'] != 'representation_model' or method not in ('epiagent', 'epizoo')
            or (resource['method'], resource['species'], resource['assembly']) != (method, species, assembly)):
        raise ValueError('Measured reference preprocessing must match the prediction model, species and assembly')
    roles = ('frequency', 'vocabulary', 'filter') if method == 'epizoo' else ('frequency', 'vocabulary')
    bindings = {role: resource['files'][role] for role in roles}
    pins = {}
    for role, item in bindings.items():
        key = role + '_sha256'
        expected = (predicted.uns if pt else provenance).get(key)
        if (expected is not None or pt) and item['sha256'] != expected:
            raise ValueError(f'Prediction and reference preprocessing differ for {role}')
        checked_file(item['path'], item['sha256'])
        pins[item['path']] = item['sha256']
    preprocessing = {role + '_sha256': item['sha256'] for role, item in bindings.items()}

    if measurement == 'native_tfidf':
        if osp:
            from agent.tools.data.model_ccre_matrix import _vocabulary
            if (reference.uns.get('model_resource', entry['id']) != entry['id']
                    or any(reference.uns.get(key, expected) != expected for key, expected in preprocessing.items())
                    or reference.uns.get('preprocessing', 'epiagent.preprocessing.global_TFIDF') != 'epiagent.preprocessing.global_TFIDF'
                    or not np.issubdtype(reference.X.dtype, np.floating)
                    or not predicted.var_names.equals(_vocabulary(bindings['vocabulary']['path'])[1])):
                raise ValueError('Native TF-IDF differs from the OSP preprocessing identity')
            frequency_confirmed = 'frequency_sha256' in reference.uns
            reference.uns.update(matrix_semantics=measurement, assembly=assembly)
            return reference, dict(route='supplied_native_tfidf', source_sha256=checksum, model_resource=entry['id'],
                frequency_confirmed=frequency_confirmed, **preprocessing), pins
        if (recorded != 'native_tfidf' or reference.uns.get('model_resource') != entry['id']
                or any(reference.uns.get(key, expected) != expected for key, expected in preprocessing.items())):
            raise ValueError('Select native TF-IDF with matching recorded preprocessing')
        if reference.isbacked:
            reference = reference.to_memory()
        values = reference.X
        values = values.data if sparse.issparse(values) else values
        if values is None or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError('Measured native TF-IDF must be finite and nonnegative')
        return reference, dict(route='supplied_native_tfidf', source_sha256=checksum,
                               model_resource=entry['id'], **preprocessing), pins

    matrix, route, path, pin = measured_input(args['reference_path'], checksum, bindings['vocabulary'],
        context=current(), assembly=assembly, reference_assembly=resource['assembly'], declared_measurement=measurement)
    counts = sparse.csr_matrix(matrix.X, dtype=np.float32)
    if not np.isfinite(counts.data).all() or (counts.data < 0).any():
        raise ValueError('Measured accessibility must be finite and nonnegative')
    counts = ad.AnnData(counts, obs=matrix.obs, var=matrix.var)
    if method == 'epiagent':
        from agent.tools.models.epiagent import native_tfidf
        full = native_tfidf(counts, bindings['frequency']['path'])
        transform = 'epiagent.preprocessing.global_TFIDF'
    else:
        from agent.tools.models import epizoo
        tfidf, resources = epizoo.prepare_tfidf(counts, epizoo._normalize_species(species), bindings)
        full = ad.AnnData(tfidf, obs=counts.obs, var=counts.var.iloc[resources.filter_indices])
        transform = 'epizoo.data.processing.compute_tfidf'
    full.uns.update(assembly=assembly, matrix_semantics='native_tfidf', model_resource=entry['id'], **preprocessing)
    prepared = dict(route=route, transform=transform, canonical_features=matrix.n_vars,
        native_features=full.n_vars, source_sha256=checksum, measured_source_sha256=pin, model_resource=entry['id'],
        **preprocessing)
    measurement = 'fragment_counts' if route == 'fragment_overlap_counts' else measurement
    if measurement is not None:
        prepared['input_measurement'] = measurement
    return full, prepared, {**pins, path: pin}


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
    sources = file_pins(paths)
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
            pinned = file_pins([resource['path']])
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
    manifest = dict(arguments=args,result=output,sources=sources,files=file_pins(root.iterdir()),
        contract=CONTRACT,profile=publication.profile,execution_identity=execution_identity,native_completion='succeeded')
    if classification:
        manifest['has_umap'] = 'umap' in scores
    if args['evaluation'] == 'imputation':
        manifest['imputation_metrics'] = [metric for metric in CORRELATION_TITLES if metric in scores]
    if scores.get('response_model') == 'OSP':
        manifest.update(response_model='OSP', has_measured_da=(root/'da_ccres.tsv.gz').exists(),
                        has_direction=(root/'osp-direction.png').exists(), has_states=(root/'osp-states.png').exists())
    elif backed:
        manifest['has_comparisons'] = (root/'pt-comparisons.tsv').exists()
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
        reference = ad.read_h5ad(args['reference_path'], backed='r')
        files.callback(reference.file.close)
        checksum = next(row['sha256'] for row in sources if row['path'] == args['reference_path'])
        from .sequence_prediction import library
        catalog = library()
        if not backed and current() is not None:
            path = args['input_path']
            accepted = [item['record'] for item in current().accepted.values()
                        if item['record']['artifact_contract'] == 'imputed_accessibility.v1'
                        and any(pin['path'] == path for pin in item['record']['files'])]
            if accepted:
                source = next(pin for pin in sources if pin['path'] == path)
                if not all(source in item['files'] for item in accepted):
                    raise ValueError('Reconstructed reference operand changed after acceptance')
                pins = {pin['path']: pin['sha256'] for item in accepted for pin in item['historical_sources']}
                model = catalog.get(predicted.uns['imputation']['model_resource'])['resource']
                for role in ('vocabulary', 'frequency', *(['filter'] if model['method'] == 'epizoo' else [])):
                    resource = model['files'][role]
                    if pins.get(resource['path']) != resource['sha256']:
                        raise ValueError(f'Accepted imputation used different {role} preprocessing')
        from .cell_representation import OSP_MEASUREMENT
        if backed and predicted.uns.get('matrix_semantics') == OSP_MEASUREMENT:
            from .response_evaluation import evaluate_osp
            from agent.tools.training_progress import phase
            phase('preparing_data')
            reference, preparation, pins = _prepare_native_reference(predicted, reference, args, checksum, catalog)
            pins.update((row['path'], row['sha256']) for row in sources)
            scores = evaluate_osp(predicted, reference, args, root, preparation, pins)
            phase('verifying_publication')
        elif backed:
            from .perturbation_panel import hgnc_resource, vocabulary
            from .response_evaluation import evaluate_populations
            expected = predicted.uns.get('pt_prediction', {}).get('hgnc_sha256')
            hgnc = hgnc_resource(catalog, expected=expected)
            reference, preparation, pins = prepare_pt_reference(predicted, reference, args, checksum, catalog)
            pins[hgnc['path']] = hgnc['sha256']
            scores = evaluate_populations(predicted, reference, args, root, vocab=vocabulary(hgnc['path']))
            if not (root/'pt-comparisons.tsv').exists():
                import pandas as pd
                from .pt_comparisons import comparison_table
                comparison_table(scores, pd.DataFrame()).to_csv(root/'pt-comparisons.tsv', sep='\t', index=False)
            scores.update(reference_preparation=preparation, hgnc_sha256=hgnc['sha256'],
                          vocabulary_sha256=reference.uns['vocabulary_sha256'],
                          frequency_sha256=reference.uns['frequency_sha256'])
        else:
            label = _reference_label(args['reference_path'], args.get('reference_label'))
            reference, preparation, pins = _prepare_native_reference(predicted, reference, args, checksum, catalog)
            scores = evaluate(predicted, reference, dict(args, reference_label=label), figure_dir=root)
            scores['reference_preparation'] = preparation
            if label:
                scores['reference_label'] = label
        sources = sorted([*sources, *file_pins(set(pins) - paths)], key=lambda row: row['path'])
        if any(row['path'] in pins and pins[row['path']] != row['sha256'] for row in sources):
            raise ValueError('Evaluation reference resource changed')
        return scores, predicted.n_obs, sources
