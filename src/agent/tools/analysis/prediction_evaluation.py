"""Evaluate fixed cell predictions against an explicitly selected reference."""
from pathlib import Path

from agent.schemas.orchestration import _serialize
from agent.schemas.verification_authority import digest
from agent.tools._file_identity import pins as file_pins, snapshots, unchanged
from agent.tools._native_process import call
from agent.tools.data.authority_context import current
from .figure_fonts import optional_plot
from .native_publication import NativePublication, accepted_sources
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

SUMMARY_FIGURES = {
    'probability.png': 'Maximum predicted class probability',
    'signal-distributions.png': 'Measured and reconstructed TF-IDF distributions',
    'pt-signal.png': 'Predicted accessibility distributions',
    'pt-change.png': 'Accessibility changes from input controls',
    'osp-signal.png': 'Predicted stimulation signal',
    'osp-change.png': 'Predicted accessibility change',
    'response-overview.png': 'Descriptive changes from measured input cells',
}
CHANGE_TABLES = {'change-summary.tsv': 'Descriptive changes by condition',
                 'largest-changes.tsv': 'Largest positive and negative changes'}
DELIVERY_FILES.update({name: (title, 'image/png') for name, title in SUMMARY_FIGURES.items()})
DELIVERY_FILES.update({name: (title, 'text/tab-separated-values') for name, title in CHANGE_TABLES.items()})
DELIVERY_FILES['changes.tsv.gz'] = ('Predicted mean TF-IDF change by cCRE', 'application/gzip')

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
DELIVERY_FILES['osp-means.tsv.gz'] = ('Predicted, resting and observed means on the full decoder axis', 'application/gzip')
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
    *((name, Path(name).stem) for name in (*PT_FIGURES, *OSP_FIGURES, *SUMMARY_FIGURES)),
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


DELIVERY_FILES.update({
    'probability.tsv': ('Maximum probability per cell', 'text/tab-separated-values'),
    'signal-distributions.tsv': ('Common bin edges and counts including zeros', 'text/tab-separated-values'),
    'means.tsv.gz': ('Predicted mean TF-IDF by cCRE', 'application/gzip'),
    'states.h5ad': ('Joint response coordinates', 'application/x-hdf5'),
    'layout.h5ad': ('Shared label comparison coordinates', 'application/x-hdf5'),
    'state.png': ('Joint response UMAP by state', 'image/png'),
    'condition.png': ('Joint response UMAP by condition', 'image/png'),
})
FIGURES += (('state.png', 'response_state'), ('condition.png', 'response_condition'))


def evaluation_files(value):
    expected = _evaluation_files(value)
    if value.get('profile') != publication.profile:
        return expected
    mode = value['result']['evaluation']
    required = [name for name in expected if not name.endswith(('.png', '.svg'))]
    if mode == 'class_probability':
        required.append('probability.tsv')
    if mode == 'imputation_distribution':
        required.append('signal-distributions.tsv')
    if mode == 'response_summary' and not value['arguments'].get('reference_path'):
        required.append('means.tsv.gz')
    if value['arguments'].get('plot', True):
        optional = set(expected)
        if value['arguments'].get('plot_umap', True):
            if mode == 'perturbation_response':
                optional.update(('states.h5ad', 'state.png', 'condition.png'))
            if mode == 'classification':
                optional.add('layout.h5ad')
        published = {Path(pin['path']).name for pin in value['files']}
        required.extend(optional.intersection(published).difference(required))
    return required


def _evaluation_files(value):
    mode = value['result']['evaluation']
    if mode == 'class_probability':
        return ('metrics.json', 'probability.png')
    if mode == 'imputation_distribution':
        return ('metrics.json', 'signal-distributions.png')
    if mode == 'response_summary':
        prefix = value['response_model'].lower()
        changes = (prefix+'-change.png', 'response-overview.png', *CHANGE_TABLES, 'changes.tsv.gz')
        return ('metrics.json', prefix+'-signal.png', *(changes if value['arguments'].get('reference_path') else ()))
    if mode == 'perturbation_response':
        if value.get('response_model') == 'OSP':
            files = ['metrics.json', 'osp-fitting.png', 'osp-change-fitting.png']
            if value.get('has_means'):
                files.append('osp-means.tsv.gz')
            if value['has_measured_da']:
                files.append('da_ccres.tsv.gz')
            if value['has_direction']:
                files.append('osp-direction.png')
            if value.get('has_states'):
                files.append('osp-states.png')
            return tuple(files)
        figures = PT_FIGURES if value.get('has_comparisons') else PT_ORIGINAL_FIGURES
        return ('metrics.json', *(('pt-comparisons.tsv',) if value.get('has_comparisons') else ()),
                *(('pt-da.tsv.gz', *figures) if value['has_measured_da'] else ()))
    if mode == 'imputation' and 'imputation_metrics' in value:
        metrics = tuple(value['imputation_metrics'])
        if metrics not in (tuple(CORRELATION_TITLES)[:2], tuple(CORRELATION_TITLES)):
            raise ValueError('Invalid imputation metric publication')
        return ('metrics.json', *(metric.replace('_', '-') + suffix
                  for metric in metrics for suffix in ('.tsv', '.png', '.svg')))
    if value['profile']==digest([KIND,1]):
        return ('metrics.json',)
    vector = ('sankey.svg',) if any(Path(pin['path']).name == 'sankey.svg' for pin in value.get('files', ())) else ()
    if mode == 'label_correspondence':
        return ('metrics.json', *SANKEY_FILES, *vector)
    if mode == 'classification' and value['profile'] in (publication.profile, CLASSIFICATION_PROFILE, digest([KIND, 3])):
        args = value['arguments']
        files = ['metrics.json', *CLASSIFICATION_TABLES, 'cell-comparison.tsv',
                 'confusion.png', 'confusion-reference-normalized.png', 'per-class.png']
        if args.get('classification_mode', 'original') != 'original':
            files += ['label-mappings.tsv', *('standardized-' + name for name in CLASSIFICATION_TABLES)]
        if value['profile'] != digest([KIND, 3]):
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
publication = NativePublication(tool=TOOL,kind=KIND,contract=CONTRACT,profile=digest([KIND, 5]),
    historical_profiles=tuple(digest([KIND, version]) for version in (1, 2, 3, 4)),
    verifier=VERIFIER, files=evaluation_files, arguments=_serialize,outputs={'metrics':'metrics.json'})
arguments, load, result, verify_result = _serialize, publication.load, publication.result, publication.verify_result


def prepare_operation(arguments, context):
    if arguments.get('evaluation') == 'classification' and arguments.get('input_path') is not None:
        from .annotation_evaluation import resolve_fields
        return resolve_fields(arguments, context)
    if arguments.get('evaluation') == 'label_correspondence' and 'label_stages' in arguments:
        from .categorical_flow import prepare_stages
        return prepare_stages(arguments, context)
    if arguments.get('evaluation') in ('imputation', 'imputation_distribution', 'response_summary', 'perturbation_response') and arguments.get('reference_model_resource_id'):
        from .cell_representation import researcher_resource
        if researcher_resource(arguments, 'reference_model_resource_id', context) is None:
            arguments = dict(arguments)
            del arguments['reference_model_resource_id']
    if arguments.get('evaluation') == 'response_summary' and arguments.get('reference_path'):
        from .cell_representation import _prepare_measurement
        return _prepare_measurement(arguments, context, dict(arguments), native_tfidf=True,
            input_key='reference_path', measurement_key='reference_matrix_semantics')
    if arguments.get('evaluation') in ('imputation', 'imputation_distribution'):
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
            keys = ('uns/imputation/source_sha256', 'uns/imputation/assembly')
            keys = tuple(name for name in keys if metadata_item(handle, name) is not None)
            inspect(handle, require_matrix=False, metadata_paths=keys)
            provenance = {name.rsplit('/', 1)[-1]: read_elem(handle[name]) for name in keys}
        checked_file(predicted.path, predicted.sha256)
        if source.sha256 != provenance.get('source_sha256'):
            result = _prepare_measurement(arguments, context, result, native_tfidf=True,
                input_key='reference_path', measurement_key='reference_matrix_semantics')
            with h5py.File(path, 'r') as handle:
                assembly = metadata_item(handle, 'uns/assembly')
                supplied_tfidf = (result.get('reference_matrix_semantics') == 'native_tfidf' and any(
                    metadata_item(handle, 'uns/' + key) is not None
                    for key in ('vocabulary_sha256', 'resources/vocabulary/sha256', 'model_resource')))
            if assembly is None and not supplied_tfidf and not result.get('reference_assembly'):
                declared = context.coordinate_context(arguments['reference_path']).get('assembly')
                if declared:
                    result['reference_assembly'] = declared
                elif expected := provenance.get('assembly'):
                    raise ScientificInputRequired(ScientificInputRequirement('reference_assembly', 'reference_assembly',
                        'scalar', choices=(expected,), messages=('Identify the assembly of the measured reference.',)),
                        bindings=result)
        if arguments['evaluation'] == 'imputation_distribution':
            return result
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
            original = source is not None and source.sha256 == declaration.get('source_sha256')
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
                original = source is not None and source.sha256 == declaration.get('source_sha256')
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


def _reference_label(path, requested, *, context=None, arguments=None, frame=None):
    import h5py
    from .categorical import cell_label_fields, fields, has_field, selected_observations
    from contextlib import nullcontext

    if requested and has_field(path, requested):
        return requested
    with (nullcontext(path) if isinstance(path, h5py.File) else h5py.File(path)) as handle:
        names = fields(handle)
        suitable = cell_label_fields(handle, names)
        if frame is None:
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
                              prediction_label=None, prediction_method=None, probability_slot=None,
                              query_role=None, label_correspondence=None, reference_model_resource_id=None, control_label=None,
                              stimulated_label=None, ot_max_iterations=None,
                              context_column=None, reference_matrix_semantics=None, reference_assembly=None,
                              classification_mode=None, label_mappings=None, incompatible_pairs=None,
                              prediction_cell_id_column=None, reference_cell_id_column=None,
                              prediction_status_column=None, reference_status_column=None,
                              prediction_abstentions=None, reference_abstentions=None,
                              prediction_abstention_statuses=None, reference_abstention_statuses=None,
                              umap_slot=None, coordinates_path=None, label_stages=None, stage_sources=None,
                              plot=True, plot_umap=True, umap_seed=None, use_rep=None, neighbors_key=None):
    values = locals().copy()
    return execute({key: value for key, value in values.items() if value is not None})


def execute(values, execution_identity=None):
    args = _serialize(values)
    return call('cell_prediction_evaluation',dict(values=args,execution_identity=execution_identity),
                lambda: _execute(args,execution_identity))


def evaluate(predicted, reference, args, *, figure_dir=None):
    import numpy as np
    from .categorical import matching_positions
    rows = matching_positions(predicted.obs_names, reference.obs_names)
    label = args.get('reference_label')
    coverage = dict(n_cells=predicted.n_obs, reference_cells=reference.n_obs)
    from .model_inputs import same_scale
    provenance = predicted.uns.get('imputation',{})
    if predicted.uns.get('matrix_semantics') != 'imputed_tfidf':
        raise ValueError('Select reconstructed TF-IDF signals')
    recorded = reference.uns.get('model_resource')
    explicit = args.get('reference_model_resource_id')
    from .sequence_reference import assembly_labels_match
    assembly = provenance.get('assembly', predicted.uns.get('assembly'))
    if (not assembly or not assembly_labels_match((reference.uns.get('assembly', assembly), assembly))
            or reference.uns.get('matrix_semantics') != 'native_tfidf'
            or not (same_scale(provenance, reference.uns) or
                    (recorded or explicit) and (recorded or explicit) == provenance.get('model_resource'))):
        raise ValueError('Select reference native TF-IDF with matching model preprocessing and assembly')
    from .response_evaluation import _measured
    coverage_features = reference.n_vars
    cols = matching_positions(predicted.var_names, reference.var_names, axis='feature')
    reference = _measured(reference, rows, cols, predicted.var_names, label=label)
    if args['evaluation'] == 'imputation_distribution':
        from agent.tools.models.scientific_figures import imputation
        imputation(reference.X, predicted.X, figure_dir, plot=args.get('plot', True))
        return dict(coverage, n_features=predicted.n_vars, reference_features=coverage_features)
    metrics = _correlations(reference, predicted, label)
    if figure_dir is not None:
        from agent.tools.models.scientific_figures import table_figure, save
        import pandas as pd
        for metric, values in metrics.items():
            feature = metric == 'feature_corr'
            identity = 'ccre_id' if feature else 'cell_id'
            frame = pd.DataFrame({identity: predicted.var_names if feature else predicted.obs_names,
                                  'pearson_r': values})
            if metric == 'cell_type_corr':
                frame['reference_cell_type'] = reference.obs[label].to_numpy()
            stem = metric.replace('_', '-')
            frame.to_csv(figure_dir / (stem + '.tsv'), sep='\t', index=False, na_rep='NA')
            if args.get('plot', True):
                with optional_plot(figure_dir):
                    fig = table_figure(stem, frame)
                    for suffix in ('.png', '.svg'):
                        save(fig, figure_dir, stem + suffix)

    def summary(values):
        defined = values[np.isfinite(values)]
        quantiles = np.quantile(defined, [0, .25, .5, .75, 1]).tolist() if defined.size else [None] * 5
        return dict(evaluated=int(values.size), defined=int(defined.size), undefined=int(values.size-defined.size),
                    mean=float(defined.mean(dtype=np.float64)) if defined.size else None,
                    **dict(zip(('min', 'q1', 'median', 'q3', 'max'), quantiles)))

    return dict(coverage, n_features=predicted.n_vars, reference_features=coverage_features,
                **{key: summary(values) for key, values in metrics.items()})


def _correlations(reference, predicted, label):
    """Use EpiZoo's Pearson kernel on complete profiles in bounded blocks."""
    import numpy as np
    from scipy import sparse
    from epizoo.metrics.correlations import rowwise_pearson

    actual, estimated = reference.X, predicted.X

    def dense(block):
        return block.toarray() if sparse.issparse(block) else block

    def blocks(count, width):
        step = max(1, 1_000_000 // width)
        for start in range(0, count, step):
            yield slice(start, start + step)

    n, m = predicted.shape
    # Keep a single bounded block for both orientations on small decoders.
    if n * m <= 1_000_000:
        estimated = estimated[:]
    cells, features = np.empty(n, dtype='f4'), np.empty(m, dtype='f4')
    metrics = dict(cell_corr=cells, feature_corr=features)
    groups = [(None, None)]
    if label:
        labels = reference.obs[label]
        groups = labels.groupby(labels, observed=True, sort=False, dropna=False).indices.items()
        grouped = np.full(n, np.nan, dtype='f4')
    for name, ids in groups:
        mean = None
        if isinstance(name, str) and name.strip():
            mean = np.asarray(actual[ids].sum(axis=0, dtype='f4')).ravel() / len(ids)
            metrics['cell_type_corr'] = grouped
        for rows in blocks(n if ids is None else len(ids), m):
            idx = rows if ids is None else ids[rows]
            values = dense(estimated[idx])
            cells[idx] = rowwise_pearson(dense(actual[idx]), values)
            if mean is not None:
                grouped[idx] = rowwise_pearson(values, np.broadcast_to(mean, values.shape))
    columns = actual.tocsc() if sparse.issparse(actual) else actual
    for cols in blocks(m, n):
        features[cols] = rowwise_pearson(dense(columns[:, cols]).T, dense(estimated[:, cols]).T)
    return metrics


def _prepare_native_reference(predicted, reference, args, checksum, catalog=None, *, pt=False):
    import anndata as ad
    import numpy as np
    from scipy import sparse
    from agent.tools._file_identity import checked_file
    from agent.tools.data.model_ccre_matrix import MEASUREMENTS, measured_input

    from .cell_representation import OSP_MEASUREMENT
    osp = predicted.uns.get('matrix_semantics') == OSP_MEASUREMENT
    provenance = predicted.uns.get('osp_prediction' if osp else 'pt_prediction' if pt else 'imputation', {})
    from .model_inputs import preprocessing_identity, matching_preprocessing_files, pinned_preprocessing, same_scale
    identity = predicted.uns if pt else provenance
    identity.update(preprocessing_identity(predicted.uns, provenance))
    reference.uns.update(preprocessing_identity(reference.uns))
    original = checksum == provenance.get('source_sha256')
    resource_id = provenance.get('model_resource')
    explicit = args.get('reference_model_resource_id')
    recorded = reference.uns.get('matrix_semantics')
    declared = args.get('reference_matrix_semantics')
    if recorded == 'unspecified_retained_measurement':
        recorded = None
    if recorded and declared and recorded != declared:
        raise ValueError('Declared measurement conflicts with the reference')
    measurement = recorded or declared or (provenance.get('input_measurement') if original else None)
    from .sequence_reference import assembly_labels_match
    from agent.tools.data.scatac_reference import species_match
    expected_assembly = 'hg38' if pt or osp else provenance.get('assembly', predicted.uns.get('assembly'))
    species = 'human' if pt or osp else provenance.get('species', predicted.uns.get('species'))
    if species and any('species' in d.uns and not species_match(species, d.uns['species'])
                       for d in (predicted, reference)):
        raise ValueError('Measured reference species must match the prediction')
    assembly = reference.uns.get('assembly', args.get('reference_assembly'))
    matched = not pt and measurement == 'native_tfidf' and same_scale(identity, reference.uns)
    if assembly is None and (original or not pt and measurement == 'native_tfidf' and (
            matched or resource_id and reference.uns.get('model_resource') == resource_id)):
        assembly = expected_assembly
    if not assembly or not expected_assembly or not assembly_labels_match((
            assembly, expected_assembly, args.get('reference_assembly', assembly),
            predicted.uns.get('assembly',expected_assembly), provenance.get('assembly',expected_assembly))):
        raise ValueError('Measured reference assembly must match the prediction')
    assembly = expected_assembly
    if measurement == 'native_tfidf':
        if osp and (reference.uns.get('preprocessing', 'epiagent.preprocessing.global_TFIDF') != 'epiagent.preprocessing.global_TFIDF'
                    or not np.issubdtype(reference.X.dtype, np.floating)):
            raise ValueError('Native TF-IDF differs from the OSP preprocessing identity')
        reference.uns.update(matrix_semantics=measurement, assembly=assembly)
        prepared = dict(route='supplied_native_tfidf', source_sha256=checksum)
        if not explicit and pt:
            return reference, prepared, {}
        if not explicit and matched:
            prepared.update(frequency_confirmed=True, **{k: provenance[k] for k in
                ('frequency_sha256','vocabulary_sha256','filter_sha256') if k in provenance})
            return reference, prepared, {}
    elif measurement is not None and measurement not in MEASUREMENTS:
        raise ValueError('Select measured accessibility or native TF-IDF')

    from .sequence_prediction import library
    pinned = pinned_preprocessing(identity)
    if not pinned and (pt or explicit and resource_id and explicit != resource_id):
        raise ValueError('Selected preprocessing resource differs from prediction or lacks a shared identity')
    entry = (catalog or library()).get(explicit or resource_id)
    resource = entry['resource']
    method = 'epiagent' if pt or osp else provenance.get('method')
    if (entry['kind'] != 'representation_model' or method not in ('epiagent', 'epizoo')
            or resource['method'] != method or not species_match(species, resource['species'])
            or not assembly_labels_match((resource['assembly'], assembly))):
        raise ValueError('Measured reference preprocessing must match the prediction model, species and assembly')
    roles = ('frequency', 'vocabulary', 'filter') if method == 'epizoo' else ('frequency', 'vocabulary')
    bindings = {role: resource['files'][role] for role in roles}
    if not matching_preprocessing_files(identity, bindings):
        raise ValueError('Prediction and reference preprocessing differ')
    history = None
    if not osp and not pinned:
        history = accepted_sources(args['input_path'], 'imputed_accessibility.v1')
    pins = {}
    for role, item in bindings.items():
        if history is not None and history.get(item['path']) != item['sha256']:
            raise ValueError(f'Accepted imputation used different {role} preprocessing')
        if measurement != 'native_tfidf' or osp and role == 'vocabulary':
            checked_file(item['path'], item['sha256'])
            pins[item['path']] = item['sha256']
    preprocessing = {role + '_sha256': item['sha256'] for role, item in bindings.items()}

    if measurement == 'native_tfidf':
        if pt:
            return reference, prepared, {}
        if (not same_scale(preprocessing, reference.uns)
                and reference.uns.get('model_resource', entry['id'] if osp else None) != entry['id']):
            raise ValueError('Select native TF-IDF with matching recorded preprocessing')
        if osp:
            from agent.tools.data.model_ccre_matrix import _vocabulary
            if not predicted.var_names.equals(_vocabulary(bindings['vocabulary']['path'])[1]):
                raise ValueError('Native TF-IDF differs from the OSP preprocessing identity')
            prepared['frequency_confirmed'] = 'frequency_sha256' in reference.uns
        elif recorded != 'native_tfidf':
            raise ValueError('Select recorded native TF-IDF')
        return reference, dict(prepared, model_resource=entry['id'], **preprocessing), pins

    matrix, route, path, pin = measured_input(args['reference_path'], checksum, bindings['vocabulary'],
        context=current(), assembly=resource['assembly'], reference_assembly=resource['assembly'],
        declared_measurement=measurement, original=reference)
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
    if (args['evaluation'] in ('classification', 'perturbation_response') and args.get('plot', True)
            and args.get('plot_umap', True) and args.get('coordinates_path')):
        paths.add(args['coordinates_path'])
    before = snapshots(paths)
    sources = file_pins(paths)
    if stages:
        checksums = {pin['path']: pin['sha256'] for pin in sources}
        if any(checksums[source['path']] != source['sha256'] for source in stages.values()):
            raise ValueError('Selected categorical stage source changed.')
    mode = args['evaluation']
    if mode == 'class_probability':
        from agent.tools.models.scientific_figures import probability
        scores = probability(args['input_path'], args.get('probability_slot'), root, plot=args.get('plot', True))
        n_cells = scores['n_cells']
    elif classification:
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
        scores, n_cells, sources = _evaluate_matrices(args, root, sources, paths)
    write(root/'metrics.json',scores)
    output = dict(status='success',evaluation=args['evaluation'],n_cells=n_cells)
    manifest = dict(arguments=args,result=output,sources=sources,files=file_pins(root.iterdir()),
        contract=CONTRACT,profile=publication.profile,execution_identity=execution_identity,native_completion='succeeded')
    if classification:
        manifest['has_umap'] = 'umap' in scores
    if args['evaluation'] == 'imputation':
        manifest['imputation_metrics'] = [metric for metric in CORRELATION_TITLES if metric in scores]
    if mode == 'response_summary':
        manifest['response_model'] = scores['response_model']
    elif scores.get('response_model') == 'OSP':
        manifest.update(response_model='OSP', has_means=True, has_measured_da=(root/'da_ccres.tsv.gz').exists(),
                        has_direction=any(row['combined'] is not None for row in scores['direction_accuracy'].values()))
    elif mode == 'perturbation_response':
        manifest['has_comparisons'] = (root/'pt-comparisons.tsv').exists()
        manifest['has_measured_da'] = (root/'pt-da.tsv.gz').exists()
    unchanged(before)
    path = root/'manifest.json'
    checksum = write(path,manifest)
    if current() is not None:
        current().register_execution(KIND,root,execution_identity)
    return publication.verify_publication(path,expected_sha256=checksum)


def _signals(handle):
    """Keep X backed and skip unrelated embeddings, graphs, layers and raw matrices."""
    import anndata as ad
    from anndata.io import read_elem
    from .peak_h5ad import inspect, metadata_item
    keys = [k for k in ('obs', 'var', 'uns', 'X') if metadata_item(handle, k) is not None]
    inspect(handle, require_matrix=False, metadata_paths=keys, storage_only=True)
    return ad.AnnData(filename=handle, **{k: read_elem(handle[k]) for k in keys if k != 'X'})


def _evaluate_matrices(args, root, sources, paths):
    import h5py
    from contextlib import ExitStack
    with ExitStack() as files:
        mode = args['evaluation']
        response = mode in ('perturbation_response', 'response_summary')
        handle = files.enter_context(h5py.File(args['input_path']))
        predicted = _signals(handle)
        semantics = predicted.uns.get('matrix_semantics')
        if response and semantics not in ('pt_predicted_tfidf','osp_predicted_tfidf'):
            raise ValueError('Select PT or OSP response predictions.')
        if not response and semantics != 'imputed_tfidf':
            raise ValueError('Select reconstructed TF-IDF signals')
        pt = semantics == 'pt_predicted_tfidf'
        reference = preparation = None
        pins = {}
        if args.get('reference_path'):
            measured = files.enter_context(h5py.File(args['reference_path']))
            reference = _signals(measured)
            checksum = next(row['sha256'] for row in sources if row['path'] == args['reference_path'])
            reference, preparation, pins = _prepare_native_reference(predicted, reference, args, checksum, pt=pt)
        if mode == 'response_summary':
            from agent.tools.models.response_summary import summarize
            scores = summarize(predicted, reference, args, root, preparation)
        elif response and not pt:
            from .response_evaluation import evaluate_osp
            from agent.tools.training_progress import phase
            phase('preparing_data')
            scores = evaluate_osp(predicted, reference, args, root, preparation)
            phase('verifying_publication')
        elif pt:
            from .sequence_prediction import library
            from .perturbation_panel import hgnc_resource, vocabulary
            from .response_evaluation import evaluate_populations
            expected = predicted.uns.get('pt_prediction', {}).get('hgnc_sha256')
            hgnc = hgnc_resource(library(), expected=expected)
            pins[hgnc['path']] = hgnc['sha256']
            scores = evaluate_populations(predicted, reference, args, root, vocab=vocabulary(hgnc['path']))
            scores.update(reference_preparation=preparation, hgnc_sha256=hgnc['sha256'],
                          vocabulary_sha256=reference.uns['vocabulary_sha256'],
                          frequency_sha256=reference.uns['frequency_sha256'])
        else:
            label = args.get('reference_label') if mode == 'imputation' else None
            if mode == 'imputation' and not label:
                label = _reference_label(measured, None, frame=reference.obs)
            scores = evaluate(predicted, reference, dict(args, reference_label=label), figure_dir=root)
            scores['reference_preparation'] = preparation
            if label:
                scores['reference_label'] = label
        if mode == 'perturbation_response' and args.get('plot', True) and args.get('plot_umap', True):
            from . import response_projection as projection
            checksum = next(row['sha256'] for row in sources if row['path'] == args['input_path'])
            with optional_plot(root):
                projection.evaluation_layout(handle, predicted, pt, checksum, args, root)
        sources = sorted([*sources, *file_pins(set(pins) - paths)], key=lambda row: row['path'])
        if any(row['path'] in pins and pins[row['path']] != row['sha256'] for row in sources):
            raise ValueError('Evaluation reference resource changed')
        return scores, predicted.n_obs, sources
