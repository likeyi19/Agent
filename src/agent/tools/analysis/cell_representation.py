"""Coordinate model-native cell representation learning and its scientific publication."""
import inspect
from dataclasses import asdict
from functools import partial
from itertools import product
from pathlib import Path
import re
from types import SimpleNamespace

from agent.schemas.orchestration import _serialize
from agent.schemas.verification_authority import digest
from agent.tools._file_identity import pins as file_pins, snapshots, unchanged
from agent.tools._native_process import call
from agent.tools.data.model_ccre_matrix import MEASUREMENTS, prepared_count_like
from agent.tools.data.authority_context import current
from agent.tools.data.scatac_reference import canonical_species, species_match
from . import perturbation_panel, model_inputs
from . import cancer_context as cancer, cross_species_cells as cross, knockout_study as ko, species_model as species_models
from .native_publication import NativePublication
from .sequence_prediction import library, write
from .sequence_reference import assembly_labels_match


EMBED = 'extract_cell_embeddings'
TRAIN = 'fine_tune_foundation_model'
CLASSIFIER = 'train_cell_type_classifier'
PREDICT = 'predict_cell_types'
DI = 'train_imputation_model'
IMPUTE = 'impute_accessibility'
RDI = 'integrate_reference_data'
RDI_TRAIN = 'train_rdi_model'
RDI_INFER = 'infer_reference_embeddings'
RDI_REFERENCES = (RDI, RDI_TRAIN, RDI_INFER)
QDM = 'map_query_data'
OSP_TRAIN = 'train_osp_model'
OSP_PREDICT = 'predict_osp_response'
PT_TRAIN = 'train_pt_model'
PT_DECLARATIONS = ('held_out_genes', 'supervision')
PT_PREDICT = 'predict_pt_response'
PROJECT = 'project_response_umap'
OT_TOOLS = (OSP_TRAIN, PT_TRAIN, RDI, RDI_TRAIN, ko.REFERENCE, ko.EVALUATE)
OSP_MEASUREMENT = 'osp_predicted_tfidf'
DEFAULT_OT_ITERATIONS = 2_000_000
HUMAN_ONLY = (*ko.TOOLS, PT_TRAIN, PT_PREDICT, RDI, RDI_TRAIN, RDI_INFER, QDM, OSP_TRAIN, OSP_PREDICT)
DIRECT_TRAINERS = {TRAIN, CLASSIFIER, DI}
CHECKPOINT_CONTROLS = {'steps', 'extra_steps', 'resume_checkpoint', 'warm_start', 'checkpoint_step', 'checkpoint_selection'}
TRAINERS = DIRECT_TRAINERS | {PT_TRAIN, RDI, RDI_TRAIN, OSP_TRAIN}
# Inputs consumed only by model initialization, except when the initial model
# also supplies the representations used for matching.
MODEL_ARGUMENTS = {'weights_path', 'weights_sha256', 'model_config_path', 'model_config_sha256',
                   'model_labels', 'num_attention_heads', 'use_flash_attn', 'from_backbone',
                   'trained_model_path', 'trained_model_sha256', 'auxiliary_path', 'auxiliary_sha256',
                   'decoder_path', 'decoder_sha256'}
MODEL_SOURCE = {**dict.fromkeys(ko.TOOLS, TRAIN), **{t:t for t in TRAINERS}, PT_PREDICT: PT_TRAIN, OSP_PREDICT: OSP_TRAIN, QDM: RDI, RDI_INFER: RDI_TRAIN, EMBED: TRAIN, PREDICT: CLASSIFIER, IMPUTE: DI}
KINDS = {RDI_TRAIN:'epiagent_rdi_model', RDI_INFER:'epiagent_reference_embeddings', PROJECT:'response_umap', **cross.KINDS, **species_models.KINDS,ko.REFERENCE:'epiagent_state_reference', ko.SIMULATE:'epiagent_ccre_knockout',
         ko.SHIFT:'epiagent_knockout_state_shift', ko.EVALUATE:'epiagent_knockout_evaluation', PT_TRAIN:'epiagent_pt_model', PT_PREDICT:'epiagent_pt_prediction', OSP_TRAIN:'epiagent_osp_model', OSP_PREDICT:'epiagent_osp_prediction', QDM:'epiagent_query_mapping', RDI:'epiagent_rdi_reference', TRAIN:'trained_foundation_model', CLASSIFIER:'trained_cell_type_classifier',
         DI:'trained_imputation_model', PREDICT:'supervised_cell_annotation',
         IMPUTE:'imputed_accessibility', EMBED:'cell_representation'}
DATA_FILES = {RDI_TRAIN:'matching.h5ad', RDI:'reference.h5ad', RDI_INFER:'reference.h5ad', PROJECT:'states.h5ad', **dict.fromkeys(cross.KINDS, 'cells.h5ad'), **ko.DATA, PT_PREDICT:'predicted.h5ad', OSP_PREDICT:'predicted.h5ad', QDM:'query.h5ad', PREDICT:'annotation.h5ad', IMPUTE:'imputed.h5ad', EMBED:'embedding.h5ad'}
FACT_FIELDS = ('method', 'species', 'n_cells', 'runtime_seconds')
STRATEGIES = tuple('/'.join(parts) for parts in product(('FFT', 'LoRA'), repeat=3))


def _validate_rare_threshold(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError('rare_threshold must be a finite frequency between 0 and 1 inclusive.')


def researcher_resource(arguments, field, context):
    """Preserve separately requested resources on an artifact-owned preparation path."""
    from agent.orchestration.active_context import current_context
    supplied = arguments.get(field)
    active = current_context()
    if supplied is None or active is None:
        return supplied
    settings = (*active.task.get('parameter_overrides', ()), *active.task.get('prepared_parameter_values', ()))
    if any(row['argument'] == field and row['tool'] == context.tool.name
           and row.get('step_id') in (None, context.step_id) and row['value'] == supplied for row in settings):
        return supplied
    submission = context.interaction.submission or {}
    if not submission.get('registered_input') and submission.get('execution_inputs', {}).get(field) == supplied:
        return supplied
    return None


def representation_resources(catalog, method, species, assembly, *, classifier=False, tissue=None):
    return {e['id']: e for e in catalog.entries() if e['kind'] == 'representation_model'
            and (classifier is None or ('classes' in e['resource'].get('files', {})) == classifier)
            and (not classifier or not tissue or e['resource'].get('tissue_scope') == tissue)
            and e['resource']['method'] == method and (species is None or species_match(species, e['resource']['species']))
            and (not assembly or assembly_labels_match((e['resource']['assembly'], assembly)))}


def _human_epiagent(values):
    return (values.get('method', 'epiagent') == 'epiagent'
            and species_match(values.get('species', 'human'), 'human')
            and assembly_labels_match((values.get('assembly', 'hg38'), 'hg38')))


def dataset_coordinates(arguments, context, *, assembly_key='assembly'):
    from agent.orchestration.scientific_inputs import ScientificInputRequired, ScientificInputRequirement
    source = arguments.get('input_path')
    if source is None:
        return arguments
    values = context.coordinate_context(source, report_conflicts=True)
    arguments = dict(arguments)
    answered = context.admitted.get('coordinate_answers', ())
    for field, key in (('species', 'species'), ('assembly', assembly_key)):
        observed, declared = values.get(field), arguments.get(key)
        conflict = field in values['conflicts']
        if not conflict and observed is not None and declared is not None:
            conflict = (not species_match(observed, declared) if field == 'species'
                        else not assembly_labels_match((observed, declared)))
        if key not in answered and conflict:
            raise ScientificInputRequired(ScientificInputRequirement(key, key, 'scalar',
                applicability={'coordinate_conflict': True}), bindings=arguments)
        if declared is None and observed is not None:
            if key == 'species':
                observed = observed['scientific_name'] if isinstance(observed, dict) else str(observed)
            arguments[key] = observed
    return arguments


def _external(tool, args, *, inspect_weights=False):
    config = model_inputs.configuration(args)
    if config is None:
        return None
    kind = str(config.get('model_class','')).lower()
    for family in ('epiagent', 'epizoo'):
        if kind.startswith(family) or config.get('package') == family:
            if config.setdefault('method', family) != family:
                raise ValueError('Conflicting model family declarations.')
    def existing_head(prefix):
        # Only ambiguous weights need inspection before confirmation.
        if kind or not inspect_weights:
            return False
        from agent.tools.models.weights import has_parameters
        probe = dict(path=str(args['weights_path']), prefix=prefix)
        return call('has_parameters', probe, lambda: has_parameters(**probe))

    labels = args.get('model_labels')
    if tool == PREDICT or tool == CLASSIFIER and not args.get('from_backbone') and (
            labels or config.get('classes') or config.get('labels') or args.get('from_backbone') is False
            or kind in ('epiagent_supervised','epizooanno') or existing_head('classifier.')):
        config['classes'] = model_inputs.ordered(labels, config.get('classes'), config.get('labels'))
        if not config['classes']:
            model_inputs.need(args, 'model_labels', 'Enter class labels in classifier order, separated by commas.')
    elif tool == RDI_INFER or tool in (RDI,RDI_TRAIN) and (
            labels or config.get('batch_mapping') or config.get('batches') or kind == 'epiagent_bc'
            or existing_head('batch_embedding.')):
        mapping = config.get('batch_mapping')
        if isinstance(mapping, list):
            if len({v['value'] for v in mapping}) != len(mapping):
                raise ValueError('Duplicate batch labels in the model mapping.')
            mapping = {v['value']:v['index'] for v in mapping}
        config['batches'] = model_inputs.ordered(labels, mapping, config.get('batches'))
        if not config['batches']:
            model_inputs.need(args, 'model_labels', 'Enter batch values in embedding index order, separated by commas.')
    elif tool in (EMBED, TRAIN) and (
            labels or 'cancer_label_mapping' in config or kind == 'epizoocancer' or cancer.is_cancer(config)
            or tool == EMBED and (args.get('cancer_column') or args.get('cancer_label'))
            or tool == TRAIN and (cancer.is_cancer(args) or args.get('cancer_column')) and existing_head('cancer_emb.')):
        values = model_inputs.ordered(labels, config.get('cancer_label_mapping'))
        if not values:
            model_inputs.need(args, 'model_labels', 'Enter cancer labels in embedding index order, separated by commas.')
        if config.setdefault('method', 'epizoo') != 'epizoo':
            raise ValueError('Cancer labels require EpiZooCancer weights.')
        config.update(model_type=cancer.MODEL_TYPE, cancer_label_mapping={v:i for i,v in enumerate(values)})
    elif tool == PT_PREDICT or tool == PT_TRAIN and (
            labels or config.get('graph') or config.get('genes') or kind == 'epiagent_pt'
            or existing_head('perturbation_embedding.')):
        graph = config['graph'] = dict(config.get('graph', {}))
        genes = model_inputs.ordered(labels, graph.get('genes'), config.get('genes'))
        if not genes:
            model_inputs.need(args,'model_labels','Enter genes in perturbation embedding order, separated by commas.')
        graph['genes'] = genes
    return config


def model_sources(tool):
    if tool in (RDI, RDI_TRAIN):
        return (RDI, RDI_TRAIN, TRAIN)
    if tool in TRAINERS:
        return (tool, TRAIN) if tool != TRAIN else (TRAIN,)
    if tool == EMBED:
        return (TRAIN, DI)
    if tool == RDI_INFER:
        return (RDI_TRAIN, RDI)
    return (RDI, RDI_INFER, RDI_TRAIN) if tool == QDM else (MODEL_SOURCE[tool],)


def _model_owner(tool, path, pin):
    choices = model_sources(tool)
    if len(choices) > 1:
        from .sequence_prediction import read
        context = current()
        manifest = context.read_manifest(path,pin,read) if context else read(path,pin)
        for name in choices:
            if manifest['contract'] == OWNERS[name].CONTRACT:
                return OWNERS[name]
        raise ValueError('Selected model belongs to a different task.')
    return OWNERS[choices[0]]


def prepare_operation(arguments, context, *, tool=EMBED):
    from agent.orchestration.scientific_inputs import ScientificDiagnostic, ScientificInputRequirement, ScientificInputRequired
    from agent.schemas import PriorOutputRef, StepOutputRef
    vocab = catalog = None
    requested_genes = arguments.get('training_genes')
    if tool in TRAINERS and any(arguments.get(key) is not None for key in CHECKPOINT_CONTROLS - {'steps'}):
        from agent.tools.models.training_checkpoint import prepare_parent
        if tool == PT_TRAIN and requested_genes is not None:
            catalog = library()
            vocab = perturbation_panel.vocabulary(perturbation_panel.hgnc_resource(catalog)['path'])
        arguments = prepare_parent(tool, arguments, context, vocab=vocab)
    if not arguments.get('weights_path') and any(arguments.get(k) for k in (
            'model_config_path','model_labels','decoder_path','model_vocabulary_path','model_mapping_path','joint_members_path')):
        from agent.orchestration.scientific_inputs import parameter_requirements
        raise ScientificInputRequired(*parameter_requirements(context.tool,('weights_path',)),bindings=arguments)
    if tool in species_models.MODELS or tool == EMBED and arguments.get('method') in (None,'epizoo') and arguments.get('trained_model_path'):
        prepared = species_models.prepare(tool, arguments, context, model_inputs.configuration(arguments))
        if prepared is not None:
            return prepared
    arguments = dict(arguments)
    if tool in (RDI_TRAIN, RDI_INFER, QDM) or tool in HUMAN_ONLY and arguments.get('weights_path'):
        arguments.setdefault('method', 'epiagent')
    if tool == QDM:
        from agent.orchestration.scientific_inputs import parameter_requirements
        task = arguments.get('query_task', 'map')
        model = arguments.get('trained_model_path')
        producer = (context.selected[model.step_id][0] if isinstance(model, StepOutputRef)
                    else model.binding.tool_name if isinstance(model, PriorOutputRef) else None)
        if task != 'infer' and not arguments.get('reference_path') and (not model or producer == RDI_TRAIN):
            raise ScientificInputRequired(*parameter_requirements(context.tool, ('reference_path',)), bindings=arguments)
        if task == 'joint' or context.properties(arguments.get('input_path'), ('obsm.X_epiagent_qdm',)).get('obsm.X_epiagent_qdm'):
            return arguments
        if not arguments.get('weights_path') and not arguments.get('trained_model_path'):
            raise ScientificInputRequired(*parameter_requirements(context.tool, ('weights_path',)), bindings=arguments)
    if tool == RDI_TRAIN:
        for name, downstream in context.selected.values():
            model = downstream.get('trained_model_path')
            if (name == RDI_INFER and isinstance(model, StepOutputRef) and model.step_id == context.step_id
                    and downstream.get('input_path') == arguments.get('input_path')):
                for key in ('batch_label','matrix_semantics'):
                    if key in downstream:
                        arguments.setdefault(key, downstream[key])
    inspect_weights = tool in TRAINERS and not (context and context.admitted.get('training_reviewed'))
    external = _external(tool, arguments, inspect_weights=inspect_weights)
    if tool == EMBED and species_models.is_species_model(arguments,external):
        return species_models.prepare(tool,arguments,context,external)
    if external is not None:
        if ((tool == PT_PREDICT or tool == PT_TRAIN and external.get('graph'))
                and not model_inputs.pt_decoder_mode(arguments, external)):
            from agent.orchestration.scientific_inputs import parameter_requirements
            raise ScientificInputRequired(*parameter_requirements(context.tool, ('decoder_path',)), bindings=arguments)
        if tool == PT_PREDICT:
            for key in ('control_label','condition_column'):
                if arguments.get('query_population') == 'by_condition' and external.get(key):
                    arguments.setdefault(key, external[key])
    if tool in OT_TOOLS:
        arguments.setdefault('ot_max_iterations', DEFAULT_OT_ITERATIONS)
    if tool == IMPUTE and arguments.get('feature_axis_path') is not None:
        arguments.setdefault('feature_mode', 'explicit')
        if arguments['feature_mode'] != 'explicit' or arguments.get('features') is not None:
            raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED',
                'A computed feature axis supplies explicit output identities; choose only one feature source.')
    saved = arguments.get('trained_model_path')
    selected_training = external
    publication = producer = None
    if saved is not None and tool in MODEL_SOURCE:
        if isinstance(saved, StepOutputRef):
            producer = context.selected.get(saved.step_id)
            if producer:
                if producer[0] not in model_sources(tool):
                    raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', 'Selected training task is incompatible.')
                selected_training = producer[1]
        else:
            pin = arguments.get('trained_model_sha256')
            model = context.existing(saved) if isinstance(saved, PriorOutputRef) else None
            if model is not None:
                saved, pin = model.path, model.sha256
            if isinstance(saved, (str, Path)) and isinstance(pin, str):
                publication, _ = _model_owner(tool, saved,pin).load(saved, pin)
                if tool == QDM and not arguments.get('reference_path') and arguments.get('query_task', 'map') == 'map':
                    k = arguments.get('k', 20)
                    if type(k) is not int or not 1 <= k <= publication['result']['n_cells']:
                        raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED',
                            f"k must be an integer between 1 and {publication['result']['n_cells']}, inclusive.")
                selected_training = publication.get('reference',publication.get('training'))
    if tool in (TRAIN, DI) and not cancer.is_cancer(selected_training) and selected_training and (adapter := selected_training.get('lora')):
        arguments.setdefault('strategy', '/'.join('LoRA' if adapter.get('use_'+group) else 'FFT'
                                                   for group in ('embedding','transformer','decoder')))
    if selected_training and selected_training.get('method'):
        selected_method = selected_training['method']
        if arguments.setdefault('method', selected_method) != selected_method:
            raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED',
                'Selected model belongs to a different method.')
    cancer_parent = (selected_training if tool in (TRAIN, EMBED) and (publication is not None or external)
                     and cancer.is_cancer(selected_training) else None)
    cancer_model = cancer_parent or arguments.get('model_type') == cancer.MODEL_TYPE
    if tool not in ko.TOOLS:
        arguments = dataset_coordinates(arguments, context)
    if cancer_model:
        if species_match(arguments.get('species'), 'human'):
            arguments['species'] = 'human'
        for field, value in dict(method='epizoo', species='human', assembly='hg38').items():
            if arguments.get(field) not in (None, value):
                raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED',
                    'EpiZooCancer uses the official human hg38 EpiZoo vocabulary.')
        arguments['method'] = 'epizoo'
        if tool == TRAIN:
            arguments['model_type'] = cancer.MODEL_TYPE
            if arguments.get('strategy') is not None:
                raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED',
                    'EpiZooCancer uses native SR + CCA training.')
    if tool == PREDICT and 'rare_threshold' in arguments:
        try:
            _validate_rare_threshold(arguments['rare_threshold'])
        except ValueError as exc:
            raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', str(exc)) from exc
    if tool in ko.TOOLS:
        arguments = {'method':'epiagent','species':'human','assembly':'hg38',**arguments}
    if not arguments.get('method') and arguments.get('model_resource_id'):
        from agent.tools._native_process import NativeExecutionError
        try:
            selected_resource = library().get(arguments['model_resource_id'])
        except (NativeExecutionError, ValueError, KeyError, OSError) as exc:
            raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED',
                'The selected model resource is unavailable.') from exc
        method = selected_resource['resource'].get('method')
        if method in ('epiagent','epizoo'):
            arguments['method'] = method
    method, species = arguments.get('method'), arguments.get('species')
    if tool in HUMAN_ONLY:
        if not _human_epiagent(arguments):
            raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', 'This operation requires human hg38 EpiAgent.')
        if 'assembly' in arguments:
            arguments['assembly'] = 'hg38'
        if species is not None:
            arguments['species'] = species = 'human'
    if tool in (EMBED, TRAIN) and not method:
        raise ScientificInputRequired(ScientificInputRequirement('method', 'method', 'scalar',
            choices=('epiagent', 'epizoo')), bindings=arguments)
    if not method:
        return arguments
    if method != 'epiagent' and arguments.get('scheduler') is not None:
        raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED',
            'Scheduler selection applies to EpiAgent training.')
    from agent.tools._native_process import NativeExecutionError
    try:
        catalog = catalog or library()
    except NativeExecutionError as exc:
        if tool in (PT_TRAIN, PT_PREDICT):
            raise perturbation_panel.resource_error('PT_MODEL_INVALID') from exc
        raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', 'Configure the scientific model resource library.') from exc
    if not species:
        explicit, assembly = arguments.get('model_resource_id'), arguments.get('assembly')
        entries = representation_resources(catalog, method, None, assembly,
            classifier=tool == PREDICT and not saved and not external, tissue=arguments.get('tissue_scope'))
        choices = ('human',) if method == 'epiagent' or cancer_model else tuple(dict.fromkeys(
            entry['resource']['species'] for key, entry in entries.items() if explicit in (None, key)))
        raise ScientificInputRequired(ScientificInputRequirement('species', 'species', 'scalar', choices=choices,
            messages=('Select the species of the input cells.',)), bindings=arguments)
    if tool in ko.TOOLS:
        from agent.schemas import PriorOutputRef, StepOutputRef
        role = 'knockout' if tool == ko.EVALUATE else 'reference'
        parent = arguments.get(role+'_path')
        if parent:
            result = dict(arguments)
            resource_id = None
            manifest = None
            if isinstance(parent, PriorOutputRef):
                accepted = context.existing(parent)
                path, pin = accepted.path, accepted.sha256
            else:
                path, pin = parent, arguments.get(role+'_sha256')
            if isinstance(parent, StepOutputRef):
                producer = context.selected.get(parent.step_id)
                if producer and producer[0] == ko.PARENT_TOOL[role]:
                    resource_id = producer[1].get('model_resource_id')
            else:
                manifest, _ = OWNERS[ko.PARENT_TOOL[role]].load(path, pin)
                resource_id = manifest['provenance']['model_resource']
            if tool == ko.SIMULATE:
                from .knockout_targets import prepare
                prepare(result,context,resource_id,reference=manifest)
            if arguments.get('input_path'):
                return _prepare_measurement(arguments,context,result)
            return result
    explicit = arguments.get('model_resource_id')
    library_classifier = tool == PREDICT and not saved and not external
    tissue = arguments.get('tissue_scope')
    both = tool in (CLASSIFIER, PREDICT) and not library_classifier and (explicit or selected_training)
    applicable = representation_resources(catalog, method, species, arguments.get('assembly'),
                                          classifier=None if both else library_classifier, tissue=tissue)
    if library_classifier and not tissue and not explicit and applicable and all(
            e['resource'].get('official_classifier') for e in applicable.values()):
        scopes = tuple(dict.fromkeys(e['resource']['tissue_scope'] for e in applicable.values()))
        if len(scopes) > 1:
            raise ScientificInputRequired(ScientificInputRequirement('tissue_scope','tissue_scope','scalar',
                choices=scopes, messages=('Select the human tissue scope for the official classifier.',)))
    ids = tuple(applicable)
    chosen = explicit or getattr(context, 'answers', {}).get('model_resource_id', {}).get(
        'parameter_change', {}).get('model_resource_id')
    if library_classifier and chosen and chosen not in applicable:
        matches = tuple(key for key,entry in applicable.items()
                        if entry['resource'].get('official_classifier') == chosen)
        if matches:
            ids, chosen = matches, matches[0] if len(matches) == 1 else None
    training = selected_training if publication or external else {}
    model_owns_resource = False
    if producer or publication:
        previous_species = selected_training.get('species')
        model_owns_resource = species_match(previous_species, species)
        if tool != EMBED and previous_species is not None and not model_owns_resource:
            raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', 'Selected checkpoint species differs.')
        if model_owns_resource:
            inherited = selected_training.get('model_resource_id' if producer else 'model_resource')
            requested = researcher_resource(arguments, 'model_resource_id', context)
            # Use the pinned vocabulary and normalization when the original
            # registration has moved. A requested zero-shot model also needs its weights.
            portable = publication and model_inputs.pinned_preprocessing(selected_training)
            if portable and inherited not in ids:
                inherited = None
                model_owns_resource = False
            if not portable and tool not in TRAINERS and inherited and requested is not None and requested != inherited:
                raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', 'Selected model and resource differ.')
            chosen = requested or inherited
    if publication or external:
        ids = tuple(key for key in ids if model_inputs.compatible_preprocessing(
            selected_training, applicable[key]['resource'], joint=tool == EMBED))
    if not ids and tool in (TRAIN, EMBED) and not saved and not external and not cancer_model:
        alternative = 'epizoo' if method == 'epiagent' else 'epiagent'
        if representation_resources(catalog, alternative, species, arguments.get('assembly')):
            raise ScientificInputRequired(ScientificInputRequirement('method', 'method', 'scalar',
                choices=(alternative,), dependencies=('declaration:species', 'declaration:assembly'),
                applicability={'incompatible_method': method, 'species': species}), bindings=arguments)
    if not arguments.get('assembly') and arguments.get('input_path') is not None:
        candidates = (chosen,) if chosen in ids else ids if chosen is None else ()
        assemblies = tuple(sorted({applicable[key]['resource']['assembly'] for key in candidates}))
        if assemblies:
            raise ScientificInputRequired(ScientificInputRequirement('assembly', 'assembly', 'scalar',
            choices=assemblies, dependencies=('declaration:species',)), bindings=arguments)
    result = dict(arguments)
    if model_owns_resource and chosen is None:
        # The preceding training step will supply its prepared resource in the publication.
        result.pop('model_resource_id', None)
        if producer is not None:
            result['species'] = producer[1]['species']
    else:
        if chosen is None and len(ids) == 1:
            chosen = ids[0]
        if chosen not in ids:
            if tool in (PT_TRAIN, PT_PREDICT) and (not ids or chosen):
                raise perturbation_panel.resource_error('PT_MODEL_INVALID')
            if not ids:
                if not applicable and canonical_species(species) is None:
                    message = f'The declared species {species!r} could not be resolved to a compatible model species.'
                elif applicable and selected_training:
                    message = 'Compatible preprocessing for the selected checkpoint is unavailable.'
                else:
                    message = f'A compatible model resource is unavailable for {method}, species {species!r} and assembly {arguments.get("assembly") or "unspecified"}.'
                raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', message)
            if chosen:
                raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED',
                    'The specified model resource is not among the compatible installed resources.')
            offers = tuple(dict(handle=key, label=applicable[key].get('label', key),
                                parameter_change={'model_resource_id': key}) for key in ids)
            raise ScientificInputRequired(ScientificInputRequirement('model_resource_id', 'model_resource_id', 'resource',
                offers=offers, dependencies=('declaration:species', 'declaration:assembly', 'declaration:method'),
                messages=('Select the installed preprocessing and model resource.',)), bindings=arguments)
        result['model_resource_id'] = chosen
        result['species'] = applicable[chosen]['resource']['species']
    if tool in (OSP_TRAIN, PT_TRAIN) and 'max_length' in arguments:
        config = (selected_training or applicable[chosen]['resource']).get('architecture') or {}
        capacity = config.get('max_rank_embeddings', config.get('max_position_embeddings'))
        if arguments['max_length'] < 2 or capacity is not None and arguments['max_length'] > capacity:
            raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED',
                'EpiAgent sequence length must include CLS and SEP and fit the selected model rank capacity.')
    if tool in (PT_TRAIN, PT_PREDICT):
        _prepare_pt_panel(tool, result, training, context, catalog, vocab, requested_genes)
    if tool == OSP_TRAIN and arguments.get('matching_mode', 'cell_type') == 'cell_type' and not arguments.get('cell_type_column'):
        raise ScientificInputRequired(ScientificInputRequirement('cell_type_column','cell_type_column','scalar',
            messages=('Select the reference observation column for cell-type-stratified OT.',)), bindings=result)
    if tool == OSP_PREDICT:
        _prepare_osp_query(result, training, context)
    if tool == CLASSIFIER:
        table = arguments.get('label_table_path')
        if table:
            if arguments.get('label_column'):
                raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED',
                    'Choose one reference label source: the observation column or associated table.')
            for field, prompt in (('table_label_column', 'Select the label column in the associated table.'),
                                  ('cell_id_column', 'Select the cell identifier column in the associated table.')):
                if not arguments.get(field):
                    raise ScientificInputRequired(ScientificInputRequirement(field, field, 'scalar',
                        messages=(prompt,)), bindings=result)
        if not table and not arguments.get('label_column'):
            raise ScientificInputRequired(ScientificInputRequirement('label_column','label_column','scalar',
                messages=('Select the training reference observation column containing cell type names.',)), bindings=result)
        if arguments.get('validation_path'):
            if method != 'epizoo':
                raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', 'The native validation DataLoader belongs to the EpiZoo annotation trainer.')
            if not (arguments.get('validation_label_column') or arguments.get('label_column')):
                raise ScientificInputRequired(ScientificInputRequirement('validation_label_column',
                    'validation_label_column', 'scalar', messages=('Select the validation observation column containing cell type names.',)),
                    bindings=result)
            result = _prepare_measurement(arguments, context, result,
                input_key='validation_path', measurement_key='validation_matrix_semantics')
    if (tool == RDI_INFER and producer and producer[0] == RDI_TRAIN
            and producer[1].get('input_path') == arguments.get('input_path')):
        # The trainer owns clarification for this exact reference, including
        # while the concatenation or measurement decision is still pending.
        for key in ('batch_label', 'matrix_semantics'):
            if key in producer[1]:
                if result.setdefault(key, producer[1][key]) != producer[1][key]:
                    raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED',
                                               'Conflicting settings for the same RDI reference.')
        return result
    if tool == RDI_INFER and result.get('zero_shot'):
        if context.properties(result.get('input_path'), ('obsm.X_epiagent_rdi',)).get('obsm.X_epiagent_rdi'):
            return result
        if not saved and not external:
            from agent.orchestration.scientific_inputs import parameter_requirements
            raise ScientificInputRequired(*parameter_requirements(context.tool, ('weights_path',)), bindings=result)
    if tool == RDI_INFER and training.get('batch_label'):
        # A selected grouping on this reference takes precedence over a
        # column name recorded on an earlier reference.
        result.setdefault('batch_label', training['batch_label'])
    result = _prepare_measurement(arguments, context, result, rdi=tool in RDI_REFERENCES,
                                  native_tfidf=tool in HUMAN_ONLY and tool not in ko.TOOLS
                                  or tool == EMBED and method == 'epiagent')
    if tool == TRAIN and cancer_model:
        cancer.prepare_training(result, context, cancer_parent)
    elif tool == EMBED and cancer_parent and result.get('input_path'):
        cancer.prepare_inference(result, context.existing(result['input_path']), cancer_parent)
    if tool == ko.REFERENCE:
        if result.get('state_b_input_path'):
            result = _prepare_measurement(arguments,context,result, input_key='state_b_input_path',measurement_key='state_b_matrix_semantics')
        if not result.get('state_b_input_path') or result.get('state_column'):
            for field in ('state_column','state_a','state_b'):
                if result.get(field) is None:
                    raise ScientificInputRequired(ScientificInputRequirement(field,field,'scalar',
                        messages=('Select '+field.replace('_',' ')+' for the continuous reference.',)),bindings=result)
    if tool == ko.SIMULATE:
        from .knockout_targets import prepare
        prepare(result,context,chosen)
    return result


def selected_genes(value):
    if isinstance(value, str):
        import json
        value = value.strip()
        value = json.loads(value) if value.startswith('[') else [part.strip() for part in value.split(',')]
    if not isinstance(value, (list, tuple)) or not value or any(not isinstance(g, str) or not g.strip() for g in value) or len(set(value)) != len(value):
        raise ValueError('Select distinct, nonempty perturbation genes')
    return list(value)


def reference_gene_choices(path, sha256, column, control, *, vocab=None):
    from agent.application.source_observations import ExistingObject, observation_frame
    labels = observation_frame(ExistingObject(str(path), sha256), (column,))[column]
    return _gene_choices(labels, control, vocab or perturbation_panel.vocabulary())[0]


def _gene_choices(labels, control, vocab, *, menu=True):
    from collections import Counter
    if not labels.index.is_unique:
        raise ValueError('Training requires unique cell IDs.')
    counts = Counter(labels) if menu else set(labels)
    if control not in counts or any(not isinstance(v, str) or not v.strip() for v in counts):
        raise ValueError('Check the control identity and missing condition labels.')
    ids, _ = perturbation_panel.identities((name for name in counts if name != control), vocab)
    if not menu:
        return None, {vocab.names[key]: key for key in ids.values()}
    totals = Counter()
    for label, key in ids.items():
        totals[key] += counts[label]
    return [dict(value=vocab.names[key], label=f'{vocab.names[key]} · {key} ({totals[key]})')
            for key in sorted(totals, key=vocab.names.get)], {vocab.names[key]: key for key in totals}


def training_collections(training):
    """Offer roles and sizes only. Membership remains with the training owner."""
    panel = training.get('graph', {}).get('genes', ())
    return [dict(argument=key, count=len(values), consumer_tool=PT_PREDICT, consumer_argument='target_genes')
            for key in ('held_out', 'supervised')
            if isinstance((values := training.get(key)), (tuple, list)) and values
            and all(isinstance(g, str) and g in panel for g in values) and len(set(values)) == len(values)]


def _pt_continuation(arguments, training, context):
    from agent.orchestration.active_context import current_context
    from agent.orchestration.scientific_inputs import ScientificDiagnostic
    from agent.schemas import PriorOutputRef
    active = current_context()
    if active is None:
        return
    source = context.existing(arguments.get('input_path'))
    same = source and source.sha256 == training.get('source_sha256')
    for row in active.task.get('retained_parameters', ()):
        if row.get('tool') != PT_PREDICT or 'collection' not in row:
            continue
        model = arguments.get('trained_model_path')
        handles = row.get('candidates', (row['result'],))
        groups = [group for group in active.results if group['handle'] in handles]
        valid = isinstance(model, PriorOutputRef) and any(
            item.binding == model.binding and item.handle in group.get('reusable_inputs', ())
            for group in groups for item in active.items)
        key = row['collection']
        if not valid or key not in {c['argument'] for c in training_collections(training)}:
            raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', 'Select the model defining this collection.')
        genes = list(training[key])
        if row['requested_count'] not in (None, len(genes)):
            raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED',
                f'The selected training collection contains {len(genes)} genes. Check the requested count.')
        if arguments.get('target_genes') and selected_genes(arguments['target_genes']) != genes:
            raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', 'Target genes conflict with the model collection.')
        arguments['target_genes'] = genes
    if (same and training.get('condition_column') and training.get('control_label')
            and arguments.get('query_population') != 'control_only'
            and all(arguments.get(k, training[k]) == training[k] for k in ('condition_column', 'control_label'))):
        arguments.update(query_population='by_condition', condition_column=training['condition_column'],
                         control_label=training['control_label'])


def model_gene_choices(training):
    if 'supervised' not in training or 'hgnc' not in training['graph']:
        return [dict(value=name, label=name) for name in training['graph']['genes']]
    supervised = set(training['supervised'])
    return [dict(value=name, label=name + ' · ' + training['graph']['hgnc'][name] + (' (supervised)' if name in supervised else ' (held out)'))
            for name in training['graph']['genes']]


def _prepare_pt_panel(tool, arguments, training, context, catalog, vocab, requested_genes):
    from agent.orchestration.scientific_inputs import ScientificDiagnostic, ScientificInputRequired, ScientificInputRequirement
    field = 'training_genes' if tool == PT_TRAIN else 'target_genes'
    if tool == PT_TRAIN:
        if training.get('supervised') and not any(arguments.get(k) for k in (field, *PT_DECLARATIONS)):
            arguments[field] = training['supervised']
        column, control = arguments.get('condition_column'), arguments.get('control_label')
        from agent.application.source_observations import observation_source, observation_frame
        source = arguments.get('input_path')
        if source is None:
            return  # The compiler still requires the reference.
        observed = context.existing(source)
        if observed is None:
            observed = observation_source(source, context.selected, context.registry)
        if not observed:
            raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED',
                'Produce and select the filtered Reference first so its perturbations can be verified.')
        if not column or not control:
            if column == '' or control == '':
                raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', 'Select a condition field and control.')
            return  # Both are required compiler operands.
        vocab = vocab or perturbation_panel.vocabulary(perturbation_panel.hgnc_resource(catalog)['path'])
        try:
            labels = observation_frame(observed, (column,))[column]
            explicit = any(arguments.get(key) is not None for key in (field, *PT_DECLARATIONS))
            rows, hgnc = _gene_choices(labels, control, vocab, menu=not explicit)
            if explicit:
                all_genes = arguments.pop('supervision', None) == 'all'
                supervised = perturbation_panel.supervision(set(hgnc), vocab, positive=arguments.get(field, requested_genes),
                    held_out=arguments.pop('held_out_genes', None), all_genes=all_genes)
                # Exact legacy continuations signed the native default (None).
                if arguments.get(field) is None and not (all_genes and arguments.get('resume_checkpoint')):
                    arguments[field] = supervised
                if training.get('supervised') and set(training['supervised']) != set(supervised):
                    raise ValueError('Supervision differs from the selected PT panel.')
                if exclusions := getattr(context, 'admitted', {}).get('pt_exclusions'):
                    requested = perturbation_panel.supervision(set(hgnc), vocab, held_out=exclusions)
                    if supervised != requested:
                        raise ValueError('The declared split conflicts with the selected exclusions.')
                return
        except ValueError as exc:
            raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', str(exc)) from exc
    elif training:
        _pt_continuation(arguments, training, context)
        source = context.existing(arguments.get('input_path'))
        if source and source.sha256 != training.get('source_sha256') and arguments.get('query_population') != 'control_only':
            if not any(arguments.get(k) for k in ('query_population','condition_column','control_label')):
                raise ScientificInputRequired(ScientificInputRequirement('query_population','query_population','scalar',
                    choices=('control_only','by_condition'),
                    messages=('Does this input contain only controls, or should a field select controls?',)), bindings=arguments)
            for key in ('condition_column', 'control_label'):
                if not arguments.get(key):
                    raise ScientificInputRequired(ScientificInputRequirement(key, key, 'scalar'), bindings=arguments)
        rows = model_gene_choices(training)
        vocab = perturbation_panel.vocabulary(expected=training.get('annotation_resources',{}).get('hgnc'))
    else:
        from agent.orchestration.active_context import current_context
        active = current_context()
        if active and any('collection' in row and row['tool'] == tool for row in active.task.get('retained_parameters', ())):
            raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', 'Select the accepted model defining this collection.')
        return
    if not rows:
        raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', 'No perturbation targets are available.')
    if not arguments.get(field):
        raise ScientificInputRequired(ScientificInputRequirement(field, field, 'scalar',
            applicability=dict(multiple_selection=rows, select_all=tool == PT_TRAIN),
            messages=(('Select supervised perturbations. Unchecked genes are held out.' if tool == PT_TRAIN else
                       'Select genes for independent single-gene predictions.'),)), bindings=arguments)
    try:
        genes = perturbation_panel.selected_symbols(selected_genes(arguments[field]), vocab)
    except ValueError as exc:
        raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', str(exc)) from exc
    if not set(genes).issubset(row['value'] for row in rows):
        raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', 'The selection includes an unavailable perturbation.')


def _prepare_osp_query(arguments, training, context):
    from agent.orchestration.scientific_inputs import ScientificInputRequirement, ScientificInputRequired
    source = arguments['input_path']
    column = arguments.get('condition_column') or training.get('condition_column')
    if not column and arguments.get('weights_path'):
        if not arguments.get('query_population'):
            model_inputs.need(arguments,'query_population','Select the resting population.', ('resting_only','by_condition'))
        if arguments['query_population'] == 'by_condition':
            model_inputs.need(arguments,'condition_column','Select the condition column.')
    if not column:
        return  # A planned training output can still supply its condition column.
    field = 'obs.' + column
    present = context.properties(source, (field,)).get(field)
    population = arguments.get('query_population')
    if present is False:
        if population == 'resting_only' and not arguments.get('condition_column'):
            return
        if population == 'by_condition' or arguments.get('condition_column'):
            raise ScientificInputRequired(ScientificInputRequirement('condition_column','condition_column','scalar',
                messages=('Select the column identifying resting inputs.',)), bindings=arguments)
        raise ScientificInputRequired(ScientificInputRequirement('query_population','query_population','scalar',
            choices=('resting_only','by_condition'), messages=('Is the whole file resting, or should a condition column select resting cells?',)), bindings=arguments)
    observed = context.existing(source)
    if not present or not observed or not training:
        return
    import h5py
    from anndata.io import read_elem
    from agent.tools._file_identity import checked_file
    checked_file(observed.path, observed.sha256)
    with h5py.File(observed.path) as handle:
        values = set(read_elem(handle['obs'][column]))
    checked_file(observed.path, observed.sha256)
    resting = arguments.get('query_resting_label') or training.get('resting_label')
    if arguments.get('weights_path') and resting in values and not (
            arguments.get('query_stimulated_label') or training.get('stimulated_label')) and len(values)>1:
        choices = tuple(sorted(v for v in values if v != resting and isinstance(v,str) and v.strip()))
        model_inputs.need(arguments,'query_stimulated_label','Select the stimulated condition.',choices)
    if resting not in values:
        choices = tuple(sorted(v for v in values if isinstance(v, str) and v.strip()))
        raise ScientificInputRequired(ScientificInputRequirement('query_resting_label', 'query_resting_label',
            'scalar', choices=choices,
            messages=('Which value represents the resting condition?',)),
            bindings=arguments)


def reference_consumers(context):
    from agent.schemas import StepOutputRef
    return [args for name, args in context.selected.values() if name in RDI_REFERENCES
            and isinstance(source := args.get('input_path'), StepOutputRef)
            and source.step_id == context.step_id]


def reference_grouping(result, context, references, common, columns, batches, count):
    from agent.orchestration.scientific_inputs import ScientificInputRequired, ScientificInputRequirement
    label = result.get('label')
    # A supplied batch column that survives the join already resolves
    # how to group the reference, even when files contain several batches.
    if any(ref.get('weights_path') and ref.get('model_config_path')
           and model_inputs.configuration(ref).get('batch_label') in common for ref in references):
        return result
    if not batches:
        return result if label else dict(result, source_label='dataset')
    separate = all(len(v) == 1 for v in batches) and len(set.union(*batches)) == len(batches)
    if separate and len(batches) == count:
        return result
    if not separate:
        # File provenance alone cannot decide how to group multi-batch references.
        from agent.application.dialogue_evidence import _unsafe_fact_field, _unsafe_fact_value
        fields = sorted(f for f in common if not _unsafe_fact_field(f) and not _unsafe_fact_value(f))
        offers = [dict(handle=f'batch.column.{i}', label=f, batch_label=f) for i, f in enumerate(fields)]
        offers.append(dict(handle='batch.files', label='One batch per input file'))
        answer = context.answers.get('source_label')
        if answer not in offers:
            raise ScientificInputRequired(ScientificInputRequirement('source_label', 'source_label',
                dependencies=('source:bytes',), offers=tuple(offers),
                applicability=dict(operand_message='preparation.referenceBatches')), bindings=result)
        if 'batch_label' in answer:
            return result
    if not label:
        label = 'source_file'
        while label in columns:
            label += '_'
        result['label'] = label
    return result


def _prepare_measurement(arguments, context, result, *, rdi=False, native_tfidf=False,
                         input_key='input_path', measurement_key='matrix_semantics', shared_declaration=False):
    import h5py
    from agent.tools._file_identity import checked_file
    from agent.orchestration.scientific_inputs import ScientificDiagnostic, ScientificInputRequirement, ScientificInputRequired
    from agent.schemas import PriorOutputRef, StepOutputRef

    accepts_tfidf = rdi or native_tfidf
    measurements = (*MEASUREMENTS, 'native_tfidf') if accepts_tfidf else MEASUREMENTS
    source = arguments.get(input_key)
    choice = getattr(context, 'answers', {}).get(measurement_key, {})
    selected = choice.get('parameter_change', {}).get(measurement_key)
    scope = getattr(context, 'admitted', {}).get('scientific_context')
    prior = {} if scope is None else scope.source_facts(source, getattr(context, 'selected', {}))
    declared = selected or arguments.get(measurement_key) or prior.get('matrix_semantics')
    fields = ('measurement.X','fragment_storage')
    if isinstance(source, StepOutputRef) and not declared:
        fields += ('count_values.X', 'count_like.X')
    if rdi:
        batch_field = 'obs.' + result.get('batch_label', 'dataset')
        fields += (batch_field, 'reference_batch', 'source_column')
    props = context.properties(source, fields)
    if rdi and 'batch_label' not in arguments:
        selected_batch = props.get('reference_batch') or props.get('source_column')
        common = props.get('common_fields', ())
        if selected_batch and result.get('batch_label') not in common:
            result['batch_label'] = selected_batch
            batch_field = 'obs.' + selected_batch
    if rdi and props.get(batch_field) is False:
        raise ScientificInputRequired(ScientificInputRequirement('batch_label','batch_label','scalar',
            messages=('Select the observation column identifying the reference batches.',)), bindings=result)
    fragments = props.get('fragment_storage')
    from .cell_result import NATIVE
    if not fragments and isinstance(source, PriorOutputRef) and source.binding.tool_name in NATIVE:
        from agent.orchestration.verification_authority import _load_context
        from agent.tools.analysis.native_gene_activity import population_ancestry
        from agent.tools.analysis.peak_h5ad import scientific_properties
        existing = context.existing(source)
        proofs = _load_context(context.sessions._application.run_store, source.binding.run_id,
                               'historical_verified_sources.v1', steps={source.binding.step_id})
        fragments = any(scientific_properties(path, ('fragment_storage',)).get('fragment_storage')
                        for path, _ in population_ancestry(existing.path, existing.sha256, proofs) if path != existing.path)
    if not fragments:
        observed = props.get('measurement.X')
        if observed == 'unspecified_retained_measurement':
            observed = None
        partial = props.get('partial_measurement.X')
        if partial and (partial not in measurements or declared and declared != partial):
            raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED',
                'The declared measurement conflicts with a selected matrix.')
        if observed and (observed not in measurements or not shared_declaration and declared and observed != declared):
            raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', 'Model preprocessing requires measured accessibility. The selected matrix has measurement ' + observed)
        if not (observed or declared) and source is not None:
            count_like = props.get('count_like.X', props.get('count_values.X'))
            existing = context.existing(source)
            if existing is not None and h5py.is_hdf5(existing.path):
                from agent.tools._file_identity import snapshot
                count_like = prepared_count_like(existing.path, snapshot(existing.path))
                checked_file(existing.path, existing.sha256)
            # An absent guarantee is not negative evidence. Native preprocessing
            # still validates the actual matrix once the producer publishes it.
            if count_like is False or partial:
                values = ('summed_peak_signal', 'native_tfidf') if accepts_tfidf else ('summed_peak_signal',)
                offers = tuple(dict(handle=value, label=value, parameter_change={measurement_key: value})
                               for value in ((partial,) if partial else values))
                raise ScientificInputRequired(ScientificInputRequirement(measurement_key, measurement_key, 'resource',
                    offers=offers, messages=('Identify the measured accessibility signal or supply a compatible input.',)),
                    bindings=result)
        if selected and shared_declaration:
            result[measurement_key] = selected
        elif (observed or declared) and not shared_declaration:
            result[measurement_key] = observed or declared
    return result


DEFAULT_STRATEGY = 'FFT/LoRA/LoRA'
FULL_STRATEGY = 'FFT/FFT/FFT'


def training_strategy(strategy):
    from epizoo.train.finetune import LoRAConfig
    strategy = strategy or DEFAULT_STRATEGY
    if strategy not in STRATEGIES:
        raise ValueError('Select an embedding/transformer/decoder strategy')
    embedding, transformer, decoder = strategy.split('/')
    return LoRAConfig(use_embedding=embedding == 'LoRA', use_transformer=transformer == 'LoRA',
                      use_decoder=decoder == 'LoRA')


# Historical PNGs remain described for reading their accepted publications.
FIGURE_TITLES = {**cross.FIGURES, species_models.JOINT:{'mapping.png':'Partner to anchor feature correspondence'}, **ko.TITLES, species_models.INITIALIZE:{'mapping.png':'Target feature correspondence'},
                 species_models.POSTTRAIN:{'training.png':'Native post-training losses'},
    PREDICT: {'classification-umap.png':'Predicted cell types on input UMAP','composition.png':'Predicted cell type composition','probability.png':'Maximum predicted class probability'},
    IMPUTE: {'signal-distributions.png':'Measured and reconstructed TF-IDF distributions'},
    RDI: {'rdi-batch.png':'Reference integration by batch','rdi-cell-types.png':'Reference integration by cell type'},
    QDM: {'qdm-source.png':'Joint reference and query UMAP','qdm-transfer.png':'L2 and cosine label transfer',
          'qdm-composition.png':'Query predicted composition'},
    PROJECT: {'state.png':'Joint UMAP by measured or predicted state','condition.png':'Joint UMAP by condition'},
    PT_PREDICT: {'response-overview.png':'Predicted mean changes from measured controls (descriptive only)', 'pt-signal.png':'Predicted accessibility distributions', 'pt-change.png':'Accessibility changes from query controls',
                 'pt-states.png':'Joint unconditioned and conditioned query cell states'},
    OSP_PREDICT: {'response-overview.png':'Predicted mean changes from resting cells (descriptive only)', 'osp-signal.png':'Predicted stimulation signal','osp-states.png':'Joint cell-state UMAP',
                  'osp-change.png':'Predicted accessibility change','osp-fitting.png':'Predicted and observed mean signals',
                  'osp-direction.png':'Up and down direction accuracy','osp-da-changes.png':'Changes at differential cCREs'}}
HISTORICAL_FIGURES = {OSP_PREDICT: ('osp.png','osp'), RDI: ('umap.png','umap'), QDM: ('qdm.png','umap')}


def _owner(tool):
    training = tool in TRAINERS or tool in species_models.MODELS
    kind = KINDS[tool]
    outputs = {'model': 'model.pth'} if training else {}
    if tool in DATA_FILES:
        outputs['analysis'] = DATA_FILES[tool]
    files = ({'model.pth': ('Trained parameters', 'application/octet-stream'),
              'training.json': ('Model and preprocessing configuration', 'application/json')}
             if training else {DATA_FILES[tool]: (tool.replace('_', ' '), 'application/x-hdf5')})
    if tool in species_models.MODELS:
        if tool in species_models.INITIALIZERS:
            files['mapping-overlap.json'] = ('Observed native mapping overlap', 'application/json')
            files['model.pth'] = ('Initialized EpiZooX parameters', 'application/octet-stream')
        files.update({'vocabulary.bed': ('Ordered target features','text/plain'),
                      'mapping.tsv': ('Target to retained reference mapping','text/tab-separated-values')})
        if tool == species_models.POSTTRAIN:
            files['model.pth'] = ('EpiZooX parameters after the training run', 'application/octet-stream')
            files.update({'loss.csv': ('Native post-training losses','text/csv'),
                          'df.npy': ('Training corpus document frequency','application/octet-stream')})
    if tool in (species_models.JOINT, species_models.POSTTRAIN):
        files.update({'anchor.bed': ('Complete anchor vocabulary','text/plain'),
            'anchor-input.bed': ('Official preprocessing feature axis','text/plain'),
            'anchor-filter.npy': ('Retained anchor feature indices','application/octet-stream'),
            'joint-members.tsv.gz': ('Ordered joint tokens and original genomic membership','application/gzip'),
            'anchor-df.npy': ('Anchor document frequency','application/octet-stream'),
            'mapping-overlap.json': ('Observed native mapping overlap','application/json')})
        if tool == species_models.POSTTRAIN:
            files['partner-df.npy'] = ('Partner document frequency','application/octet-stream')
    if tool in TRAINERS:
        files.update({'resume.json': ('Training checkpoint receipt', 'application/json'),
                      'optimizer.pt': ('Optimizer, schedule, scaler and random state', 'application/octet-stream')})
    if tool == PT_TRAIN:
        files.update({'ot_matches.tsv.gz': ('Per-gene control to measured cell matches','application/gzip'),
                      'decoder.tsv.gz': ('Frozen ordered cCRE decoder axis','application/gzip')})
    if tool in TRAINERS or tool == species_models.POSTTRAIN:
        from agent.tools.training_history import FILES
        files.update(FILES)
    if tool in (TRAIN, DI):
        files['training.csv'] = ('Native training loss history', 'text/csv')
    if tool == CLASSIFIER:
        files['training_log.csv'] = ('Native classification history', 'text/csv')
    if tool in (PT_PREDICT, OSP_PREDICT):
        files['change-summary.tsv'] = ('Descriptive predicted TF-IDF changes by condition', 'text/tab-separated-values')
        files['largest-changes.tsv'] = ('Largest positive and negative predicted mean changes','text/tab-separated-values')
        files['changes.tsv.gz'] = ('Predicted mean TF-IDF change by cCRE','application/gzip')
    if tool == OSP_TRAIN:
        files.update({'classifier.pth': ('OSP condition classifier weights', 'application/octet-stream'),
                      'ot_matches.tsv.gz': ('Resting to stimulated reference cell matches', 'application/gzip'),
                      'training_metrics.json': ('Native OSP loss history and update counts', 'application/json')})
    if tool == OSP_PREDICT:
        files.update({'osp.png': ('OSP cell states, predicted changes and available evaluation', 'image/png'),
                      'metrics.json': ('Query stimulation evaluation', 'application/json'),
                      'da_ccres.tsv.gz': ('Evaluated differential cCREs', 'application/gzip')})
    if tool == RDI_TRAIN:
        files.update({'classifier.pth': ('Batch classifier training weights', 'application/octet-stream'),
                      'matching.tsv': ('RDI training cell lineage', 'text/tab-separated-values'),
                      'matching.h5ad': ('Reference preparation, sentences and initial matching embeddings', 'application/x-hdf5')})
    if tool == RDI:
        files.update({'reference.h5ad': ('Integrated reference cells', 'application/x-hdf5'),
                      'classifier.pth': ('Batch classifier training weights', 'application/octet-stream'),
                      'matching.tsv': ('RDI training cell lineage', 'text/tab-separated-values'),
                      'metrics.json': ('Integration metrics', 'application/json'),
                      'umap.png': ('Reference UMAP comparisons', 'image/png')})
    if tool == QDM:
        files['query.h5ad'] = ('Mapped query cells and original accessibility', 'application/x-hdf5')
        files.update({'neighbors.tsv.gz': ('Ranked reference neighbors and FAISS scores', 'application/gzip'),
                      'metrics.json': ('Mapping summary and prediction counts', 'application/json'),
                      'qdm.png': ('Query mapping in the reference embedding space', 'image/png')})
    if tool in cross.KINDS:
        files['metrics.json'] = ('Cross-species analysis evidence','application/json')
        if tool == cross.TRANSFER:
            files['neighbors.tsv.gz'] = ('Ranked reference neighbors and cosine similarities','application/gzip')
    if tool in ko.TOOLS:
        files.update(ko.files(tool))
    titles = FIGURE_TITLES.get(tool, {})
    files.update({name:(title,'image/png') for name,title in titles.items()})
    figures = tuple((name, ('response-' if tool == PROJECT else '') + Path(name).stem) for name in titles)
    if tool in TRAINERS:
        figures += (('training.png', 'training'),)
    if tool in HISTORICAL_FIGURES:
        figures += (HISTORICAL_FIGURES[tool],)
    old_profile = digest([kind, 'upstream representation learning v1'])
    figures_profile = digest([kind,'independent scientific figures v2']) if titles else old_profile
    prediction = tool in (PREDICT, IMPUTE, PT_PREDICT, OSP_PREDICT)
    previous = {QDM: digest([kind, 'query analysis v3']), OSP_PREDICT: digest([kind, 'prediction only v3']),
               RDI_TRAIN: digest([kind, 'matching dataset v2']),
               RDI: digest([kind, 'integration only v3'])}.get(tool, figures_profile)
    profile = digest([kind, 'fixed predictions']) if prediction else previous
    def publication_files(value):
        if prediction and value['profile'] == profile:
            return {DATA_FILES[tool]}
        if tool == PROJECT:
            return {'states.h5ad', *(Path(pin['path']).name for pin in value['files'] if Path(pin['path']).name in titles)}
        if tool == TRAIN and cancer.is_cancer(value['training']):
            return {'model.pth', 'training.json', 'training.csv', 'training.png', *value['output_files']}
        if tool in cross.KINDS:
            info = value['provenance']
            required = {'cells.h5ad','metrics.json'}
            if tool == cross.TRANSFER:
                required.add('neighbors.tsv.gz')
                for direction,row in info['directions'].items():
                    if 'evaluation' in row:
                        required.add(direction.split('_to_')[1]+'-confusion.png')
            elif info['umap']:
                if info.get('paired_umap'):
                    required.update('raw-harmony-'+color+'.png' for color in info['colorings'])
                required.update(rep+'-'+color+'.png' for rep in info['representations'] for color in info['colorings'])
            return required
        if tool in species_models.MODELS:
            required = set(files)
            if tool == species_models.POSTTRAIN:
                # A portable joint vocabulary can predate or omit the original liftOver report.
                optional = {'training_history.tsv', 'training_summary.json', 'mapping.tsv', 'mapping-overlap.json'}
                required.difference_update(optional - set(value['output_files']))
            if value['training'].get('vocabulary_kind') == 'joint':
                required.discard('df.npy')
                if not value['training']['anchor'].get('official_branch'):
                    required.difference_update({'anchor-input.bed','anchor-filter.npy'})
                return required
            required.difference_update({'anchor.bed','anchor-input.bed','anchor-filter.npy','joint-members.tsv.gz',
                                        'anchor-df.npy','partner-df.npy'})
            if 'mapping_overlap' not in value['training'] or tool != species_models.INITIALIZE:
                required.discard('mapping-overlap.json')
            if value['training'].get('strategy') == 'de_novo':
                required.difference_update({'mapping.tsv', 'mapping.png'})
            return required
        if tool in ko.TOOLS:
            # Optional panels depend on comparable populations and a usable reference projection.
            names = set(files) - {'distances.png','reference-displacement.png','reference.png'}
            names.update(set(titles).intersection(value['output_files']))
            if tool == ko.SHIFT and not value['provenance'].get('comparison_recomputed'):
                names = {n for n in names if not n.startswith('comparison')}
            return names
        if tool == PT_PREDICT:
            if value['provenance'].get('baseline_unavailable'):
                return {'predicted.h5ad', 'pt-signal.png'}
            required = {'predicted.h5ad', 'changes.tsv.gz', 'pt-signal.png', 'pt-change.png'}
            if value['provenance']['state_projection'] == 'Joint UMAP':
                required.add('pt-states.png')
            if value['provenance']['state_projection'] == 'Not requested':
                required.update(('change-summary.tsv','largest-changes.tsv','response-overview.png'))
            return required
        if tool in (OSP_TRAIN, PT_TRAIN):
            periodic = [name for name in value['output_files']
                        if name.startswith('checkpoint_step_') and name.endswith('.pth')
                        and name[16:-4].isdigit()]
            return (*(key for key in files if key not in ('resume.json','optimizer.pt', *FILES) or key in value['output_files']), *periodic)
        if tool == OSP_PREDICT:
            if value['provenance'].get('baseline_unavailable'):
                return ['predicted.h5ad', 'osp-signal.png']
            required = ['predicted.h5ad']
            if value['profile'] == old_profile:
                required.append('osp.png')
            else:
                required.extend(['osp-signal.png','osp-change.png'])
                if value['provenance']['state_projection'] == 'Not requested':
                    required.extend(('changes.tsv.gz','change-summary.tsv','largest-changes.tsv','response-overview.png'))
                if value['provenance']['state_projection'] == 'Joint UMAP':
                    required.append('osp-states.png')
                if value['profile'] == previous:
                    return required
                if value['provenance']['truth_cells']:
                    required.append('osp-fitting.png')
                    if 'da_ccres.tsv.gz' in value['output_files']:
                        required.append('osp-da-changes.png')
                    if any('up' in v or 'down' in v for v in value['provenance']['evaluation']['direction_accuracy'].values()):
                        required.append('osp-direction.png')
            if value['provenance']['truth_cells']:
                required.append('metrics.json')
                if 'da_ccres.tsv.gz' in value['output_files']:
                    required.append('da_ccres.tsv.gz')
            return required
        if tool == QDM:
            if value['profile'] == profile:
                return (['query.h5ad', 'metrics.json', 'neighbors.tsv.gz']
                        if value['arguments'].get('query_task', 'map') == 'map' else ['query.h5ad'])
            required = ['query.h5ad','metrics.json','neighbors.tsv.gz']
            if value['profile'] == old_profile:
                return required + ['qdm.png']
            prov=value['provenance']
            umap=prov['visualization']['method']=='Scanpy joint UMAP'
            if umap: required.append('qdm-source.png')
            if prov['transfer_status']=='performed':
                required.append('qdm-composition.png')
                if umap: required.append('qdm-transfer.png')
            return required
        if value['profile'] != old_profile and tool in (PREDICT,IMPUTE):
            required = [DATA_FILES[tool],*titles]
            if tool==PREDICT and 'classification-umap.png' not in value['output_files']:
                required.remove('classification-umap.png')
            return required
        if value['profile'] != old_profile and tool == RDI:
            required = {'reference.h5ad', 'model.pth', 'classifier.pth', 'matching.tsv', 'training.json'}
            if value['profile'] == figures_profile:
                required.update(('rdi-batch.png', 'metrics.json'))
            else:
                required.update(('training_history.tsv', 'training_summary.json'))
            return required.union(value['output_files'])
        return value['output_files']

    def publication_outputs(value):
        # The accepted result of an older training run contains only the model port.
        if tool == RDI_TRAIN and value['profile'] == old_profile:
            return {'model': 'model.pth'}
        return outputs

    publication = NativePublication(tool=tool, kind=kind, contract=kind+'.v1',
        profile=profile, historical_profiles=({old_profile, figures_profile, previous} - {profile}
            if tool not in ko.TOOLS else ()),
        verifier=dict(id='agent.'+kind, compatibility_version='1'), files=publication_files,
        arguments=_serialize, outputs=publication_outputs)
    result_fields = dict(status=(str,), method=(str,), species=(str,), n_cells=(int,), runtime_seconds=(float,),
                         manifest_path=(str,), manifest_sha256=(str,))
    for prefix in outputs:
        result_fields[prefix+'_path'] = (str,)
        result_fields[prefix+'_sha256'] = (str,)
    return SimpleNamespace(TOOL=tool, KIND=kind, OUTPUTS=outputs, RESULT_FIELDS=result_fields, publication=publication, CONTRACT=publication.contract,
        VERIFIER=publication.verifier, FIGURES=figures, DELIVERY_FILES=files, load=publication.load, result=publication.result,
        verify_result=publication.verify_result, arguments=_serialize, execute=partial(execute,tool))


def execute(tool, values, execution_identity=None, *, prior=None, checkpoint_parent=None):
    if tool == PREDICT and 'rare_threshold' in values:
        _validate_rare_threshold(values['rare_threshold'])
    args = _serialize(values)
    if tool == PT_TRAIN and any(args.pop(key, None) is not None for key in PT_DECLARATIONS):
        raise ValueError('Supervision declarations require scientific preparation.')
    if prior is None and tool in (OSP_TRAIN, PT_TRAIN):
        from agent.orchestration.prior_outputs import prior_stages
        prior = list(prior_stages(tool))
    if tool in TRAINERS and not args.get('resume_checkpoint') and (
            args.get('checkpoint_step') or args.get('checkpoint_selection') in ('latest','choose')):
        raise ValueError('Select an exact checkpoint through preparation before execution.')
    if tool in TRAINERS and checkpoint_parent is None:
        from agent.tools.models.training_checkpoint import parent
        checkpoint_parent = parent(tool, args)
    return call('cell_representation', dict(tool=tool, values=args, execution_identity=execution_identity,
                prior=prior, checkpoint_parent=checkpoint_parent),
                lambda: _execute(tool, args, execution_identity, prior=prior, checkpoint_parent=checkpoint_parent))


def initialize_epizoo_species_model(output_dir, *, strategy=None, species=None, assembly=None, input_path=None,
        vocabulary_path=None, reference_species=None, genome_resource_id=None, seam_resource_id=None,
        model_resource_id=None, chain_resource_id=None, batch_size=128, device='cuda', seed=0,
        weights_path=None, weights_sha256=None, model_config_path=None, model_config_sha256=None,
        num_attention_heads=None, use_flash_attn=None):
    return execute(species_models.INITIALIZE, locals())


def compare_cross_species_cells(anchor_path, partner_path, output_dir, *, anchor_label=None, partner_label=None,
                                representation='raw', project=False, seed=0):
    return execute(cross.COMPARE, locals())


def transfer_cross_species_cell_labels(anchor_path, partner_path, output_dir, *, direction='anchor_to_partner',
                                       anchor_label=None, partner_label=None, k=20):
    return execute(cross.TRANSFER, locals())


def initialize_epizoo_joint_model(output_dir, *, species=None, assembly=None, input_path=None,
        vocabulary_path=None, reference_species=None, trained_model_path=None, trained_model_sha256=None,
        genome_resource_id=None, seam_resource_id=None, model_resource_id=None, chain_resource_id=None,
        batch_size=128, device='cuda', seed=0,
        weights_path=None, weights_sha256=None, model_config_path=None, model_config_sha256=None,
        num_attention_heads=None, use_flash_attn=None):
    return execute(species_models.JOINT, locals())


def posttrain_epizoo_model(input_path, output_dir, trained_model_path=None, trained_model_sha256=None, *,
        method='epizoo', species=None, assembly=None, steps=1000, warmup_steps=None, learning_rate=5e-5,
        cca_alpha=1, max_length=8192, batch_size=1, seed=0, device='cuda', recompute_df=False,
        additional_input_path=None, matrix_semantics=None, additional_matrix_semantics=None,
        partner_input_path=None, partner_matrix_semantics=None, partner_species=None, partner_assembly=None,
        num_attention_heads=None, use_flash_attn=None,
        weights_path=None, weights_sha256=None, model_config_path=None, model_config_sha256=None, df_corpus_cells=None,
        model_vocabulary_path=None, model_vocabulary_sha256=None,
        model_mapping_path=None, model_mapping_sha256=None,
        document_frequency_path=None, document_frequency_sha256=None,
        joint_members_path=None, joint_members_sha256=None,
        anchor_vocabulary_path=None, anchor_vocabulary_sha256=None,
        anchor_input_path=None, anchor_input_sha256=None,
        anchor_filter_path=None, anchor_filter_sha256=None,
        anchor_frequency_path=None, anchor_frequency_sha256=None,
        partner_frequency_path=None, partner_frequency_sha256=None):
    return execute(species_models.POSTTRAIN, locals())


def extract_cell_embeddings(input_path, output_dir, method=None, species=None, assembly=None, *, trained_model_path=None,
                            trained_model_sha256=None, model_resource_id=None, matrix_semantics=None, batch_size=None,
                            max_length=8192, device='cuda', seed=0, dataset_role=None, model_dtype=None,
                            cancer_column=None, cancer_label=None,
        weights_path=None, weights_sha256=None, model_config_path=None, model_config_sha256=None, model_labels=None, df_corpus_cells=None,
        model_vocabulary_path=None, model_vocabulary_sha256=None,
        model_mapping_path=None, model_mapping_sha256=None,
        document_frequency_path=None, document_frequency_sha256=None,
        joint_members_path=None, joint_members_sha256=None,
        anchor_vocabulary_path=None, anchor_vocabulary_sha256=None,
        anchor_input_path=None, anchor_input_sha256=None,
        anchor_filter_path=None, anchor_filter_sha256=None,
        anchor_frequency_path=None, anchor_frequency_sha256=None,
        partner_frequency_path=None, partner_frequency_sha256=None,
        num_attention_heads=None, use_flash_attn=None, moe_top_k=None):
    return execute(EMBED, locals())


def embedding_batch_size(method, batch_size):
    if batch_size is not None:
        return batch_size
    return 64 if method == 'epiagent' else 4


def fine_tune_foundation_model(input_path, output_dir, method=None, species=None, assembly=None, steps=None, *,
                               strategy=None, model_resource_id=None, matrix_semantics=None, batch_size=None,
                               max_length=8192, device='cuda', seed=0, learning_rate=None, warmup_steps=None,
                               log_steps=None, model_type=None,
                               cancer_column=None, cancer_labels=None, cca_alpha=None, use_amp=None,
                               weight_decay=None, epoch_decay=None, scheduler=None,
        save_steps=None, resume_checkpoint=None, warm_start=False, extra_steps=None,
        checkpoint_selection=None, checkpoint_step=None,
        trained_model_path=None, trained_model_sha256=None, weights_path=None, weights_sha256=None,
        model_config_path=None, model_config_sha256=None, num_attention_heads=None, use_flash_attn=None,
        model_labels=None):
    return execute(TRAIN, locals())


def train_cell_type_classifier(input_path, output_dir, method, species, assembly, steps, label_column=None, *,
                               label_table_path=None, table_label_column=None, cell_id_column=None,
                               validation_path=None, validation_label_column=None, validation_matrix_semantics=None,
                               model_resource_id=None, matrix_semantics=None, batch_size=2, max_length=8192,
                               device='cuda', seed=0, learning_rate=None, warmup_steps=None, log_steps=None,
        save_steps=None, resume_checkpoint=None, warm_start=False, extra_steps=None,
        checkpoint_selection=None, checkpoint_step=None,
        trained_model_path=None, trained_model_sha256=None, weights_path=None, weights_sha256=None,
        model_config_path=None, model_config_sha256=None, num_attention_heads=None, use_flash_attn=None,
        model_labels=None, from_backbone=None):
    return execute(CLASSIFIER, locals())


def predict_cell_types(input_path, output_dir, method, species, assembly, *, trained_model_path=None,
                       trained_model_sha256=None, model_resource_id=None, matrix_semantics=None,
                       tissue_scope=None, filter_rare=None, rare_threshold=0.005, embeddings=False,
                       batch_size=4, max_length=8192, device='cuda', seed=0,
        weights_path=None, weights_sha256=None, model_config_path=None, model_config_sha256=None, model_labels=None,
        num_attention_heads=None, use_flash_attn=None, moe_top_k=None):
    return execute(PREDICT, locals())


def train_imputation_model(input_path, output_dir, method, species, assembly, steps, *,
                           strategy=None, model_resource_id=None, matrix_semantics=None, batch_size=2,
                           max_length=8192, device='cuda', seed=0, learning_rate=None, warmup_steps=None,
                           log_steps=None, scheduler=None,
        save_steps=None, resume_checkpoint=None, warm_start=False, extra_steps=None,
        checkpoint_selection=None, checkpoint_step=None,
        trained_model_path=None, trained_model_sha256=None, weights_path=None, weights_sha256=None,
        model_config_path=None, model_config_sha256=None, num_attention_heads=None, use_flash_attn=None):
    return execute(DI, locals())


def integrate_reference_data(input_path, output_dir, method, species, assembly, *, steps=200000,
                             batch_label='dataset', label_column=None, model_resource_id=None,
                             matrix_semantics=None, batch_size=5, inference_batch_size=8,
                             max_length=8192, device='cuda', seed=0, learning_rate=5e-4,
                             classifier_learning_rate=1e-5, weight_decay=0.01, warmup_steps=30000,
                             log_steps=1000, save_steps=50000,
                             ot_max_iterations=DEFAULT_OT_ITERATIONS,
        resume_checkpoint=None, warm_start=False, extra_steps=None,
        checkpoint_selection=None, checkpoint_step=None,
        trained_model_path=None, trained_model_sha256=None, weights_path=None, weights_sha256=None,
        model_config_path=None, model_config_sha256=None, num_attention_heads=None, use_flash_attn=None,
        model_labels=None, auxiliary_path=None, auxiliary_sha256=None):
    return execute(RDI, locals())


def train_rdi_model(input_path, output_dir, method, species, assembly, *, steps=200000,
                             batch_label='dataset', label_column=None, model_resource_id=None,
                             matrix_semantics=None, batch_size=5, inference_batch_size=8,
                             max_length=8192, device='cuda', seed=0, learning_rate=5e-4,
                             classifier_learning_rate=1e-5, weight_decay=0.01, warmup_steps=30000,
                             log_steps=1000, save_steps=50000,
                             ot_max_iterations=DEFAULT_OT_ITERATIONS,
        resume_checkpoint=None, warm_start=False, extra_steps=None,
        checkpoint_selection=None, checkpoint_step=None,
        trained_model_path=None, trained_model_sha256=None, weights_path=None, weights_sha256=None,
        model_config_path=None, model_config_sha256=None, num_attention_heads=None, use_flash_attn=None,
        model_labels=None, auxiliary_path=None, auxiliary_sha256=None):
    return execute(RDI_TRAIN, locals())


def infer_reference_embeddings(input_path, output_dir, method, species, assembly, *, trained_model_path=None,
        trained_model_sha256=None, batch_label=None, label_column=None, model_resource_id=None,
        matrix_semantics=None, batch_size=None, max_length=None, device=None, seed=None, is_random=None,
        zero_shot=False,
        weights_path=None, weights_sha256=None, model_config_path=None, model_config_sha256=None, model_labels=None,
        num_attention_heads=None, use_flash_attn=None):
    return execute(RDI_INFER, locals())


def map_query_data(input_path, output_dir, method='epiagent', species='human', assembly='hg38',
                   trained_model_path=None, trained_model_sha256=None, *, model_resource_id=None, matrix_semantics=None,
                   k=20, reference_label=None, batch_size=None, reference_path=None, transfer_labels=True, query_task='map',
                   weights_path=None, weights_sha256=None, model_config_path=None, model_config_sha256=None,
                   num_attention_heads=None, use_flash_attn=None,
                   max_length=None, seed=None, is_random=None, device=None):
    return execute(QDM, locals())


def train_osp_model(input_path, output_dir, method, species, assembly, steps, condition_column,
                    resting_label, stimulated_label, cell_type_column=None, *, matching_mode='cell_type',
                    model_resource_id=None, matrix_semantics=None, batch_size=2, max_length=8192,
                    device='cuda', seed=0, learning_rate=4e-5, warmup_steps=30000, log_steps=500,
                    ot_max_iterations=DEFAULT_OT_ITERATIONS,
        save_steps=None, resume_checkpoint=None, warm_start=False, extra_steps=None,
        checkpoint_selection=None, checkpoint_step=None,
        trained_model_path=None, trained_model_sha256=None, weights_path=None, weights_sha256=None,
        model_config_path=None, model_config_sha256=None, num_attention_heads=None, use_flash_attn=None,
        auxiliary_path=None, auxiliary_sha256=None):
    return execute(OSP_TRAIN, locals())


def predict_osp_response(input_path, output_dir, method, species, assembly, trained_model_path=None,
                         trained_model_sha256=None, *, cell_type_column=None, condition_column=None,
                         query_population=None, query_resting_label=None, query_stimulated_label=None,
                         model_resource_id=None, matrix_semantics=None, batch_size=None, max_length=None,
                         seed=None, device=None,
        weights_path=None, weights_sha256=None, model_config_path=None, model_config_sha256=None,
        num_attention_heads=None, use_flash_attn=None):
    return execute(OSP_PREDICT, locals())


def train_pt_model(input_path, output_dir, method, species, assembly, steps, condition_column,
                   control_label, *, training_genes=None, held_out_genes=None, supervision=None,
                   context_column=None, modality=None,
                   feature_mode='top', top_n=50000, features=None, model_resource_id=None,
                   matrix_semantics=None, batch_size=2, max_length=8192, device='cuda', seed=0,
                   learning_rate=5e-5, warmup_steps=10000, log_steps=500, scheduler=None,
                   ot_max_iterations=DEFAULT_OT_ITERATIONS,
        save_steps=None, resume_checkpoint=None, warm_start=False, extra_steps=None,
        checkpoint_selection=None, checkpoint_step=None,
        trained_model_path=None, trained_model_sha256=None, weights_path=None, weights_sha256=None,
        model_config_path=None, model_config_sha256=None, num_attention_heads=None, use_flash_attn=None,
        model_labels=None, decoder_path=None, decoder_sha256=None):
    return execute(PT_TRAIN, locals())


def prepare_projection(arguments, context):
    if arguments.get('reference_path') is None:
        return arguments
    from .response_projection import measured_reference
    from .prediction_evaluation import prepare_response_reference
    measured_reference(arguments)
    return prepare_response_reference(arguments, context, projection=True)


def project_response_umap(input_path, output_dir, *, include_measured=None, reference_path=None, reference_label=None,
                          reference_assembly=None, reference_matrix_semantics=None, stimulated_label=None, seed=None):
    return execute(PROJECT, {k:v for k,v in locals().items() if v is not None})


def predict_pt_response(input_path, output_dir, method, species, assembly, trained_model_path=None,
                        trained_model_sha256=None, *, target_genes, query_population=None,
                        condition_column=None, control_label=None, context_column=None, model_resource_id=None,
                        matrix_semantics=None, batch_size=None, max_length=None, device=None, seed=None,
        weights_path=None, weights_sha256=None, model_config_path=None, model_config_sha256=None, model_labels=None,
        decoder_path=None, decoder_sha256=None, features=None, feature_mode=None,
        num_attention_heads=None, use_flash_attn=None):
    return execute(PT_PREDICT, locals())


def impute_accessibility(input_path, output_dir, method, species, assembly, trained_model_path=None,
                         trained_model_sha256=None, *, model_resource_id=None, matrix_semantics=None,
                         feature_mode='top', top_n=50000, features=None, embeddings=False,
                         batch_size=4, max_length=8192, device='cuda', seed=0,
                         feature_axis_path=None, feature_axis_sha256=None,
        weights_path=None, weights_sha256=None, model_config_path=None, model_config_sha256=None,
        num_attention_heads=None, use_flash_attn=None, moe_top_k=None):
    return execute(IMPUTE, locals())


def simulate_ccre_knockout(output_dir, *, method='epiagent', species='human', assembly='hg38', input_path=None, targets=None,
        baseline_embedding_path=None, target_mode=None, genes=None, regions=None, group_column=None, upstream_window=5000, scenario_mode='independent', combinations=None,
        query_kind='real', query_size=None, mixing_proportion=.5, random_repeats=0,
        population_column=None, population_value=None, reference_path=None, reference_sha256=None,
        tfidf_mode=None, trained_model_path=None, trained_model_sha256=None, model_resource_id=None,
        matrix_semantics=None, max_length=None, device=None, batch_size=None, seed=None,
        weights_path=None, weights_sha256=None, model_config_path=None, model_config_sha256=None):
    return execute(ko.SIMULATE, locals())


def build_cell_state_reference(input_path, output_dir, state_column=None, state_a=None, state_b=None,
        *, method='epiagent', species='human', assembly='hg38', reference_size=None, state_b_input_path=None, state_b_matrix_semantics=None, baseline_embedding_path=None, tfidf_mode=None, trained_model_path=None, trained_model_sha256=None,
        model_resource_id=None, matrix_semantics=None, max_length=None, device=None, batch_size=None, seed=None,
        ot_max_iterations=DEFAULT_OT_ITERATIONS,
        weights_path=None, weights_sha256=None, model_config_path=None, model_config_sha256=None):
    return execute(ko.REFERENCE, locals())


def analyze_knockout_state_shift(output_dir, reference_path, reference_sha256, knockout_path, knockout_sha256,
                                 *, method='epiagent', species='human', assembly='hg38', k=20):
    return execute(ko.SHIFT, locals())


def evaluate_ccre_knockout(input_path, output_dir, knockout_path, knockout_sha256, observed_column, observed_populations,
                           *, method='epiagent', species='human', assembly='hg38', matrix_semantics=None, context_column=None,
                           ot_max_iterations=DEFAULT_OT_ITERATIONS, plot=True):
    return execute(ko.EVALUATE, locals())


def native_device(value):
    """Use PyTorch spelling for CPU and CUDA, including explicit indices."""
    if isinstance(value, str) and re.fullmatch(r'(?:cpu|cuda)(?::[0-9]+)?', value, re.IGNORECASE | re.ASCII):
        return value.lower()
    return value


WARMUP_DIVISOR = 5
CANCER_WARMUP_LIMIT = 200


def automatic_warmup(tool, arguments):
    if arguments.get('warmup_steps') is None:
        if tool == species_models.POSTTRAIN:
            return dict(divisor=WARMUP_DIVISOR)
        if tool == TRAIN and arguments.get('model_type') == cancer.MODEL_TYPE:
            return dict(divisor=WARMUP_DIVISOR, limit=CANCER_WARMUP_LIMIT)


def warmup_default(steps, *, divisor=WARMUP_DIVISOR, limit=None):
    return min(steps // divisor, limit) if limit is not None else steps // divisor


def _foundation_defaults(options, cancer_model):
    if options.get('batch_size') is None:
        options['batch_size'] = 4 if cancer_model else 2
    if cancer_model:
        for key, default in dict(steps=1000, learning_rate=5e-5, cca_alpha=1, log_steps=50,
                                 use_amp=True, weight_decay=0.01, epoch_decay=0.9).items():
            if options.get(key) is None:
                options[key] = default
        if options.get('warmup_steps') is None:
            options['warmup_steps'] = warmup_default(options['steps'], limit=CANCER_WARMUP_LIMIT)


def _epiagent_defaults(tool):
    from epiagent import train
    fn = {CLASSIFIER: train.fine_tune_epiagent_for_SCA, OSP_TRAIN: train.fine_tune_epiagent_for_OSP}.get(
        tool, train.fine_tune_epiagent_for_UFE)
    defaults = {k: v.default for k, v in inspect.signature(fn).parameters.items()}
    if tool == DI:
        from agent.tools.models.epiagent import DI_SCHEDULER
        defaults['scheduler'] = DI_SCHEDULER
    return defaults


def training_review(tool, arguments):
    """Editable loop settings, resolved as in execution without binding omitted options."""
    from . import epizoo_sequence
    name = tool.name
    if name == epizoo_sequence.TRAIN:
        return epizoo_sequence.training_review(arguments)
    posttrain = name == species_models.POSTTRAIN
    if name not in TRAINERS and not posttrain:
        return {}
    args = dict(arguments)
    cancer_model = name == TRAIN and args.get('model_type') == cancer.MODEL_TYPE
    if name == TRAIN:
        _foundation_defaults(args, cancer_model)
    signature = inspect.signature(globals()[name]).parameters
    fields = ['steps', 'batch_size', 'learning_rate', 'warmup_steps', 'log_steps', 'save_steps',
              'max_length', 'seed', 'device', 'ot_max_iterations']
    defaults = {}
    if posttrain:
        fields.extend(('cca_alpha', 'recompute_df'))
        defaults['warmup_steps'] = warmup_default(args.get('steps', signature['steps'].default))
    elif cancer_model or args.get('method') == 'epizoo':
        # The managed complete checkpoint interval is EpiAgent-only.
        fields.remove('save_steps')
        from epizoo.train.annotation import AnnotationTrainConfig
        from epizoo.train.cancer import CancerTrainConfig
        from epizoo.train.finetune import FineTuneConfig
        config = AnnotationTrainConfig if name == CLASSIFIER else CancerTrainConfig if cancer_model else FineTuneConfig
        defaults = {k: v.default for k, v in inspect.signature(config).parameters.items()}
        defaults['learning_rate'] = defaults['lr']
        if cancer_model:
            fields.extend(('cca_alpha', 'use_amp', 'weight_decay', 'epoch_decay'))
        elif name in (TRAIN, DI):
            fields.append('strategy')
            defaults['strategy'] = FULL_STRATEGY if name == DI else DEFAULT_STRATEGY
    elif name in (RDI, RDI_TRAIN):
        fields.extend(('classifier_learning_rate', 'weight_decay', 'inference_batch_size'))
    else:
        defaults = _epiagent_defaults(name)
        fields.append('scheduler')
    if args.get('resume_checkpoint') and not args.get('warm_start'):
        fields = ['extra_steps' if args.get('extra_steps') else 'steps', 'log_steps', 'save_steps', 'device']
    review = {}
    for key in fields:
        if key not in tool.optional_arguments and key not in tool.required_arguments:
            continue
        value = args.get(key, signature[key].default)
        if value is inspect.Parameter.empty or value is None:
            value = defaults.get(key)
        if key == 'steps' and args.get('resume_checkpoint') and key not in args:
            value = None
        review[key] = value
    return review


def effective_options(tool, args):
    """Apply native defaults without signing or forwarding preparation-only fields."""
    bound = inspect.signature(globals()[tool]).bind(**args)
    bound.apply_defaults()
    if tool == PT_TRAIN:
        for key in PT_DECLARATIONS:
            bound.arguments.pop(key)
    if tool == TRAIN and bound.arguments['method'] == 'epiagent' and bound.arguments['batch_size'] is None:
        bound.arguments['batch_size'] = 2
    return bound.arguments


def _training_settings(tool, options):
    """Compare effective scientific options, including defaults delegated to the trainer."""
    controls = CHECKPOINT_CONTROLS | {'output_dir', 'device', 'save_steps', 'log_steps'}
    values = _serialize({k:v for k,v in options.items() if k not in controls
                         and (k not in MODEL_ARGUMENTS or tool not in DIRECT_TRAINERS and v is not None)})
    if tool == TRAIN:
        # These fields were part of the original EpiAgent signature.
        values.update(trained_model_path=None, trained_model_sha256=None)
    if tool in (TRAIN, CLASSIFIER, DI, PT_TRAIN):
        defaults = _epiagent_defaults(tool)
        for key in ('learning_rate', 'warmup_steps', 'scheduler'):
            if key in values and values[key] is None:
                values[key] = defaults[key]
    return values


def training_contract(tool, options, source_pins, parent=None, input_sha=None):
    from agent.tools.models.training_checkpoint import digest
    settings = _training_settings(tool, options)
    if parent and 'arguments' in parent:
        _checkpoint_inputs(tool, parent, settings, source_pins, input_sha, options['warm_start'])
    return digest([tool, settings, source_pins])


def _checkpoint_inputs(tool, parent, settings, source_pins, input_sha, warm):
    """Use RunStore evidence when the receipt has no separate scientific contract."""
    from agent.tools.models.training_checkpoint import digest
    previous = effective_options(tool, parent['arguments'])
    root = Path(previous['output_dir'])
    if not warm:
        old = _training_settings(tool, previous)
        if parent['manifest_sha256']:
            saved, _ = OWNERS[tool].load(root/'manifest.json', parent['manifest_sha256'])
            if saved['sources'] != source_pins:
                raise ValueError('Checkpoint scientific input files changed')
            config = saved['training'].get('training_config', {})
            for key in ('learning_rate', 'warmup_steps', 'scheduler'):
                if key in old and key in config:
                    old[key] = config[key]
        elif previous.get('label_table_path'):
            raise ValueError('Cannot establish the original classifier label table identity')
        changed = [key for key in old if old[key] != settings[key]]
        if changed:
            raise ValueError('Checkpoint training settings changed: ' + ', '.join(changed))
        return

    if tool == OSP_TRAIN:
        parent['axes'] = digest([previous['resting_label'], previous['stimulated_label']])
        return
    selectors = {
        CLASSIFIER: ('label_column', 'label_table_path', 'table_label_column', 'cell_id_column'),
        RDI: ('batch_label',), RDI_TRAIN: ('batch_label',),
        PT_TRAIN: ('condition_column', 'control_label', 'context_column', 'training_genes',
                   'feature_mode', 'features', 'top_n', 'matrix_semantics'),
    }
    if tool not in selectors:
        return
    # The same measured input and selectors determine the same order even if
    # training was interrupted before a result manifest could be published.
    if (input_sha and input_sha == parent['source_sha256'] and not previous.get('label_table_path')
            and all(previous[key] == settings[key] for key in selectors[tool])):
        return
    axis = 'perturbation genes and decoder features' if tool == PT_TRAIN else 'classifier labels'
    if not parent['manifest_sha256']:
        raise ValueError(f'Cannot establish ordered {axis} from the original checkpoint input')
    saved, _ = OWNERS[tool].load(root/'manifest.json', parent['manifest_sha256'])
    training = saved['training']
    if tool == PT_TRAIN:
        from agent.tools.models.epiagent_pt import saved_axes
        axes = saved_axes(root, training, saved['files'])
    else:
        axes = training['classes'] if tool == CLASSIFIER else training['batches']
    parent.update(axes=digest(axes), axis=axis)


def _execute(tool, args, execution_identity, *, prior=None, checkpoint_parent=None,
             embedding_source=None, original=None, count_slot='X'):
    from . import ccre_evolution
    if tool == PROJECT:
        from .response_projection import execute as project
        return project(args, execution_identity)
    if tool == ccre_evolution.REVIEW:
        from .ccre_refinement import evidence
        return evidence(**args)
    if tool in ccre_evolution.KINDS:
        return ccre_evolution.execute(tool, args, execution_identity)
    if tool in cross.KINDS:
        return cross.execute(tool, args, execution_identity)
    external = _external(tool,args) if tool == EMBED else None
    if tool in species_models.MODELS:
        return species_models.execute(tool, args, execution_identity, model_inputs.configuration(args))
    if tool == EMBED and (species_models.is_species_model(args, external) or
            args.get('method') in (None, 'epizoo') and species_models.parent_operation(
                args.get('trained_model_path'), args.get('trained_model_sha256'))):
        if args.get('model_dtype') is not None:
            raise ValueError('Explicit model precision applies to official EpiZoo embedding extraction')
        return species_models.execute(tool, args, execution_identity, external,
                                      embedding_source=embedding_source, original=original, count_slot=count_slot)
    if tool in (OSP_TRAIN, OSP_PREDICT, PT_TRAIN, PT_PREDICT):
        # Set before the isolated worker first creates a CUDA BLAS handle.
        import os
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import random
    import time
    import anndata as ad
    import numpy as np
    import torch
    from agent.tools.models import epiagent, epizoo
    from agent.tools.data.model_ccre_matrix import measured_input
    owner = OWNERS[tool]
    training = tool in TRAINERS
    from agent.tools.training_progress import phase, observe_trainer
    if training or tool in (EMBED, PREDICT, IMPUTE, OSP_PREDICT, PT_PREDICT, RDI_INFER, QDM): phase('preparing_data')
    options = effective_options(tool, args)
    if 'ot_max_iterations' in options:
        budget = options['ot_max_iterations']
        if type(budget) is not int or budget < 1:
            raise ValueError('ot_max_iterations must be a positive integer')
    method, species = options['method'], options['species']
    if tool == EMBED:
        options['batch_size'] = embedding_batch_size(method, options['batch_size'])
    cancer_model = options.get('model_type') == cancer.MODEL_TYPE
    if method != 'epiagent' and options.get('scheduler') is not None:
        raise ValueError('Scheduler selection applies to EpiAgent training.')
    if embedding_source is None:
        root = Path(args['output_dir'])
        root.mkdir(parents=True, exist_ok=True)
        if any(root.iterdir()):
            raise ValueError('Model execution requires an empty result directory')
    sources = {str(args['input_path'])} if args.get('input_path') else set()
    reference = record = None
    if tool in HUMAN_ONLY:
        if not _human_epiagent(options):
            raise ValueError('This operation requires human hg38 EpiAgent')
        options['assembly'] = 'hg38'
    if tool == QDM:
        from agent.tools.models import epiagent_qdm as qdm
        if options['reference_path']:
            sources.add(str(options['reference_path']))
        query_before = snapshots(sources)
        original = (qdm.joint_input(args['input_path']) if options['query_task'] == 'joint'
                    else ad.read_h5ad(args['input_path']))
        if qdm.QUERY_KEY in original.obsm or options['query_task'] == 'joint':
            return qdm.reuse(original, root, args, options, query_before, execution_identity)
    if tool in ko.TOOLS:
        publications = ko.parents(tool,options,OWNERS)
        for role, value in publications.items():
            sources.add(str(options[role+'_path']))
            sources.update(row['path'] for row in value['files'])
        study_parent = publications.get('reference') or publications.get('knockout')
        if study_parent:
            ko.inherit(options,study_parent)
        for key,value in dict(max_length=8192, batch_size=8, device='cuda', tfidf_mode='local', seed=0).items():
            if options.get(key) is None:
                options[key] = value
        if tool == ko.SIMULATE and options['query_kind']=='synthetic' and 'reference' not in publications:
            raise ValueError('Select an accepted reference for a synthetic Query')
    options['device'] = native_device(options['device'])
    sources.update(str(options[k]) for k in ('label_table_path','validation_path','state_b_input_path') if options.get(k))
    feature_axis = options.get('feature_axis_path')
    feature_axis_sha = options.get('feature_axis_sha256')
    if feature_axis is not None or feature_axis_sha is not None:
        if (not feature_axis or not feature_axis_sha or options['feature_mode'] != 'explicit'
                or options['features'] is not None):
            raise ValueError('Select one exact feature axis for explicit reconstruction')
        sources.add(str(feature_axis))
    precision = options.get('model_dtype')
    if precision is not None and (tool != EMBED or method != 'epizoo'
                                  or precision not in ('float16', 'float32')):
        raise ValueError('Select float16 or float32 for official EpiZoo embedding extraction')
    resource_id = options.get('model_resource_id')
    if tool != EMBED:
        external = _external(tool, options)
    direct = checkpoint_parent and tool in DIRECT_TRAINERS
    if direct and (external or options.get('trained_model_path')):
        raise ValueError('Select one starting model or a saved training checkpoint.')
    # Separate initialization files from the data and preprocessing that define the stream.
    initial = model_inputs.attachments(options, 'decoder', 'auxiliary')
    saved = external
    checkpoint = options.get('weights_path')
    native_extract = tool == EMBED and method == 'epiagent' and options['matrix_semantics'] == 'native_tfidf'
    if options.get('trained_model_path') or options.get('trained_model_sha256'):
        if not all(options.get(k) for k in ('trained_model_path', 'trained_model_sha256')):
            raise ValueError('Select the trained model publication and its exact checksum')
        path = Path(options['trained_model_path'])
        trained = _model_owner(tool,path,options['trained_model_sha256']).publication
        if trained.tool == RDI_TRAIN or native_extract:
            # Check the selected manifest here and pin only consumed members below.
            manifest, sha = trained.load(path, options['trained_model_sha256'])
            result = trained.result(manifest, path, sha)
        else:
            manifest, result = trained.selected(path, options['trained_model_sha256'])
        saved = manifest.get('reference',manifest.get('training'))
        if tool == QDM and 'reference' in manifest:
            if not saved.get('model_path'):
                raise ValueError('Select the RDI model for query inference and bind this file as the reference.')
            result.update(model_path=saved['model_path'], model_sha256=saved['checkpoint_sha256'])
            initial[result['model_path']] = result['model_sha256']
        if cancer_model or cancer.is_cancer(saved):
            method = method or saved['method']
            species = species or saved['species']
            options['assembly'] = options['assembly'] or saved['assembly']
        same_species = species_match(saved['species'], species)
        if tool != EMBED and not same_species:
            raise ValueError('Selected checkpoint species differs.')
        required = {result['model_path']}
        if tool == QDM:
            if options['query_task'] != 'infer' and not options['reference_path']:
                if not result.get('analysis_path'):
                    raise ValueError('Select the reference embeddings for this model.')
                required.add(result['analysis_path'])
            if 'reference' in manifest:
                required.remove(result['model_path'])
        if tool in (OSP_TRAIN,RDI,RDI_TRAIN) and any(row['path'] == str(path.parent/'classifier.pth') for row in manifest['files']):
            options['auxiliary_path'] = str(path.parent/'classifier.pth')
            required.add(options['auxiliary_path'])
        if tool == PT_PREDICT or tool == PT_TRAIN and saved.get('graph'):
            required.add(str(path.parent/'decoder.tsv.gz'))
        model_files = [row for row in manifest['files'] if row['path'] in required]
        if len(model_files) != len(required):
            raise ValueError('Missing required trained model member')
        checkpoint = result['model_path']
        initial[str(path)] = options['trained_model_sha256']
        initial.update((row['path'], row['sha256']) for row in model_files)
        if same_species:
            if resource_id is None:
                resource_id = saved['model_resource']
            if not training and resource_id != saved['model_resource'] and (
                    not model_inputs.pinned_preprocessing(saved)):
                raise ValueError('Selected preprocessing resource differs from the trained model')
    if saved and saved.get('method', method) != method:
        raise ValueError('The selected method and model configuration differ.')
    cancer_model = cancer_model or cancer.is_cancer(saved)
    if cancer_model:
        method, species = method or 'epizoo', species or 'human'
        options['assembly'] = options['assembly'] or 'hg38'
        if method != 'epizoo' or not species_match(species, 'human') or not assembly_labels_match((options['assembly'], 'hg38')):
            raise ValueError('EpiZooCancer requires the official human hg38 EpiZoo vocabulary.')
    if tool == TRAIN:
        _foundation_defaults(options, cancer_model)
        if cancer_model:
            if options['strategy'] is not None:
                raise ValueError('EpiZooCancer uses full native SR + CCA training with frozen sequence embeddings.')
            options.update(model_type=cancer.MODEL_TYPE, method=method, species=species)
        elif any(options[key] is not None for key in ('cancer_column', 'cancer_labels', 'cca_alpha',
                                                     'use_amp', 'weight_decay', 'epoch_decay')):
            raise ValueError('These settings require EpiZooCancer training.')
        if type(options['steps']) is not int or options['steps'] <= 0:
            raise ValueError('Positive training budget required')
    catalog = library()
    if not resource_id:
        raise ValueError('Prepare and select the representation model resource before execution')
    entry = catalog.get(resource_id)
    resource = entry['resource']
    if entry['kind'] != 'representation_model' or resource['method'] != method or not species_match(species, resource['species']):
        raise ValueError('Prepared model resource does not match the selected method and species')
    options['species'] = species = resource['species']
    library_classifier = tool == PREDICT and saved is None
    official = library_classifier and bool(resource.get('official_classifier'))
    if tool != CLASSIFIER and not (tool == PREDICT and saved) and ('classes' in resource['files']) != library_classifier:
        raise ValueError('Selected resource has an incompatible scientific task')
    if official and options.get('tissue_scope') and options['tissue_scope'] != resource['tissue_scope']:
        raise ValueError('Selected classifier tissue scope differs')
    bindings = resource['files']
    if saved and not model_inputs.compatible_preprocessing(saved, resource, joint=tool == EMBED):
        raise ValueError('Query requires compatible model axes and preprocessing resources.')
    extend = tool == RDI_INFER and options['zero_shot'] and not saved
    if not extend and not saved and tool in (QDM, RDI_INFER, IMPUTE, OSP_PREDICT, PT_PREDICT):
        raise ValueError('Select a trained model.')
    frequency = Path(bindings['frequency']['path'])
    vocabulary = bindings['vocabulary']
    resources = {k:v for k,v in bindings.items() if k not in ('checkpoint', 'classes')}
    installed = {}
    if not saved and not direct and not extend:
        installed['checkpoint'] = bindings['checkpoint']
        checkpoint = installed['checkpoint']['path']
        if 'classes' in bindings and not options.get('from_backbone'):
            installed['classes'] = bindings['classes']
        initial.update((v['path'], v['sha256']) for v in installed.values())
    checkpoint = Path(checkpoint) if checkpoint else None
    # Pin only inputs consumed after inspecting the stored preparation.
    deferred_checkpoint = None
    if native_extract or (tool == RDI_INFER and options['trained_model_path'] and options['zero_shot']):
        deferred_checkpoint = initial.pop(str(checkpoint))
    if native_extract:
        resources = {}
    sources.update(initial)
    sources.update(row['path'] for row in resources.values())
    if tool == PT_TRAIN:
        pt_annotations = perturbation_panel.training_resources(catalog)
        pt_resources = {key: ref['path'] for key, ref in pt_annotations.items()}
        sources.update(pt_resources.values())
    elif tool == PT_PREDICT:
        ref = perturbation_panel.hgnc_resource(catalog, expected=saved.get('annotation_resources',{}).get('hgnc'))
        resources['hgnc'] = ref
        sources.add(ref['path'])
    baseline_publication = None
    if tool in (ko.SIMULATE,ko.REFERENCE) and options.get('baseline_embedding_path'):
        baseline = Path(options['baseline_embedding_path'])
        parent_path = baseline.parent/'manifest.json'
        parent_manifest, sha = OWNERS[EMBED].load(parent_path)
        verified = OWNERS[EMBED].publication.verify_publication(parent_path,expected_sha256=sha)
        if verified['analysis_path'] != str(baseline):
            raise ValueError('Selected embedding differs from its accepted output')
        baseline_publication = parent_manifest
        sources.update((str(baseline),str(parent_path)))
    gene_rows = []
    if tool == ko.SIMULATE and (options.get('target_mode')=='gene' or options.get('genes')):
        from .knockout_targets import annotation_files, candidates
        annotations=annotation_files(catalog)
        sources.update(r['path'] for r in annotations)
    before = snapshots(sources)
    if tool == QDM:
        before.update(query_before)
    if embedding_source is not None:
        sources.remove(embedding_source['path'])
    source_pins = file_pins(sources)
    if embedding_source is not None:
        source_pins.append(embedding_source)
    pins = {row['path']:row['sha256'] for row in source_pins}
    if tool == PT_TRAIN and any(pins[r['path']] != r['sha256'] for r in pt_annotations.values()):
        raise ValueError('The managed perturbation annotations changed during preparation')
    if any(pins[r['path']] != r['sha256'] for r in resources.values()):
        raise ValueError('Pretrained model or preprocessing resources changed during preparation')
    if feature_axis is not None:
        if pins[str(feature_axis)] != feature_axis_sha:
            raise ValueError('Selected feature axis bytes changed')
        from .peak_h5ad import read_axis_names
        selected_features = read_axis_names(feature_axis, 'var')
    if tool == ko.SIMULATE and (options.get('target_mode')=='gene' or options.get('genes')):
        if any(pins[r['path']] != r['sha256'] for r in annotations):
            raise ValueError('The managed target annotations changed')
        gene_rows=candidates(options['genes'],options['upstream_window'],vocabulary['path'],*annotations)
        if not gene_rows:
            raise ValueError('No candidates overlap the selected gene windows')
    elif tool == ko.SIMULATE and options.get('regions'):
        from .knockout_targets import region_candidates
        gene_rows=region_candidates(options['regions'],vocabulary['path'])
    if tool in ko.TOOLS:
        for role,parent in publications.items():
            if (pins[str(options[role+'_path'])]!=options[role+'_sha256']
                    or any(pins[r['path']]!=r['sha256'] for r in parent['files'])):
                raise ValueError('Selected study publication changed during preparation')
    if any(pins[path] != expected for path,expected in initial.items()):
        raise ValueError('Selected model file changed.')
    classes = model_inputs.installed_classes(resource) if 'classes' in installed else (saved or {}).get('classes')
    input_sha = pins.get(args.get('input_path'))

    def include_source(name, expected):
        if name not in pins:
            before.update(snapshots([name]))
            pin, = file_pins([name])
            source_pins.append(pin)
            source_pins.sort(key=lambda row: row['path'])
            pins[name] = pin['sha256']
        if pins[name] != expected:
            raise ValueError('Selected scientific source changed')

    # Only products that augment the original H5AD need its layers and representations.
    if tool in (PREDICT, RDI, RDI_INFER):
        original = ad.read_h5ad(args['input_path'])
    measured_source = matching = initial_embeddings = None
    retained = tool == RDI_INFER and 'X_epiagent_rdi' in original.obsm
    if tool == RDI_INFER and not external and not extend and trained.tool == RDI_TRAIN:
        from agent.tools.models.epiagent_rdi import matching_source
        if not retained:
            measured_source = matching_source(original, input_sha, options, manifest, current())
        candidate = Path(options['trained_model_path']).parent / 'matching.h5ad'
        if (measured_source or retained and options['zero_shot']) and candidate.exists():
            member, = (row for row in manifest['files'] if row['path'] == str(candidate))
            matching = member, saved
        elif not retained:
            measured_source = None
    if retained:
        from .clustering_evaluation import _json_compatible
        link = _json_compatible(original.uns.get('epiagent_rdi', {}))
        link.update(model_inputs.preprocessing_identity(link))
        if (not link.get('model_sha256') or link.get('vocabulary_sha256') != vocabulary['sha256']
                or not model_inputs.compatible_preprocessing(link, resource)):
            raise ValueError('Select compatible reference embeddings with their model and preprocessing identities.')
        if options['matrix_semantics'] and options['matrix_semantics'] != link.get('input_measurement'):
            raise ValueError('Existing reference measurement differs.')
        if extend:
            saved = dict(link, batches=link['batch_values'])
            if 'X_epiagent_zero_shot' not in original.obsm:
                from agent.tools.models.epiagent_rdi import linked_matching
                matching = linked_matching(current(), args['input_path'], input_sha)
        data, route, measured_sha = original, link['preparation'], link.get('measured_source_sha256')
    elif extend:
        raise ValueError('Select an RDI model for new integrated embeddings.')
    elif matching:
        data, route, measured_sha = original, saved['preparation'], saved['measured_source_sha256']
    elif tool in ko.TOOLS and input_sha is None:
        data, route, measured_sha = None, 'accepted_study', None
    elif (tool in HUMAN_ONLY and tool not in ko.TOOLS or tool == EMBED) and options['matrix_semantics'] == 'native_tfidf':
        from agent.tools.models import epiagent_rdi
        if method != 'epiagent':
            raise ValueError('This native TF-IDF input requires EpiAgent.')
        data = original if original is not None else ad.read_h5ad(args['input_path'])
        if tool == EMBED and 'epiagent_matching' in data.uns:
            initial_embeddings = epiagent_rdi.matching_input(data, bindings)
            route = 'rdi_matching_sentences'
        else:
            include_source(vocabulary['path'], vocabulary['sha256'])
            epiagent_rdi.validate_preprocessed_input(data, vocabulary, resource, options['assembly'])
            route = 'ordered_native_tfidf'
        measured_source, measured_sha = args['input_path'], input_sha
    else:
        data, route, measured_source, measured_sha = measured_input(args['input_path'], input_sha, vocabulary,
            assembly=options['assembly'], reference_assembly=resource['assembly'], context=current(),
            declared_measurement=options.get('matrix_semantics'), original=original, count_slot=count_slot)

    if measured_source is not None:
        include_source(measured_source, measured_sha)
    reference_settings = link if retained else {}
    if tool == QDM and options['query_task'] == 'map':
        if path := options['reference_path']:
            result = dict(analysis_path=path, analysis_sha256=pins[str(path)],
                          model_sha256=pins[str(checkpoint)], separate_reference=True)
            manifest = {'training': saved}
        label = options['reference_label'] if options['transfer_labels'] else ''
        prepared = qdm._reference(manifest, result, label)
        reference_settings = prepared[0].uns['epiagent_rdi']
        if reference_settings.get('vocabulary_sha256') != vocabulary['sha256']:
            raise ValueError('Reference and query require the same ordered vocabulary.')
        if external:
            saved = dict(saved, architecture={**reference_settings.get('architecture', {}), **saved['architecture']})
    if tool in (OSP_PREDICT, PT_PREDICT, RDI_INFER, QDM):
        defaults = dict(max_length=8192, seed=0, device='cuda', batch_size=8)
        if tool in (RDI_INFER, QDM):
            defaults['is_random'] = True
        if tool == QDM:
            options['explicit_inference'] = {key:args[key] for key in defaults if args.get(key) is not None}
        if tool == RDI_INFER:
            defaults.update(batch_label='dataset', label_column=None)
        for key, default in defaults.items():
            if options[key] is None:
                field = 'inference_batch_size' if tool in (RDI_INFER, QDM) and key == 'batch_size' else key
                options[key] = reference_settings.get(field, saved.get(field, default))
                if key == 'label_column' and options[key] not in original.obs:
                    options[key] = 'cell_type' if 'cell_type' in original.obs else None
    seed = options['seed']
    random.seed(seed)
    if tool in (OSP_TRAIN, OSP_PREDICT, PT_TRAIN, PT_PREDICT):
        from epiagent.train import _seed_osp
        _seed_osp(seed)
    else:
        np.random.seed(seed)
        torch.manual_seed(seed)
    device = options['device']
    start = time.monotonic()
    common = {key: options[key] for key in ('device', 'batch_size', 'max_length')}
    provenance = dict(method=method, species=species, assembly=options['assembly'], source_sha256=input_sha,
                      preparation=route, measured_source_sha256=measured_sha, model_resource=entry['id'],
                      checkpoint_sha256=deferred_checkpoint or pins.get(str(checkpoint)), seed=seed, **common)
    if external and not retained:
        provenance['model_source'] = 'external'
        if options.get('model_config_sha256'):
            provenance['model_config_sha256'] = options['model_config_sha256']
        if options.get('decoder_sha256'):
            provenance['decoder_sha256'] = options['decoder_sha256']
    if 'ot_max_iterations' in options:
        provenance['ot_max_iterations'] = options['ot_max_iterations']
    measurement = 'fragment_counts' if route == 'fragment_overlap_counts' else options['matrix_semantics']
    if measurement is not None:
        provenance['input_measurement'] = measurement
    cancer_ids = None
    if cancer_model:
        if training:
            data, cancer_ids, context = cancer.training_cells(data, options, saved if cancer.is_cancer(saved) else None)
        else:
            cancer_ids, context = cancer.inference_cells(data.obs, options, saved)
        provenance.update(context, model_type=cancer.MODEL_TYPE)
    elif tool == EMBED and any(options[key] is not None for key in cancer.CONTEXT_PARAMETERS):
        raise ValueError('Cancer-context embeddings require a trained EpiZooCancer model.')
    from agent.tools.models import cell_prediction as prediction
    classifier = tool in (CLASSIFIER, PREDICT)
    continuous = tool in (DI, IMPUTE) or tool == EMBED and (
        (saved or {}).get('task') == DI or (saved or {}).get('model_class') in ('EpiAgent_MSE', 'EpiZooDI'))
    n_cells = data.n_obs if data is not None else 0
    config = (saved or resource).get('architecture')
    if (training or cancer_model) and options.get('trained_model_sha256'):
        provenance['parent_model_sha256'] = options['trained_model_sha256']
    if training and method == 'epiagent':
        from agent.tools.training_progress import current as attempt
        from agent.tools.models.training_checkpoint import public_pointer, TrainingState
        run = attempt()
        if not run and checkpoint_parent:
            raise ValueError('Checkpoint restore requires a managed training attempt')
        if run:
            state = TrainingState(run, None, checkpoint_parent, source_sha256=input_sha,
                                  warm_start=options['warm_start'], extra_steps=options['extra_steps'])
            contract_pins = source_pins
            if direct and 'encoder' not in state.record:
                # Earlier receipts also signed the installed checkpoint descriptor.
                contract_pins = sorted([*source_pins, bindings['checkpoint']], key=lambda row:row['path'])
            elif tool in DIRECT_TRAINERS and initial:
                contract_pins = [row for row in source_pins if row['path'] not in initial]
            state.contract = training_contract(tool, options, contract_pins, checkpoint_parent, input_sha)
            options['_checkpoint'] = state
            provenance['checkpoint_parent'] = public_pointer(checkpoint_parent)
            if checkpoint_parent:
                provenance['training_start'] = 'warm_start' if options['warm_start'] else 'resume'
            if direct:
                record = state.record
                config = record.get('encoder', config)
                classes = record.get('classes')
                provenance['checkpoint_sha256'] = record['files']['model' if record['split'] else 'state']
                checkpoint = state.parameters()
    elif training and (options.get('save_steps') or checkpoint_parent):
        raise ValueError('Complete training state applies to EpiAgent')
    config = model_inputs.model_settings(config, options, method)
    if tool in (RDI_INFER, PT_PREDICT, OSP_PREDICT):
        saved = dict(saved, architecture=config or {})
    if training:
        provenance.setdefault('training_start', 'weights' if saved else 'pretrained')
        # The original EpiZoo checkpoint identifies the shared human/mouse token space.
        if method == 'epizoo' and saved and (origin := saved.get('resources', {}).get('checkpoint')):
            resources['checkpoint'] = origin
        training_resources = {k:{field:v[field] for field in ('sha256', 'size_bytes') if field in v}
                              for k,v in (resources | installed).items()}
    if tool == CLASSIFIER:
        labels = prediction.reference_labels(data, options['table_label_column'] if options['label_table_path'] else options['label_column'],
            options['label_table_path'], options['cell_id_column'])
        if options['from_backbone']:
            if direct:
                raise ValueError('A new head requires a weights source instead of a training-state restore.')
            classes = None
            if config:
                config.pop('num_classes', None)
        transfer = False if classes or direct else options['from_backbone']
        classes, encoded = prediction.encode_labels(labels, classes)
    reused = None
    if initial_embeddings:
        provenance['tfidf_frequency_usage'] = initial_embeddings['tfidf_frequency_usage']
        if epiagent_rdi.compatible_initial(initial_embeddings, provenance['checkpoint_sha256'], options, config):
            reused = data.obsm[epiagent_rdi.INITIAL]
            provenance['reused_embedding'] = epiagent_rdi.INITIAL
    if deferred_checkpoint and reused is None and not retained:
        include_source(str(checkpoint), deferred_checkpoint)
    if reused is None and (training or tool in (EMBED, PREDICT, IMPUTE, OSP_PREDICT, PT_PREDICT)):
        phase('loading_model')
    if method == 'epiagent' and (tool == EMBED or tool in ko.TOOLS):
        provenance['encoder'] = epiagent.encoder_settings(config)
    if tool in (RDI, RDI_TRAIN, RDI_INFER, OSP_TRAIN, PT_TRAIN):
        options['backbone_config'] = resource.get('architecture') if tool == RDI_INFER else config
        if training:
            options['initial_model'] = saved or {}
    if tool in ko.TOOLS:
        provenance['setting_sources'] = {
            k: ('execution_argument' if args.get(k) is not None else
                'accepted_study' if study_parent and k in study_parent['provenance']['study_model']
                else 'operation_default')
            for k in ('tfidf_mode','max_length','device','batch_size','seed')}
        provenance['study_model'] = {k: options.get(k) for k in ('trained_model_path','trained_model_sha256',
            'max_length','device','batch_size','tfidf_mode')}
        if external:
            provenance['study_model'].update({k:options[k] for k in ('weights_path','weights_sha256','model_config_path','model_config_sha256')})
        options['architecture'] = config
        provenance['study_model']['model_resource_id'] = resource_id
        provenance['vocabulary_sha256'] = vocabulary['sha256']
        if tool==ko.REFERENCE and options.get('state_b_input_path'):
            second=options['state_b_input_path']
            other, other_route, other_source, other_sha=measured_input(second,pins[second],vocabulary,
                assembly=options['assembly'],reference_assembly=resource['assembly'],context=current(),
                declared_measurement=options['state_b_matrix_semantics'])
            include_source(other_source, other_sha)
            provenance['state_b_source']=dict(source_sha256=pins[second],measurement_source_sha256=other_sha,
                                              preparation=other_route,state_column=options.get('state_column'))
            data=ko.combine_states(data,other,options)
        if baseline_publication:
            if pins[str(baseline)]!=verified['analysis_sha256'] or pins[str(parent_path)]!=sha:
                raise ValueError('Selected baseline embeddings changed during preparation')
            provenance['prior_embedding_sha256'] = verified['analysis_sha256']
        if gene_rows and options.get('genes'):
            provenance['target_annotation'] = dict(hgnc_sha256=annotations[0]['sha256'],transcripts_sha256=annotations[1]['sha256'])
        if tool == ko.SIMULATE:
            provenance['scenarios'] = {k:options[k] for k in ('targets','scenario_mode','combinations','random_repeats','seed')}
        n_cells = ko.run(tool,data,checkpoint,bindings,options,publications,root,provenance,gene_rows,baseline_publication)
    elif tool in (OSP_TRAIN, OSP_PREDICT):
        from agent.tools.models import epiagent_osp
        if tool == OSP_TRAIN:
            record = epiagent_osp.train(data, checkpoint, frequency, root, options, provenance, training_resources, prior=prior, sources=before)
        else:
            n_cells = epiagent_osp.predict(data, checkpoint, frequency, root, options, provenance, bindings, saved)
    elif tool in (PT_TRAIN, PT_PREDICT):
        from agent.tools.models import epiagent_pt
        if tool == PT_TRAIN:
            provenance['annotation_resources'] = {role:pins[path] for role,path in pt_resources.items()}
            record = epiagent_pt.train(data, checkpoint, frequency, root, options, provenance, training_resources, pt_resources, prior=prior, sources=before)
            n_cells = record['training_cells']
        else:
            provenance['hgnc_sha256'] = ref['sha256']
            n_cells = epiagent_pt.predict(data, checkpoint, frequency, root, options, provenance, bindings, saved, ref['path'])
    elif tool in (RDI,RDI_TRAIN):
        from agent.tools.models.epiagent_rdi import integrate
        record = integrate(data, checkpoint, frequency, root, options, provenance, training_resources, train_only=tool==RDI_TRAIN, original=original)
    elif tool == RDI_INFER:
        from agent.tools.models.epiagent_rdi import reference_embeddings
        if extend:
            provenance['checkpoint_sha256'] = saved['model_sha256']
        reference = reference_embeddings(data, original, checkpoint, frequency, root, options, provenance,
                                         bindings, saved, matching, include_source)
    elif tool == QDM:
        qdm.infer_query(data, original, frequency, options, provenance, checkpoint, config, bindings)
        if options['query_task'] == 'map':
            qdm.map_query(original, root, options, provenance, manifest, result, prepared)
        phase('saving_result')
        original.write_h5ad(root/'query.h5ad')
    elif method == 'epiagent' and reused is None:
        if classifier:
            model = epiagent.load_classifier(checkpoint, classes, device, from_backbone=training and transfer, config=config)
        else:
            model = epiagent.load_model(checkpoint, device, continuous=continuous, from_backbone=training and not direct, config=config)
        if tool in (TRAIN, DI) and hasattr(model, 'signal_decoder'):
            decoder = (saved or {}).get('decoder_ccres', (config or {}).get('decoder_ccres'))
            if model.signal_decoder.out_features != data.n_vars or decoder is not None and not np.array_equal(decoder, data.var_names):
                raise ValueError('Native training requires the decoder in the full input cCRE order.')
        if tool == EMBED:
            phase('preparing_data')
        if initial_embeddings:
            sentences = data.obs['cell_sentences'].tolist()
        elif tool == EMBED and route == 'ordered_native_tfidf':
            sentences = epiagent_rdi.prepare_sentences(data, frequency, provenance)[1]
        else:
            prepared, sentences = epiagent.prepare(data, frequency, continuous=continuous)
            if tool not in (TRAIN, DI, IMPUTE):
                del prepared
    elif method == 'epizoo':
        architecture = ('EpiZooAnno' if classifier else 'EpiZooDI' if continuous else
                        'EpiZooCancer' if cancer_model else None)
        dtype = None if saved or library_classifier else torch.float32
        model = epizoo.load_model(checkpoint, device=device,
            architecture=architecture, config=config, lora=(saved or resource).get('lora'),
            from_backbone=training and (transfer if classifier else not cancer.is_cancer(saved)), num_classes=len(classes) if classifier else None,
            num_cancer_types=len(provenance['cancer_label_mapping']) if cancer_model else None,
            verified_sha256=pins[str(checkpoint)],
            dtype=getattr(torch, precision) if precision else dtype)
        if tool != EMBED:
            epizoo.check_vocabulary(model, species)
    if precision:
        provenance['model_dtype'] = precision
    if method == 'epizoo' and (classifier or tool == IMPUTE):
        sentences, prepared = epizoo.prepare_sentences(data, epizoo._normalize_species(species),
                                                       bindings, continuous=continuous)
    if training and tool not in (RDI, RDI_TRAIN, OSP_TRAIN, PT_TRAIN):
        if method=='epiagent':
            from agent.tools.models.training_checkpoint import attach
            attach(model, options, axes=classes if classifier else None)
            observe_trainer(model, root)
        if options['steps'] <= 0:
            raise ValueError('Positive training budget required')
        kwargs = {k: options[k] for k in ('learning_rate', 'warmup_steps', 'log_steps', 'save_steps') if options[k] is not None}
        model_class = type(model).__name__
        if method == 'epiagent' and continuous:
            model_class = 'EpiAgent_MSE'
        record = dict(provenance, task=tool, model_class=model_class, resources=training_resources,
                      parameters={k:v for k,v in options.items() if not k.startswith('_') and not k.endswith(('_path','_dir'))})
        if classifier:
            if options.get('label_table_path'):
                record['label_table_sha256'] = pins[options['label_table_path']]
            validation = None
            val_path = options.get('validation_path')
            if val_path:
                if method != 'epizoo':
                    raise ValueError('The selected native trainer has no validation DataLoader')
                val, val_route, val_source, val_sha = measured_input(val_path,pins[val_path],vocabulary,
                    assembly=options['assembly'], reference_assembly=resource['assembly'], context=current(),
                    declared_measurement=options.get('validation_matrix_semantics'))
                include_source(val_source, val_sha)
                val_sentences, _ = epizoo.prepare_sentences(val, epizoo._normalize_species(species), prepared)
                label_index = {v:i for i,v in enumerate(classes)}
                val_labels = val.obs[options['validation_label_column'] or options['label_column']]
                if not val_labels.isin(classes).all():
                    raise ValueError('Validation data contains labels outside the training vocabulary')
                validation = (val_sentences, [label_index[v] for v in val_labels])
                record.update(validation_source_sha256=pins[val_path], validation_preparation=val_route)
            architecture = model.config.to_dict() if method == 'epiagent' else asdict(model.cfg)
            architecture.update(getattr(model, '_agent_vocab_sizes', ()))
            record.update(classes=classes, architecture=architecture)
            trained_model = prediction.train_classifier(method, model, sentences, encoded, root,
                steps=options['steps'], validation=validation, **common, **kwargs)
            record['training_config'] = trained_model._agent_training_config
        elif method == 'epiagent':
            if options['strategy'] is not None:
                raise ValueError('Module-wise FFT/LoRA strategy applies only to EpiZoo')
            record['architecture'] = model.config.to_dict()
            if options['scheduler'] is not None:
                kwargs['scheduler'] = options['scheduler']
            trained_model = epiagent.fine_tune(model, prepared, sentences, root, steps=options['steps'], continuous=continuous, **common, **kwargs)
            record['training_config'] = dict(trained_model._agent_training_config, alpha_for_CCA=1)
        else:
            lora = training_strategy(options['strategy'] or (FULL_STRATEGY if continuous or cancer_model else None))
            restored = getattr(model, '_agent_native_lora', {})
            if restored:
                from epizoo.train.finetune import LoRAConfig
                overrides = {k:v for k,v in vars(lora).items() if k.startswith('use_')} if options['strategy'] else {}
                lora = LoRAConfig(**(restored | overrides))
            record.update(architecture=asdict(model.cfg), lora=asdict(lora))
            if 'learning_rate' in kwargs:
                kwargs['lr'] = kwargs.pop('learning_rate')
            if cancer_model:
                kwargs.update({key: options[key] for key in ('cca_alpha', 'use_amp', 'weight_decay', 'epoch_decay')})
            trained_model = epizoo.fine_tune(model, data, species, bindings, root, steps=options['steps'],
                                             lora=lora, continuous=continuous, cancer_type_ids=cancer_ids,
                                             **common, **kwargs)
            record['training_config'] = trained_model._agent_training_config
        if getattr(model, '_agent_native_lora', None):
            record['lora'] = model._agent_native_lora
        if continuous:
            record.update(reconstruction_loss='MSELoss', reconstruction_target='observed_native_tfidf', cca_alpha=1)
        record.update(requested_iterations=options['steps'], **trained_model.training_observations)
        model_inputs.write_training(root, record)
    elif tool == PREDICT:
        use_filter = official if options['filter_rare'] is None else options['filter_rare']
        if use_filter and not official:
            raise ValueError('Rare-class filtering requires an official classifier')
        provenance['classifier'] = resource.get('official_classifier') if official else ('trained' if saved and not external else 'external_classifier')
        classified = prediction.annotation_result(original, model, sentences, classes, provenance,
            embeddings=options['embeddings'], rare_threshold=options['rare_threshold'] if use_filter else None
        )
        classified.write_h5ad(root/DATA_FILES[tool])
    elif tool == IMPUTE:
        provenance.update(vocabulary_sha256=vocabulary['sha256'], frequency_sha256=bindings['frequency']['sha256'])
        if feature_axis is not None:
            provenance['output_feature_axis_sha256'] = feature_axis_sha
        if method == 'epizoo':
            provenance['filter_sha256'] = bindings['filter']['sha256']
        prediction.reconstruct(root/DATA_FILES[tool], data, model, prepared, sentences, provenance,
            mode=options['feature_mode'], top_n=options['top_n'],
            features=selected_features if feature_axis is not None else options['features'],
            decoder_ccres=saved.get('decoder_ccres', (config or {}).get('decoder_ccres')),
            embeddings=options['embeddings'])
    elif tool == EMBED:
        if method == 'epiagent':
            values = reused if reused is not None else epiagent.embed(model, sentences, **common)
            if values.ndim != 2 or len(values) != data.n_obs or not np.isfinite(values).all():
                raise ValueError('Invalid ordered cell representation')
        else:
            values = epizoo.embed_cells(model, data, species=species, resources_dir=bindings,
                                        random_sample=True, random_seed=seed, show_progress=False,
                                        cancer_type_ids=cancer_ids, **common).embeddings
        phase('saving_result')
        h5ad_provenance = dict(provenance)
        if cancer_model:
            mapping = h5ad_provenance.pop('cancer_label_mapping')
            h5ad_provenance.pop('cancer_label_counts')
            h5ad_provenance['cancer_labels_by_embedding_index'] = sorted(mapping, key=mapping.get)
            h5ad_provenance['cancer_type_ids'] = np.asarray(cancer_ids)
        embedded = ad.AnnData(obs=data.obs, obsm={'X_'+method:values}, uns={'representation':h5ad_provenance})
        if embedding_source is not None:
            unchanged(before)
            return embedded, source_pins
        embedded.write_h5ad(root/'embedding.h5ad')
    result = dict(status='success', method=method, species=species, n_cells=n_cells,
                  runtime_seconds=time.monotonic()-start)
    if training:
        from agent.tools.training_history import publish
        provenance['training_summary'] = publish(root, record)
    return _publish(tool, args, execution_identity, result, provenance, before, source_pins, reference, record)


def _publish(tool, args, execution_identity, result, provenance, before, source_pins, reference=None, record=None):
    from agent.tools.training_progress import phase
    root = Path(args['output_dir'])
    owner = OWNERS[tool]
    if tool in TRAINERS or tool in (EMBED, PREDICT, IMPUTE, OSP_PREDICT, PT_PREDICT, RDI_INFER, QDM):
        phase('verifying_publication')
    output_files = sorted(p.name for p in root.iterdir() if p.is_file())
    manifest = dict(arguments=args, result=result, sources=source_pins, files=file_pins(root/p for p in output_files),
        contract=owner.CONTRACT, profile=owner.publication.profile, output_files=output_files,
        execution_identity=execution_identity, native_completion='succeeded', provenance=provenance,
        representation_evidence_version=1)
    if tool == RDI_INFER:
        manifest['reference'] = reference
    if tool in TRAINERS:
        manifest['training'] = record
    unchanged(before)
    path = root/'manifest.json'
    checksum = write(path, manifest)
    if current() is not None:
        current().register_execution(owner.KIND, root, execution_identity)
    return owner.publication.verify_publication(path, expected_sha256=checksum)


OWNERS = {tool: _owner(tool) for tool in KINDS}
