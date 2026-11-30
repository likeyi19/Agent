"""Coordinate model-native cell representation learning and its scientific publication."""
from dataclasses import asdict
from functools import partial
from itertools import product
from pathlib import Path
from types import SimpleNamespace

from agent.schemas.orchestration import _serialize
from agent.schemas.verification_authority import digest
from agent.tools._file_identity import file_closure, snapshots, unchanged
from agent.tools._native_process import call
from agent.tools.data.model_ccre_matrix import MEASUREMENTS
from agent.tools.data.authority_context import current
from .native_publication import NativePublication
from .sequence_prediction import library, write


EMBED = 'extract_cell_embeddings'
TRAIN = 'fine_tune_foundation_model'
FACT_FIELDS = ('method', 'species', 'n_cells', 'runtime_seconds')
STRATEGIES = tuple('/'.join(parts) for parts in product(('FFT', 'LoRA'), repeat=3))


def prepare_operation(arguments, context):
    from agent.orchestration.scientific_inputs import ScientificDiagnostic, ScientificInputRequirement, ScientificInputRequired
    method, species = arguments.get('method'), arguments.get('species')
    if not method or not species:
        return arguments
    from agent.tools._native_process import NativeExecutionError
    try:
        catalog = library()
    except NativeExecutionError as exc:
        raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', 'Configure the scientific model resource library.') from exc
    applicable = {e['id']: e for e in catalog.entries() if e['kind'] == 'representation_model'
                and e['resource']['method'] == method and e['resource']['species'] == species
                and (not arguments.get('assembly') or e['resource']['assembly'] == arguments['assembly'])}
    ids = tuple(applicable)
    chosen = arguments.get('model_resource_id')
    saved = arguments.get('trained_model_path')
    from agent.schemas import PriorOutputRef, StepOutputRef
    pin = arguments.get('trained_model_sha256')
    if isinstance(saved, PriorOutputRef):
        accepted = context.existing(saved)
        saved, pin = accepted.path, accepted.sha256
    if isinstance(saved, StepOutputRef):
        producer = context.selected.get(saved.step_id)
        if producer and producer[0] == TRAIN and producer[1].get('method') not in (None, method):
            raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', 'Selected model belongs to a different method.')
        if producer and producer[0] == TRAIN and producer[1].get('species') == species:
            original_id = producer[1].get('model_resource_id')
            if chosen and original_id and original_id != chosen:
                raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', 'Selected training and inference resources differ.')
            chosen = chosen or original_id
    base_checkpoint = None
    if isinstance(saved, (str, Path)) and isinstance(pin, str):
        manifest, _ = OWNERS[TRAIN].load(saved, pin)
        training = manifest['training']
        if training['method'] != method:
            raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', 'Selected model belongs to a different method.')
        base_checkpoint = training['resources']['checkpoint']['sha256']
        if training['species'] == species:
            if chosen and chosen != training['model_resource']:
                raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', 'Selected model and resource differ.')
            chosen = training['model_resource']
    if base_checkpoint:
        ids = tuple(identity for identity in ids
                    if applicable[identity]['resource']['files']['checkpoint']['sha256'] == base_checkpoint)
    if chosen is None and len(ids) == 1:
        chosen = ids[0]
    if chosen not in ids:
        if chosen or not ids:
            raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', 'Required model resource is unavailable for the selected method, assembly and species.')
        raise ScientificInputRequired(ScientificInputRequirement('model_resource_id','model_resource_id','scalar',choices=ids,
            messages=('Select the installed preprocessing and model resource.',)))
    try:
        catalog.check(applicable[chosen])
    except (OSError, ValueError) as exc:
        raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED',
                                   'Required model or preprocessing files are unavailable or have changed.') from exc
    result = dict(arguments, model_resource_id=chosen)
    props = context.properties(arguments.get('input_path'), ('measurement.X','fragment_storage'))
    fragments = props.get('fragment_storage')
    source = arguments.get('input_path')
    if not fragments and isinstance(source, PriorOutputRef):
        from agent.orchestration.verification_authority import _load_context
        from agent.tools.analysis.native_gene_activity import population_ancestry
        from agent.tools.analysis.peak_h5ad import scientific_properties
        existing = context.existing(source)
        proofs = _load_context(context.sessions._application.run_store, source.binding.run_id, 'historical_verified_sources.v1')
        fragments = any(scientific_properties(path, ('fragment_storage',)).get('fragment_storage')
                        for path, _ in population_ancestry(existing.path, existing.sha256, proofs))
    if not fragments:
        observed = props.get('measurement.X')
        if observed == 'unspecified_retained_measurement':
            observed = None
        declared = arguments.get('matrix_semantics')
        if observed and (observed not in MEASUREMENTS or declared and observed != declared):
            raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', 'Model preprocessing requires measured accessibility. The selected matrix has measurement ' + observed)
        if not observed and not declared:
            raise ScientificInputRequired(ScientificInputRequirement('matrix_semantics','matrix_semantics','scalar',
                choices=MEASUREMENTS, messages=('Select the measurement represented by the input matrix.',)), bindings=result)
        result['matrix_semantics'] = observed or declared
    return result


def training_strategy(strategy):
    from epizoo.train.finetune import LoRAConfig
    strategy = strategy or 'FFT/LoRA/LoRA'
    if strategy not in STRATEGIES:
        raise ValueError('Select an embedding/transformer/decoder strategy')
    embedding, transformer, decoder = strategy.split('/')
    return LoRAConfig(use_embedding=embedding == 'LoRA', use_transformer=transformer == 'LoRA',
                      use_decoder=decoder == 'LoRA')


def _owner(tool):
    training = tool == TRAIN
    kind = 'trained_foundation_model' if training else 'cell_representation'
    outputs = {'model': 'model.pth'} if training else {'analysis': 'embedding.h5ad'}
    files = ({'model.pth': ('Trained parameters', 'application/octet-stream'),
              'training.json': ('Model and preprocessing configuration', 'application/json')}
             if training else {'embedding.h5ad': ('Cell embeddings', 'application/x-hdf5')})
    publication = NativePublication(tool=tool, kind=kind, contract=kind+'.v1',
        profile=digest([kind, 'upstream representation learning v1']),
        verifier=dict(id='agent.'+kind, compatibility_version='1'), files=lambda v: v['output_files'],
        arguments=_serialize, outputs=outputs)
    result_fields = dict(status=(str,), method=(str,), species=(str,), n_cells=(int,), runtime_seconds=(float,),
                         manifest_path=(str,), manifest_sha256=(str,))
    for prefix in outputs:
        result_fields[prefix+'_path'] = (str,)
        result_fields[prefix+'_sha256'] = (str,)
    return SimpleNamespace(TOOL=tool, KIND=kind, RESULT_FIELDS=result_fields, publication=publication, CONTRACT=publication.contract,
        VERIFIER=publication.verifier, DELIVERY_FILES=files, load=publication.load, result=publication.result,
        verify_result=publication.verify_result, arguments=_serialize, execute=partial(execute,tool))


def execute(tool, values, execution_identity=None):
    args = _serialize(values)
    return call('cell_representation', dict(tool=tool, values=args, execution_identity=execution_identity),
                lambda: _execute(tool, args, execution_identity))


def extract_cell_embeddings(input_path, output_dir, method, species, assembly, *, trained_model_path=None,
                            trained_model_sha256=None, model_resource_id=None, matrix_semantics=None, batch_size=4, max_length=8192, device='cuda', seed=0):
    return execute(EMBED, locals())


def fine_tune_foundation_model(input_path, output_dir, method, species, assembly, steps, *,
                               strategy=None, model_resource_id=None, matrix_semantics=None, batch_size=2, max_length=8192, device='cuda', seed=0,
                               learning_rate=None, warmup_steps=None, log_steps=None):
    return execute(TRAIN, locals())


def _execute(tool, args, execution_identity):
    import inspect
    import random
    import time
    import anndata as ad
    import numpy as np
    import torch
    from agent.tools.models import epiagent, epizoo
    from agent.tools.data.model_ccre_matrix import measured_input
    owner = OWNERS[tool]
    training = tool == TRAIN
    function = fine_tune_foundation_model if training else extract_cell_embeddings
    effective = inspect.signature(function).bind(**args)
    effective.apply_defaults()
    options = effective.arguments
    method, species = args['method'], args['species']
    root = Path(args['output_dir'])
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError('Model execution requires an empty result directory')
    sources = {str(args['input_path'])}
    resource_id = options.get('model_resource_id')
    saved = None
    if options.get('trained_model_path') or options.get('trained_model_sha256'):
        if not all(options.get(k) for k in ('trained_model_path', 'trained_model_sha256')):
            raise ValueError('Select the trained model publication and its exact checksum')
        path = Path(options['trained_model_path'])
        trained = OWNERS[TRAIN].publication
        result = trained.verify_publication(path, expected_sha256=options['trained_model_sha256'])
        manifest, _ = trained.load(path, options['trained_model_sha256'])
        saved = manifest['training']
        if saved['method'] != method:
            raise ValueError('Selected model method differs from the trained checkpoint')
        sources.update([str(path), *(r['path'] for r in manifest['files'])])
        if saved['species'] == species:
            if resource_id != saved['model_resource']:
                raise ValueError('Selected preprocessing resource differs from the trained model')
    catalog = library()
    if not resource_id:
        raise ValueError('Prepare and select the representation model resource before execution')
    entry = catalog.get(resource_id)
    resource = catalog.check(entry)
    if entry['kind'] != 'representation_model' or resource['method'] != method or resource['species'] != species:
        raise ValueError('Prepared model resource does not match the selected method and species')
    bindings = resource['files']
    if saved and saved['resources']['checkpoint']['sha256'] != bindings['checkpoint']['sha256']:
        raise ValueError('Prepared preprocessing resource belongs to a different base checkpoint')
    checkpoint = Path(result['model_path'] if saved else bindings['checkpoint']['path'])
    frequency = Path(bindings['frequency']['path'])
    vocabulary = bindings['vocabulary']
    sources.update(r['path'] for r in entry['files'])
    before = snapshots(sources)
    source_pins = file_closure(sources)
    input_sha = next(p['sha256'] for p in source_pins if p['path'] == args['input_path'])
    data, route, measured_source, measured_sha = measured_input(args['input_path'],input_sha,vocabulary,
        assembly=args['assembly'],reference_assembly=resource['assembly'],context=current(), declared_measurement=options.get('matrix_semantics'))
    if measured_source not in sources:
        extra = file_closure([measured_source])[0]
        if extra['sha256'] != measured_sha:
            raise ValueError('Accepted fragment source changed')
        source_pins = sorted([*source_pins,extra],key=lambda pin:pin['path'])
    seed = options['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = options['device']
    start = time.monotonic()
    common = {key: options[key] for key in ('device', 'batch_size', 'max_length')}
    pins = {item['path']: item['sha256'] for item in source_pins}
    provenance = dict(method=method, species=species, assembly=args['assembly'], source_sha256=input_sha,
                      preparation=route, measured_source_sha256=measured_sha, model_resource=entry['id'],
                      checkpoint_sha256=pins[str(checkpoint)], seed=seed, **common)
    if method == 'epiagent':
        model = epiagent.load_model(checkpoint, device)
        counts, sentences = epiagent.prepare(data, frequency)
    elif saved:
        from epizoo.train.finetune import LoRAConfig
        model = epizoo.load_trained_model(checkpoint, saved['architecture'], LoRAConfig(**saved['lora']), device)
    else:
        model = epizoo.load_model(checkpoint, device='cpu' if training else device)
    if training:
        if options['steps'] <= 0:
            raise ValueError('Positive training budget required')
        kwargs = {k: options[k] for k in ('learning_rate', 'warmup_steps', 'log_steps') if options[k] is not None}
        record = dict(provenance,
                      parameters={k:v for k,v in options.items() if k not in ('input_path','output_dir')},
                      resources={k:{'sha256':v['sha256'], 'size_bytes':v['size_bytes']} for k,v in bindings.items()})
        if method == 'epiagent':
            if options['strategy'] is not None:
                raise ValueError('Module-wise FFT/LoRA strategy applies only to EpiZoo')
            record['architecture'] = model.config.to_dict()
            from epiagent.train import fine_tune_epiagent_for_UFE
            native = inspect.signature(fine_tune_epiagent_for_UFE).parameters
            record['training_config'] = {k:kwargs.get(k, native[k].default) for k in
                                         ('learning_rate','warmup_steps','log_steps','save_steps')}
            record['training_config'].update(num_steps=options['steps'], alpha_for_CCA=1,
                optimizer_fused=torch.device(device).type == 'cuda',
                offload_optimizer_state=torch.device(device).type == 'cuda')
            trained_model = epiagent.fine_tune(model, counts, sentences, root, steps=options['steps'], **common, **kwargs)
        else:
            lora = training_strategy(options['strategy'])
            record.update(architecture=asdict(model.cfg), lora=asdict(lora))
            if 'learning_rate' in kwargs:
                kwargs['lr'] = kwargs.pop('learning_rate')
            trained_model = epizoo.fine_tune(model, data, species, bindings, root, steps=options['steps'],
                                             lora=lora, **common, **kwargs)
            record['training_config'] = trained_model._agent_training_config
        record.update(requested_iterations=options['steps'], **trained_model.training_observations)
        write(root / 'training.json', record)
    else:
        if method == 'epiagent':
            values = epiagent.embed(model, sentences, **common)
        else:
            values = epizoo.embed_cells(model, data, species=species, resources_dir=bindings,
                                        random_seed=seed, show_progress=False, **common).embeddings
        if values.shape != (data.n_obs, 512) or not np.isfinite(values).all():
            raise ValueError('Invalid ordered cell representation')
        ad.AnnData(obs=data.obs.copy(), obsm={'X_'+method:values},
                   uns={'representation':provenance}).write_h5ad(root/'embedding.h5ad')
    result = dict(status='success', method=method, species=species, n_cells=data.n_obs,
                  runtime_seconds=time.monotonic()-start)
    output_files = sorted(p.name for p in root.iterdir() if p.is_file())
    manifest = dict(arguments=args, result=result, sources=source_pins, files=file_closure(root/p for p in output_files),
        contract=owner.CONTRACT, profile=owner.publication.profile, output_files=output_files,
        execution_identity=execution_identity, native_completion='succeeded', provenance=provenance,
        representation_evidence_version=1)
    if training:
        manifest['training'] = record
    unchanged(before)
    path = root/'manifest.json'
    checksum = write(path, manifest)
    if current() is not None:
        current().register_execution(owner.KIND, root, execution_identity)
    return owner.publication.verify_publication(path, expected_sha256=checksum)


OWNERS = {tool: _owner(tool) for tool in (TRAIN, EMBED)}
