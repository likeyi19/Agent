"""Structured native decisions; shared scientific execution and accepted history.

This boundary has no interpreter, planner, prompt, model profile or provider.
"""
from pathlib import Path
from agent.schemas import AgentRequest, AgentPlan, PlanStep
from agent.schemas.orchestration import _serialize
from agent.schemas.verification_authority import digest
from agent.tools.analysis import native_callable as owner
from .session_state import OutputSelection
from agent.orchestration.run_store import RunNotFoundError
from .shared_resources import scientific_resource_scope

DATASET_OPERATIONS = ('split_cells', 'summarize_cell_observations')


def discover(registry, package, function=None):
    if package != 'Agent':
        return owner.discover(package, function)
    if function is not None and function not in DATASET_OPERATIONS:
        raise ValueError('Unknown structured dataset operation')
    functions = []
    for name in (DATASET_OPERATIONS if function is None else (function,)):
        spec = registry.get(name)
        parameters = [dict(name='input_path', required=True, default_known=False, kind='string',
                           annotation='Path', input_kind='file', description='Source AnnData H5AD.')]
        for key, argument in spec.optional_arguments.items():
            if key in ('input_sha256', 'selections'):
                continue
            kinds = {int: 'integer', str: 'string'}
            kind = kinds.get(argument.accepted_types[0], 'value')
            defaults = {'method': 'random', 'seed': 42, 'axis': 'obs'}
            visibility = {}
            if name == 'split_cells':
                if key in ('field', 'groups'):
                    visibility['show_when'] = dict(method=['groupwise'] if key == 'groups' else ['stratified', 'groupwise'])
                if key in ('seed', 'counts', 'proportions'):
                    visibility['hide_when_supplied'] = 'groups'
            parameters.append(dict(name=key, required=False, default_known=key in defaults,
                default=defaults.get(key), annotation=kind, kind=kind, choices=list(argument.choices),
                description=argument.planning.description, **visibility))
        functions.append(dict(name=name, limitation=None, parameters=parameters,
                              description=spec.planning.description))
    return dict(package=package, version=None, functions=functions)


def dataset_preview(result):
    data = _serialize(result)
    compact = {key: data[key] for key in ('n_cells', 'n_features', 'n_groups', 'parameters') if key in data}
    if 'subsets' in data:
        compact['subsets'] = [{key: subset[key] for key in ('name', 'n_cells', 'allocation_units')}
                              for subset in data['subsets'][:12]]
    return dict(return_value=dict(encoding='json', type='dict', value=compact),
                modified_inputs={}, produced_files=[])


def _bind_dataset(app, session_id, state, payload):
    from agent.orchestration.prior_outputs import binding_for_locator
    from agent.schemas import PriorOutputRef

    function = payload['function']
    if function not in DATASET_OPERATIONS or set(payload.get('inputs', {})) != {'input_path'} or payload.get('outputs'):
        raise ValueError('Select one source H5AD for the dataset operation.')
    entry = payload['inputs']['input_path']
    parameters = payload.get('parameters', {})
    registry = app._application.registry
    spec = registry.get(function)
    if set(parameters) - (set(spec.optional_arguments) - {'selections', 'input_sha256'}):
        raise ValueError('Unknown structured dataset parameter.')
    if entry.get('adapter') == 'accepted' and set(entry) == {'adapter', 'revision_id', 'output'}:
        revision = next((r for r in state.revisions if r.revision_id == entry['revision_id']), None)
        output = None if revision is None else next((o for o in revision.outputs if o.name == entry['output']), None)
        if output is None:
            raise ValueError('Select an accepted dataset from this Native Functions Session.')
        binding = binding_for_locator(output, app._application.run_store, registry)
        if binding.semantic_type not in spec.semantic_planning.consumer_ports[0].accepted_upstream_types:
            raise ValueError('Select an accepted H5AD dataset.')
        source = PriorOutputRef(binding, output.output_key)
        identity = {'accepted': binding.to_dict(), 'output_key': output.output_key}
    elif entry.get('adapter') in ('file', 'anndata') and set(entry) == {'adapter', 'resource_id'}:
        record = app.resources.load(entry['resource_id'])
        if record.session_id != session_id:
            raise ValueError('Input belongs to another workspace Session')
        source = record.source_path
        identity = dict(resource_id=record.resource_id, sha256=record.source_sha256)
        parameters = dict(parameters, input_sha256=record.source_sha256)
    else:
        raise ValueError('Select a managed H5AD file.')
    groups = parameters.get('groups')
    if function == 'split_cells' and isinstance(groups, dict) and groups and all(isinstance(v, list) for v in groups.values()):
        parameters = dict(parameters)
        if 'names' not in parameters:
            parameters['names'] = list(groups)
        parameters['groups'] = {f'group_{i}_{j}': value
            for i, values in enumerate(groups.values(), 1) for j, value in enumerate(values, 1)}
    request_id = 'native-' + digest(dict(session=session_id, call=payload['call_id']))
    request = AgentRequest(request_id, None, dict(package='Agent', function_name=function,
        inputs={'input_path': identity}, parameters=parameters, outputs={}))
    _, run = app._application._prepare_request(request)
    args = dict(parameters, input_path=source, output_dir=str(run.scientific / 'native'))
    plan = AgentPlan(request_id + ':native', request_id, 'structured-native', (PlanStep('native', function, args),))
    return request, plan


def catalog(library=None):
    models = [] if library is None else [dict(id=e['id'],label=e['label'],kind=e['kind'],package='epizoo' if e['kind'] in ('seam', 'sequence_predictor') else e['resource']['method'])
        for e in library.entries() if e['kind'] in ('representation_model', 'seam') or
        e['kind'] == 'sequence_predictor' and e['resource']['family'] == 'EpiZooSeq']
    from agent.tools.data import go_resources
    references = [] if library is None else [
        dict(id=e['id'], kind=e['kind'], label=e['label'], version=e['version'])
        for e in library.entries() if e['kind'] in (go_resources.ONTOLOGY, go_resources.ANNOTATION)
    ]
    genomes = [] if library is None else [
        dict(id=e['id'], label=e['label'], assembly=e['resource']['assembly'])
        for e in library.entries() if e['kind'] == 'genome'
    ]
    return dict(models=models, go_references=references, genomes=genomes, packages=[dict(name='Agent', language='Python')] + [dict(name=name, language='R' if name in owner.R_RUNTIMES else 'CLI' if name in ('MACS3', 'bedtools', owner.meme_suite.PACKAGE, owner.msbio.PACKAGE) else 'Python') for name in owner.packages()
        if name != owner.msbio.PACKAGE or library is not None and owner.msbio.entries(library)])


def _accepted(app, session_id, revision_id):
    state = app._application.sessions.load(session_id)
    revision = next(r for r in state.revisions if r.revision_id == revision_id)
    output = next(o for o in revision.outputs if o.name == 'native_result')
    from .native_delivery import _publication
    origin = state.turn(revision.turn_id)
    data = _publication(app, revision, origin, output)
    manifest = data[7]
    if manifest['contract'] != owner.CONTRACT:
        raise ValueError('Selected result requires its own native input representation')
    return revision, manifest


def _descriptors(manifest):
    # Only bounded accepted previews enter the Web process. Full values remain
    # in result.json and are loaded by the next isolated scientific invocation.
    data = manifest['result']['preview']
    result = {'return': data['return_value']}
    result.update({'modified:' + k: v for k, v in data['modified_inputs'].items()})
    result.update({'file:' + str(i): dict(encoding='file', type='native_file', file=v['file'])
        for i, v in enumerate(data['produced_files'])})
    # Nested members retain their keys/order; select using stable structural paths.
    def walk(name, value):
        if value['encoding'] in ('tuple', 'list'):
            for i, v in enumerate(value.get('items', ())):
                result[name + '/' + str(i)] = v
                walk(name + '/' + str(i), v)
        elif value['encoding'] == 'dict':
            for i, entry in enumerate(value.get('items', ())):
                result[name + '/' + str(i)] = entry['value']
                walk(name + '/' + str(i), entry['value'])
    for name, value in tuple(result.items()): walk(name, value)
    return result


def bind(app, session_id, payload):
    """Resolve client identities to immutable input bytes before reserving science."""
    state = app._application.sessions.load(session_id)
    package, function = payload['package'], payload['function']
    if package == 'Agent':
        return _bind_dataset(app, session_id, state, payload)
    with scientific_resource_scope(app.resources.library):
        metadata = owner.discover(package, function)
    if len(metadata['functions']) != 1: raise ValueError('Unknown installed public function')
    function_metadata = metadata['functions'][0]
    if function_metadata['limitation']: raise ValueError(function_metadata['limitation'])
    specs = {p['name']: p for p in function_metadata['parameters']}
    def file_parameter(key):
        annotation = specs[key]['annotation'].lower()
        return (specs[key].get('input_kind') in ('file', 'genome_reference') or 'path' in annotation or any(part in key.lower() for part in ('filename', 'directory', 'filepath', 'outdir', 'cache_dir', 'url'))
            or key.lower() in ('file', 'output', 'path', 'save_dir'))
    parameters = payload.get('parameters', {})
    bindings = payload.get('inputs', {})
    outputs = payload.get('outputs', {})
    if set(parameters) & set(bindings) or set(outputs) & (set(parameters) | set(bindings)):
        raise ValueError('Each native argument needs exactly one explicit binding')
    supplied = set(parameters) | set(bindings) | set(outputs)
    if supplied - specs.keys(): raise ValueError('Unknown native parameter')
    missing = {k for k, p in specs.items() if p['required']} - supplied
    if missing: raise ValueError('Required native inputs: ' + ', '.join(sorted(missing)))
    for key in parameters:
        annotation = specs[key]['annotation'].lower()
        if file_parameter(key) or 'callable' in annotation:
            raise ValueError(key + ' requires a managed file/object binding; executable callbacks are unsupported')
        if key in ('save', 'cache_dir', 'backup_url') and isinstance(parameters[key], str):
            raise ValueError(key + ' requires a managed file binding')
        if package == 'MACS3' and isinstance(parameters[key], str) and ('/' in parameters[key] or '\\' in parameters[key]):
            raise ValueError('CLI file paths require managed file bindings')
    def accepted_input(key,entry):
        if set(entry) != {'adapter', 'revision_id', 'output'}: raise ValueError('Invalid accepted output selection')
        revision, manifest = _accepted(app, session_id, entry['revision_id'])
        descriptor = _descriptors(manifest)[entry['output']]
        if descriptor.get('restorable') is False:
            raise ValueError('Rendered images cannot restore the original native object; use its downloadable visual artifact')
        if descriptor['encoding'] == 'r' and package not in owner.R_RUNTIMES:
            raise ValueError('The selected RDS object requires an installed R runtime')
        if file_parameter(key) and descriptor['encoding'] != 'file':
            raise ValueError(key + ' requires an accepted native-produced file')
        root = Path(manifest['arguments']['output_dir']) / 'objects'
        result_path = root.parent / 'result.json'
        result_pin = next(p for p in manifest['files'] if p['path'] == str(result_path))
        return dict(adapter='accepted', descriptor={k: descriptor[k] for k in ('type', 'encoding')}, root=str(root),
            selection=entry['output'], result_path=str(result_path), result_sha256=result_pin['sha256'],
            files=[p for p in manifest['files'] if Path(p['path']).parent == root or p == result_pin],
            source=dict(revision_id=revision.revision_id, run_id=revision.run_id, output=entry['output'],
                manifest_sha256=digest(manifest)))

    def model_object(entry, key):
        adapter = entry['adapter']
        if package not in ('epiagent','epizoo'):
            raise ValueError('Choose a model package for this native object')
        if adapter == 'accepted':
            return accepted_input(key,entry)
        if adapter == 'sequence_trainer':
            if package != 'epizoo' or function != 'train.EpiZooSeqTrainer.train' or set(entry) - {
                    'adapter','model','loader','config','criterion'}:
                raise ValueError('Select the native EpiZooSeq trainer model, loader and options')
            config = entry.get('config', {})
            if set(config) & {'output_dir', 'log_file'}:
                raise ValueError('The native training destination is managed by Agent')
            if entry['loader']['adapter'] != 'sequence_loader':
                raise ValueError('Select a native SEAM sequence DataLoader')
            criterion = entry.get('criterion')
            return dict(adapter=adapter, model=model_object(entry['model'], key),
                        loader=model_object(entry['loader'], key), config=config,
                        criterion=accepted_input(key, criterion) if criterion else None)
        if adapter == 'sequence_loader':
            if package != 'epizoo' or set(entry) - {'adapter','sequences','options'}:
                raise ValueError('Select exact native SEAM sequences and DataLoader options')
            options = entry.get('options', {})
            if set(options) - {'targets','max_tokens','batch_size','shuffle','seed'}:
                raise ValueError('Unknown native sequence loader option')
            return dict(adapter=adapter, sequences=entry['sequences'],
                        options=dict(batch_size=1) | options)
        if adapter == 'trainer':
            if package != 'epizoo' or set(entry) - {'adapter','model','loader','config','lora','optimizer_options','val_loader'}:
                raise ValueError('Invalid EpiZoo trainer construction')
            if entry['model']['adapter'] not in ('model','accepted') or entry['loader']['adapter'] != 'cell_loader':
                raise ValueError('Trainer requires a native model and a native DataLoader')
            options = entry.get('optimizer_options', {})
            if set(options) - {'fused','foreach'} or any(type(v) is not bool for v in options.values()):
                raise ValueError('Select boolean AdamW fused/foreach options')
            annotation = function == 'train.EpiZooAnnotationTrainer.train'
            validation = entry.get('val_loader')
            if validation and (not annotation or validation.get('adapter') != 'cell_loader'):
                raise ValueError('Select a validation DataLoader for the annotation trainer')
            return dict(adapter=adapter, annotation=annotation, posttraining=function == 'train.EpiZooXPostTrainer.train',
                        cancer=function == 'train.EpiZooCancerTrainer.train',
                        val_loader=model_object(validation,key) if validation else None, optimizer_options=options, model=model_object(entry['model'],key), loader=model_object(entry['loader'],key),
                        config=entry.get('config',{}), lora=entry.get('lora',{}))
        if adapter == 'model':
            if set(entry) - {'adapter','model_resource_id','device','architecture','classes','batch_num','group_embeddings','config','cancer_labels'}:
                raise ValueError('Select an installed model resource')
            record = app.resources.library.get(entry['model_resource_id'])
            if package == 'epizoo' and (record['kind'] == 'sequence_predictor'
                    and record['resource']['family'] == 'EpiZooSeq' or
                    record['kind'] == 'seam' and entry.get('architecture') == 'EpiZooSeq'):
                bundle = record['kind'] == 'sequence_predictor'
                resource = app.resources.library.check(record)
                pin = resource['bundle' if bundle else 'checkpoint']
                return dict(adapter=adapter, package=package, architecture='EpiZooSeq', bundle=bundle,
                            path=pin['path'], sha256=pin['sha256'], device=entry.get('device', 'cpu'),
                            embeddings=entry.get('group_embeddings'), config=entry.get('config', {}))
            if set(entry) & {'group_embeddings','config'}:
                raise ValueError('Fixed group embeddings and sequence configuration apply to EpiZooSeq only')
            if package == 'epizoo' and record['kind'] == 'seam':
                resource = app.resources.library.check(record)
                checkpoint = resource['checkpoint']
                return dict(adapter=adapter,package=package,architecture='SEAM',path=checkpoint['path'],
                            sha256=checkpoint['sha256'],device=entry.get('device','cpu'))
            if record['kind'] != 'representation_model' or record['resource']['method'] != package:
                raise ValueError('Selected checkpoint belongs to a different model family')
            resource = app.resources.library.check(record)
            checkpoint = resource['files']['checkpoint']
            config = {k:entry[k] for k in ('architecture','classes') if k in entry}
            if config.get('architecture') == 'EpiZooCancer':
                from agent.tools.analysis.cancer_context import official_resource
                labels = entry.get('cancer_labels')
                if (not official_resource(resource)
                        or not isinstance(labels, list) or not labels
                        or any(not isinstance(label, str) or not label for label in labels)
                        or len(set(labels)) != len(labels)):
                    raise ValueError('Select the official human EpiZoo resource and exact distinct cancer labels.')
                config['cancer_labels'] = labels
            elif 'cancer_labels' in entry:
                raise ValueError('Cancer labels require the EpiZooCancer architecture.')
            if 'batch_num' in entry:
                if config.get('architecture') != 'EpiAgent_BC' or type(entry['batch_num']) is not int or entry['batch_num'] < 1:
                    raise ValueError('Select a positive EpiAgent_BC batch count')
                config['config'] = dict(batch_num=entry['batch_num'])
            if 'classes' in resource['files']:
                import json
                # Official demos fit sklearn LabelEncoder on the JSON strings.
                classes = json.loads(Path(resource['files']['classes']['path']).read_text())
                if resource.get('official_classifier'):
                    classes = sorted(set(classes))
                arch = 'EpiAgent_supervised' if package == 'epiagent' else 'EpiZooAnno'
                if config.get('architecture',arch) != arch or config.get('classes', classes) != classes:
                    raise ValueError('Official classifier architecture and vocabulary must match the resource')
                config = dict(architecture=arch, classes=classes, from_backbone=False, config=resource.get('architecture'))
            return dict(adapter=adapter,package=package,**config,path=checkpoint['path'],sha256=checkpoint['sha256'],device=entry.get('device','cpu'))
        if set(entry) == {'adapter','source','options'} and entry['source'].get('adapter') == 'accepted':
            source = accepted_input(key,entry['source'])
            if source['descriptor']['encoding'] not in ('anndata', 'osp_dataset', 'joint_dataset', 'cancer_dataset', 'list'):
                raise ValueError('Select a tokenized AnnData or an accepted native Dataset')
            return dict(adapter=adapter,package=package,source=source,options=entry['options'])
        if set(entry) != {'adapter','resource_id','options'}:
            raise ValueError('Select a tokenized H5AD and native dataset options')
        record = app.resources.load(entry['resource_id'])
        if record.session_id != session_id:
            raise ValueError('DataLoader source belongs to another Session')
        return dict(adapter=adapter,package=package,path=record.source_path,sha256=record.source_sha256,
                    options=entry['options'])
    if package == 'goatools' and bindings.get('self', {}).get('adapter') != 'goea_study':
        raise ValueError('Construct the native GO enrichment study from selected library references and a population.')
    bound = {}
    for key, entry in bindings.items():
        adapter = entry['adapter']
        if adapter == 'goea_study':
            from agent.tools.data import go_resources
            if package != 'goatools' or key != 'self' or set(entry) - {
                    'adapter', 'ontology_resource', 'annotation_resource', 'population', 'options'}:
                raise ValueError('Select the Native GOATOOLS study object inputs.')
            library = app.resources.library
            refs = [library.get(entry[name]) for name in ('ontology_resource', 'annotation_resource')]
            if tuple(r['kind'] for r in refs) != (go_resources.ONTOLOGY, go_resources.ANNOTATION):
                raise ValueError('Select installed GO ontology and gene annotation references.')
            population = entry['population']
            if (not isinstance(population, list) or not population
                    or any(type(gene) not in (str, int) for gene in population)
                    or len(set(population)) != len(population)):
                raise ValueError('Select a nonempty population of unique native gene IDs.')
            options = entry.get('options', {})
            if not isinstance(options, dict) or set(options) - {'namespaces', 'propagate_counts', 'alpha', 'methods'}:
                raise ValueError('Unknown GO enrichment study constructor option.')
            bound[key] = dict(adapter=adapter, population=population, options=options,
                ontology=refs[0]['resource'], annotation=refs[1]['resource'],
                files=[f for ref in refs for f in ref['files']], resource_ids=[ref['id'] for ref in refs])
        elif adapter == 'library_genome':
            if package != 'epizoo' or specs[key].get('input_kind') != 'genome_reference' or set(entry) != {
                    'adapter', 'resource_id'}:
                raise ValueError('Select a managed native reference genome')
            entry = app.resources.library.get(entry['resource_id'])
            if entry['kind'] != 'genome':
                raise ValueError('Select the installed genome with the queried assembly')
            genome = entry['resource']['genome']
            bound[key] = dict(adapter=adapter, reference=[genome['fasta'], genome['fai']], files=entry['files'])
        elif adapter == 'seam_tokenizer':
            if specs[key].get('input_kind') != 'seam_tokenizer' or set(entry) != {'adapter'}:
                raise ValueError('Select the pinned SEAM tokenizer for this argument.')
            from agent.tools._file_identity import file_closure
            from agent.tools.models.epizoo_sequence import CONFIG_FILES, config_directory

            directory = config_directory()
            bound[key] = dict(adapter=adapter, directory=str(directory),
                              files=file_closure(directory / name for name in CONFIG_FILES))
        elif adapter == 'library_state_dict':
            if package != 'epizoo' or key != 'state_dict' or set(entry) != {'adapter', 'model_resource_id'}:
                raise ValueError('Select an installed EpiZoo checkpoint for state_dict.')
            record = app.resources.library.get(entry['model_resource_id'])
            if record['kind'] != 'representation_model' or record['resource']['method'] != package:
                raise ValueError('Select an EpiZoo representation checkpoint.')
            checkpoint = app.resources.library.check(record)['files']['checkpoint']
            bound[key] = dict(adapter='state_dict', path=checkpoint['path'], sha256=checkpoint['sha256'])
        elif adapter in ('seam_config','epizoo_seq_config'):
            if package != 'epizoo' or specs[key].get('input_kind') != adapter or set(entry) - {'adapter','config'}:
                raise ValueError('Canonical SEAM configuration is required for this constructor')
            config = entry.get('config', {})
            if set(config) - {'seq_emb_dim','hidden_dim','dropout','trust_remote_code'}:
                raise ValueError('Unknown EpiZooSeq architecture option')
            bound[key] = dict(adapter=adapter, config=config)
        elif adapter in ('model','cell_loader','trainer','sequence_loader','sequence_trainer'):
            bound[key] = model_object(entry,key)
        elif adapter in ('value', 'array'):
            if file_parameter(key):
                raise ValueError(key + ' requires a managed file binding')
            if set(entry) != {'adapter', 'value'}: raise ValueError('Invalid inline object construction')
            bound[key] = dict(entry)
        elif adapter == 'accepted':
            if specs[key].get('input_kind') == 'genome_reference':
                raise ValueError('Use the selected installed indexed genome reference')
            bound[key] = accepted_input(key, entry)
        else:
            if specs[key].get('input_kind') == 'genome_reference':
                raise ValueError('Use the selected installed indexed genome reference')
            if adapter not in ('anndata', 'dataframe', 'column', 'matrix', 'sparse', 'numpy', 'file', 'state_dict', 'r_matrix'):
                raise ValueError('No input adapter for ' + adapter)
            allowed = {'adapter', 'resource_id', 'separator', 'column', 'format', 'options', 'orientation'}
            if set(entry) - allowed: raise ValueError('Unknown input construction option')
            if entry.get('orientation', 'unchanged') not in ('unchanged', 'transpose'):
                raise ValueError('Choose unchanged or transposed matrix orientation')
            record = app.resources.load(entry['resource_id'])
            if record.session_id != session_id: raise ValueError('Input belongs to another workspace Session')
            if entry.get('separator', ',') not in (',', '\t'): raise ValueError('Choose CSV or TSV explicitly')
            options = entry.get('options', {})
            if set(options) - {'header', 'index_col', 'dtype'}: raise ValueError('Unsupported table construction option')
            bound[key] = {k: v for k, v in entry.items() if k != 'resource_id'}
            bound[key].update(path=record.source_path, sha256=record.source_sha256,
                resource_id=record.resource_id)
    for key, name in outputs.items():
        if type(name) is not str or not name or Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('Choose a relative managed output filename')
    request_id = 'native-' + digest(dict(session=session_id, call=payload['call_id']))
    request = AgentRequest(request_id, None, dict(package=package, function_name=function,
        inputs=bound, parameters=parameters, outputs=outputs))
    _, run = app._application._prepare_request(request)
    args = dict(package=package, function_name=function, inputs=bound, parameters=parameters,
        outputs=outputs, output_dir=str(run.scientific / 'native'))
    plan = AgentPlan(request_id + ':native', request_id, 'structured-native',
        (PlanStep('native', owner.TOOL, args),))
    return request, plan


def execute(app, session_id, payload, prepared):
    request, plan = prepared
    from agent.orchestration.prior_outputs import session_runs
    state = app._application.sessions.load(session_id)
    with (scientific_resource_scope(app.resources.library), session_runs(t.run_id for t in state.turns if t.run_id),
          app._application.sessions.processing_lease(session_id, payload['call_id'])):
        app._application.sessions.run(session_id, payload['call_id'], request,
            (OutputSelection('native_result', 'native', 'manifest_path'),),
            expected_generation=payload['expected_generation'], prepared_plan=plan)
    return history(app, session_id)


def history(app, session_id):
    state = app._application.sessions.load(session_id)
    calls = []
    for turn in state.turns:
        if not turn.run_id: continue
        try: run = app._application.run_store.load(turn.run_id)
        except RunNotFoundError: continue
        if run.request.prompt is not None: continue
        row = dict(call_id=turn.turn_id, status=run.lifecycle_status.value.lower(), revision_id=turn.revision_id,
            function=run.request.inputs['package'] + '.' + run.request.inputs['function_name'],
            errors=[_serialize(e.to_dict()) for e in run.errors])
        if not turn.revision_id and run.lifecycle_status.value in ('PLANNING', 'VALIDATED', 'RUNNING', 'SUCCEEDED'):
            processing = app._application.sessions._store.is_processing(session_id, turn.turn_id)
            if not processing:
                row['status'] = 'awaiting_acceptance' if run.lifecycle_status.value == 'SUCCEEDED' else 'interrupted'
            elif run.lifecycle_status.value == 'SUCCEEDED':
                row['status'] = 'finalizing'
        if row['status']=='running':
            from agent.tools.training_progress import view
            progress=next((view(run,step) for step in run.steps if step.status.value=='RUNNING'),None)
            if progress is not None: row['training_progress']=progress
        if run.lifecycle_status.value == 'FAILED':
            failure = app._application._workspace.run_paths(turn.run_id).scientific / 'native' / 'failure.json'
            if failure.is_file():
                row['native_error'] = owner.read(failure)
        if turn.revision_id:
            from .native_delivery import _publication, accepted_artifacts
            revision = next(r for r in state.revisions if r.revision_id == turn.revision_id)
            output = next(o for o in revision.outputs if o.name == 'native_result')
            publication = _publication(app, revision, turn, output)
            manifest = publication[7]
            if run.request.inputs['package'] == 'Agent':
                summary = manifest['result']
                row['preview'] = dataset_preview(summary)
                spec = app._application.registry.get(run.request.inputs['function_name'])
                fields = {port.members[0].field_name for _, port in spec.collection_members(summary)}
                row['outputs'] = [dict(key=o.name, type='AnnData', encoding='file', dataset=True)
                                  for o in revision.outputs if o.output_key in fields]
            else:
                if manifest['contract'] != owner.CONTRACT:
                    raise ValueError('Selected result requires its own native input representation')
                row['preview'] = manifest['result']['preview']
                row['outputs'] = [dict(key=k, type=v['type'], encoding=v['encoding'], shape=v.get('shape'))
                    for k, v in _descriptors(manifest).items() if v.get('restorable') is not False
                    and not (v['encoding'] == 'json' and v['value'] is None)]
            row['downloads'] = [a.reference.to_dict() for a in accepted_artifacts(app, session_id, revision, turn, output, publication=publication)]
        calls.append(row)
    return dict(session_id=session_id, generation=state.generation, calls=calls)
