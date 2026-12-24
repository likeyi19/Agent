"""Structured native decisions; shared scientific execution and accepted history.

This boundary has no interpreter, planner, prompt, model profile or provider.
"""
import json
from pathlib import Path
from agent.schemas import AgentRequest, AgentPlan, PlanStep
from agent.schemas.orchestration import _serialize
from agent.schemas.verification_authority import digest
from agent.tools.analysis import native_callable as owner
from .session_state import OutputSelection
from agent.orchestration.run_store import RunNotFoundError
from .shared_resources import scientific_resource_scope


def _historical_dataset_preview(data):
    """Read compact summaries for accepted dataset calls predating package-only discovery."""
    compact = {key: data[key] for key in ('n_cells', 'n_features', 'n_groups', 'parameters') if key in data}
    if 'subsets' in data:
        compact['subsets'] = [{key: subset[key] for key in ('name', 'n_cells', 'allocation_units')}
                              for subset in data['subsets']]
    return dict(return_value=dict(encoding='json', type='dict', value=compact),
                modified_inputs={}, produced_files=[])


def catalog(library=None):
    entries = () if library is None else tuple(library.entries())
    models = [] if library is None else [dict(id=e['id'],label=e['label'],kind=e['kind'],package='epizoo' if e['kind'] in ('seam', 'sequence_predictor') else e['resource']['method'])
        for e in entries if e['kind'] in ('representation_model', 'seam') or
        e['kind'] == 'sequence_predictor' and e['resource']['family'] == 'EpiZooSeq']
    from agent.tools.data import go_resources
    references = [] if library is None else [
        dict(id=e['id'], kind=e['kind'], label=e['label'], version=e['version'])
        for e in entries if e['kind'] in (go_resources.ONTOLOGY, go_resources.ANNOTATION)
    ]
    genomes = [] if library is None else [
        dict(id=e['id'], label=e['label'], assembly=e['resource']['assembly'])
        for e in entries if e['kind'] == 'genome'
    ]
    return dict(models=models, go_references=references, genomes=genomes, packages=[dict(name=name, language='R' if name in owner.R_RUNTIMES else 'CLI' if name in ('MACS3', 'bedtools', owner.meme_suite.PACKAGE, owner.msbio.PACKAGE) else 'Python') for name in owner.packages()
        if name != owner.msbio.PACKAGE or library is not None and owner.msbio.entries(library)])


def relative(name):
    if (not isinstance(name, str) or not name or '\\' in name or '\0' in name
            or any(part in ('', '.', '..') for part in name.split('/'))):
        raise ValueError('Choose a relative path inside this invocation')
    return name


def bind(app, session_id, payload):
    """Resolve client identities to immutable input bytes before reserving science."""
    package, function = payload['package'], payload['function']
    with scientific_resource_scope(app.resources.library):
        metadata = owner.discover(package, function)
    if len(metadata['functions']) != 1: raise ValueError('Unknown installed public function')
    function_metadata = metadata['functions'][0]
    if function_metadata['limitation']: raise ValueError(function_metadata['limitation'])
    specs = {p['name']: p for p in function_metadata['parameters']}
    parameters = dict(payload.get('parameters', {}))
    bindings = payload.get('inputs', {})
    outputs = payload.get('outputs', {})
    if set(parameters) & set(bindings) or set(outputs) & (set(parameters) | set(bindings)):
        raise ValueError('Each native argument needs exactly one explicit binding')
    supplied = set(parameters) | set(bindings) | set(outputs)
    if supplied - specs.keys(): raise ValueError('Unknown native parameter')
    # SEAM loads trusted tokenizer code from its config directory.
    for key in supplied:
        if specs[key].get('input_kind') == 'seam_config' and bindings.get(key, {}).get('adapter') != 'seam_config':
            raise ValueError('Tokenizer code requires the pinned SEAM configuration')
    save_inputs = list(dict.fromkeys(payload.get('save_inputs', [])))
    if set(save_inputs) - (parameters.keys() | bindings.keys()):
        raise ValueError('Only supplied arguments can be saved')

    def input_file(resource_id):
        if resource_id.startswith('result.'):
            _, result_id, handle = resource_id.split('.')
            artifact = app._scientific_artifact(session_id, result_id, handle)
            if artifact.reference.sha256 != artifact.sha256:
                raise ValueError('Select a stored file, not a download conversion.')
            return dict(resource_id=resource_id, path=str(artifact.path), sha256=artifact.sha256,
                        filename=relative(artifact.path.name))
        record = app.resources.load(resource_id)
        if record.session_id != session_id:
            raise ValueError('Input belongs to another workspace Session')
        return dict(resource_id=resource_id, path=record.source_path, sha256=record.source_sha256,
                    filename=relative(record.label))

    def file_group(entry):
        members = []
        for item in entry['members']:
            if entry['adapter'] == 'directory' and item.get('empty') is True:
                member = dict(empty=True, filename=Path(relative(item['relative_path'])).name)
            else:
                member = input_file(item['resource_id'])
            if entry['adapter'] == 'directory':
                name = relative(item['relative_path'])
                if Path(name).name != member['filename']:
                    raise ValueError('Directory member filename differs from its upload')
                member['relative_path'] = name
            members.append(member)
        if not members:
            raise ValueError('Select files to upload')
        if entry['adapter'] == 'directory':
            paths = {m['relative_path'] for m in members}
            if len(paths) != len(members) or len({p.split('/')[0] for p in paths}) != 1 or any('/' not in p for p in paths):
                raise ValueError('Select one directory with distinct member paths')
        return dict(adapter=entry['adapter'], members=members)

    def group_embeddings(entry):
        value = entry.get('group_embeddings')
        if isinstance(value, dict):
            return dict(adapter='numpy', **input_file(value['resource_id']))
        if value is None:
            raise ValueError('EpiZooSeq needs group_embeddings as a matrix or an uploaded NPY resource')
        return value

    def model_object(entry):
        adapter = entry['adapter']
        if package not in ('epiagent','epizoo'):
            raise ValueError('Choose a model package for this native object')
        if adapter == 'sequence_trainer':
            if package != 'epizoo' or function != 'train.EpiZooSeqTrainer.train' or set(entry) - {
                    'adapter','model','loader','config','criterion'}:
                raise ValueError('Select the native EpiZooSeq trainer model, loader and options')
            config = entry.get('config', {})
            if entry['loader']['adapter'] != 'sequence_loader':
                raise ValueError('Select a native SEAM sequence DataLoader')
            criterion = entry.get('criterion')
            return dict(adapter=adapter, model=model_object(entry['model']),
                        loader=model_object(entry['loader']), config=config,
                        criterion=criterion)
        if adapter == 'sequence_loader':
            if package != 'epizoo' or set(entry) - {'adapter','sequences','options'}:
                raise ValueError('Select exact native SEAM sequences and DataLoader options')
            return dict(adapter=adapter, sequences=entry['sequences'],
                        options={'batch_size': 1, **entry.get('options', {})})
        if adapter == 'trainer':
            if package != 'epizoo' or set(entry) - {'adapter','model','loader','config','lora','optimizer_options','val_loader'}:
                raise ValueError('Invalid EpiZoo trainer construction')
            if entry['model']['adapter'] not in ('model', 'weights') or entry['loader']['adapter'] != 'cell_loader':
                raise ValueError('Trainer requires a native model and a native DataLoader')
            options = entry.get('optimizer_options', {})
            if set(options) - {'fused','foreach'}:
                raise ValueError('Only fused and foreach can be set on the constructed optimizer')
            annotation = function == 'train.EpiZooAnnotationTrainer.train'
            validation = entry.get('val_loader')
            if validation and (not annotation or validation.get('adapter') != 'cell_loader'):
                raise ValueError('Select a validation DataLoader for the annotation trainer')
            return dict(adapter=adapter, annotation=annotation, posttraining=function == 'train.EpiZooXPostTrainer.train',
                        cancer=function == 'train.EpiZooCancerTrainer.train',
                        val_loader=model_object(validation) if validation else None, optimizer_options=options, model=model_object(entry['model']), loader=model_object(entry['loader']),
                        config=entry.get('config',{}), lora=entry.get('lora',{}))
        from agent.tools.analysis.model_inputs import installed_classes, model_metadata, ordered
        if adapter == 'weights':
            source = input_file(entry['resource_id'])
            metadata = model_metadata(entry.get('config', {}), source['sha256'])
            config = metadata['architecture']
            transfer = entry.get('from_backbone', False)
            if type(transfer) is not bool:
                raise ValueError('Choose whether to initialize from a backbone.')
            declared = metadata.get('model_class')
            architecture = entry.get('architecture') or declared
            if metadata.get('package', package) != package:
                raise ValueError('Selected checkpoint belongs to a different model family')
            if not transfer and declared and architecture != declared:
                raise ValueError('Requested architecture differs from the exported model.')
            if architecture == 'EpiZooSeq' and package == 'epizoo':
                if not transfer and entry.get('group_embeddings') is None:
                    from agent.tools.models.epizoo_sequence import bundle_metadata
                    if bundle_metadata(source['path'], optional=True, config=metadata):
                        return dict(adapter='model', package=package, architecture=architecture,
                                    source='bundle', **source, device=entry.get('device', 'cpu'))
                return dict(adapter='model', package=package, architecture='EpiZooSeq',
                            source='seam' if transfer else 'checkpoint',
                            **source, device=entry.get('device', 'cpu'),
                            group_embeddings=group_embeddings(entry), config=config)
            if set(entry) - {'adapter','resource_id','device','architecture','config','classes','cancer_labels','lora','from_backbone'}:
                raise ValueError('Unexpected checkpoint constructor field')
            model = dict(entry, **source, package=package, adapter='model', architecture=architecture,
                         config=config, from_backbone=transfer)
            if not transfer:
                if architecture in ('EpiAgent_supervised', 'EpiZooAnno'):
                    model['classes'] = ordered(entry.get('classes'), metadata.get('classes'), metadata.get('labels'))
                if architecture == 'EpiZooCancer':
                    model['cancer_labels'] = ordered(entry.get('cancer_labels'), metadata.get('cancer_label_mapping')) or None
            if metadata.get('lora') and model.setdefault('lora', metadata['lora']) != metadata['lora']:
                raise ValueError('LoRA settings conflict with the supplied model configuration.')
            return model
        if adapter == 'model':
            if set(entry) - {'adapter','model_resource_id','device','architecture','classes','batch_num','group_embeddings','config','cancer_labels'}:
                raise ValueError('Select an installed model resource')
            # Bind the immutable descriptor. The native worker pins the selected bytes
            # before constructing the object. Only class labels are consumed here.
            record = app.resources.library.get(entry['model_resource_id'])
            if package == 'epizoo' and (record['kind'] == 'sequence_predictor'
                    and record['resource']['family'] == 'EpiZooSeq' or
                    record['kind'] == 'seam' and entry.get('architecture') == 'EpiZooSeq'):
                bundle = record['kind'] == 'sequence_predictor'
                resource = record['resource']
                pin = resource['bundle' if bundle else 'checkpoint']
                return dict(adapter=adapter, package=package, architecture='EpiZooSeq', source='bundle' if bundle else 'seam',
                            path=pin['path'], sha256=pin['sha256'], device=entry.get('device', 'cpu'),
                            group_embeddings=None if bundle else group_embeddings(entry), config=entry.get('config', {}))
            if 'group_embeddings' in entry:
                raise ValueError('Fixed group embeddings apply to EpiZooSeq only')
            if package == 'epizoo' and record['kind'] == 'seam':
                resource = record['resource']
                checkpoint = resource['checkpoint']
                return dict(adapter=adapter,package=package,architecture='SEAM',path=checkpoint['path'],
                            sha256=checkpoint['sha256'], config=entry.get('config'), device=entry.get('device','cpu'))
            if record['kind'] != 'representation_model' or record['resource']['method'] != package:
                raise ValueError('Selected checkpoint belongs to a different model family')
            resource = record['resource']
            checkpoint = resource['files']['checkpoint']
            config = {k:entry[k] for k in ('architecture','classes') if k in entry}
            settings = dict(resource.get('architecture') or {})
            for key, value in entry.get('config', {}).items():
                if settings.setdefault(key, value) != value:
                    raise ValueError('Model settings conflict with the installed configuration.')
            if resource.get('lora'):
                config['lora'] = resource['lora']
            if config.get('architecture') == 'EpiZooCancer':
                config['cancer_labels'] = entry['cancer_labels']
            elif 'cancer_labels' in entry:
                raise ValueError('Cancer labels require the EpiZooCancer architecture.')
            if 'batch_num' in entry:
                if config.get('architecture') != 'EpiAgent_BC':
                    raise ValueError('Select an EpiAgent_BC batch count')
                if settings.setdefault('batch_num', entry['batch_num']) != entry['batch_num']:
                    raise ValueError('Conflicting batch counts.')
            if settings:
                config['config'] = settings
            if 'classes' in resource['files']:
                classes = installed_classes(resource)
                arch = 'EpiAgent_supervised' if package == 'epiagent' else 'EpiZooAnno'
                if config.get('architecture',arch) != arch or config.get('classes', classes) != classes:
                    raise ValueError('Classifier architecture and vocabulary must match the resource')
                config.update(architecture=arch, classes=classes, from_backbone=False)
            return dict(adapter=adapter,package=package,**config,path=checkpoint['path'],sha256=checkpoint['sha256'],device=entry.get('device','cpu'))
        if set(entry) != {'adapter','resource_id','options'}:
            raise ValueError('Select a tokenized H5AD and native dataset options')
        return dict(adapter=adapter, package=package, **input_file(entry['resource_id']), options=entry['options'])
    bound = {}
    for key, entry in bindings.items():
        if not isinstance(entry, dict):
            raise ValueError('Expected an input representation for ' + key)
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
            options = entry.get('options', {})
            bound[key] = dict(adapter=adapter, population=population, options=options,
                ontology=refs[0]['resource'], annotation=refs[1]['resource'],
                files=[f for ref in refs for f in ref['files']], resource_ids=[ref['id'] for ref in refs])
        elif adapter == 'library_genome':
            if package != 'epizoo' or set(entry) != {
                    'adapter', 'resource_id'}:
                raise ValueError('Select a managed native reference genome')
            entry = app.resources.library.get(entry['resource_id'])
            if entry['kind'] != 'genome':
                raise ValueError('Select the installed genome with the queried assembly')
            genome = entry['resource']['genome']
            bound[key] = dict(adapter=adapter, reference=[genome['fasta'], genome['fai']], files=entry['files'])
        elif adapter == 'seam_tokenizer':
            if package != 'epizoo' or set(entry) != {'adapter'}:
                raise ValueError('Select the pinned SEAM tokenizer for this argument.')
            from agent.tools._file_identity import file_closure
            from agent.tools.models.epizoo_sequence import CONFIG_FILES, config_directory

            directory = config_directory()
            bound[key] = dict(adapter=adapter, directory=str(directory),
                              files=file_closure(directory / name for name in CONFIG_FILES))
        elif adapter == 'library_state_dict':
            if package != 'epizoo' or set(entry) != {'adapter', 'model_resource_id'}:
                raise ValueError('Select an installed EpiZoo checkpoint for state_dict.')
            record = app.resources.library.get(entry['model_resource_id'])
            if record['kind'] != 'representation_model' or record['resource']['method'] != package:
                raise ValueError('Select an EpiZoo representation checkpoint.')
            checkpoint = record['resource']['files']['checkpoint']
            bound[key] = dict(adapter='state_dict', path=checkpoint['path'], sha256=checkpoint['sha256'])
        elif adapter in ('seam_config', 'configuration'):
            if specs[key].get('input_kind') != adapter:
                raise ValueError('No native configuration constructor for ' + key)
            bound[key] = dict(adapter=adapter, config=entry.get('config', {}))
        elif adapter == 'classifier' and package == 'epiagent':
            bound[key] = dict(adapter=adapter, config=entry['config'])
        elif adapter in ('model','weights','cell_loader','trainer','sequence_loader','sequence_trainer'):
            bound[key] = model_object(entry)
        elif adapter in ('files', 'directory'):
            bound[key] = file_group(entry)
        elif adapter in ('value', 'array', 'tuple', 'mapping', 'list', 'vector'):
            # Keep structured JSON text intact through canonical plan serialization.
            if 'json' in entry and not isinstance(entry['json'], str):
                raise ValueError('Expected JSON text for ' + key)
            if adapter == 'array' and entry.get('dtype') == 'float32':
                fields = entry.keys() - {'dtype'}
            else:
                fields = entry.keys()
            if fields not in ({'adapter', 'value'}, {'adapter', 'json'}):
                raise ValueError('Invalid inline object construction')
            # Scalar options are also consumed by the training and licensed launch owners.
            if adapter == 'value' and (package in (owner.msbio.PACKAGE, owner.meme_suite.PACKAGE)
                    or 'json' in entry and not entry['json'].lstrip().startswith(('[', '{'))):
                parameters[key] = json.loads(entry['json']) if 'json' in entry else entry['value']
            else:
                bound[key] = dict(entry)
        else:
            if adapter not in ('anndata', 'dataframe', 'column', 'matrix', 'sparse', 'numpy', 'file', 'state_dict', 'r_matrix'):
                raise ValueError('No input adapter for ' + adapter)
            allowed = {'adapter', 'resource_id', 'separator', 'column', 'format', 'options', 'orientation'}
            if set(entry) - allowed: raise ValueError('Unknown input construction option')
            if entry.get('orientation', 'unchanged') not in ('unchanged', 'transpose'):
                raise ValueError('Choose unchanged or transposed matrix orientation')
            options = entry.get('options', {})
            if set(options) - {'header', 'index_col', 'dtype'}: raise ValueError('Unsupported table construction option')
            bound[key] = dict(entry, **input_file(entry['resource_id']))
    for destination in outputs.values():
        if isinstance(destination, dict) and set(destination) == {'directory'}:
            relative(destination['directory'])
        else:
            relative(destination)
    request_id = 'native-' + digest(dict(session=session_id, call=payload['call_id']))
    arguments = dict(package=package, function_name=function, inputs=bound, parameters=parameters,
                     outputs=outputs, save_inputs=save_inputs)
    request = AgentRequest(request_id, None, arguments)
    _, run = app._application._prepare_request(request)
    args = dict(arguments, output_dir=str(run.scientific / 'native'))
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
    return history(app, session_id, payload['call_id'])


def history(app, session_id, call_id=None):
    state = app._application.sessions.load(session_id)
    calls = []
    for turn in state.turns:
        if not turn.run_id or call_id is not None and turn.turn_id != call_id: continue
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
        elif row['function'].startswith('epiagent.train.') and run.steps:
            # Only expose this recorded attempt. The Session download route
            # rechecks membership, the receipt and the member digest.
            from agent.tools.training_progress import identity
            from agent.tools.models.training_checkpoint import available
            step = run.steps[0]
            root = (step.resolved_arguments or {}).get('output_dir')
            if root and step.attempt_count:
                attempt = identity(turn.run_id, step.step_id, step.attempt_count, root)
                row['checkpoints'] = [dict(step=pin['step'], checkpoint=pin['checkpoint'], files=record['files'])
                                      for pin, record in available([attempt], 'latest')]
        if run.lifecycle_status.value == 'FAILED':
            failure = app._application._workspace.run_paths(turn.run_id).scientific / 'native' / 'failure.json'
            if failure.is_file():
                row['native_error'] = owner.read(failure)
        if turn.revision_id:
            from .native_delivery import _publication, accepted_artifacts
            revision = turn
            output = next(o for o in revision.outputs if o.name == 'native_result')
            from agent.orchestration.verification_authority import _accepted
            from agent.orchestration.prior_outputs import accepted_step_digest
            accepted = _accepted(app._application.run_store, run.run_id, output.step_id,
                                 state=run, registry=app._application.registry)
            if accepted_step_digest(accepted[0]) != output.accepted_step_sha256:
                raise ValueError('Native output anchor changed')
            publication = _publication(app, revision, turn, output, accepted=accepted)
            manifest = publication[7]
            if run.request.inputs['package'] == 'Agent':
                row['preview'] = _historical_dataset_preview(manifest['result'])
            else:
                if manifest['contract'] != owner.CONTRACT:
                    raise ValueError('Selected result requires its own native input representation')
                row['preview'] = manifest['result']['preview']
            row['downloads'] = [a.reference.to_dict() for a in accepted_artifacts(app, session_id, revision, turn, output, publication=publication, accepted=accepted)]
        calls.append(row)
    return dict(session_id=session_id, generation=state.generation, calls=calls)
