"""Prepare model resources and execute EpiZooX in the shared representation worker."""
from dataclasses import asdict, replace
from pathlib import Path
import inspect
import shutil
import time

from agent.tools._file_identity import pins as file_pins, snapshots, unchanged
from agent.tools.data.authority_context import current
from agent.tools.data.model_ccre_matrix import measured_input
from agent.tools.data.scatac_reference import canonical_species, species_match
from .sequence_prediction import library, read, write

INITIALIZE = 'initialize_epizoo_species_model'
POSTTRAIN = 'posttrain_epizoo_model'
JOINT = 'initialize_epizoo_joint_model'
INITIALIZERS = (INITIALIZE, JOINT)
MODELS = (*INITIALIZERS, POSTTRAIN)
KINDS = {JOINT:'initialized_joint_model', INITIALIZE:'initialized_species_model', POSTTRAIN:'posttrained_species_model'}


# Shared native axes used by species embeddings, cCRE extraction and variant scoring.
SINGLE_FILES = {'model_vocabulary': 'vocabulary.bed', 'document_frequency':'df.npy'}
JOINT_FILES = {'joint_members':'joint-members.tsv.gz', 'anchor_vocabulary':'anchor.bed',
               'anchor_input':'anchor-input.bed', 'anchor_filter':'anchor-filter.npy',
               'anchor_frequency':'anchor-df.npy','partner_frequency':'partner-df.npy'}
EMBEDDING_FILES = {**SINGLE_FILES, **JOINT_FILES, 'model_mapping':'mapping.tsv'}
FORMATS = {key: ('tsv','tsv.gz','gz') if key == 'joint_members' else (name.split('.')[-1],)
           for key,name in EMBEDDING_FILES.items()}


def is_species_model(args, config):
    return bool(config and (args.get('model_vocabulary_path') or args.get('joint_members_path')
                or args.get('model_mapping_path') or config.get('vocabulary_kind') or 'ccre_offset' in config['architecture']
                or str(config.get('model_class','')).split('.')[-1] == 'EpiZooX'))


def model_files(args, config):
    names = {'weights':'model.pth','model_config':'config.json', **EMBEDDING_FILES}
    files = {name:dict(path=str(args[key+'_path']),sha256=args[key+'_sha256'])
             for key,name in names.items() if args.get(key+'_path')}
    expected = (config or {}).get('files', {})
    for name in files.keys() & EMBEDDING_FILES.values():
        digest = expected.get(name)
        if isinstance(digest, dict):
            digest = digest.get('sha256')
        if digest and digest != files[name]['sha256']:
            raise ValueError('Supplied EpiZooX axes differ from the model configuration.')
    return files


def require_axes(args,config,context,*,extract=False):
    from agent.orchestration.scientific_inputs import parameter_requirements, ScientificInputRequired
    training = getattr(context.tool, 'name', None) == POSTTRAIN
    roles = ['model_vocabulary']
    if extract or config.get('vocabulary_kind') == 'joint' or args.get('joint_members_path'):
        roles = ['joint_members']
        if extract and any(not config.get(role,{}).get(field) for role in ('anchor','partner') for field in ('species','assembly')):
            if args.get('model_config_path'):
                from agent.orchestration.scientific_inputs import ScientificDiagnostic
                raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED',
                    'Identify species and assembly for both anchor and partner in the joint model configuration.')
            roles.append('model_config')
        if extract or training or args.get('dataset_role') == 'partner':
            roles.append('model_vocabulary')
        if extract or training or args.get('dataset_role') == 'anchor':
            official = config.get('anchor',{}).get('official_branch')
            if extract or training or not official:
                roles.append('anchor_vocabulary')
            if not extract and official:
                roles.extend(('anchor_input','anchor_filter'))
    elif not training and config.get('model_state') == 'initialized' and config.get('strategy') == 'mapped':
        roles.append('model_mapping')
    role = args.get('dataset_role')
    if not args.get('recompute_df') and (args.get('document_frequency_path') and not config.get('df_corpus_cells')
            or role and args.get(role+'_frequency_path') and not config.get(role,{}).get('df_corpus_cells')):
        roles.append('df_corpus_cells')
    fields = [role if role=='df_corpus_cells' else role+'_path' for role in roles]
    missing = [key for key in fields if not args.get(key)]
    if missing:
        raise ScientificInputRequired(*parameter_requirements(context.tool,missing),bindings=args)


def parent_operation(path, checksum):
    from .cell_representation import OWNERS
    if not path or not checksum:
        return None
    context = current()
    manifest = context.read_manifest(path, checksum, read) if context else read(path, checksum)
    contract = manifest['contract']
    return next((OWNERS[k] for k in MODELS if OWNERS[k].CONTRACT == contract), None)


def _matches(key, declared, expected, identity):
    """A portable species model carries its own scope, independent of the genome catalog."""
    from .sequence_reference import genome_species_names
    if key != 'species' or declared is None:
        return declared in (None, expected)
    if identity is None:
        return species_match(declared, expected)
    names = genome_species_names(identity)
    return all(species_match(value, identity) or (canonical_species(value) is None and value in names)
               for value in (expected, declared))


def prepare(tool, args, context, external=None):
    from agent.orchestration.scientific_inputs import ScientificInputRequired, ScientificInputRequirement, ScientificDiagnostic
    from agent.schemas import PriorOutputRef, StepOutputRef
    from .cell_representation import _prepare_measurement, dataset_coordinates
    from .sequence_reference import genome_species_names
    args = dict(args)
    def question(key, message, choices=()):
        if choices:
            offers = tuple(dict(handle=str(value), label=str(value), parameter_change={key:value}) for value in choices)
            requirement = ScientificInputRequirement(key, key, 'resource', offers=offers, messages=(message,))
        else:
            requirement = ScientificInputRequirement(key, key, 'scalar', messages=(message,))
        raise ScientificInputRequired(requirement, bindings=args)
    def select(key, entries, title):
        ids = [e['id'] for e in entries]
        if not ids:
            raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', 'Missing compatible '+title)
        if args.get(key) is None and len(ids) == 1:
            args[key] = ids[0]
        if args.get(key) not in ids:
            question(key,'Select '+title,ids)
        return entries[ids.index(args[key])]
    parent = args.get('trained_model_path')
    pin = args.get('trained_model_sha256')
    while isinstance(parent, StepOutputRef):
        producer = context.selected.get(parent.step_id)
        if not producer or producer[0] not in MODELS:
            if tool == POSTTRAIN:
                raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', 'Select an initialized or post-trained EpiZooX publication.')
            return None
        if producer[0] in INITIALIZERS:
            inherited = dict(producer[1], vocabulary_kind='joint' if producer[0] == JOINT else 'single')
            break
        parent = producer[1].get('trained_model_path')
        pin = producer[1].get('trained_model_sha256')
    else:
        if isinstance(parent, PriorOutputRef):
            result = context.existing(parent)
            parent, pin = result.path, result.sha256
        owner = parent_operation(parent, pin)
        inherited = owner.load(parent, pin)[0]['training'] if owner else external
        if external and args.get('joint_members_path'):
            inherited['vocabulary_kind'] = 'joint'
    if tool in INITIALIZERS:
        for answer in context.answers.values():
            args.update(answer.get('parameter_change', {}))
        entries = library().entries()
        args = dataset_coordinates(args, context)
        species = args.get('species')
        genomes = [e for e in entries if e['kind']=='genome' and
                   args.get('assembly') in (None,e['resource']['assembly']) and
                   (not species or species_match(species, e['resource']['species'])
                    or species in genome_species_names(e['resource']['species']))]
        if args.get('input_path') and not args.get('assembly') and genomes:
            selected = args.get('genome_resource_id')
            assemblies = tuple(sorted({e['resource']['assembly'] for e in genomes
                                       if selected in (None, e['id'])}))
            if assemblies:
                raise ScientificInputRequired(ScientificInputRequirement('assembly', 'assembly', 'scalar',
                    choices=assemblies, dependencies=('declaration:species',)), bindings=args)
        def request_reference(key, message, *, alternative=(), **details):
            raise ScientificInputRequired(ScientificInputRequirement(key, key, 'resource',
                applicability={'reference_upload': details}, messages=(message,), offers=alternative), bindings=args)
        if not genomes and not args.get('genome_resource_id'):
            for field in ('species', 'assembly'):
                if not args.get(field):
                    question(field, 'Specify the target ' + field + ' for the reference genome.')
            request_reference('genome_resource_id', 'Upload a reusable reference FASTA for '
                + args['species'] + ' (' + args['assembly'] + ').', kind='genome',
                species=args['species'], assembly=args['assembly'],
                needs_taxonomy_id=canonical_species(args['species']) is None)
        genome = select('genome_resource_id',genomes,'target genome FASTA')['resource']
        args.update(species=genome['species']['scientific_name'], assembly=genome['assembly'])
        select('seam_resource_id',[e for e in entries if e['kind']=='seam'],'pretrained SEAM checkpoint')
        adapted = tool == JOINT and args.get('trained_model_path') is not None
        if adapted and (not inherited or inherited.get('vocabulary_kind') == 'joint' or
                        inherited.get('model_state', 'posttrained') != 'posttrained'):
            raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', 'Select a post-trained single-species EpiZooX anchor.')
        mapped = tool == JOINT or args.get('strategy') == 'mapped'
        if tool == INITIALIZE and not args.get('strategy'):
            question('strategy','Select the parameter transfer strategy.',('mapped','de_novo'))
        if mapped and not adapted and not args.get('reference_species'):
            question('reference_species','Select the reference branch.',('human','mouse'))
        if args.get('strategy') == 'de_novo':
            args.pop('reference_species', None)
            args.pop('chain_resource_id', None)
        branch = args.get('reference_species')
        candidates = [e for e in entries if e['kind']=='representation_model' and
             e['resource']['method']=='epizoo' and (not branch or species_match(branch, e['resource']['species'])) and
             'classes' not in e['resource']['files']]
        if args.get('strategy') == 'de_novo':
            if external:
                return args
            if candidates and not args.get('model_resource_id'):
                # Equivalent branch registrations supply the same shared encoder.
                first = candidates[0]['resource']
                if all(e['resource']['files']['checkpoint']['sha256'] == first['files']['checkpoint']['sha256']
                       and e['resource'].get('architecture') == first.get('architecture') for e in candidates):
                    candidates = candidates[:1]
        if adapted:
            destination = inherited['assembly']
            destination_species = inherited['species']
            if branch or args.get('model_resource_id'):
                raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', 'The adapted anchor supplies its model and preprocessing.')
        else:
            ref = select('model_resource_id',candidates,'compatible EpiZoo reference')
            destination = ref['resource']['assembly']
            destination_species = ref['resource']['species'] if branch else None
            if branch:
                args['reference_species'] = destination_species
        if mapped:
            anchor_genome = (inherited.get('genome_resource') or inherited.get('genome_resource_id')) if adapted else None
            anchor_fai = library().get(anchor_genome)['resource']['genome']['fai']['sha256'] if anchor_genome else None
            chains = [e for e in entries if e['kind']=='liftover_chain' and
                      e['resource']['input_assembly']==args['assembly'] and
                      e['resource']['input_fai']['sha256']==genome['genome']['fai']['sha256'] and
                      e['resource']['destination_assembly']==destination and
                      (not anchor_fai or e['resource']['destination_fai']['sha256'] == anchor_fai) and
                      (species_match(destination_species, e['resource']['destination_species'])
                       or destination_species in genome_species_names(e['resource']['destination_species']))]
            if not chains:
                request_reference('chain_resource_id', 'Upload a reusable liftOver chain from '
                    + args['assembly'] + ' to ' + destination + ' for mapped transfer.',
                    alternative=() if tool == JOINT else (dict(handle='strategy.de_novo', label='Switch to de novo transfer',
                        parameter_change={'strategy': 'de_novo', 'reference_species': None, 'chain_resource_id': None}),),
                    kind='liftover_chain', species=args['species'], assembly=args['assembly'],
                    input_genome=args['genome_resource_id'], destination_species=destination_species,
                    destination_assembly=destination)
            select('chain_resource_id', chains, 'target-to-reference chain')
        return args
    if inherited is None:
        if tool == POSTTRAIN and parent:
            raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED','Select an initialized or post-trained EpiZooX publication.')
        return None
    if inherited.get('vocabulary_kind') == 'joint':
        args['method'] = 'epizoo'
        direct_parent = args.get('trained_model_path')
        initialized = (context.selected[direct_parent.step_id][0] == JOINT
                       if isinstance(direct_parent, StepOutputRef) else inherited.get('model_state') == 'initialized')
        if tool != POSTTRAIN and initialized:
            raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', 'Post-train the joint EpiZooX before extracting cell embeddings.')
        if tool == POSTTRAIN and not args.get('partner_input_path'):
            from agent.orchestration.scientific_inputs import parameter_requirements
            requirement, = parameter_requirements(context.tool, ('partner_input_path',))
            raise ScientificInputRequired(requirement, bindings=args)
        from .joint_cells import compatible_roles, dataset_scope
        if external:
            args = dataset_coordinates(args, context)
            for role in ('anchor','partner'):
                inherited.setdefault(role, {})
        roles = inherited if 'anchor' in inherited else {
            'anchor': {'species':inherited.get('reference_species')},
            'partner': {key:inherited.get(key) for key in ('species','assembly')}}
        for field, measurement, role in (
                ('input_path', 'matrix_semantics', 'anchor' if tool == POSTTRAIN else args.get('dataset_role')),
                ('additional_input_path', 'additional_matrix_semantics', 'anchor'),
                ('partner_input_path', 'partner_matrix_semantics', 'partner')):
            group = args.get(field)
            if group is None:
                continue
            for source in group if isinstance(group, (list, tuple)) else (group,):
                existing = context.existing(source)
                try:
                    scope = dataset_scope(existing.path, existing.sha256) if existing else {}
                    primary = field == 'input_path'
                    declared = args if primary else {}
                    # Step-wide declarations may describe the anchor. For other datasets
                    # only their own producer/accepted lineage can supply coordinates.
                    if primary and tool != POSTTRAIN:
                        coordinates = context.coordinate_context(source, observe=not existing or isinstance(source, PriorOutputRef))
                    elif isinstance(source, (PriorOutputRef, StepOutputRef)):
                        coordinates = replace(context, admitted={'scientific_context': context.admitted.get('scientific_context')}).coordinate_context(source)
                    else:
                        view = context.admitted.get('scientific_context')
                        coordinates = {} if view is None else view.source_facts(source, context.selected)
                    if external and tool == POSTTRAIN and role == 'partner':
                        declared = {key:args.get('partner_'+key) for key in ('species','assembly')}
                    choices = compatible_roles(roles, role, scope, coordinates, declared)
                    scope = coordinates | scope
                except ValueError as exc:
                    raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', str(exc)) from exc
                if external and tool == POSTTRAIN:
                    for key in ('species', 'assembly'):
                        value = scope.get(key) or declared.get(key)
                        if value:
                            roles[role].setdefault(key, value['scientific_name'] if isinstance(value,dict) else value)
                if primary and tool != POSTTRAIN and not role:
                    if len(choices) == 1:
                        args['dataset_role'] = choices[0]
                    elif 'anchor' in inherited or not any(row.get(key) for row in (args, scope) for key in ('species','assembly')):
                        question('dataset_role', 'Which joint model species supplies the selected cells?', ('anchor','partner'))
                    else:
                        for key in ('assembly','species'):
                            if scope.get(key) and not args.get(key):
                                args[key] = scope[key]['scientific_name'] if isinstance(scope[key], dict) else str(scope[key])
                _prepare_measurement({**args, field:source}, context, args, input_key=field,
                                     measurement_key=measurement, shared_declaration=not primary)
        if external:
            require_axes(args,external,context)
            if tool == POSTTRAIN:
                for role in ('anchor','partner'):
                    for key in ('species','assembly'):
                        field = 'partner_'+key if role == 'partner' else key
                        if not roles[role].get(key):
                            question(field, 'Identify the '+key+' of the '+role+' vocabulary.')
                        args.setdefault(field, roles[role][key])
                return args
            for field in ('species','assembly'):
                if not (args.get(field) or roles[args['dataset_role']].get(field)):
                    question(field, 'Select the '+field+' of the supplied vocabulary.')
        return args
    if external:
        require_axes(args,external,context)
    bound_resource = inherited.get('model_resource') or inherited.get('model_resource_id')
    args = dataset_coordinates(args, context)
    if args.get('model_resource_id') and args['model_resource_id'] != bound_resource:
        raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', 'Selected resource conflicts with the inherited model.')
    for key in ('method','species','assembly'):
        value = 'epizoo' if key=='method' else inherited.get(key)
        if external and not value and not args.get(key):
            question(key,'Select the '+key+' of the supplied vocabulary.')
        if value is not None:
            if not _matches(key, args.get(key), value, inherited.get('identity')):
                raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED','Selected model and '+key+' differ.')
            if key in ('species','assembly') and not args.get(key) and args.get('input_path'):
                raise ScientificInputRequired(ScientificInputRequirement(key, key, 'scalar', choices=(value,),
                    dependencies=('declaration:species',)), bindings=args)
            args[key]=value
    result = _prepare_measurement(args, context, args)
    additional = args.get('additional_input_path')
    if tool == POSTTRAIN and additional:
        for source in additional if isinstance(additional, (list,tuple)) else (additional,):
            _prepare_measurement(dict(args, additional_input_path=source), context, result,
                input_key='additional_input_path', measurement_key='additional_matrix_semantics', shared_declaration=True)
    return result


def execute(tool, args, identity, external=None, *, embedding_source=None, original=None, count_slot='X'):
    from .sequence_reference import genome_species_names
    import random
    import torch
    import numpy as np
    import pandas as pd
    import anndata as ad
    from agent.tools.training_progress import phase
    from agent.tools.models import epizoox as native
    from . import cell_representation as rep
    owner = rep.OWNERS[tool]
    from .model_inputs import model_settings
    bound = inspect.signature(getattr(rep,tool)).bind(**args)
    bound.apply_defaults()
    opts = bound.arguments
    opts['device'] = rep.native_device(opts['device'])
    if tool == rep.EMBED:
        phase('preparing_data')
        opts['batch_size'] = rep.embedding_batch_size('epizoo', opts['batch_size'])
    root = None
    if embedding_source is None:
        root = Path(opts['output_dir'])
        root.mkdir(exist_ok=True, parents=True)
        if any(root.iterdir()):
            raise ValueError('Species model execution requires an empty result directory.')
    seed = opts['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    start = time.monotonic()
    sources = set()
    bound_digests = {}
    def resource(key, kind):
        catalog = library()
        entry = catalog.get(opts[key])
        if entry['kind']!=kind:
            raise ValueError('Incompatible selected resource: '+key)
        value = catalog.check(entry)
        bound_digests.update((r['path'], r['sha256']) for r in entry['files'])
        sources.update(bound_digests)
        return value
    if opts.get('input_path'):
        sources.add(str(opts['input_path']))
    if tool in INITIALIZERS:
        adapted = tool == JOINT and opts.get('trained_model_path') is not None
        genome = resource('genome_resource_id','genome')
        seam = resource('seam_resource_id','seam')
        if adapted:
            parent, pin = opts['trained_model_path'], opts['trained_model_sha256']
            selected = parent_operation(parent, pin)
            if not selected or selected.TOOL != POSTTRAIN or opts.get('model_resource_id') or opts.get('reference_species'):
                raise ValueError('Select one accepted post-trained single-species anchor.')
            manifest, _ = selected.publication.selected(parent, pin)
            inherited = manifest['training']
            if inherited['model_state'] != 'posttrained' or inherited.get('vocabulary_kind') == 'joint':
                raise ValueError('The adapted anchor requires a post-trained single-species model.')
            pins = {Path(f['path']).name:f for f in manifest['files']
                    if Path(f['path']).name in ('model.pth', 'vocabulary.bed', 'df.npy')}
            bound_digests.update((f['path'], f['sha256']) for f in pins.values())
            bound_digests[str(parent)] = pin
            sources.update(bound_digests)
            anchor_species, destination = inherited['species'], inherited['assembly']
            checkpoint = pins['model.pth']
            branch = None
        else:
            ref = {}
            if opts['model_resource_id']:
                entry = library().get(opts['model_resource_id'])
                ref = entry['resource']
                if entry['kind'] != 'representation_model' or ref['method'] != 'epizoo':
                    raise ValueError('Select a compatible EpiZoo reference.')
            files = ref.get('files', {})
            if external:
                from .model_inputs import attachments, compatible_preprocessing
                if ref and opts.get('reference_species') and not compatible_preprocessing(external, ref, joint=True):
                    raise ValueError('Starting model and reference vocabulary differ.')
                checkpoint = dict(path=opts['weights_path'], sha256=opts['weights_sha256'])
                bound_digests.update(attachments(opts))
                ref = dict(ref, architecture=external['architecture'])
            else:
                checkpoint = files['checkpoint']
                bound_digests[checkpoint['path']] = checkpoint['sha256']
            branch = ref.get('species')
            anchor_species, destination = branch, ref.get('assembly')
            if opts.get('reference_species'):
                for role in ('vocabulary','filter','frequency') if tool == JOINT else ('vocabulary','filter'):
                    bound_digests[files[role]['path']] = files[role]['sha256']
            sources.update(bound_digests)
        if (genome['assembly'],genome['species']['scientific_name']) != (opts['assembly'],opts['species']):
            raise ValueError('Selected target genome differs from the declared species or assembly.')
        if opts.get('vocabulary_path'):
            sources.add(str(opts['vocabulary_path']))
        from agent.tools.models.epizoo_sequence import config_directory
        config = config_directory()
        sources.update(str(p) for p in config.iterdir() if p.is_file())
        chain = None
        if tool == JOINT or opts['strategy']=='mapped':
            chain = resource('chain_resource_id','liftover_chain')
            if adapted:
                anchor_genome = library().get(inherited['genome_resource'])['resource']
                if chain['destination_fai']['sha256'] != anchor_genome['genome']['fai']['sha256']:
                    raise ValueError('The destination chromosome sizes differ from the adapted anchor genome.')
            if (chain['destination_assembly']!=destination or chain['input_assembly']!=genome['assembly']
                    or chain['input_fai']['sha256']!=genome['genome']['fai']['sha256']
                    or chain['input_species']!=genome['species'] or branch!=opts['reference_species']
                    or anchor_species not in genome_species_names(chain['destination_species'])):
                raise ValueError('Reference branch or chain direction differs from the selected assemblies.')
        elif opts['strategy']!='de_novo' or opts['chain_resource_id'] or opts['reference_species']:
            raise ValueError('Select a compatible transfer strategy.')
        before = snapshots(sources)
        names = native.target_vocabulary(root/'vocabulary.bed', bed=opts['vocabulary_path'], matrix=opts['input_path'], assembly=opts['assembly'])
        if tool == JOINT:
            if genome['species'] == chain['destination_species']:
                raise ValueError('Joint modeling requires two distinct species.')
            if adapted:
                from agent.tools.data.model_ccre_matrix import _vocabulary
                _, anchors = _vocabulary(pins['vocabulary.bed']['path'])
                shutil.copyfile(pins['vocabulary.bed']['path'], root/'anchor.bed')
                shutil.copyfile(pins['df.npy']['path'], root/'anchor-df.npy')
                corpus = inherited['df_corpus_cells']
            else:
                from agent.tools.models.epizoo import HUMAN_CONFIG, MOUSE_CONFIG
                anchors, retained = native.retained_vocabulary(files, branch)
                native.write_regions(root/'anchor.bed', anchors)
                np.save(root/'anchor-filter.npy', retained)
                shutil.copyfile(files['frequency']['path'], root/'anchor-df.npy')
                shutil.copyfile(files['vocabulary']['path'], root/'anchor-input.bed')
                corpus = (HUMAN_CONFIG if branch == 'human' else MOUSE_CONFIG).cell_number
            mapping = native.map_regions(root, names, anchors, root/'anchor.bed', chain['chain']['path'],
                                         joint_species=(chain['destination_species']['scientific_name'], opts['species']))
        else:
            mapping = native.map_vocabulary(root,names,files,chain['chain']['path'],branch) if chain else None
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as temp:
            fasta = Path(temp)/'genome.fa'
            fasta.symlink_to(genome['genome']['fasta']['path'])
            shutil.copyfile(genome['genome']['fai']['path'], str(fasta)+'.fai')
            seq = native.sequence_embeddings(names,str(fasta),seam['checkpoint']['path'],
                                             config,opts['device'],opts['batch_size'])
        if tool == JOINT:
            architecture = model_settings((inherited if adapted else ref).get('architecture'), opts, 'epizoo')
            model = native.initialize_joint(root, anchors, names, mapping, checkpoint['path'], seq, branch, architecture)
        else:
            model = native.initialize(checkpoint['path'],seq,opts['strategy'],mapping,branch,
                                      model_settings(ref.get('architecture'), opts, 'epizoo'))
        n_cells = 0
        record = dict(architecture=asdict(model.cfg), model_state='initialized',method='epizoo',species=opts['species'],
            assembly=opts['assembly'],strategy=opts.get('strategy','joint'),seed=seed,source_checkpoint=checkpoint['sha256'],
            reference_species=opts['reference_species'],model_resource=opts['model_resource_id'],seam_resource=opts['seam_resource_id'],
            genome_resource=opts['genome_resource_id'],chain_resource=opts['chain_resource_id'],
            n_features=len(names),vocabulary_origin='supplied_bed' if opts['vocabulary_path'] else 'matrix_features',
            mapped_features=None if mapping is None else len(mapping),unique_reference_features=None if mapping is None else len(set(mapping.values())),
            mapped_fraction=None if mapping is None else len(mapping)/len(names),optimizer_updates=0,executed_iterations=0,
            amp_skipped_updates=0,requested_iterations=0)
        if tool == JOINT:
            record.pop('assembly')
            record.update(species=', '.join((chain['destination_species']['scientific_name'], opts['species'])),
                vocabulary_kind='joint', n_features=model.cfg.signal_vocab_size,
                anchor=dict(identity=chain['destination_species'], species=chain['destination_species']['scientific_name'], assembly=destination,
                    n_features=len(anchors), df_corpus_cells=corpus, official_branch=branch),
                partner=dict(identity=genome['species'], species=opts['species'], assembly=opts['assembly'], n_features=len(names)),
                anchor_manifest_sha256=opts.get('trained_model_sha256'), token_offset=4)
        else:
            record['identity'] = genome['species']
        provenance = dict(preparation=record['vocabulary_origin'])
        if mapping is not None:
            import json
            record['mapping_overlap'] = json.loads((root/'mapping-overlap.json').read_text())
    else:
        pin = opts['trained_model_sha256']
        if external:
            inherited = external
            pins = model_files(opts, external)
        else:
            parent = Path(opts['trained_model_path'])
            selected = parent_operation(parent,pin)
            if selected is None:
                raise ValueError('Select an EpiZooX model.')
            manifest,_ = selected.publication.selected(parent,pin)
            inherited = manifest['training']
            pins = {Path(f['path']).name:f for f in manifest['files']}
            bound_digests[str(parent)] = pin
        # Carry the scientific axes across generations. The new trainer and
        # writer own the run settings, completion and exported file identities.
        scope = ('species', 'identity', 'assembly', 'n_features', 'df_corpus_cells')
        record = {k: inherited[k] for k in (*scope, 'vocabulary_kind', 'strategy', 'model_state', 'source_checkpoint',
            'reference_species', 'model_resource', 'seam_resource', 'genome_resource', 'chain_resource',
            'vocabulary_origin', 'mapped_features', 'unique_reference_features', 'mapped_fraction',
            'mapping_overlap', 'anchor_manifest_sha256') if k in inherited}
        record.update(method='epizoo', architecture=model_settings(inherited['architecture'], opts, 'epizoo') or {})
        joint = inherited.get('vocabulary_kind') == 'joint' or opts.get('joint_members_path')
        if joint:
            record['vocabulary_kind'] = 'joint'
            for role in ('anchor', 'partner'):
                member = inherited.get(role, {})
                record[role] = {k: member[k] for k in (*scope, 'official_branch') if k in member}
        if external:
            if joint and tool == POSTTRAIN:
                for role, prefix in (('anchor', ''), ('partner', 'partner_')):
                    for key in ('species', 'assembly'):
                        record[role].setdefault(key, opts[prefix+key])
            else:
                target = record[opts['dataset_role']] if joint else record
                for key in ('species', 'assembly', 'df_corpus_cells'):
                    if opts.get(key) is not None:
                        target.setdefault(key, opts[key])
        for key in (() if joint else ('method','species','assembly')):
            if not _matches(key, opts.get(key), record[key], record.get('identity')):
                raise ValueError('Selected model and dataset '+key+' differ.')
        if opts.get('model_resource_id') and opts['model_resource_id'] != record['model_resource']:
            raise ValueError('Selected resource conflicts with the inherited model.')
        if joint:
            from .joint_cells import apply_model
            product, n_cells, provenance, before = apply_model(tool, root, record, pins, opts, sources,
                bound_digests, embedding_source=embedding_source, original=original, count_slot=count_slot)
            if tool == POSTTRAIN:
                model = product
            else:
                embedded = product
        else:
            required = {'model.pth', 'config.json', 'vocabulary.bed'}
            if not opts.get('recompute_df'):
                required.add('df.npy')
            if tool == POSTTRAIN or record.get('model_state') == 'initialized':
                required.add('mapping.tsv')
            bound_digests.update((f['path'], f['sha256']) for name, f in pins.items() if name in required)
            sources.update(bound_digests)
            if opts.get('partner_input_path') or opts.get('dataset_role'):
                raise ValueError('Select a joint EpiZooX model for species-specific inputs.')
            paths = [str(opts['input_path'])]
            additional = opts.get('additional_input_path') or ()
            if isinstance(additional, (str, Path)):
                additional = (additional,)
            paths.extend(map(str, additional))
            if len(paths)!=len(set(paths)):
                raise ValueError('Training population contains repeated input datasets.')
            sources.update(paths)
            before = snapshots(sources)
            datasets, routes, measurements = [], [], []
            for path in paths:
                checksum = (embedding_source or file_pins([path])[0])['sha256']
                bound_digests[path] = checksum
                from .peak_h5ad import scientific_properties
                observed = opts['matrix_semantics'] if original is not None else scientific_properties(path, ('measurement.X',)).get('measurement.X')
                if observed == 'unspecified_retained_measurement':
                    observed = None
                declared = opts['matrix_semantics'] if path == paths[0] else (observed or opts.get('additional_matrix_semantics'))
                data, route, origin, origin_sha = measured_input(path,checksum,pins['vocabulary.bed'],context=current(),
                    assembly=record['assembly'],reference_assembly=record['assembly'],declared_measurement=declared,
                    original=original, count_slot=count_slot)
                if origin not in sources:
                    if file_pins([origin])[0]['sha256']!=origin_sha: raise ValueError('Fragment ancestry changed.')
                    sources.add(origin)
                    before.update(snapshots([origin]))
                datasets.append(data)
                routes.append(route)
                measurements.append(dict(source_sha256=checksum, measurement='fragment_counts' if route=='fragment_overlap_counts'
                    else observed or declared, preparation=route, measurement_source_sha256=origin_sha, cells=data.n_obs))
            data = ad.concat(datasets,join='inner') if len(datasets)>1 else datasets[0]
            if not data.n_obs or data.n_vars!=record.setdefault('n_features',data.n_vars):
                raise ValueError('Empty corpus or incompatible prepared feature axis.')
            inherited_df='df.npy' in pins and not opts.get('recompute_df')
            ranked, df, corpus = native.sentences(data,np.load(pins['df.npy']['path']) if inherited_df else None,
                                                  record.get('df_corpus_cells') if inherited_df else None)
            phase('loading_model')
            model = native.reload(pins['model.pth']['path'],record['architecture'])
            provenance = dict(source_sha256=bound_digests[paths[0]], preparation=routes[0] if len(routes)==1 else routes,matrix_semantics=opts['matrix_semantics'],
                              df_source='inherited_training' if inherited_df else 'current_data', df_corpus_cells=corpus,
                              checkpoint_sha256=pins['model.pth']['sha256'])
            if pin:
                provenance['parent_manifest_sha256'] = pin
            if model.cfg.signal_vocab_size != data.n_vars:
                raise ValueError('Ordered vocabulary differs from the model decoder axis')
            n_cells = data.n_obs
            if tool == POSTTRAIN:
                provenance['datasets'] = measurements
                record.update(native.train(model,ranked,root,opts))
                record.update(model_state='posttrained',
                              seed=seed,df_corpus_cells=corpus,parent_manifest_sha256=pin)
                shutil.copyfile(pins['vocabulary.bed']['path'],root/'vocabulary.bed')
                if 'mapping.tsv' in pins:
                    shutil.copyfile(pins['mapping.tsv']['path'], root/'mapping.tsv')
                np.save(root/'df.npy',df)
            else:
                indices=None
                if external:
                    provenance['model_source'] = 'external'
                if record.get('model_state') == 'initialized':
                    if record.get('strategy') != 'mapped' or record.get('mapped_features') == 0:
                        raise ValueError('Post-train this model before embedding cells. No target identity rows inherited reference parameters.')
                    mapping = pd.read_csv(pins['mapping.tsv']['path'], sep='\t')
                    indices = mapping.target_index
                    if (len(indices) != record.get('mapped_features',len(indices)) or not indices.is_unique
                            or not indices.between(0, data.n_vars-1).all()
                            or 'target_region' in mapping and not np.array_equal(data.var_names[indices], mapping.target_region)):
                        raise ValueError('Mapped target indices differ from the model vocabulary.')
                values,sizes=native.embed(model,ranked,mapped_indices=indices,device=opts['device'],
                                          batch_size=opts['batch_size'],max_length=opts['max_length'])
                phase('saving_result')
                obs=data.obs
                if indices is not None:
                    obs['epizoo_mapped_accessible_features']=sizes
                provenance.update(embedding_dim=values.shape[1], n_features=record['n_features'], token_selection='mapped_only' if indices is not None else 'full_vocabulary',
                    cells_without_informative_tokens=int((sizes==0).sum()),model_state=record.get('model_state','unknown'))
                embedded = ad.AnnData(obs=obs,obsm={'X_epizoo':values},uns={'representation':provenance})
    provenance.setdefault('species', record.get('species'))
    if record.get('vocabulary_kind') != 'joint':
        provenance.update(assembly=record['assembly'])
    provenance['method'] = 'epizoo'
    if tool == POSTTRAIN:
        record.update(architecture=asdict(model.cfg), checkpoint_sha256=pins['model.pth']['sha256'])
        if joint:
            record.update(token_offset=model.cfg.ccre_offset, n_features=model.cfg.signal_vocab_size)
        provenance['training_start'] = 'weights'
        if external:
            provenance['model_source'] = 'external'
    if tool in MODELS:
        torch.save(model.state_dict(),root/'model.pth')
        from .model_inputs import write_training
        record['model_class'] = 'EpiZooX'
        write_training(root, record, *(name for name in EMBEDDING_FILES.values() if (root/name).is_file()))
    if tool == POSTTRAIN:
        from agent.tools.training_history import publish
        provenance['training_summary'] = publish(root, record)
    if embedding_source is not None:
        sources.remove(embedding_source['path'])
    source_pins = file_pins(sources)
    if any(f['sha256'] != bound_digests.get(f['path'], f['sha256']) for f in source_pins):
        raise ValueError('Selected scientific input differs from its bound content identity.')
    unchanged(before)
    if tool == rep.EMBED:
        if embedding_source is not None:
            return embedded, [embedding_source, *source_pins]
        embedded.write_h5ad(root/'embedding.h5ad')
        phase('verifying_publication')
    outputs = sorted(p.name for p in root.iterdir() if p.is_file())
    manifest=dict(arguments=args,result=dict(status='success',method='epizoo',species=provenance['species'],
        n_cells=n_cells,runtime_seconds=time.monotonic()-start),sources=source_pins,
        files=file_pins(root/p for p in outputs),contract=owner.CONTRACT,profile=owner.publication.profile,
        output_files=outputs,execution_identity=identity,native_completion='succeeded',provenance=provenance,
        species_model_evidence_version=1)
    if tool in MODELS: manifest['training']=record
    path=root/'manifest.json'
    pin=write(path,manifest)
    if current() is not None:current().register_execution(owner.KIND,root,identity)
    return owner.publication.verify_publication(path,expected_sha256=pin)
