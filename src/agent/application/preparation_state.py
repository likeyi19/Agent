"""Immutable scientific preparation records in existing Interaction history.

This module owns identities and answer reduction, not scientific qualification.
Reopening history validates recorded shapes/digests without consulting providers,
files, today's Registry or native science. Live reanalysis owns those checks.
"""
from collections import Counter
from collections.abc import Mapping
from dataclasses import replace

from agent.locales import message, resolve_locale, task_message, task_message_id
from agent.schemas.orchestration import _serialize
from agent.orchestration.semantic_compiler import candidate_record, candidate_from_record, candidate_identity
from .session_state import SessionError, SessionConflictError, digest

VERSION = 2


PREPARATION_OUTPUT_FIELDS = frozenset({'preparation_result', 'native_resource_bindings', 'cluster_followup',
    'choices', 'resource_options', 'scientific_selection', 'scientific_declarations', 'scientific_explicit_focus'})

def origin_record(interactions, record):
    origin = next((i for i in interactions if i.turn_id == record['task_origin']), None)
    if origin is None or origin.preparation is None or 'task' not in origin.preparation:
        raise SessionError('Preparation task origin is unavailable.')
    return origin.preparation


def inherited_answers(previous, candidate, history, context=None):
    """Keep answers only while their operation and data ancestry still match."""
    from agent.orchestration.semantic_compiler import SemanticContextSource

    def source_key(source):
        if isinstance(source, SemanticContextSource) and source.handle is not None and context:
            return SemanticContextSource(source.target_port, binding=context.binding(source.handle))
        return source

    def scopes(plan):
        return {s.step_id: (s.tool_name, {v.target_port: source_key(v) for v in s.sources})
                for s in plan.steps}

    old, new = scopes(previous), scopes(candidate)
    changed = {step for step in old if old[step] != new.get(step)}
    return tuple((answer, req) for answer, req in history
                 if answer['step_id'] not in changed
                 and changed.isdisjoint(req.get('source_steps', ()))
                 and not (answer['kind'] == 'scope' and answer['value'] in changed))


def candidate_for(interactions, record):
    if record['candidate_origin'] is None:
        return None
    origin = next((i for i in interactions if i.turn_id == record['candidate_origin']), None)
    if origin is None or origin.preparation is None or 'candidate' not in origin.preparation:
        raise SessionError('Canonical candidate is unavailable.')
    return candidate_from_record(origin.preparation['candidate'])


def amendments(interactions, interaction):
    """Semantic changes along the same exact chain as deterministic answers."""
    changes = []
    by_id = interactions if isinstance(interactions, Mapping) else {i.turn_id:i for i in interactions}
    while interaction.preparation and interaction.preparation['previous']:
        record = interaction.preparation
        if record.get('amendment'):
            changes.append(interaction)
        interaction = by_id[record['previous']]
    return reversed(changes)


def amended_products(candidate, interactions, interaction):
    """A presentation edit leaves the immutable scientific candidate intact."""
    from agent.orchestration.semantic_compiler import PlannedProduct
    products = {p.name:p for p in candidate.products}
    retained = dict.fromkeys(candidate.retain)
    for turn in amendments(interactions, interaction):
        record = turn.preparation
        if record['candidate_origin'] != interaction.preparation['candidate_origin'] or 'candidate' in record:
            continue  # A later scientific plan already incorporates these instructions.
        change = record['amendment']
        for name in change.get('omit', ()):
            products.pop(name, None)
            retained.pop(name, None)
        for item in change.get('products', ()):
            product = PlannedProduct(**dict(item, use=tuple(item['use'])))
            products[product.name] = product
        retained.update(dict.fromkeys(change.get('retain', ())))
    if tuple(products.values()) == candidate.products and tuple(retained) == candidate.retain:
        return candidate
    return replace(candidate, products=tuple(products.values()), retain=tuple(retained))


def head(interactions, task_id):
    return next((i for i in reversed(interactions) if i.preparation is not None
                 and i.preparation['task_id'] == task_id), None)


def start(session_id, interaction, objective, *, candidate=None, contract_identity=None, sources=None, context=None):
    task_id = digest(dict(session=session_id, origin=interaction.turn_id))
    record = dict(version=VERSION, task_id=task_id, task_origin=interaction.turn_id,
        candidate_origin=None if candidate is None else interaction.turn_id,
        candidate_id=None if candidate is None else candidate_identity(candidate),
        previous=None, answers=[], task=dict(objective=objective, submission_turn_id=interaction.turn_id,
            sources=_serialize(sources or {}), context=_serialize(context or {}),
            base_generation=interaction.base_generation, base_revision_id=interaction.base_revision_id))
    if candidate is not None:
        record.update(candidate=candidate_record(candidate), contract_identity=contract_identity)
    return record


def question(record, interaction, requirements, *, blocked=(), status='NEEDS_INPUT', diagnostics=()):
    rows = [_serialize(r.to_dict() if hasattr(r, 'to_dict') else r) for r in requirements]
    basis = dict(task_id=record['task_id'], candidate_id=record['candidate_id'],
        binding_head=interaction.turn_id, base_generation=interaction.base_generation,
        base_revision_id=interaction.base_revision_id, requirements=rows)
    return dict(version=record['version'], status=status, requirements=rows, blocked_checks=_serialize(blocked),
                diagnostics=_serialize(diagnostics), question_version=digest(basis))


def observation(interaction):
    return (interaction.prerequisite or {}).get('preparation_question') or (interaction.admitted or {}).get('preparation_result')


def interrupted_answer(interaction):
    """An admitted answer with a reusable candidate and no preparation outcome."""
    record = interaction.preparation or {}
    resumed_answer = (record.get('resume') or {}).get('continue_answer') is True
    return bool(record.get('candidate_id') and observation(interaction) is None
                and (record.get('answers') or record.get('authorization') or resumed_answer)
                and (interaction.admitted is not None or record.get('authorization') or resumed_answer
                     or bool(record['answers']) and all(a['kind'] in {'scalar', 'scope', 'resource'}
                         for a in record['answers'])))


def resumable(state, interaction):
    """A preparation task still outside the scientific reservation boundary."""
    if interaction is None or interaction.preparation is None:
        return False
    task_id = interaction.preparation['task_id']
    if head(state.interactions, task_id) != interaction:
        return False
    task_turns = {i.turn_id for i in state.interactions if i.preparation is not None
                  and i.preparation['task_id'] == task_id}
    return not any(t.turn_id in task_turns for t in state.turns)


def choices(interaction):
    record, result = interaction.preparation, observation(interaction)
    if record is None or result is None:
        return ()
    if result['status']=='READY':
        return (dict(handle='spp.'+result['question_version']+'.execute',task_id=record['task_id'],
            question_version=result['question_version'],action='execute_preparation',label=message('en', 'conversation.runPreparedAnalysis')),)
    if result['status']!='NEEDS_INPUT':
        return ()
    options = []
    for req in result['requirements']:
        token = 'spp.' + result['question_version'] + '.' + req['requirement_id']
        identity = dict(handle=token, task_id=record['task_id'], candidate_id=record['candidate_id'],
            requirement_id=req['requirement_id'], question_version=result['question_version'],
            step_id=req['step_id'], tool=req['tool_name'], port=req['port'], argument=req['argument'],
            label=req['step_id'] + ' · ' + req['argument'])
        if req.get('native_function') is not None:
            identity['native_function'] = req['native_function']
        if req.get('member') is not None:
            identity['member'] = req['member']
        if req['kind']=='external_input' or req.get('applicability',{}).get('source_input_types'):
            options.append(dict(identity, handle=token+'.upload', action='upload_source', label=message('en', 'preparation.uploadArgument', argument=operand_label(req, 'en'))))
        if req['kind'] == 'scalar' and not req.get('choices'):
            option = dict(identity, action='parameter')
            selection = req.get('applicability', {})
            if selection.get('training_review'):
                option.update(training_review=True, previous_value=selection['previous_value'])
                if 'automatic_warmup' in selection:
                    option['automatic_warmup'] = selection['automatic_warmup']
            if 'multiple_selection' in selection:
                option.update(multiple_selection=selection['multiple_selection'], select_all=selection['select_all'])
            for field in ('selection_mapping', 'selection_builder', 'indexed_selection', 'value_types'):
                if field in selection:
                    option[field] = selection[field]
            options.append(option)
        offers = req.get('offers', ())
        if req['kind'] in ('scope', 'scalar') and req.get('choices'):
            offers = [dict(handle=str(value), label=str(value), value=value) for value in req['choices']]
            if req.get('applicability', {}).get('checkpoint_choices'):
                captions = _checkpoint_labels(req, 'en')
                for option in offers:
                    option['label'] = captions[option['value']]
                    saved = req['applicability']['checkpoint_choices'][option['value']].get('saved_at')
                    if saved:
                        option['checkpoint_time'] = saved
            if req['argument'] == 'target_reference_field':
                counts = req['applicability'].get('target_reference_counts', {})
                for option in offers:
                    count = counts.get(option['value'])
                    if count is not None:
                        option['label'] = f"{option['value']} · {count['observed_categories']}"

        for index, option in enumerate(offers):
            public = {key: value for key, value in option.items() if key not in ({'component','source','role'} if req['kind'] == 'input_role' else {'component'})}
            options.append({**identity, **public, 'choice_identity': option['handle'], 'handle': token + '.' + str(index)})
    return tuple(options)


_POPULATION_LABELS = {
    'uncalled_single_sample': 'preparation.uncalledSample',
    'study_selected': 'preparation.cellsAlreadySelectedByTheStudy',
    'depth_prefiltered': 'preparation.depthFiltered',
    'multiple_samples': 'preparation.barcodesFromMultipleSamples',
}
_MEASUREMENT_FIELDS = {
    'matrix_semantics': 'preparation.inputMatrix',
    'reference_matrix_semantics': 'preparation.referenceMatrix',
    'validation_matrix_semantics': 'preparation.validationMatrix',
    'additional_matrix_semantics': 'preparation.additionalMatrix',
    'partner_matrix_semantics': 'preparation.partnerMatrix',
    'state_b_matrix_semantics': 'preparation.stateBMatrix',
}
_MEASUREMENT_LABELS = {
    'peak_counts': 'preparation.peakCounts',
    'fragment_counts': 'preparation.fragmentCounts',
    'binary_accessibility': 'preparation.binaryAccessibility',
    'insertion_counts': 'preparation.insertionCounts',
    'paired_insertion_counts': 'preparation.pairedInsertionCounts',
    'summed_peak_signal': 'preparation.summedPeakSignal',
    'native_tfidf': 'preparation.nativeTfidf',
}
_TRAINING_LABELS = {
    'epochs': 'preparation.epochs',
    'warmup_epochs': 'preparation.warmupEpochs',
    'lr_head_warmup': 'preparation.headWarmupRate',
    'lr_head': 'preparation.headRate',
    'lr_backbone': 'preparation.backboneRate',
    'specialization_epochs': 'preparation.specializationEpochs',
    'shuffle': 'preparation.shuffle',
    'batch_size': 'preparation.batchSize',
    'learning_rate': 'preparation.learningRate',
    'warmup_steps': 'preparation.warmupSteps',
    'log_steps': 'preparation.logInterval',
    'save_steps': 'preparation.checkpointInterval',
    'extra_steps': 'preparation.extraSteps',
    'max_length': 'preparation.maxSequenceLength',
    'seed': 'preparation.randomSeed',
    'device': 'preparation.device',
    'scheduler': 'preparation.scheduler',
    'strategy': 'preparation.trainingStrategy',
    'cca_alpha': 'preparation.ccaRatio',
    'weight_decay': 'preparation.weightDecay',
    'epoch_decay': 'preparation.epochDecay',
    'classifier_learning_rate': 'preparation.classifierLearningRate',
    'inference_batch_size': 'preparation.inferenceBatchSize',
}
_OPERAND_LABELS = {
    'input_path': 'preparation.inputMatrix',
    'reference_input_path': 'preparation.referenceMatrix',
    'partner_input_path': 'preparation.partnerMatrix',
    'trained_model_path': 'native.model',
    'weights_path': 'preparation.modelWeights',
    'model_config_path': 'preparation.modelConfig',
    'model_labels': 'preparation.modelLabels',
    'model_measurement': 'preparation.modelMeasurement',
    'model_mapping_path': 'attachment.chooseMappingFile',
    'model_vocabulary_path': 'preparation.modelVocabulary',
    'decoder_path': 'preparation.modelDecoder',
    'group_embeddings_path': 'preparation.modelGroupEmbeddings',
    'joint_members_path': 'preparation.modelJointMembers',
    'df_corpus_cells': 'preparation.modelCorpusSize',
    'zero_shot': 'preparation.modelZeroShot',
    'species': 'preparation.inputOrganism',
    'assembly': 'preparation.inputAssembly',
    'reference_assembly': 'preparation.inputAssembly',
    'resume_checkpoint': 'preparation.checkpoint',
    'method': 'preparation.representationMethod',
    'sequence_model_resource': 'preparation.trainedSequenceModel',
    'sequence_ids': 'preparation.dnaRecords',
    'track_windows': 'preparation.orientedGenomicWindows',
    'pair_choices': 'preparation.sequenceAndGroupPairs',
    'attribution_ids': 'preparation.sequenceAndGroupAttributions',
    'chrom_sizes_path': 'preparation.chromosomeSizesReference',
    'gene_anno_path': 'preparation.geneAnnotationReference',
    'reference_path': 'preparation.referenceGenome',
    'qc_population': 'preparation.cellSelectionHistory',
    'effective_genome_size': 'preparation.effectiveGenomeSize',
    'genome_size_basis': 'preparation.basisForTheEffectiveGenomeSize',
    'clusters': 'preparation.louvainClusters',
    'anchor_annotation_id': 'preparation.anchorSpeciesGeneAnnotation',
    'partner_annotation_id': 'preparation.partnerSpeciesGeneAnnotation',
    'gene_relationship_id': 'preparation.crossSpeciesGeneRelationships',
    'go_clusters': 'preparation.macroCcreGroups',
    'go_species': 'preparation.species',
    'go_directions': 'preparation.pairingDirections',
    'motif_clusters': 'preparation.regulatoryGroups',
    'motif_species': 'preparation.species',
    'motif_category': 'preparation.regulatoryCategory',
    'gene_column': 'preparation.studyGeneIdentifierColumn',
    'background_column': 'preparation.backgroundGeneIdentifierColumn',
    'group_column': 'preparation.cellGroupingField',
    'second_group_column': 'preparation.secondInputGroupingField',
    'control_group_column': 'preparation.controlGroupingField',
    'primary_groups': 'preparation.primaryPopulations',
    'second_groups': 'preparation.secondInputPopulations',
    'control_bindings': 'preparation.controlPopulations',
    'coordinate_system': 'preparation.coordinateConvention',
    'second_coordinate_system': 'preparation.secondCoordinates',
    'control_coordinate_system': 'preparation.controlCoordinateConvention',
    'pool': 'preparation.populationAnalysis',
    'tissue': 'preparation.tissueScope',
    'num_clusters': 'preparation.numberOfClusters',
    'target_cluster_count': 'clustering.targetCount',
    'target_count_source': 'clustering.countSource',
    'target_reference_field': 'clustering.referenceField',
    'target_count_conflict': 'clustering.strategy',
    'barcode_tag': 'preparation.barcodeTag',
    'barcode_regex': 'preparation.barcodeRegex',
}
_BARCODE_MESSAGES = {
    'native-parameter.barcode_tag': 'preparation.barcodeTagChoice',
    'native-parameter.barcode_regex': 'preparation.barcodeRegexChoice',
    'native-parameter.barcode_tag.RG': 'preparation.readGroupChoice',
}


def field_operand_message(requirement):
    if purpose := requirement.get('applicability', {}).get('operand_message'):
        return purpose
    if requirement.get('applicability', {}).get('training_review'):
        return _TRAINING_LABELS.get(requirement['argument'])
    field = requirement.get('applicability', {}).get('observation_field')
    if field is not None:
        if requirement['argument'] == 'groupby':
            return 'preparation.groupingField'
        return 'preparation.referenceAnnotationField' if field['reference'] else 'preparation.sourceField'
    return None


def field_question_presentation(requirement):
    if requirement.get('applicability', {}).get('starting_population'):
        return dict(question_message='preparation.startingPopulation')
    if requirement['argument'] == 'target_reference_field':
        return dict(question_message='clustering.referenceQuestion')
    if operand := field_operand_message(requirement):
        if requirement.get('applicability', {}).get('boolean_parameter'):
            return dict(operand_message=operand, question_message='preparation.booleanQuestion')
        if (requirement['kind'] == 'resource' and question_mode(requirement) == 'select'
                and requirement['applicability'].get('observation_field', {}).get('reference')
                and (purpose := task_message_id(requirement['tool_name']))):
            return dict(operand_message=operand, question_message='preparation.chooseOperandForTask',
                        purpose_message=purpose)
        return dict(operand_message=operand, question_message='preparation.chooseOperand'
                    if requirement['kind'] == 'resource' or requirement.get('choices') else 'preparation.scalarQuestion')
    return {}


def operand_label(requirement, language=None):
    name = requirement.get('member') or requirement['argument']
    if requirement.get('applicability', {}).get('starting_population'):
        return message(language, 'preparation.startingPopulationLabel')
    if field := requirement.get('applicability', {}).get('subset_field'):
        return field
    if field := field_operand_message(requirement):
        return message(language, field)
    if name in _MEASUREMENT_FIELDS:
        return message(language, _MEASUREMENT_FIELDS[name])
    if name == 'kwargs' and any(o['handle'] in _BARCODE_MESSAGES for o in requirement.get('offers', ())):
        return message(language, 'preparation.barcodeExtraction')
    if name == 'clusters' and requirement.get('applicability', {}).get('grouping_field', 'louvain') != 'louvain':
        return message(language, 'preparation.refinedGroups')
    if requirement.get('applicability', {}).get('field_selection'):
        return message(language, 'preparation.groupingField')
    if requirement.get('port') == 'dataset' and name in ('path','dataset'):
        return message(language, 'preparation.inputMatrix')
    label = _OPERAND_LABELS.get(name)
    if label:
        return message(language, label)
    return name


def choice_message_id(requirement, option):
    """Only typed, application-owned options receive catalog wording."""
    argument = requirement['argument']
    handle = option.get('choice_identity')
    value = option.get('value')
    if requirement.get('applicability', {}).get('pt_exclusion'):
        return {'pt.hold': 'preparation.ptHold', 'pt.remove': 'preparation.ptRemove'}.get(handle)
    if argument == 'source_label' and handle == 'batch.files':
        return 'preparation.fileBatches'
    if argument == 'join' and requirement['tool_name'] == 'concat_cells':
        return {'inner': 'preparation.joinInner', 'outer': 'preparation.joinOuter'}.get(value)
    if argument == 'species':
        return {'human': 'preparation.human', 'mouse': 'preparation.mouse'}.get(value) if isinstance(value, str) else None
    if option.get('action') == 'upload_source':
        return 'conversation.attachAFile'
    if is_annotation_tissue(requirement) and value == 'ALL':
        return 'preparation.tissueUnrestricted'
    if argument in ('target_count_conflict', 'target_count_source'):
        return {'target_count': 'clustering.targetStrategy', 'reference': 'clustering.referenceCount',
                'explicit': 'clustering.explicitCount' if argument == 'target_count_source' else 'clustering.explicitSettings'}.get(value)
    if argument == 'qc_population':
        return _POPULATION_LABELS.get(value)
    if argument in _MEASUREMENT_FIELDS:
        return _MEASUREMENT_LABELS.get(value if isinstance(value, str) else handle)
    if handle in _BARCODE_MESSAGES and argument == 'kwargs':
        return _BARCODE_MESSAGES[handle]
    if requirement.get('applicability', {}).get('observed_selection'):
        if type(value) is bool and argument == 'pool':
            return 'preparation.poolSelectedPopulations' if value else 'preparation.analyzeIndependently'
        if argument in ('coordinate_system', 'second_coordinate_system', 'control_coordinate_system'):
            return {'zero_based_half_open': 'preparation.zeroBasedHalfOpen',
                    'one_based_closed': 'preparation.oneBasedClosed'}.get(value)
        if value == 'unstratified' and requirement['applicability'].get('field_selection'):
            return 'preparation.ungrouped'
    if argument == 'motif_category':
        return {'species_specific': 'preparation.speciesSpecific', 'shared': 'preparation.shared',
                'all': 'preparation.allCategories'}.get(value)
    if requirement.get('applicability', {}).get('reference_upload'):
        return {'composition_only': 'preparation.continueComposition', 'pairs_only': 'preparation.continuePairs',
                'strategy.de_novo': 'preparation.deNovo'}.get(handle)
    if argument == 'annotation' and requirement['kind'] == 'declaration':
        return {'annotation-umap:generate': 'preparation.generateUmap',
                'annotation-umap:skip': 'preparation.skipUmap'}.get(handle)
    return None


def _checkpoint_labels(requirement, locale, revisions=()):
    """Use accepted Session numbering and only disambiguate identical captions."""
    from .workspace import ManagedWorkspace
    details = requirement.get('applicability', {}).get('checkpoint_choices', {})
    if not details:
        return {}
    numbers = {rev.run_id: i for i, rev in enumerate(revisions, 1)}
    task = 'EpiAgent ' + task_message(locale, requirement['tool_name'])
    separator = {'fr': '\u202f', 'de': '.', 'es': '.'}.get(resolve_locale(locale), ',')

    def number(value):
        return f'{value:,}'.replace(',', separator)

    captions = {}
    for key, item in details.items():
        index = numbers.get(item['run'])
        source = f"{message(locale, 'results.item')} {index}" if index else item.get('filename')
        title = ' · '.join(filter(None, (task, source)))
        progress = message(locale, 'preparation.checkpointOption',
                           saved=number(item['saved']), target=number(item['target']))
        captions[key] = title + '\n' + ' · '.join(filter(None, (progress, item.get('saved_at'))))
    counts = Counter(captions.values())
    short = {key: ManagedWorkspace.run_digest(details[key]['run'])[:8]
             for key, caption in captions.items() if counts[caption] > 1}
    collisions = Counter((captions[key], token) for key, token in short.items())
    for key, token in short.items():
        if collisions[captions[key], token] > 1:
            token += '-' + digest(details[key])[:6]
        captions[key] += ' · #' + token
    return captions


def capture_labels(interaction, requirement, locale, revisions=()):
    """Freeze sparse fixed captions alongside the saved response, outside scientific identities."""
    labels = {}
    checkpoints = _checkpoint_labels(requirement, locale, revisions)
    for option in choices(interaction):
        if option.get('requirement_id') != requirement['requirement_id']:
            continue
        if checkpoints:
            labels[option['handle']] = checkpoints[option['value']]
        elif binding := option.get('accepted_binding'):
            for number, revision in enumerate(revisions, 1):
                if revision.run_id != binding['run_id']:
                    continue
                names = [o.name for o in revision.outputs
                         if o.accepted_step_sha256 == binding['accepted_step_sha256']]
                name = names[0] if len(names) == 1 else binding['source_port']
                labels[option['handle']] = ' · '.join((f"{message(locale, 'results.item')} {number}",
                                                       task_message(locale, binding['tool_name']), name))
                break
        elif identity := choice_message_id(requirement, option):
            labels[option['handle']] = message(locale, identity)
        elif field := field_choice_presentation(requirement, option):
            labels[option['handle']] = field_choice_label(locale, **field)
        elif field_operand_message(requirement) and option.get('action') == 'parameter':
            labels[option['handle']] = operand_label(requirement, locale)
    mapped = {}
    if requirement['tool_name'] == 'analyze_motif_enrichment' and requirement['argument'] == 'control_bindings':
        rows = requirement.get('applicability', {}).get('selection_mapping', ())
        if any(choice['value'] == 'native_shuffle' for row in rows for choice in row['choices']):
            mapped['native_shuffle'] = message(locale, 'preparation.shuffledControl')
    return dict(requirement_id=requirement['requirement_id'], operand=operand_label(requirement, locale),
                options=labels, mapped=mapped)


def field_choice_presentation(requirement, option):
    applicability = requirement.get('applicability', {})
    if applicability.get('starting_population') and option.get('value') in applicability['counts']:
        value = option['value']
        name = applicability['cell_names'].get(value, {}).get('name', '')
        label = name + ' (' + value + ')' if name and name.casefold() != value.casefold() else value
        return dict(label=label, count=applicability['counts'][value], unit='cells')
    field = applicability.get('observation_field')
    if field is not None and option.get('source_field') is not None:
        value = option['value']
        return dict(label=value, count=field.get('counts', {}).get(value),
                    previous_reference=value == field.get('previous_reference'))
    if count := applicability.get('target_reference_counts', {}).get(option.get('choice_identity')):
        return dict(label=option['value'], count=count['observed_categories'])
    return None


def field_choice_label(locale, label, count, previous_reference=False, unit=None):
    if count is not None:
        label = message(locale, 'preparation.populationCount' if unit == 'cells' else 'clarification.plotFieldCount',
                        field=label, count=count)
    return message(locale, 'preparation.previousReferenceField', field=label) if previous_reference else label


def displayed_choice(choice, labels):
    if choice['handle'] in labels.get('options', {}):
        return dict(choice, display_label=labels['options'][choice['handle']])
    if labels.get('mapped') and choice.get('selection_mapping'):
        return dict(choice, selection_mapping=[dict(row, choices=[
            dict(item, display_label=labels['mapped'][item['value']])
            if item['value'] in labels['mapped'] else item for item in row['choices']])
            for row in choice['selection_mapping']])
    return choice


def is_annotation_tissue(requirement):
    return (requirement.get('tool_name') == 'annotate_scATAC_cell_types'
            and requirement.get('argument') == 'tissue' and requirement.get('kind') == 'resource')


def current_requirement(result):
    if result and result['status'] == 'NEEDS_INPUT':
        return next(iter(result['requirements']), None)
    return None


def grouped_requirements(interaction):
    """Group only candidate parameters with an independent, inline answer."""
    result = observation(interaction)
    first = current_requirement(result)
    if not first or not interaction.preparation.get('candidate_id') or (interaction.prerequisite or {}).get('native_failure'):
        return ()

    def eligible(row):
        details = row.get('applicability', {})
        if any(details.get(k) for k in ('source_input_types', 'reference_upload', 'incompatible_method')):
            return False
        if row['kind'] == 'resource':
            return bool(row.get('offers'))
        return row['kind'] == 'scalar' and (row.get('choices') or any(details.get(key) for key in (
            'inline_parameter', 'multiple_selection', 'selection_mapping', 'selection_builder', 'indexed_selection')))
    rows = tuple(row for row in result['requirements'] if eligible(row))
    return rows if len(rows) > 1 and rows[0] == first else ()


def selected_handles(previous, selection):
    """Resolve the exact set once, independently of answer or option order."""
    offered = {c['handle']: c for c in choices(previous)}
    handles = selection.get('handles', (selection.get('handle'),))
    selected = {}
    for handle in handles:
        choice = offered.get(handle)
        if not choice or 'requirement_id' not in choice or choice['requirement_id'] in selected:
            raise SessionConflictError('Preparation question version or choice changed.')
        selected[choice['requirement_id']] = choice
    if 'handles' in selection:
        labels = (previous.presentation or {}).get('preparation_labels') or {}
        group = labels.get('items') if labels else grouped_requirements(previous)
        expected = {r['requirement_id'] for r in group or ()}
        if not expected or set(selected) != expected or 'handle' in selection:
            raise SessionConflictError('Answer does not match the offered group.')
    return selected


def question_mode(requirement):
    """Describe the existing question without changing answer authority."""
    applicability = requirement.get('applicability', {})
    options = requirement.get('choices') or requirement.get('offers', ())
    if applicability.get('subset_question') and options:
        return 'select'
    if any(applicability.get(key) for key in ('reference_upload', 'source_input_types')):
        return 'select' if options else 'provide'
    if len(options) == 1 and requirement['kind'] in {'scalar', 'resource', 'input_resource', 'declaration'} and not is_annotation_tissue(requirement):
        return 'confirm'
    if options or is_annotation_tissue(requirement) or any(applicability.get(key) for key in (
            'multiple_selection', 'selection_mapping', 'selection_builder', 'indexed_selection')):
        return 'select'
    return 'provide'


def correction_requirement(interaction, preceding):
    selection = (interaction.submission or {}).get('clarification_choice') or {}
    if not selection.get('handle', '').endswith('.correct'):
        return None
    _, previous = intake_context(interaction, preceding)
    result = observation(previous)
    prefix = 'spp.' + result['question_version'] + '.'
    requirement = (current_requirement(result) if selection['handle'] == prefix + 'correct' else
                   next((r for r in grouped_requirements(previous)
                         if selection['handle'] == prefix + r['requirement_id'] + '.correct'), None))
    if (not interaction.utterance.strip() or selection['question_turn_id'] != previous.turn_id
            or requirement is None or question_mode(requirement) != 'confirm'):
        raise SessionConflictError('Correction requires the current scientific confirmation.')
    return requirement


def question_text(requirement, language=None):
    from .dialogue_evidence import _unsafe_fact_value
    name = requirement['argument']
    label = operand_label(requirement, language)
    applicability = requirement.get('applicability', {})
    if names := applicability.get('pt_exclusion'):
        return message(language, 'preparation.ptExclusion', genes=', '.join(names))
    if applicability.get('checkpoint_choices'):
        return message(language, 'preparation.restartWeights' if applicability.get('warm_start') else
                       'preparation.restoreLatest' if applicability.get('latest') else 'preparation.restoreTraining')
    if 'saved_step' in applicability:
        return message(language, 'preparation.restartTarget' if applicability['warm_start'] else
                       'preparation.extendTarget', saved=applicability['saved_step'])
    if purpose := applicability.get('subset_question'):
        field = applicability.get('subset_field') or ''
        missing = applicability.get('subset_missing') or ''
        if purpose in ('include', 'exclude'):
            question = message(language, 'preparation.subset.' + ('fieldMissing' if purpose == 'field_missing' else purpose), field=field)
            return (message(language, 'preparation.subset.unmatched', values=missing) + ' ' + question
                    if missing and not _unsafe_fact_value(missing) else question)
        return message(language, 'preparation.subset.' + ('fieldMissing' if purpose == 'field_missing' else purpose), field=field, name=missing)
    if applicability.get('starting_population'):
        return message(language, 'preparation.startingPopulation')
    if applicability.get('coordinate_conflict'):
        return message(language, 'preparation.coordinateConflict', label=label)
    if method := applicability.get('incompatible_method'):
        return message(language, 'preparation.incompatibleRepresentation', method=method,
                       species=applicability['species'], alternative=requirement['choices'][0])
    upload = applicability.get('reference_upload')
    if upload:
        kind = upload.get('kind')
        if kind in ('go_ontology', 'go_annotation', 'go_gene_mapping') and upload.get('species'):
            formats = {'go_ontology': 'go-basic.obo', 'go_annotation': 'NCBI gene2go',
                       'go_gene_mapping': message(language, 'preparation.uploadGeneMapping')}
            return message(language, 'preparation.uploadGo', species=upload['species'], format=formats[kind])
        templates = {
            'genome': ('preparation.uploadIndexed' if name == 'genome_resources' else 'preparation.uploadGenome',
                       ('species', 'assembly')),
            'gene_annotation': ('preparation.uploadAnnotation', ('species', 'assembly')),
            'gene_relationship': ('preparation.uploadRelationships', ('species', 'partner_species')),
            'liftover_chain': ('preparation.uploadChain', ('assembly', 'destination_assembly')),
        }
        if kind in templates:
            identity, fields = templates[kind]
            if all(upload.get(field) for field in fields):
                return message(language, identity, **{field: upload[field] for field in fields})
        return requirement['messages'][0]
    if applicability.get('association_scopes'):
        scopes = ', '.join(applicability['association_scopes'])
        return message(language, 'preparation.associationScopes', scopes=scopes)
    if applicability.get('field_selection'):
        return message(language, 'preparation.selectTheGroupingField')
    if applicability.get('unavailable_control'):
        return message(language, 'preparation.unavailableControl')
    if applicability.get('selection_mapping'):
        return message(language, 'preparation.selectControls')
    if applicability.get('selection_builder'):
        return message(language, 'preparation.addPopulation')
    if applicability.get('indexed_selection'):
        return message(language, 'preparation.searchTraits')
    if name in ('motif_clusters', 'motif_species', 'motif_category', 'primary_groups', 'second_groups'):
        return message(language, 'preparation.motifOperand', label=label)
    if requirement.get('applicability', {}).get('multiple_selection'):
        if applicability.get('selection_options'):
            return message(language, 'preparation.selectOneOrMoreLabel', label=label)
        if requirement.get('tool_name') == 'score_dna_variants' and name == 'groups':
            return message(language, 'preparation.referenceGroups')
        if requirement.get('tool_name') in ('interpret_regulatory_sequences', 'annotate_regulatory_motifs'):
            if name == 'groups':
                return message(language, 'preparation.selectModelGroups')
            return message(language, 'preparation.selectOneOrMoreLabel', label=label)
        if requirement.get('tool_name') == 'train_regulatory_sequence_model' and name == 'groups':
            return message(language, 'preparation.trainingGroups')
        if name in ('go_clusters', 'go_species', 'go_directions'):
            return message(language, 'preparation.goOperands', label=label)
        if name == 'clusters':
            return message(language, 'preparation.ccreGroups', label=label)
        if name == 'training_genes':
            return message(language, 'preparation.trainingGenes')
        if name == 'target_genes':
            return message(language, 'preparation.predictionGenes')
    if is_annotation_tissue(requirement):
        anatomy = requirement.get('applicability', {}).get('tissue_context')
        lines = [message(language, 'preparation.tissueQuestion')]
        if anatomy and not _unsafe_fact_value(anatomy):
            lines.append(message(language, 'preparation.anatomy', anatomy=anatomy))
        lines.append(message(language, 'preparation.tissueHelp'))
        return '\n\n'.join(lines)
    if name == 'target_reference_field':
        return message(language, field_question_presentation(requirement)['question_message'])
    if question_mode(requirement) == 'confirm':
        if requirement.get('choices'):
            value, = requirement['choices']
            option = dict(label=str(value), value=value, choice_identity=str(value))
        else:
            offer, = requirement['offers']
            option = dict(offer, choice_identity=offer['handle'])
        identity = choice_message_id(requirement, option)
        value = message(language, identity) if identity else option['label']
        if not _unsafe_fact_value(value):
            return message(language, 'preparation.confirmOperand', label=label, value=value)
    if name == 'target_count_conflict':
        return message(language, 'clustering.conflictQuestion')
    if name == 'qc_population':
        return message(language, 'preparation.populationQuestion')
    if name == 'effective_genome_size':
        return message(language, 'preparation.genomeSizeQuestion')
    if name in _MEASUREMENT_FIELDS:
        tfidf = 'native_tfidf' in requirement.get('choices', ()) or any(
            offer.get('parameter_change', {}).get(name) == 'native_tfidf' for offer in requirement.get('offers', ()))
        return message(language, 'preparation.inputMatrixTfidfQuestion' if tfidf
                       else 'preparation.inputMatrixQuestion', matrix=label)
    if requirement['kind'] == 'input_resource':
        return message(language, 'preparation.configuredResource')
    if requirement['kind'] in ('resource', 'external_input', 'input_role'):
        presentation = field_question_presentation(requirement)
        if purpose := presentation.get('purpose_message'):
            return message(language, presentation['question_message'], label=label,
                           purpose=message(language, purpose))
        return message(language, 'preparation.chooseOperand', label=label)
    if requirement['kind'] == 'scope':
        return message(language, 'preparation.chooseStep', label=label)
    if requirement['kind'] == 'scalar':
        return message(language, field_question_presentation(requirement).get('question_message',
                       'preparation.scalarQuestion'), label=label)
    if name == 'annotation' and requirement['kind'] == 'declaration':
        if any(o['handle'] == 'annotation-umap:generate' for o in requirement.get('offers', ())):
            return message(language, 'preparation.umapQuestion')
        return message(language, 'preparation.annotationSource')
    if requirement.get('messages'):
        details = '\n'.join(m for m in requirement['messages'] if not _unsafe_fact_value(m))
        if details:
            return message(language, 'preparation.declarationDetails', label=label, details=details)
    return message(language, 'preparation.provideOperand', label=label)


def legacy_question_text(requirement, language):
    """Read an unsaved field prompt from the historical requirement without updating it."""
    from .dialogue_evidence import _unsafe_fact_value
    if requirement['kind'] == 'declaration' or requirement.get('applicability', {}).get('reference_upload'):
        for text in requirement.get('messages', ()):
            if text and not _unsafe_fact_value(text):
                return text
    return question_text(requirement, language)


def legacy_enum_label(requirement, value, language):
    """Old scalar choices captured typed values only. Never reinterpret a saved offer label."""
    if requirement.get('choices') and not requirement.get('offers') and value in requirement['choices']:
        identity = choice_message_id(requirement, {'value': value})
        if identity:
            return message(language, identity)
    return value


def displayed_answers(interaction, preceding, language=None):
    """Read exact human answers without displaying internal source identities."""
    from .dialogue_evidence import _unsafe_fact_value
    if interaction.utterance or interaction.preparation is None:
        return ()
    by_id = {item.turn_id: item for item in preceding}
    rows = []
    selection = (interaction.submission or {}).get('clarification_choice') or {}
    batch = selected_handles(by_id[selection['question_turn_id']], selection) if 'handles' in selection else {}
    for answer in interaction.preparation['answers']:
        if answer['provenance'] != 'exact_submission':
            continue
        origin = by_id[answer['question_turn_id']]
        asked = observation(origin)
        labels = (origin.presentation or {}).get('preparation_labels', {})
        requirement = next(r for r in asked['requirements'] if r['requirement_id'] == answer['requirement_id'])
        labels = next((item for item in labels.get('items', (labels,))
                       if item.get('requirement_id') == requirement['requirement_id']), {})
        caption = labels.get('operand') or operand_label(requirement, language)
        value = answer['value']
        if isinstance(value, Mapping) and answer['kind'] != 'scalar':
            value = value.get('label')
        choice = batch.get(answer['requirement_id'])
        selected_handle = (choice or selection).get('handle')
        if labels:
            if requirement.get('offers') or requirement.get('choices'):
                value = labels['options'].get(selected_handle, value)
        else:
            value = legacy_enum_label(requirement, value, language)
        applicability = requirement.get('applicability', {})
        options = applicability.get('multiple_selection') or applicability.get('selection_builder', {}).get('items')
        if applicability.get('selection_options'):
            value = _selected_values(value, options)
        if options and isinstance(value, (tuple, list)):
            captions = {(type(row['value']), row['value']): row.get('confirmation_label', row['label'])
                        for row in options}
            selected = [captions[type(item), item] for item in value]
            if not _unsafe_fact_value(selected):
                rows.append(dict(label=caption, selected_labels=selected))
            continue
        if isinstance(value, Mapping) and applicability.get('selection_mapping'):
            title = message(language, 'preparation.selectedControls')
            pairs = []
            for row in applicability['selection_mapping']:
                choice = next(option for option in row['choices'] if option['value'] == value[row['key']])
                label = choice.get('confirmation_label', choice['label'])
                label = labels.get('mapped', {}).get(choice['value'], label)
                pairs.append(f"{row.get('confirmation_label', row['label'])} → {label}")
            if not _unsafe_fact_value(pairs):
                rows.append(dict(text='\n'.join([title, *pairs])))
            continue
        if (applicability.get('observation_field') or applicability.get('target_reference_counts')
                or applicability.get('starting_population')):
            if choice is None:
                choice = next((option for option in choices(origin) if option['handle'] == selected_handle), None)
            if choice and (field := field_choice_presentation(requirement, choice)):
                value = field['label']
        if value is not None and not _unsafe_fact_value(value):
            row = dict(label=caption, value=_serialize(value))
            if applicability.get('checkpoint_choices'):
                saved = applicability['checkpoint_choices'][answer['value']].get('saved_at')
                if saved:
                    row['checkpoint_time'] = saved
            rows.append(row)
    return tuple(rows)


def validate_exact_submission(interactions, interaction, previous):
    """Replay received input identity as well as the exact offered answer."""
    received = interaction.submission or {}
    admitted = previous.admitted or {}
    record = previous.preparation
    if any(key not in admitted.get('inputs', {}) or _serialize(value) != _serialize(admitted['inputs'][key])
           for key, value in received.get('execution_inputs', {}).items()):
        raise SessionConflictError('Exact answer changed the captured scientific inputs.')
    if received.get('registered_input') is not None:
        original = next(i for i in interactions if i.turn_id == record['task_origin'])
        identities = [admitted.get('registered_input'), (original.submission or {}).get('registered_input')]
        offered = previous.snapshot.get('dialogue', {}).get('source_view', {}).get('registered_input')
        if (offered is not None and offered.get('composition') == 'scientific-role-selection.v1'
                and offered.get('attachment_candidates') is True and _serialize(offered.get('roles')) == []
                and offered.get('resource_choice') is None):
            # The Web may retransmit its still-staged catalog on an exact click.
            # Only this question's complete neutral offer identity is reusable;
            # the selected Answer and source owner still bind the actual input.
            identities.append(offered)
        if not any(_serialize(received['registered_input']) == _serialize(value) for value in identities):
            raise SessionConflictError('Exact answer changed the captured source selection.')


def answer_question(interactions, interaction, *, values, interpreted=False):
    """Reduce one exact offered question, with no interpretation or planning.

    Caller supplies already typed values indexed by requirement identity. A
    question is consumed once even if another Interaction uses its token.
    """
    selection = (interaction.submission or {}).get('clarification_choice')
    if interpreted:
        _, previous = intake_context(interaction, interactions)
    else:
        if selection is None:
            raise SessionConflictError('An exact preparation question is required.')
        previous = next((i for i in interactions if i.turn_id == selection['question_turn_id']), None)
    if previous is None or previous.preparation is None:
        raise SessionConflictError('Unknown scientific preparation question.')
    record, result = previous.preparation, observation(previous)
    if (head(interactions, record['task_id']) != previous or result is None
            or result['status'] != 'NEEDS_INPUT' or previous.status != 'clarification'
            or previous.base_generation != interaction.base_generation
            or previous.base_revision_id != interaction.base_revision_id):
        raise SessionConflictError('Scientific preparation question is stale or consumed.')
    if not all(r['kind'] == 'input_resource' for r in result['requirements']):
        validate_exact_submission(interactions, interaction, previous)
    if interpreted:
        matches = [(r, option) for r in result['requirements'] if r['kind'] in ('input_resource', 'resource')
                   for option in r.get('offers', ()) if values == {r['requirement_id']: _serialize(option)}]
        if len(matches) != 1:
            raise SessionConflictError('Interpreted resource was not exactly offered.')
        req, option = matches[0]
        selected = next(c for c in choices(previous) if c['requirement_id'] == req['requirement_id']
                        and c['choice_identity'] == option['handle'])
        selections = {req['requirement_id']: selected}
    else:
        selections = selected_handles(previous, selection)
    if set(values) != set(selections):
        raise SessionConflictError('Answer does not address this preparation question.')
    for req in result['requirements']:
        if req['requirement_id'] in selections:
            validate_choice(req, selections[req['requirement_id']], values[req['requirement_id']])
    return record_answers(previous, interaction, values, provenance='interpreted_resource' if interpreted else 'exact_submission')


def _selected_values(value, rows):
    # Preserve the submitted text or array in the ledger. Use canonical
    # choices only when validating the offer and showing the saved answer.
    names = {row['value'].casefold(): row['value'] for row in rows}
    if isinstance(value, str):
        value = value.split(',')
    if isinstance(value, (list, tuple)):
        return [names.get(v.strip().casefold()) if isinstance(v, str) else None for v in value]
    return value


def validate_choice(selected_requirement, selected, value):
    if selected_requirement['kind'] in ('resource','scope','input_role','input_resource','declaration') or selected_requirement.get('choices'):
        index = int(selected['handle'].rsplit('.', 1)[1])
        expected = (selected_requirement['choices'][index] if selected_requirement['kind'] in ('scope', 'scalar')
                    else selected_requirement['offers'][index])
        if (_serialize(value) != _serialize(expected) or
                type(expected) in (str, int, bool, float) and type(value) is not type(expected)):
            raise SessionConflictError('Answer changed the exact offered identity.')
    applicability = selected_requirement.get('applicability', {})
    value = _serialize(value)
    if rows := applicability.get('multiple_selection'):
        if applicability.get('selection_options'):
            value = _selected_values(value, rows)
        if not isinstance(value, list) or not value or any(type(item) not in (str, int, float, bool) for item in value):
            raise SessionConflictError('Select exact, distinct offered options.')
        identities = {(type(item), item) for item in value}
        allowed = {(type(row['value']), row['value']) for row in rows
                   if not row.get('disabled') and row.get('available', True)}
        if len(identities) != len(value) or not identities <= allowed:
            raise SessionConflictError('Select exact, distinct offered options.')
    if rows := applicability.get('selection_mapping'):
        if (not isinstance(value, dict) or set(value) != {row['key'] for row in rows}
                or any(value[row['key']] not in [entry['value'] for entry in row['choices']] for row in rows)):
            raise SessionConflictError('Map each offered population to an exact offered option.')
    if builder := applicability.get('selection_builder'):
        allowed = {row['value'] for row in builder['items']}
        if (not isinstance(value, list) or not value or not all(type(item) is str for item in value)
                or len(set(value)) != len(value) or not set(value) <= allowed):
            raise SessionConflictError('Select exact, distinct offered list entries.')
    if applicability.get('indexed_selection'):
        from agent.tools.analysis.gwas_catalog import selection_shape
        if not selection_shape(value):
            raise SessionConflictError('Select exact, distinct indexed identities and ontology scopes.')


def record_answers(previous, interaction, values, *, provenance):
    record, result = previous.preparation, observation(previous)
    requirements = {r['requirement_id']:r for r in result['requirements']}
    if set(values) - set(requirements):
        raise SessionError('Answer is outside the captured scientific question.')
    answers = [dict(requirement_id=key, value=_serialize(value), answering_interaction=interaction.turn_id,
        question_version=result['question_version'], question_turn_id=previous.turn_id,
        step_id=requirements[key]['step_id'], argument=requirements[key]['argument'],
        member=requirements[key].get('member'), kind=requirements[key]['kind'],
        provenance=provenance) for key, value in values.items()]
    return dict(version=VERSION, task_id=record['task_id'], task_origin=record['task_origin'],
        candidate_origin=record['candidate_origin'], candidate_id=record['candidate_id'],
        previous=previous.turn_id, answers=answers)


def continued_admission(interactions, record, request_id):
    """Replay exact scalar/scope admission from its immutable question owner.

    A scope click changes a consumer identity, never the original declaration's
    value or grounding text. A resource choice is replayed separately by its exact
    operation input owner; it cannot rewrite the admitted source or declarations.
    """
    previous = next(i for i in interactions if i.turn_id == record['previous'])
    admitted = {k: _serialize(v) for k, v in previous.admitted.items()
                if k not in PREPARATION_OUTPUT_FIELDS}
    requirements = {r['requirement_id']: r for r in observation(previous)['requirements']}
    for answer in record['answers']:
        if answer['provenance'] not in ('exact_submission', 'interpreted_resource', 'interpreted_parameter') or answer['kind'] not in ('scope', 'scalar', 'resource'):
            raise SessionError('This answer requires its scientific input owner.')
        if answer['kind'] != 'scope':
            continue
        req = requirements[answer['requirement_id']]
        if req.get('member') is not None and req['step_id'].startswith('@scope:'):
            # The answer selects one native keyword. Keep the original kwargs
            # declaration whole and project the answer through the task ledger.
            continue
        if req['step_id'].startswith('@request:'):
            index = int(req['step_id'].split(':')[1])
            row = admitted['requested_parameters'][index]
            if isinstance(row, str):
                row = dict(tool=admitted['tool'], argument=row)
                admitted['requested_parameters'][index] = row
            rows = [row]
        else:
            rows = [r for r in admitted.get('arguments', ()) if r['tool'] == req['tool_name']
                and r['argument'] == req['argument'] and r.get('native_function') == req['native_function']]
        if len(rows) != 1:
            raise SessionError('Scope answer requires one originating declaration.')
        rows[0]['step_id'] = answer['value']
    from .source_observations import apply_source_choices
    admitted = apply_source_choices(admitted, record['answers'], requirements, None,
        captured_group=previous.snapshot.get('dialogue', {}).get('source_view', {}).get('registered_input'))
    if withdrawn := record.get('amendment', {}).get('withdraw'):
        from .structured_parameters import withdraw_requirements
        withdraw_requirements(admitted, previous, interactions, withdrawn)
    admitted['request_id'] = request_id
    return admitted


def argument_origin(interactions, interaction):
    """Find the text that actually admitted a declaration, not an empty click."""
    by_id = {i.turn_id: i for i in interactions}
    while interaction is not None and interaction.preparation is not None:
        record = interaction.preparation
        if not record['previous'] or ('resume' not in record and 'authorization' not in record and not record.get('amendment') and (not record['answers'] or any(
                a['provenance'] not in ('exact_submission', 'interpreted_resource', 'interpreted_parameter') or a['kind'] not in ('scope', 'scalar', 'resource')
                for a in record['answers']))):
            break
        interaction = by_id[record['previous']]
    return interaction


def validate_record(session_id, interaction, preceding):
    """Versioned historical decoding. Never requalifies scientific bindings."""
    record = interaction.preparation
    if 'preparation' in interaction.snapshot and not (interaction.submission or {}).get('resume_task_id'):
        intake_context(interaction, preceding, require_current=False)
    if record is None:
        return
    required = {'version','task_id','task_origin','candidate_origin','candidate_id','previous','answers'}
    if record.get('version') not in (1, VERSION) or set(record) - required - ({'task','candidate','contract_identity','source_pins','declarations','resume','authorization','amendment'} if record.get('version') == 2 else {'task','candidate','contract_identity'}) or not required <= set(record):
        raise SessionError('Invalid scientific preparation record.')
    if 'amendment' in record:
        if not record['previous'] or not interaction.utterance.strip() or not isinstance(record['amendment'], Mapping):
            raise SessionError('A task change requires a researcher instruction.')
    if 'task' in record:
        if (record['task_origin'] != interaction.turn_id or record['previous'] is not None
                or record['task_id'] != digest(dict(session=session_id, origin=interaction.turn_id))
                or not isinstance(record['task'].get('objective'), str) or not record['task']['objective'].strip()):
            raise SessionError('Invalid preparation task origin.')
    else:
        original = origin_record(preceding, record)
        if original['task_id'] != record['task_id']:
            raise SessionError('Preparation changed task identity.')
    if 'candidate' in record:
        if (record['candidate_origin'] != interaction.turn_id
                or candidate_identity(candidate_from_record(record['candidate'])) != record['candidate_id']
                or not isinstance(record.get('contract_identity'), str)):
            raise SessionError('Canonical candidate identity changed.')
    elif record['candidate_origin'] is not None:
        if candidate_identity(candidate_for(preceding, record)) != record['candidate_id']:
            raise SessionError('Candidate reference changed.')
    elif record['candidate_id'] is not None:
        raise SessionError('Candidate has no canonical origin.')
    if 'source_pins' in record:
        import re
        pins = record['source_pins']
        if ('candidate' not in record or not isinstance(pins, (tuple, list))
                or any(set(pin) not in ({'source_path'}, {'source_path','source_sha256'})
                    or not isinstance(pin['source_path'], str) or not pin['source_path']
                    or ('source_sha256' in pin and (not isinstance(pin['source_sha256'], str)
                        or re.fullmatch('[0-9a-f]{64}', pin['source_sha256']) is None)) for pin in pins)
                or len({pin['source_path'] for pin in pins}) != len(pins)):
            raise SessionError('Invalid candidate source byte identities.')
    if record['previous'] is not None:
        previous = head(preceding, record['task_id'])
        if previous is None or previous.turn_id != record['previous']:
            raise SessionError('Preparation binding head changed.')
        if record['version'] < previous.preparation['version']:
            raise SessionError('Preparation record version cannot be downgraded.')
        if (previous.preparation['candidate_origin'] is not None and record['version'] >= 2
                and not (record.get('amendment', {}).get('replan') is True and 'candidate' in record)):
            if ('candidate' in record or record['candidate_origin'] != previous.preparation['candidate_origin']
                    or record['candidate_id'] != previous.preparation['candidate_id']):
                raise SessionError('Preparation cannot replace its immutable candidate.')
        if 'authorization' in record:
            result=observation(previous)
            selection=(interaction.submission or {}).get('clarification_choice') or {}
            if (record['answers'] or result is None or result['status']!='READY' or previous.status!='answered'
                    or record['authorization']!=dict(question_turn_id=previous.turn_id,question_version=result['question_version'])
                    or selection!=dict(question_turn_id=previous.turn_id,handle='spp.'+result['question_version']+'.execute')):
                raise SessionError('Prepared execution requires the exact current READY authorization.')
        if 'resume' in record:
            submission = interaction.submission or {}
            expected = dict(base_generation=previous.base_generation, base_revision_id=previous.base_revision_id)
            if record['resume'].get('continue_answer') is True:
                requirement = current_requirement(observation(previous)) or {}
                if not interrupted_answer(previous) and not (
                        submission.get('parameter_overrides') and record['candidate_id'] is not None
                        and (previous.admitted or {}).get('kind') == 'execute'
                        and requirement.get('applicability', {}).get('reference_upload')):
                    raise SessionError('Preparation resume has no exact answer authority.')
                expected['continue_answer'] = True
            if (record['version'] < 2 or record['answers'] or record['resume'] != expected
                    or submission.get('resume_task_id') != record['task_id']):
                raise SessionError('Preparation resume has no exact task authority.')
        elif (previous.base_generation != interaction.base_generation
                or previous.base_revision_id != interaction.base_revision_id):
            raise SessionError('Preparation answer changed the captured context.')
        if record['version'] >= 2 and any(a['provenance'] == 'exact_submission' and a['kind'] not in {'input_resource', 'declaration'} for a in record['answers']):
            validate_exact_submission(preceding, interaction, previous)
        answer_ids = [a['requirement_id'] for a in record['answers']]
        if len(set(answer_ids)) != len(answer_ids):
            raise SessionError('Duplicate preparation answers.')
        selection = (interaction.submission or {}).get('clarification_choice') or {}
        exact = selected_handles(previous, selection) if any(
            a['provenance'] == 'exact_submission' for a in record['answers']) else {}
        if 'handles' in selection:
            if not exact or set(answer_ids) != set(exact) or any(a['provenance'] != 'exact_submission' for a in record['answers']):
                raise SessionError('Batch differs from submitted answers.')
        for answer in record['answers']:
            if answer['provenance'] not in (('exact_submission', 'interpreted_declaration', 'interpreted_role', 'interpreted_resource', 'interpreted_source', 'interpreted_parameter') if record['version'] >= 2 else ('exact_submission', 'interpreted_declaration')):
                raise SessionError('Unknown preparation answer provenance.')
            if answer['answering_interaction'] != interaction.turn_id:
                raise SessionError('Answering Interaction changed.')
            result = observation(previous)
            if result is None or answer['question_version'] != result['question_version']:
                raise SessionError('Preparation answer question changed.')
            matches = [r for r in result['requirements'] if r['requirement_id'] == answer['requirement_id']]
            if (len(matches) != 1 or any(answer[k] != matches[0].get(k) for k in ('step_id','argument','member','kind'))
                    or answer['kind'] in ('resource', 'scalar') and matches[0]['candidate_id'] != previous.preparation['candidate_id']):
                raise SessionError('Preparation answer scope changed.')
            if answer['question_turn_id'] != previous.turn_id:
                raise SessionError('Answer question identity changed.')
            if answer['provenance'] == 'interpreted_parameter':
                correction = correction_requirement(interaction, preceding)
                if (answer['kind'] != 'scalar' or interaction.snapshot.get('preparation', {}).get('binding_turn_id') != previous.turn_id
                        or correction is not None and correction != matches[0]
                        or parameter_value(interaction, matches[0], answer['grounding']) != _serialize(answer['value'])):
                    raise SessionError('Interpreted parameter changed its captured value or scope.')
            if answer['provenance'] == 'interpreted_source':
                if (answer['kind'] != 'declaration' or matches[0]['step_id'] != '@task'
                        or interaction.snapshot.get('preparation', {}).get('binding_turn_id') != previous.turn_id):
                    raise SessionError('Source declaration has no captured task authority.')
            if answer['provenance'] == 'interpreted_resource':
                if (answer['kind'] not in ('input_resource', 'resource') or answer['value'] not in matches[0].get('offers', ())
                        or interaction.snapshot.get('preparation', {}).get('binding_turn_id') != previous.turn_id):
                    raise SessionError('Interpreted resource changed its captured offer.')
            if answer['provenance'] == 'interpreted_role':
                value, requirement = answer['value'], matches[0]
                role = value.get('role', {})
                if (record['version'] < 2 or answer['kind'] != 'input_role'
                        or set(value) != {'handle','label','role','source'}
                        or role.get('tool') != requirement['tool_name']
                        or role.get('port') != requirement['port']
                        or role.get('source') != value['handle']
                        or value['label'] != value['source'].get('label')):
                    raise SessionError('Interpreted role answer changed its exact consumer or source.')
            if answer['provenance'] == 'exact_submission':
                selected = exact.get(answer['requirement_id'])
                if selection.get('question_turn_id') != previous.turn_id or not selected:
                    raise SessionError('Answer has no exact submitted question token.')
                validate_choice(matches[0], selected, answer['value'])
                if answer['kind'] == 'scalar' and not matches[0].get('choices'):
                    settings = [r for r in (interaction.submission or {}).get('parameter_overrides', ())
                        if r.get('step_id') == answer['step_id'] and r.get('argument') == answer['argument']
                        and r.get('tool') == matches[0]['tool_name']
                        and (record['version'] == 1 or r.get('native_function') == matches[0]['native_function'])]
                    if len(settings) != 1:
                        raise SessionError('Scalar answer has no exact submitted parameter.')
                    supplied = settings[0]['value']
                    if answer['member'] is not None:
                        supplied = supplied[answer['member']]
                    if _serialize(supplied) != _serialize(answer['value']):
                        raise SessionError('Scalar answer differs from its submitted value.')
    elif record['answers']:
        raise SessionError('Preparation answer has no predecessor.')
    if record['version'] >= 2:
        if any(a['provenance'] == 'interpreted_declaration' for a in record['answers']):
            raise SessionError('Source declarations cannot satisfy resource requirements.')
        if 'declarations' in record and interaction.admitted is not None:
            previous = next(i for i in preceding if i.turn_id == record['previous'])
            field = (interaction.admitted.get('continuation') or {}).get('field') or intake_task(preceding, record)
            if field is None or _serialize(record['declarations']) != declaration_changes(
                    previous, interaction, interaction.admitted, field, origin_record(preceding, record)['task']['sources']):
                raise SessionError('Preparation declaration provenance changed.')
    result = observation(interaction)
    if result is not None:
        if result['status'] not in ('READY','NEEDS_INPUT','INVALID'):
            raise SessionError('Invalid preparation disposition.')
        expected = question(record, interaction, result['requirements'], blocked=result['blocked_checks'],
                            status=result['status'], diagnostics=result['diagnostics'])
        if _serialize(result) != expected:
            raise SessionError('Scientific preparation question changed.')
        if result['status'] == 'READY' and result['requirements']:
            raise SessionError('Unresolved requirements cannot be READY.')


from agent.orchestration.preparation_dependencies import operation_sources, operation_dependencies


def active_answers(interactions, record, *, bindings_only=False):
    """Reduce answers and source-scoped declaration deltas along one task ledger.

    Requirements carry dependencies from their scientific owner and source
    operands from the compiler graph. This is a projection of that graph, not
    another plan or lifecycle. Invalidated historical answers remain immutable.
    """
    chain, by_id, seen = [record], {i.turn_id:i for i in interactions}, set()
    while chain[-1]['previous'] is not None:
        ref = chain[-1]['previous']
        if ref in seen or ref not in by_id:
            raise SessionError('Broken preparation answer chain.')
        seen.add(ref)
        chain.append(by_id[ref].preparation)
    active = {}
    candidate = None
    for row in reversed(chain):
        for change in row.get('declarations', ()):
            paths = source_identities(change['scope']['sources'])
            declaring = by_id.get(change.get('evidence', {}).get('interaction_id'))
            admission = {} if declaring is None else declaring.admitted or {}
            selected = (admission.get('raw_resource_choice') or '').removeprefix('resource.')
            components = (admission.get('raw_resource_evidence', {}).get(selected) or {}).get('components', {})
            def affected(requirement):
                sources = set(requirement.get('source_dependencies', ()))
                if not sources and isinstance(requirement.get('applicability', {}).get('source'), str):
                    sources.add(requirement['applicability']['source'])
                # Pre-migration questions have no graph projection. A matching
                # declaration dependency must be reasked, never blindly replayed.
                source_match = (bool(paths & sources) if 'source_dependencies' in requirement
                                else not sources or bool(paths & sources))
                dependencies = requirement.get('dependencies', ())
                member = change['member']
                declared = any(d.endswith(':declaration:' + member) for d in dependencies)
                reference_change = member in {'resource', 'resource_preference'} and (
                    requirement['port'] in components if components
                    else any(d.endswith(':declaration:assembly') for d in dependencies))
                return source_match and (declared or reference_change or member in {'source', 'members'})
            active = {key: value for key, value in active.items() if not affected(value[1])
                      or (value[0]['kind'] == 'resource' and change['value'] is not None
                          and value[0]['value'].get('coordinates', {}).get(change['member']) == change['value'])}
        if withdrawn := row.get('amendment', {}).get('withdraw'):
            active = {k:v for k,v in active.items() if v[0]['requirement_id'] not in withdrawn}
        for answer in row['answers']:
            question_turn = by_id[answer['question_turn_id']]
            requirement = next(r for r in observation(question_turn)['requirements']
                               if r['requirement_id'] == answer['requirement_id'])
            if answer['kind'] == 'scalar' and (answer['provenance'] == 'interpreted_parameter'
                    or requirement.get('applicability', {}).get('incompatible_method')):
                member = answer['argument']
                paths = set(requirement.get('source_dependencies', ()))
                active = {key: entry for key, entry in active.items() if not (
                    any(dep.endswith(':declaration:' + member) for dep in entry[1].get('dependencies', ()))
                    and (answer['step_id'] == entry[0]['step_id'] or
                         paths and paths == set(entry[1].get('source_dependencies', ()))
                         and member in ('species', 'assembly')))}
            if answer['kind'] == 'resource' and requirement['port'] == 'reference':
                paths = set(requirement.get('source_dependencies', ()))
                active = {key: value for key, value in active.items()
                    if not (any(d.endswith(':reference:fasta') for d in value[1].get('dependencies', ()))
                            and (answer['step_id'] in value[1].get('source_steps', ())
                                if 'source_steps' in value[1] else not paths or paths & set(value[1].get('source_dependencies', ()))))}
            # Rebinding a field or its dataset retires only its dependent choices.
            for key, (_, prior) in tuple(active.items()):
                source = prior.get('applicability', {}).get('category_source')
                if source and key[0] == answer['step_id'] and (
                        source['parent'] == answer['argument'] or source['port'] == requirement['port']):
                    del active[key]
            active[(answer['step_id'], answer['argument'], answer.get('member'))] = (answer, requirement)
        # Answers on the replanning turn address the preceding question too.
        # Retire them here so reusing an ID on a later plan cannot revive them.
        if 'candidate' in row:
            if candidate is not None and active:
                kept = inherited_answers(candidate_from_record(candidate), candidate_from_record(row['candidate']),
                                         active.values())
                active = {(a['step_id'], a['argument'], a.get('member')): (a, req) for a, req in kept}
            candidate = row['candidate']
    history = tuple(active.values())
    return binding_answers(history) if bindings_only else history


def binding_answers(history):
    steps_by_id = {a['step_id']: (a, req) for a, req in history if a['argument'] == 'steps' and a.get('member') is None}
    # Accepting a displayed value keeps its original authority, including
    # omission when execution computes the default from other settings.
    def accepted(answer, req):
        details = req.get('applicability', {})
        if not details.get('training_review'):
            return False
        previous = details['previous_value']
        if (rule := details.get('automatic_warmup')) and (steps := steps_by_id.get(answer['step_id'])):
            from agent.tools.analysis.cell_representation import warmup_default
            previous = warmup_default(steps[0]['value'], **rule)
        return previous == answer['value']
    return tuple((answer, req) for answer, req in history if not accepted(answer, req))


def resource_bindings(interactions, record, *, history=None):
    result = {}
    for answer, _ in active_answers(interactions, record) if history is None else history:
        if answer['kind'] == 'resource' and answer['provenance'] in ('exact_submission', 'interpreted_resource'):
            result.setdefault(answer['step_id'], {})[answer['argument']] = _serialize(answer['value'])
    return result


def intake_task(interactions, record):
    return origin_record(interactions, record)['task'].get('context', {}).get('intake_owner')


def capture_intake(interactions, generation, revision_id, submission, predecessor=None):
    """Capture a canonical input question, never an executable task selection."""
    if predecessor is not None or not interactions:
        return None
    selection = (submission or {}).get('clarification_choice') or {}
    prior = (next((i for i in interactions if i.turn_id == selection.get('question_turn_id')), None)
             if selection else interactions[-1])
    if (prior is not None and (prior.status == 'failed' or (prior.admitted or {}).get('intent') == 'guidance') and prior.preparation is None
            and (prior.snapshot.get('preparation') or {}).get('binding_turn_id')):
        reference = prior.snapshot['preparation']
        prior = next((i for i in interactions if i.turn_id == reference['binding_turn_id']), None)
    if (prior is None or prior.preparation is None or prior.status != 'clarification'
            or prior.base_generation != generation or prior.base_revision_id != revision_id
            or head(interactions, prior.preparation['task_id']) != prior
):
        return None
    return dict(task_id=prior.preparation['task_id'], binding_turn_id=prior.turn_id,
                question_version=observation(prior)['question_version'])


def intake_context(interaction, preceding, *, require_current=True):
    ref = interaction.snapshot.get('preparation')
    if ref is None:
        raise SessionConflictError('No captured preparation task.')
    previous = next((i for i in preceding if i.turn_id == ref['binding_turn_id']), None)
    if (previous is None or previous.preparation is None
            or ref != dict(task_id=previous.preparation['task_id'], binding_turn_id=previous.turn_id,
                           question_version=observation(previous)['question_version'])
            or require_current and head(preceding, ref['task_id']) != previous
            or previous.base_generation != interaction.base_generation
            or previous.base_revision_id != interaction.base_revision_id):
        raise SessionConflictError('Preparation intake question is stale or changed.')
    original = next(i for i in preceding if i.turn_id == previous.preparation['task_origin'])
    return original, previous


def declaration_members(admitted, field, captured_source, registry=None):
    """Resolve the intake's source through its actual registered consumer.

    A source omitted from a declaration may already be selected by a role. The
    attachment list is only an identity catalog, never selection authority.
    """
    declaration = admitted.get(field, {})
    captured = admitted.get(field + '_sources', {})
    handles = ([row['source'] for row in declaration.get('members', ())]
               if field == 'fastq' else [declaration.get('source')])
    if handles == [None] and admitted.get('roles'):
        if registry is None:
            from agent.orchestration.registry import build_default_tool_registry
            registry = build_default_tool_registry()
        from agent.orchestration.registry import ArtifactSemanticKind
        tool = registry.get(admitted['tool'])
        ports = {port.name for port in tool.semantic_planning.consumer_ports
            if any(member.field_name in tool.required_arguments
                and tool.required_arguments[member.field_name].planning is not None
                and ArtifactSemanticKind.RAW_SCATAC in
                    tool.required_arguments[member.field_name].planning.accepted_artifact_kinds
                for member in port.members)}
        handles = sorted({row['source'] for row in admitted['roles']
                          if row['tool'] == tool.name and row['port'] in ports})
        if len(handles) > 1:
            raise SessionConflictError('Declaration requires an exact consumer source selection.')
    members = []
    for handle in handles:
        if handle is None:
            continue
        index = int(handle.split('.')[1])
        catalog = captured.get('members', ())
        if index >= len(catalog):
            raise SessionError('Declaration source is outside its captured members.')
        member = catalog[index]
        # The source owner validates the immutable prefix and explicitly
        # authorized appends. Initial unselected offers are not an admission
        # gate for a file supplied later to answer the same task's prerequisite.
        members.append(member)
    return tuple(members)


def declaration_source(admitted, field, captured_source):
    """Identify only the declared original source, never another offered file."""
    pins = [{key: _serialize(member[key]) for key in
             ('resource_id', 'record_sha256', 'source_path', 'source_sha256') if key in member}
            for member in declaration_members(admitted, field, captured_source)]
    if not pins and captured_source.get('accepted_results'):
        pins = [dict(accepted_binding=_serialize(binding)) for binding in captured_source['accepted_results']]
    if not pins:
        # Accepted-result declarations retain their exact selected result/context
        # identities; an absent source is not an invented input identity.
        pins = [_serialize(admitted.get('annotation_source_evidence', {}))] if field == 'annotation' else []
    if (not pins or any(not pin for pin in pins)) and captured_source.get('source_path') == admitted.get('inputs', {}).get('input_path') and captured_source.get('source_sha256'):
        pins = [_serialize(captured_source)]
    if not pins or any(not pin for pin in pins):
        raise SessionConflictError('Declaration correction has no exact captured scientific source identity.')
    return dict(owner=field, sources=pins)


def declaration_changes(previous, interaction, admitted, field, captured_source):
    before = previous.admitted or {}
    if field not in before or field not in admitted:
        raise SessionError('Declaration has no captured scientific owner.')
    scope = declaration_source(before, field, captured_source)
    if scope != declaration_source(admitted, field, captured_source):
        raise SessionConflictError('Declaration correction changed its scientific source identity.')
    old, new = _serialize(before[field]), _serialize(admitted[field])
    evidence = dict(interaction_id=interaction.turn_id, utterance_sha256=digest(interaction.utterance),
                    addition=_serialize(admitted.get(field + '_addition', {})),
                    unknown_fields=_serialize(admitted.get('unknown_fields', ())))
    return [dict(scope=scope, member=member, old_value=old.get(member), value=new.get(member), evidence=evidence)
            for member in sorted(set(old) | set(new)) if old.get(member) != new.get(member)]


def captured_owner(interaction, preceding):
    """Resolve a captured canonical task's scientific intake owner, without a pending projection."""
    if 'preparation' not in interaction.snapshot:
        return None
    _, previous = intake_context(interaction, preceding)
    return intake_task(preceding, previous.preparation)


def source_context(interaction, preceding):
    """Canonical ancestry for scientific declaration replay, including fresh tasks."""
    record = interaction.preparation
    if record is not None:
        if record['previous'] is None:
            return interaction, None
        return (next(i for i in preceding if i.turn_id == record['task_origin']),
                next(i for i in preceding if i.turn_id == record['previous']))
    return intake_context(interaction, preceding)


def public_question(interaction, preceding):
    """Transient projection of the one captured preparation observation."""
    if 'preparation' not in interaction.snapshot:
        return None
    origin, previous = intake_context(interaction, preceding)
    field = intake_task(preceding, previous.preparation)
    result = dict(handle='@roles' if field in {'roles','fastq','bam','fragments','annotation'} else '@resources',
        field=field or 'preparation', tool=previous.admitted.get('tool'),
        objective=origin.preparation['task']['objective'], task_id=previous.preparation['task_id'],
        missing=[m for r in observation(previous)['requirements'] for m in r.get('messages', ())],
        choices=[dict(handle=c['choice_identity'], label=c['label']) for c in choices(previous) if 'choice_identity' in c],
        resource_options=[_serialize(c) for c in choices(previous)])
    if field == 'roles':
        result.update(required_roles=_serialize(origin.admitted['required_roles']), roles=_serialize(previous.admitted['roles']))
    elif field in {'fastq','bam','fragments','annotation'}:
        result['declarations'] = _serialize(previous.admitted[field])
        result['source_declaration_field'] = field
    requirements = observation(previous)['requirements']
    resource_requirements = {r['requirement_id'] for r in requirements if r['kind'] in ('resource', 'input_resource')}
    result['resource_answer_choices'] = [dict(handle=c['handle'], label=c['label'])
        for c in choices(previous) if c['requirement_id'] in resource_requirements and 'choice_identity' in c]
    correction = correction_requirement(interaction, preceding)
    if correction is not None:
        requirements = [correction]
        result['correction'] = True
        correction_choices = {choice['handle'] for choice in choices(previous)
                              if choice['requirement_id'] == correction['requirement_id']}
        result['resource_answer_choices'] = [choice for choice in result['resource_answer_choices']
                                             if choice['handle'] in correction_choices]
    if previous.preparation['candidate_origin'] is not None and any(r['kind']=='scalar' for r in requirements):
        result.update(handle='@parameters', field='parameters',
            missing=[{k:r[k] for k in ('step_id','tool_name','native_function','argument','member')}
                     for r in requirements if r['kind'] == 'scalar'])
    return result


def parameter_value(interaction, requirement, grounding, registry=None):
    """Replay grounded text using the existing scientific parameter owner."""
    from .dialogue_execution import _bind_arguments
    from .turn_decisions import _scientific_arguments, ExplicitArgument
    if registry is None:
        from agent.orchestration.registry import build_default_tool_registry
        registry = build_default_tool_registry()
    declaration, = _scientific_arguments([_serialize(grounding)])
    if (declaration.tool != requirement['tool_name'] or declaration.argument != requirement['argument']
            or getattr(declaration, 'native_function', None) != requirement['native_function']
            or getattr(declaration, 'step_id', requirement['step_id']) != requirement['step_id']):
        raise SessionError('Parameter declaration changed its consumer scope.')
    if isinstance(declaration, ExplicitArgument) and _serialize(grounding) not in _serialize((interaction.submission or {}).get('parameter_overrides', ())):
        raise SessionError('Structured parameter is not in the received submission.')
    values = _bind_arguments(registry, interaction.utterance, {}, (declaration,))
    if len(values) != 1:
        raise SessionError('Parameter declaration has no single registered operand.')
    value, = values.values()
    return answer_value(requirement, value)


def answer_value(requirement, value):
    if requirement.get('member') is not None:
        value = value[requirement['member']]
    if (question_mode(requirement) != 'confirm' and requirement.get('choices')
            and value not in requirement['choices']):
        from agent.tools.data.scatac_reference import species_match
        if requirement['argument'] not in ('species', 'reference_species') or not any(
                species_match(value, option) for option in requirement['choices']):
            raise SessionError('Parameter value is outside the captured choices.')
    return _serialize(value)


def source_identities(pins):
    """Exact source paths and accepted atomic-output anchors, never display names."""
    result = {pin['source_path'] for pin in pins if pin.get('source_path')}
    from agent.orchestration.preparation_dependencies import accepted_source_identity
    result.update(accepted_source_identity(pin['accepted_binding']) for pin in pins if pin.get('accepted_binding'))
    return result
