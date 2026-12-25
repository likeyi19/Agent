"""Typed scientific questions and display evidence for individual interactions."""
from collections import Counter
from collections.abc import Mapping

from agent.locales import message, resolve_locale, task_message, task_message_id
from agent.schemas.orchestration import _serialize
from .session_state import SessionConflictError, digest

VERSION = 2


PREPARATION_OUTPUT_FIELDS = frozenset({'preparation_result', 'native_resource_bindings', 'cluster_followup',
    'choices', 'resource_options', 'scientific_selection', 'scientific_declarations', 'scientific_explicit_focus'})


def observation(interaction):
    record = interaction.preparation or {}
    if 'requirements' in record:
        return record
    return (interaction.prerequisite or {}).get('preparation_question') or (interaction.admitted or {}).get('preparation_result')


def interrupted_answer(interaction):
    return bool(interaction.preparation and interaction.status == 'admitted' and not interaction.presentation)


def resumable(state, interaction):
    task = state.tasks.get((interaction.preparation or {}).get('task_id'))
    return bool(task and task['turn_id'] == interaction.turn_id and
                any(op['status'] == 'pending' for op in task['operations']))


def choices(interaction):
    record, result = interaction.preparation, observation(interaction)
    if record is None or result is None:
        return ()
    options = []
    for req in result['requirements']:
        token = 'spp.' + result['question_version'] + '.' + req['requirement_id']
        identity = dict(handle=token, task_id=record['task_id'],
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
            public = {key: value for key, value in option.items() if key not in {'component','accepted_binding','source_field','qualified_resource'}}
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
    if field is not None and 'value' in option:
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
    if result:
        return next(iter(result['requirements']), None)
    return None


def grouped_requirements(interaction):
    """Group only candidate parameters with an independent, inline answer."""
    result = observation(interaction)
    first = current_requirement(result)
    if not first or not interaction.preparation or (interaction.prerequisite or {}).get('native_failure'):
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
    for answer in interaction.preparation.get('answers', ()):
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
    if selected_requirement['kind'] in ('resource','scope','input_resource','declaration') or selected_requirement.get('choices'):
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
