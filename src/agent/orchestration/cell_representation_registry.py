"""Representation learning operations and their typed dataset/model dependencies."""
from collections.abc import Mapping
from pathlib import Path
from functools import partial
from agent.tools.analysis import cell_representation as owner
from agent.tools.analysis import knockout_study as ko, species_model as species_models
from .native_delivery import delivery_spec
from .native_callable_registry import classify
from .registry import (ToolSpec, ResultContract, DurableToolHooks, ScientificAuthorityHooks,
    SemanticToolSpec, SemanticConsumerPortSpec as Consumer, SemanticProducerPortSpec as Producer,
    PlanningSourceEligibility as Source, PlanningProvenanceRole, PlanningToolRole, ArtifactSemanticKind as Artifact,
    _planning_argument as arg, _planning_result, _semantic_argument_port as scalar,
    _semantic_member as member, _semantic_request as request, _semantic_request_member as rm, _tool_planning)
from .scientific_inputs import ScientificContract


def embedding_contract(args):
    method = args.get('method')
    data = dict(format='h5ad', x=False, preserves_counts=False, native_values=False,
                fragment_storage=False, paired_fragments=False, scanpy_auto_rep=False, scanpy_x_rep=False)
    if method in ('epiagent','epizoo'):
        key = 'X_'+method
        data.update(representations=(key,), produced_representation=key)
        data['obsm.'+key] = True
    return ScientificContract(inputs={'dataset':{'format':'h5ad'}}, outputs={'dataset':data})


def matrix_contract(name, args, *, inherited=()):
    contract = _matrix_contract(name, args)
    if name in (species_models.POSTTRAIN,owner.IMPUTE,owner.PT_PREDICT,owner.OSP_PREDICT,owner.RDI_INFER) and not (
            args.get('weights_path') or name == owner.RDI_INFER and args.get('zero_shot')):
        from dataclasses import replace
        return replace(contract, parameters=dict(contract.parameters, required_ports=('model',)))
    if inherited and any(args.get(k) for k in owner.CHECKPOINT_CONTROLS - {'steps'}):
        from dataclasses import replace
        return replace(contract, selection=dict(contract.selection, inherited_parameters=inherited))
    return contract


def _matrix_contract(name, args):
    if name == owner.EMBED:
        return embedding_contract(args)
    if name in ko.TOOLS:
        required = (('reference',) if args.get('query_kind')=='synthetic' else ('dataset',)) if name==ko.SIMULATE else ()
        return ScientificContract(inputs={'dataset':{'format':'h5ad'}} if name != ko.SHIFT else {},
                                  parameters={'required_ports':required} if required else {})
    inputs = {'dataset': {'format':'h5ad'}}
    if name in species_models.INITIALIZERS:
        return ScientificContract(inputs=inputs, parameters={} if args.get('vocabulary_path') else {'required_ports':('dataset',)},
                                  outputs={'model': {'architecture':'EpiZooX', 'model_state':'initialized'}})
    if name == owner.TRAIN and args.get('model_type') != owner.cancer.MODEL_TYPE:
        return ScientificContract(inputs=inputs, parameters={'required_ports': ('method', 'species', 'assembly', 'steps')})
    if name == owner.PT_TRAIN:
        return ScientificContract(inputs=inputs, selection={'preparation_parameters': owner.PT_DECLARATIONS})
    if name == species_models.POSTTRAIN or name in owner.TRAINERS and name not in owner.DATA_FILES:
        return ScientificContract(inputs=inputs)
    dataset = {'format':'h5ad'}
    if name in (*owner.RDI_REFERENCES, owner.QDM):
        if name == owner.RDI_TRAIN:
            keys = ('X_epiagent_initial',)
            dataset['measurement.X'] = 'native_tfidf'
        elif name == owner.QDM:
            keys = ('X_epiagent_qdm',)
        else:
            keys = ('X_epiagent_rdi', 'X_epiagent_zero_shot') if name == owner.RDI or args.get('zero_shot') else ('X_epiagent_rdi',)
        dataset.update(representations=keys, produced_representation=keys[0])
        dataset.update({'obsm.' + key: True for key in keys})
        if name == owner.QDM and args.get('query_task') == 'joint':
            return ScientificContract(inputs=inputs, outputs={'dataset':dataset}, effects={'cell_axis':'concatenate'})
        if name != owner.QDM:
            dataset['reference_batch'] = args.get('batch_label', 'dataset')
    elif name == owner.PT_PREDICT:
        dataset.update({'x': True, 'measurement.X':'pt_predicted_tfidf', 'count_values.X':False,
                        'representations':('X_epiagent_pt','X_epiagent_control'), 'produced_representation':'X_epiagent_pt',
                        'obsm.X_epiagent_pt':True, 'obsm.X_epiagent_control':True})
    elif name == owner.OSP_PREDICT:
        dataset.update({'x': True, 'measurement.X': 'osp_predicted_tfidf', 'count_values.X': False, 'representations': ('X_epiagent_osp', 'X_epiagent_resting'),
                        'produced_representation': 'X_epiagent_osp', 'obsm.X_epiagent_osp': True,
                        'obsm.X_epiagent_resting': True})
    elif name == owner.IMPUTE:
        dataset.update({'x':True, 'measurement.X':'imputed_tfidf', 'count_values.X':False})
        inputs['feature_axis'] = {'format': 'h5ad'}
    return ScientificContract(inputs=inputs, outputs={'dataset':dataset})


def tool_specs():
    specs = []
    for name, operation in owner.OWNERS.items():
        if name == owner.PROJECT:
            specs.append(projection_spec(operation))
            continue
        if name in owner.cross.KINDS:
            specs.append(cross_species_spec(operation))
            continue
        human_only = name in owner.HUMAN_ONLY
        training = name in owner.TRAINERS or name in species_models.MODELS
        pub = operation.publication
        direct_choice = dict(scientific_parameter=True, conversational_choice=True)
        required = dict(input_path=arg((str,Path),'Selected cell-by-cCRE or cell-by-peak H5AD.',
                                        source=Source.REQUEST_INPUT_OR_UPSTREAM_RESULT,artifacts=(Artifact.RAW_SCATAC,)),
                        output_dir=arg((str,Path),'Managed scientific output directory.'),
                        method=arg((str,),'Selected representation learning method.',choices=('epiagent',) if human_only else ('epiagent','epizoo'),**direct_choice),
                        species=arg((str,), 'Species of the input cells. Use a species name or taxonomy identifier.', waiting_on=('method',),
                                    scientific_parameter=True, conversational_exact_string=True),
                        assembly=arg((str,), 'Genomic assembly of the selected matrix.', waiting_on=('method', 'species'),
                                     scientific_parameter=True, conversational_exact_string=True))
        optional = dict(matrix_semantics=arg((str,), 'Measurement of the selected matrix before model preprocessing.', choices=(*owner.MEASUREMENTS, 'native_tfidf') if name == owner.EMBED or human_only and name not in ko.TOOLS else owner.MEASUREMENTS, **direct_choice), model_resource_id=arg((str,),'Exact installed resource ID when explicitly requested. A same-species trained model supplies its own preprocessing resource. Omit this operand when selecting that model.',
                                              scientific_parameter=True,conversational_exact_string=True),
                        batch_size=arg((int,),'DataLoader batch size.',minimum=1,scientific_parameter=True),
                        max_length=arg((int,),'Maximum token sequence length including special tokens.',minimum=2,scientific_parameter=True,
                            clarification_terms=('length', 'longer', 'shorter', 'truncate', 'truncation', 'context window', '长度', '截断', '序列更长', '序列更短')),
                        device=arg((str,), 'Native execution device, such as cpu, cuda, or cuda:0.',
                                   scientific_parameter=True, conversational_exact_string=True),
                        seed=arg((int,),'Sampling and training seed.',scientific_parameter=True,minimum=0))
        if name in (*species_models.MODELS, *owner.TRAINERS, owner.EMBED, owner.PREDICT, owner.IMPUTE,
                    owner.RDI_INFER, owner.QDM, owner.OSP_PREDICT, owner.PT_PREDICT):
            optional.update(
                num_attention_heads=arg((int,), 'Attention heads for supplied weights.', minimum=1, scientific_parameter=True),
                use_flash_attn=arg((bool,), 'Native FlashAttention setting for supplied weights.', scientific_parameter=True))
        if name in (owner.EMBED, owner.PREDICT, owner.IMPUTE):
            optional['moe_top_k'] = arg((int,), 'Number of experts selected per token by the EpiZoo router.',
                                        minimum=1, scientific_parameter=True)
        dataset_alias = {species_models.JOINT:'partner_input_path',owner.CLASSIFIER:'reference_path',owner.PREDICT:'query_path',owner.PT_TRAIN:'reference_path',owner.PT_PREDICT:'query_path',owner.OSP_TRAIN:'reference_path',owner.OSP_PREDICT:'query_path',owner.QDM:'query_path'}.get(name,'input_path')
        dataset_sources = [request(dataset_alias,rm('dataset',dataset_alias))]
        if name == owner.EMBED:
            dataset_sources.append(request('partner_input_path',rm('dataset','partner_input_path')))
        if dataset_alias != 'input_path':
            dataset_sources.append(request('input_path',rm('dataset','input_path')))
        ports = [Consumer('dataset',(member('dataset','input_path'),),True,
            request_sources=tuple(dataset_sources),
            accepted_upstream_types=('raw_scatac_dataset.v1','native_matrix_h5ad.v1','scatac_matrix_h5ad.v1','hierarchical_annotation_h5ad.v1'))]
        if name in (*species_models.MODELS, owner.EMBED, owner.TRAIN, owner.QDM):
            for key in ('method','species','assembly'):
                optional[key] = required.pop(key)
        if name in species_models.INITIALIZERS:
            from dataclasses import replace
            optional['input_path'] = required.pop('input_path')
            ports[0] = replace(ports[0], required=False)
            del optional['method'], optional['matrix_semantics'], optional['max_length']
            optional['strategy'] = arg((str,), 'Choose native mapped or de novo parameter transfer.',choices=('mapped','de_novo'),**direct_choice)
            optional['reference_species'] = arg((str,), 'Species of the official EpiZoo reference branch for mapped transfer.',
                                                 scientific_parameter=True, conversational_exact_string=True)
            optional['vocabulary_path'] = arg((str,Path),'Ordered target peak BED.',source=Source.REQUEST_INPUT_OR_UPSTREAM_RESULT,artifacts=(Artifact.SCATAC_REGULATORY_REGIONS,))
            ports.append(Consumer('vocabulary',(member('dataset','vocabulary_path'),),False,
                request_sources=(request('vocabulary_path',rm('dataset','vocabulary_path')),)))
            for key in ('genome_resource_id','seam_resource_id','chain_resource_id'):
                optional[key] = arg((str,), 'Selected '+key.replace('_',' '),scientific_parameter=True,conversational_exact_string=True)
        if name == species_models.JOINT:
            del optional['strategy']
            for key in ('trained_model_path','trained_model_sha256'):
                optional[key] = arg((str,), 'Optional accepted single-species post-trained anchor.',
                                    source=Source.REQUEST_INPUT_OR_UPSTREAM_RESULT)
            ports.append(Consumer('model',(member('path','trained_model_path'),member('sha256','trained_model_sha256')),False,
                request_sources=(request('trained_model_path',rm('path','trained_model_path'),rm('sha256','trained_model_sha256')),),
                accepted_upstream_types=(owner.OWNERS[species_models.POSTTRAIN].CONTRACT,)))
        if name == owner.EMBED:
            optional['model_dtype'] = arg((str,), 'Explicit weight precision for official EpiZoo embedding extraction.',
                                         choices=('float16', 'float32'), **direct_choice)
            optional['dataset_role'] = arg((str,), 'Species role of cells in a joint model, if assembly is unspecified.',
                choices=('anchor','partner'), **direct_choice)
            optional['cancer_label'] = arg((str,), 'Explicit shared trained cancer label for all selected cells.',
                scientific_parameter=True, conversational_exact_string=True)
        if name in (owner.TRAIN, owner.EMBED):
            optional['cancer_column'] = arg((str,), 'Exact observation field containing cancer-type labels.',
                observation_source='dataset', scientific_parameter=True, conversational_exact_string=True)
        if name == species_models.POSTTRAIN:
            del optional['model_resource_id']
            optional['additional_matrix_semantics'] = arg((str,),
                'Measurement of additional training inputs without recorded measurement metadata.',
                choices=owner.MEASUREMENTS, **direct_choice)
            optional['additional_input_path'] = arg((str,Path,list,tuple), 'Additional selected training H5AD inputs in the same target assembly.',
                source=Source.REQUEST_INPUT_OR_UPSTREAM_RESULT, artifacts=(Artifact.RAW_SCATAC,))
            ports.append(Consumer('additional_dataset',(member('dataset','additional_input_path'),),False,
                request_sources=(request('additional_input_path',rm('dataset','additional_input_path')),),
                accepted_upstream_types=ports[0].accepted_upstream_types))
            optional['partner_input_path'] = arg((str,Path,list,tuple), 'Partner training populations for a joint model. Primary and additional inputs are anchor populations.',
                source=Source.REQUEST_INPUT_OR_UPSTREAM_RESULT, artifacts=(Artifact.RAW_SCATAC,))
            for key in ('species', 'assembly'):
                optional['partner_'+key] = arg((str,), 'Partner '+key+' for a joint vocabulary.',
                    scientific_parameter=True, conversational_exact_string=True)
            optional['partner_matrix_semantics'] = arg((str,), 'Partner accessibility measurement.',choices=owner.MEASUREMENTS, **direct_choice)
            ports.append(Consumer('partner_dataset',(member('dataset','partner_input_path'),),False,
                request_sources=(request('partner_input_path',rm('dataset','partner_input_path')),),
                accepted_upstream_types=ports[0].accepted_upstream_types))
            for key in ('trained_model_path','trained_model_sha256'):
                optional[key] = arg((str,), 'Selected EpiZooX model publication.',source=Source.REQUEST_INPUT_OR_UPSTREAM_RESULT)
            ports.append(Consumer('model',(member('path','trained_model_path'),member('sha256','trained_model_sha256')),False,
                request_sources=(request('trained_model_path',rm('path','trained_model_path'),rm('sha256','trained_model_sha256')),),
                accepted_upstream_types=tuple(owner.OWNERS[k].CONTRACT for k in species_models.MODELS)))
            optional['recompute_df'] = arg((bool,), 'Refit document frequencies to this corpus.',operand_message='preparation.recomputeDf', scientific_parameter=True)
            optional['cca_alpha'] = arg((int,float),'Native CCA sampling ratio.',scientific_parameter=True,minimum=0)
        if name in ko.TOOLS:
            for field in ('method','species','assembly'):
                optional[field] = required.pop(field)
            exact = dict(scientific_parameter=True, conversational_exact_string=True)
            if name == ko.SIMULATE:
                optional['input_path'] = required.pop('input_path')
                from dataclasses import replace
                ports[0] = replace(ports[0], required=False)
                optional.update(target_mode=arg((str,), 'Identify canonical cCRE coordinates directly or select upstream gene candidates.', choices=('direct','gene'), **direct_choice),
                    genes=arg((str,list,tuple), 'Selected human gene symbols or aliases.',**exact),
                    targets=arg((str,list,tuple), 'Researcher-selected canonical cCRE coordinates in hg38.',**exact),
                    regions=arg((str,list,tuple), 'Optional zero-based, half-open genomic intervals for selecting overlapping canonical cCREs.',**exact),
                    group_column=arg((str,), 'Optional observation column for group-specific target accessibility summaries.',observation_source='dataset',**exact),
                    upstream_window=arg((int,), 'Strand-aware upstream window in bp, default 5000.',minimum=0,scientific_parameter=True),
                    scenario_mode=arg((str,), 'Independent, joint, both or named custom combinations.',choices=('independent','joint','both','custom'),**direct_choice),
                    combinations=arg((dict,),'JSON object mapping scenario names to selected target lists.',scientific_parameter=True,conversational_json_object=True),
                    random_repeats=arg((int,), 'Count-matched random deletions per scenario and cell.',minimum=0,scientific_parameter=True),
                    query_kind=arg((str,), 'Real measured cells or synthetic cells from the selected continuous reference.',choices=('real','synthetic'),**direct_choice),
                    query_size=arg((int,), 'Number of synthetic Query cells.',minimum=1,scientific_parameter=True),
                    mixing_proportion=arg((int,float),'Requested synthetic Query state B contribution, default 0.5.',minimum=0,scientific_parameter=True),
                    population_column=arg((str,),'Optional Query population column.',observation_source='dataset',**exact),
                    population_value=arg((str,),'Exact Query population value.',**exact))
            if name in (ko.SIMULATE,ko.REFERENCE):
                optional['baseline_embedding_path']=arg((str,Path),'Optional accepted EpiAgent embedding H5AD to reuse when its model, actual input sentences, frequency and cells agree.',source=Source.REQUEST_INPUT_OR_UPSTREAM_RESULT,artifacts=(Artifact.CELL_EMBEDDING,))
                ports.append(Consumer('baseline_embedding',(member('dataset','baseline_embedding_path'),),False,
                    accepted_upstream_types=('cell_embedding_h5ad.v1',)))
                optional['tfidf_mode']=arg((str,), 'Use study-fitted local frequency by default, or managed global frequency.',choices=('local','global'),**direct_choice)
            if name==ko.REFERENCE:
                optional['state_b_input_path']=arg((str,Path),'Optional separate measured H5AD defining State B. The primary H5AD then defines State A.',source=Source.REQUEST_INPUT_OR_UPSTREAM_RESULT,artifacts=(Artifact.RAW_SCATAC,))
                ports.append(Consumer('state_b_dataset',(member('dataset','state_b_input_path'),),False,
                    request_sources=(request('state_b_input_path',rm('dataset','state_b_input_path')),),
                    accepted_upstream_types=ports[0].accepted_upstream_types))
                optional['state_b_matrix_semantics']=arg((str,), 'Measurement of the optional State B matrix before model preparation.', choices=owner.MEASUREMENTS, **direct_choice)
                optional['state_column']=arg((str,), 'Population column defining the two states.',observation_source='dataset',**exact)
                for field in ('state_a','state_b'):
                    optional[field]=arg((str,), 'Exact population value for '+field,**exact)
                optional['reference_size']=arg((int,),'Number of synthetic reference cells; default one per state B cell.',minimum=1,scientific_parameter=True)
            if name in (ko.SHIFT,ko.EVALUATE):
                for key in ('max_length','device','batch_size','seed','model_resource_id'):
                    optional.pop(key)
            if name==ko.SHIFT:
                del required['input_path'], optional['matrix_semantics']
                ports.clear()
                optional['k']=arg((int,), 'Reference neighbors (default 20, capped at actual reference size).',minimum=1,scientific_parameter=True)
            if name==ko.EVALUATE:
                optional['plot'] = arg((bool,), 'Draw evaluation distances (default true).', scientific_parameter=True)
                required['observed_column']=arg((str,),'Measured perturbation population column.',observation_source='dataset',**exact)
                required['observed_populations']=arg((dict,),'JSON object mapping selected scenario names to experimental population values.',scientific_parameter=True,conversational_json_object=True)
                optional['context_column']=arg((str,),'Optional shared context column for experimental comparison.', operand_message='preparation.contextField',observation_source='dataset',**exact)
            for role in ko.PARENTS[name]:
                dest = optional if name==ko.SIMULATE else required
                for suffix in ('path','sha256'):
                    dest[role+'_'+suffix]=arg((str,), 'Selected accepted '+role+' publication '+suffix+'.',source=Source.REQUEST_INPUT_OR_UPSTREAM_RESULT)
                ports.append(Consumer(role,tuple(member(k,role+'_'+k) for k in ('path','sha256')),name!=ko.SIMULATE,
                    request_sources=(request(role+'_path',*(rm(k,role+'_'+k) for k in ('path','sha256'))),),
                    accepted_upstream_types=(owner.OWNERS[ko.PARENT_TOOL[role]].CONTRACT,)))
        if name in (owner.PT_TRAIN, owner.PT_PREDICT):
            fields = required if training else optional
            fields['condition_column'] = arg((str,), 'Measured gene perturbation observation column.', operand_message='preparation.perturbationField', scientific_parameter=True,
                conversational_exact_string=True, observation_source='dataset')
            fields['control_label'] = arg((str,), 'Exact unperturbed control label.', category_field='condition_column', operand_message='preparation.controlCategory', scientific_parameter=True, conversational_exact_string=True)
            optional['context_column'] = arg((str,), 'Optional context column for within-context matching or Query control summaries. Omit to pool cells.', operand_message='preparation.contextField',
                scientific_parameter=True, conversational_exact_string=True, observation_source='dataset')
            operand = 'training_genes' if training else 'target_genes'
            (optional if training else required)[operand] = arg((str,list,tuple),
                'Positive list of supervised perturbations. Other measured genes stay in the graph for prediction.' if training else
                'Selected panel genes for independent single-gene predictions. Supply names as a list or comma-separated string.',
                scientific_parameter=True, conversational_exact_string=True,
                waiting_on=('condition_column', 'control_label') if training else ())
            if training:
                optional['held_out_genes'] = arg((str,list,tuple),
                    'Genes to retain in the graph but exclude from supervision. Supply the named holdouts directly.',
                    scientific_parameter=True, conversational_exact_string=True)
                optional['supervision'] = arg((str,), 'Only for explicit supervision of every measured perturbation.',
                    choices=('all',), **direct_choice)
                optional.update(feature_mode=arg((str,), 'Select decoder cCREs on training cells.', choices=('top','all','explicit'), **direct_choice),
                    top_n=arg((int,), 'Number of training-ranked cCREs.',minimum=1,scientific_parameter=True),
                    features=arg((str,list,tuple),'Ordered explicit cCREs.',scientific_parameter=True,conversational_exact_string=True),
                    modality=arg((str,), 'Experimental perturbation modality.',scientific_parameter=True,conversational_exact_string=True))
            else:
                optional['features'] = arg((str,list,tuple), 'Frozen decoder cCRE identities in exact output order.',
                                           scientific_parameter=True, conversational_exact_string=True)
                optional['feature_mode'] = arg((str,), 'Declare all cCREs. Use canonical order when no ordered axis is supplied.',
                                               choices=('all',), **direct_choice)
                optional['query_population'] = arg((str,), 'Identify unperturbed input cells.',choices=('control_only','by_condition'), **direct_choice)
        if name in (owner.OSP_TRAIN, owner.OSP_PREDICT):
            (required if training else optional)['condition_column'] = arg((str,), 'Observation column identifying resting and stimulated cells.',
                operand_message='preparation.stimulationField', observation_source='dataset', scientific_parameter=True, conversational_exact_string=True)
            optional['cell_type_column'] = arg((str,), 'Reference stratification column, or optional descriptive cell types.',
                operand_message='preparation.cellTypeField', observation_source='dataset', scientific_parameter=True, conversational_exact_string=True)
        if name == owner.OSP_PREDICT:
            optional['query_population'] = arg((str,), 'Select resting_only when the researcher identifies the entire dataset as resting. by_condition uses the specified or inherited column.', choices=('resting_only','by_condition'), **direct_choice)
            for field, role in [('query_resting_label','resting'), ('query_stimulated_label','stimulated')]:
                optional[field] = arg((str,), f'Exact Query label explicitly identified as equivalent to the trained {role} condition.',
                    operand_message='preparation.restingCategory' if role == 'resting' else 'preparation.stimulatedCategory',
                    scientific_parameter=True, conversational_exact_string=True)
        if name == owner.OSP_TRAIN:
            for field, purpose in (('resting_label', 'preparation.restingCategory'),
                                   ('stimulated_label', 'preparation.stimulatedCategory')):
                required[field] = arg((str,), 'Exact ' + field.replace('_', ' ') + ' for one experimental contrast.',
                                      category_field='condition_column', operand_message=purpose,
                                      scientific_parameter=True, conversational_exact_string=True)
            optional['matching_mode'] = arg((str,), 'Reference OT matching, cell_type by default or explicitly global.',
                                            choices=('cell_type', 'global'), **direct_choice)
        if training:
            if name in owner.TRAINERS:
                optional.update(
                    save_steps=arg((int,), 'EpiAgent complete checkpoint interval in iterations.', minimum=1, scientific_parameter=True),
                    checkpoint_selection=arg((str,), 'Select a Session checkpoint only when requested. Attached or selected model weights already start fresh training. Exact continuation requires saved training state.',
                        choices=('latest', 'choose', 'warm_start'), **direct_choice),
                    checkpoint_step=arg((int,), 'Previously saved iteration selected by the researcher, distinct from the target.', minimum=1, scientific_parameter=True),
                    resume_checkpoint=arg((str,), 'Only an explicit Session checkpoint digest. For natural-language requests use checkpoint_selection.',
                        scientific_parameter=True, conversational_exact_string=True),
                    warm_start=arg((bool,), 'Load only compatible checkpoint weights into a new EpiAgent training run.', scientific_parameter=True),
                    extra_steps=arg((int,), 'Additional iterations after the selected checkpoint. Total steps must equal completed plus extra.',
                        minimum=1, scientific_parameter=True))
            required['steps'] = arg((int,),'Requested training-loop iterations. AMP can skip an optimizer update.',
                                    operand_message='preparation.trainingSteps', minimum=1, scientific_parameter=True)
            optional.update(strategy=arg((str,),'EpiZoo embedding / MoE transformer / signal decoder. Default FFT/LoRA/LoRA.',
                                         choices=owner.STRATEGIES,**direct_choice),
                            learning_rate=arg((float,int),'Native optimizer learning rate.',scientific_parameter=True),
                            log_steps=arg((int,),'Native logging interval in steps.',scientific_parameter=True,minimum=1),
                            warmup_steps=arg((int,),'Native scheduler warmup steps.',scientific_parameter=True,minimum=1))
            if name in (owner.DI, owner.TRAIN, owner.PT_TRAIN):
                default_scheduler = 'NoamLR' if name == owner.DI else 'LambdaLR'
                optional['scheduler'] = arg((str,), f'EpiAgent learning rate scheduler. Default {default_scheduler}.',
                                            choices=('LambdaLR', 'NoamLR'), **direct_choice)
            if name == owner.TRAIN:
                optional['steps'] = required.pop('steps')
                optional['warmup_steps'] = arg((int,), 'Native scheduler warmup steps.', scientific_parameter=True, minimum=0)
                optional.update(model_type=arg((str,), 'Select epizoo_cancer for a human EpiZooCancer model. Ordinary models use method.',
                        choices=(owner.cancer.MODEL_TYPE,), **direct_choice),
                    cancer_labels=arg((str,list,tuple), 'Exact observed cancer labels selected for training.',
                        scientific_parameter=True, conversational_exact_string=True),
                    cca_alpha=arg((int,float), 'Native ratio of CCA negative to positive examples for EpiZooCancer.',
                        scientific_parameter=True, minimum=0),
                    use_amp=arg((bool,), 'Use native CUDA AMP for EpiZooCancer.', operand_message='preparation.useAmp', scientific_parameter=True),
                    weight_decay=arg((int,float), 'Native AdamW weight decay for EpiZooCancer.', scientific_parameter=True, minimum=0),
                    epoch_decay=arg((int,float), 'Native per-epoch learning-rate decay for EpiZooCancer.', scientific_parameter=True, minimum=0))
            if name in owner.TRAINERS:
                if name == owner.CLASSIFIER:
                    optional['from_backbone'] = arg((bool,), 'Initialize a new classification head instead of restoring the existing classes.', scientific_parameter=True)
                for key in ('trained_model_path','trained_model_sha256'):
                    optional[key] = arg((str,), 'Explicitly selected compatible model for new training.',
                        source=Source.REQUEST_INPUT_OR_UPSTREAM_RESULT)
                ports.append(Consumer('model',(member('path','trained_model_path'),member('sha256','trained_model_sha256')),False,
                    request_sources=(request('trained_model_path',rm('path','trained_model_path'),rm('sha256','trained_model_sha256')),),
                    accepted_upstream_types=tuple(owner.OWNERS[t].CONTRACT for t in owner.model_sources(name))))
            if name in species_models.MODELS:
                del optional['log_steps']
                if name in species_models.INITIALIZERS:
                    del required['steps'], optional['learning_rate'], optional['warmup_steps']
                    if name == species_models.JOINT:
                        del optional['strategy']
                    else:
                        optional['strategy'] = arg((str,), 'Target parameter transfer strategy.',choices=('mapped','de_novo'),**direct_choice)
                else:
                    del optional['strategy']
                    optional['steps'] = required.pop('steps')
                    optional['warmup_steps'] = arg((int,), 'Native warmup iterations.',scientific_parameter=True,minimum=0)
            if name in (owner.OSP_TRAIN, owner.PT_TRAIN):
                del optional['strategy']
            if name in (owner.RDI,owner.RDI_TRAIN):
                optional['steps'] = required.pop('steps')
                del optional['strategy']
                for field, description in (('batch_label','Reference batch observation column (default dataset).'),
                                           ('label_column','Optional reference annotation for later label transfer. Defaults to cell_type when present.')):
                    optional[field] = arg((str,), description, observation_source='dataset', scientific_parameter=True,
                                          conversational_exact_string=True)
                optional['inference_batch_size'] = arg((int,), 'Batch size for initial embeddings used in matching.', minimum=1, scientific_parameter=True)
                optional['weight_decay'] = arg((float,int), 'AdamW weight decay for both optimizers.', minimum=0, scientific_parameter=True)
                optional['classifier_learning_rate'] = arg((float,int), 'Batch classifier AdamW learning rate.', scientific_parameter=True)
            if name == owner.CLASSIFIER:
                del optional['strategy']
                optional['label_column'] = arg((str,), 'Reference observation column containing cell type names.', operand_message='preparation.cellTypeField',
                    observation_source='dataset', scientific_parameter=True, conversational_exact_string=True)
                for key, description in (('table_label_column','Cell type column in the selected label table.'),
                        ('cell_id_column','Exact cell ID column in the selected label table.')):
                    optional[key] = arg((str,), description, scientific_parameter=True, conversational_exact_string=True)
                optional['validation_label_column'] = arg((str,), 'Cell type column in the optional EpiZoo validation data.', operand_message='preparation.validationCellTypeField',
                    observation_source='validation',scientific_parameter=True,conversational_exact_string=True)
                optional['validation_matrix_semantics'] = arg((str,), 'Measurement of the validation matrix.', choices=owner.MEASUREMENTS, **direct_choice)
                for port_name, field, description in (('labels','label_table_path','Reference cell IDs and their exact labels.'),
                        ('validation','validation_path','Explicit labeled validation dataset for EpiZoo.')):
                    optional[field] = arg((str,Path), description, source=Source.REQUEST_INPUT_OR_UPSTREAM_RESULT, artifacts=(Artifact.RAW_SCATAC,) if port_name=='validation' else (Artifact.CELL_ANNOTATION,))
                    ports.append(Consumer(port_name,(member('dataset',field),),False,
                        request_sources=(request(field,rm('dataset',field)),)))
            elif name == owner.DI:
                optional['strategy'] = arg((str,), 'EpiZoo embedding / transformer / decoder strategy. Default FFT/FFT/FFT.',
                    choices=owner.STRATEGIES, **direct_choice)
            port = Producer('model',operation.CONTRACT,(member('path','manifest_path'),member('sha256','manifest_sha256')),
                            publication_output_field='model_path')
            outputs = ('model_path','model_sha256')
        else:
            if name not in (ko.SHIFT,ko.EVALUATE):
                for key in ('trained_model_path','trained_model_sha256'):
                    optional[key] = arg((str,), 'Exact trained model publication identity.',source=Source.REQUEST_INPUT_OR_UPSTREAM_RESULT)
                ports.append(Consumer('model',(member('path','trained_model_path'),member('sha256','trained_model_sha256')),False,
                                      request_sources=(request('trained_model_path',rm('path','trained_model_path'),rm('sha256','trained_model_sha256')),),
                                      accepted_upstream_types=tuple(owner.OWNERS[k].CONTRACT for k in (
                                          *owner.model_sources(name), *(species_models.MODELS if name == owner.EMBED else ())))))
            if name == owner.RDI_INFER:
                for field in ('batch_label','label_column'):
                    optional[field] = arg((str,), field.replace('_',' '), observation_source='dataset',
                                          scientific_parameter=True, conversational_exact_string=True)
                optional['zero_shot'] = arg((bool,), 'Also compute a pretrained baseline for comparison when unavailable.', operand_message='preparation.modelZeroShot', scientific_parameter=True)
                optional['is_random'] = arg((bool,), 'Sample tokens randomly.', scientific_parameter=True, operand_message='preparation.isRandom')
            if name == owner.QDM:
                optional['reference_path'] = arg((str,Path), 'Reference H5AD with conditioned embeddings and encoder identity.',
                    source=Source.REQUEST_INPUT_OR_UPSTREAM_RESULT, artifacts=(Artifact.RAW_SCATAC,))
                ports.append(Consumer('reference', (member('dataset','reference_path'),), False,
                    request_sources=(request('reference_path', rm('dataset','reference_path')),),
                    accepted_upstream_types=('raw_scatac_dataset.v1','native_matrix_h5ad.v1','cell_embedding_h5ad.v1','scatac_matrix_h5ad.v1')))
                optional['query_task'] = arg((str,), 'Infer query embeddings only, map (default), or assemble fixed embeddings for joint analysis.',
                    choices=('infer','map','joint'), scientific_parameter=True, planner_choice=True)
                optional['transfer_labels'] = arg((bool,), 'Transfer available reference labels during mapping. Disable for neighbors only.',
                    scientific_parameter=True, operand_message='preparation.transferLabels')
                optional.update(k=arg((int,), 'Number of reference neighbors per metric (default 20).', minimum=1, scientific_parameter=True),
                    reference_label=arg((str,), 'Label column in the selected RDI reference.', scientific_parameter=True, conversational_exact_string=True),
                    is_random=arg((bool,), 'Random token sampling. Inherits the RDI inference setting.', operand_message='preparation.isRandom', scientific_parameter=True))
            if name in (owner.PREDICT, owner.IMPUTE):
                optional['embeddings'] = arg((bool,), 'Retain native cell embeddings.', operand_message='preparation.embeddings', scientific_parameter=True)
            if name == owner.PREDICT:
                optional.update(tissue_scope=arg((str,), 'Official EpiAgent tissue scope.', choices=('brain','other'), **direct_choice),
                    filter_rare=arg((bool,), 'Apply native frequency filtering to official predictions.', operand_message='preparation.filterRare', scientific_parameter=True),
                    rare_threshold=arg((float,int), 'Finite rare-class frequency cutoff from 0 to 1, inclusive.',
                                       scientific_parameter=True, minimum=0))
            if name == owner.IMPUTE:
                optional.update(feature_mode=arg((str,), 'Delivered cCRE selection.', choices=('top','all','explicit'), **direct_choice),
                    top_n=arg((int,), 'Count of top accessible cCREs. Default 50000.', scientific_parameter=True, minimum=1),
                    features=arg((str,list,tuple), 'Explicit ordered genomic cCRE identities, as a list or comma-separated names.', scientific_parameter=True, conversational_exact_string=True),
                    feature_axis_path=arg((str,Path), 'Exact H5AD supplying the ordered feature identities for explicit reconstruction.',
                        source=Source.UPSTREAM_RESULT_ONLY),
                    feature_axis_sha256=arg((str,), 'Captured checksum of that exact H5AD.', source=Source.UPSTREAM_RESULT_ONLY))
                ports.append(Consumer('feature_axis', (member('dataset','feature_axis_path'),
                    member('sha256','feature_axis_sha256')), False, accepted_upstream_types=('native_matrix_h5ad.v1',)))
            if name in ko.TOOLS:
                role = {ko.SIMULATE:'knockout',ko.REFERENCE:'reference',ko.SHIFT:'shift',ko.EVALUATE:'evaluation'}[name]
                port = Producer(role,operation.CONTRACT,(member('path','manifest_path'),member('sha256','manifest_sha256')))
            elif name == owner.EMBED:
                port = Producer('dataset','cell_embedding_h5ad.v1',(member('dataset','analysis_path'),),
                                accepted_file_sha256_field='analysis_sha256', lineage_from_port='dataset')
            else:
                port = Producer('dataset','native_matrix_h5ad.v1',
                    (member('dataset','analysis_path'), member('sha256','analysis_sha256')), lineage_from_port='dataset')
            outputs = ('analysis_path','analysis_sha256')
        producers = (port,)
        if name == owner.RDI_INFER:
            producers += (Producer('model',operation.CONTRACT,(member('path','manifest_path'),member('sha256','manifest_sha256'))),)
        if training and name in owner.DATA_FILES:
            producers += (Producer('dataset','native_matrix_h5ad.v1',
                (member('dataset','analysis_path'), member('sha256','analysis_sha256')), lineage_from_port='dataset'),)
            outputs += ('analysis_path', 'analysis_sha256')
        if name in owner.OT_TOOLS:
            optional['ot_max_iterations'] = arg((int,),
                'Maximum iterations per exact POT solve (numItermax, default 2000000). Independent of training steps.',
                minimum=1, scientific_parameter=True, operand_message='preparation.otMaxIterations')
        if name in (owner.EMBED, species_models.POSTTRAIN):
            optional['df_corpus_cells'] = arg((int,), 'Number of cells underlying document frequencies.',minimum=1,scientific_parameter=True)
        ports.extend(scalar(k,required=k in required) for k in (*required,*optional)
                     if k not in ('partner_input_path','additional_input_path','vocabulary_path','state_b_input_path','baseline_embedding_path','reference_path','reference_sha256','knockout_path','knockout_sha256','input_path','trained_model_path','trained_model_sha256','label_table_path','validation_path','feature_axis_path','feature_axis_sha256'))
        attachments = {}
        if name in (*species_models.MODELS, *owner.TRAINERS, owner.RDI_INFER, owner.QDM, owner.PREDICT, owner.IMPUTE, owner.EMBED, owner.OSP_PREDICT,
                    owner.PT_PREDICT, ko.SIMULATE, ko.REFERENCE):
            from .model_inputs import model_inputs
            labels = {owner.RDI_INFER:'Batch values in embedding index order.', owner.PREDICT:'Class labels in classifier order.',
                      owner.PT_PREDICT:'Genes in perturbation embedding order.',owner.EMBED:'Cancer labels in embedding order.'}
            for trainer, consumer in ((owner.TRAIN,owner.EMBED), (owner.CLASSIFIER,owner.PREDICT),
                                      (owner.PT_TRAIN,owner.PT_PREDICT), (owner.RDI,owner.RDI_INFER),
                                      (owner.RDI_TRAIN,owner.RDI_INFER)):
                labels[trainer] = labels[consumer]
            companions = {'decoder':('tsv','gz','tsv.gz')} if name in (owner.PT_TRAIN,owner.PT_PREDICT) else {}
            if name in (owner.OSP_TRAIN,owner.RDI,owner.RDI_TRAIN):
                companions = {'auxiliary':('pt','pth','bin')}
            if name in (owner.EMBED,species_models.POSTTRAIN):
                companions = species_models.FORMATS
            attachments = model_inputs(optional, ports, labels=labels.get(name), **companions)
        reference_input = {'reference': ('h5ad',)} if name == owner.QDM else {}
        specs.append(ToolSpec(name=name,function=getattr(owner,name),required_arguments=required,optional_arguments=optional,
            preparation_owner=partial(owner.prepare_operation, tool=name),
            application_inputs=frozenset((
                *((*owner.PT_DECLARATIONS,'training_genes') if name == owner.PT_TRAIN else ()),
                *(('target_genes','query_population','control_label') if name == owner.PT_PREDICT else ()),
                'method', 'species', 'assembly', 'model_resource_id', 'genome_resource_id', 'seam_resource_id',
                'chain_resource_id', 'matrix_semantics', 'additional_matrix_semantics',
                'partner_matrix_semantics', 'dataset_role', 'state_b_matrix_semantics',
                'partner_species', 'partner_assembly', 'model_type',
                *(('strategy',) if name in (owner.TRAIN, owner.DI) else ()),
                *(('ot_max_iterations',) if name in owner.OT_TOOLS else ()),
                *(('strategy', 'reference_species') if name in (*species_models.MODELS, owner.EMBED) else ()),
                *(('feature_mode',) if name == owner.IMPUTE else ()),
                *(('validation_matrix_semantics',) if name == owner.CLASSIFIER else ()))) & frozenset(required.keys() | optional.keys()),
            source_request_aliases={} if name==ko.SHIFT else {'dataset':dataset_alias, **({'additional_dataset':'additional_input_path','partner_dataset':'partner_input_path'} if name==species_models.POSTTRAIN else {}), **({'vocabulary':'vocabulary_path'} if name in species_models.INITIALIZERS else {})},
            source_encodings={} if name==ko.SHIFT else {**attachments, **reference_input, 'dataset':('h5ad',), **({'additional_dataset':('h5ad',),'partner_dataset':('h5ad',)} if name==species_models.POSTTRAIN else {}), **({'vocabulary':('bed',)} if name in species_models.INITIALIZERS else {}), **({'state_b_dataset':('h5ad',)} if name==ko.REFERENCE else {}), **({'validation':('h5ad',),'labels':('tsv','csv')} if name==owner.CLASSIFIER else {})},
            source_input_types={} if name==ko.SHIFT else {**dict.fromkeys(attachments, ('attachment',)), **reference_input, 'dataset':('h5ad',), **({'additional_dataset':('h5ad',),'partner_dataset':('h5ad',)} if name==species_models.POSTTRAIN else {}), **({'vocabulary':('attachment',)} if name in species_models.INITIALIZERS else {}), **({'state_b_dataset':('h5ad',)} if name==ko.REFERENCE else {}), **({'validation':('h5ad',),'labels':('attachment',)} if name==owner.CLASSIFIER else {})},
            scientific_contract=partial(matrix_contract, name, inherited=tuple(
                k for k, spec in {**required, **optional}.items()
                if name in owner.TRAINERS and (k in owner.MODEL_ARGUMENTS or spec.planning and spec.planning.scientific_parameter))),
            scientific_delivery=delivery_spec(operation, 'scientific_native_result',
                figures=operation.FIGURES,
                complete_output=(port.publication_output_field or port.members[0].field_name,
                                 name.replace('_', ' ').capitalize()),
                tables=((('change-summary.tsv','tsv'), ('largest-changes.tsv', 'tsv')) if name in (owner.OSP_PREDICT,owner.PT_PREDICT) else ())
                       + ((('da_ccres.tsv.gz', 'tsv.gz'),) if name == owner.OSP_PREDICT else ()),
                h5ad_roles=(owner.DATA_FILES[name],'population.h5ad') if name in (ko.REFERENCE,ko.SIMULATE) else (owner.DATA_FILES[name],) if name in owner.DATA_FILES else ()),
            result_contract=ResultContract(name, operation.RESULT_FIELDS,planning_fields={k:_planning_result('Model or representation publication.',bindable=True, artifact={owner.EMBED:Artifact.CELL_EMBEDDING,owner.IMPUTE:Artifact.SCATAC_CELL_BY_CCRE,owner.PREDICT:Artifact.SCATAC_CELL_TYPE_ANNOTATION}.get(name) if k=='analysis_path' else None)
                for k in (*outputs,'manifest_path','manifest_sha256')}),
            durable_hooks=DurableToolHooks(operation.execute,pub.recover),exception_classifier=classify,
            recovery_policy_version=pub.contract, scientific_authority=ScientificAuthorityHooks(kind=pub.kind,
                producer_ports=tuple(p.name for p in producers),describe=pub.describe,publication_record=pub.publication_record,
                reuse_result=pub.reuse_result,proof_metadata=pub.proof_metadata,independent_active_publications=True),
            planning=None if name == owner.RDI else _tool_planning(PlanningToolRole.OPERATION,
                {species_models.JOINT:'Initialize EpiZoo-Evo, a two-species joint-vocabulary EpiZooX, from a complete official human or mouse anchor or a single-species post-trained model. Supply the partner genome feature matrix or BED. The partner-to-anchor liftOver chain and SEAM supply the joint vocabulary and native parameter transfer.',
                 species_models.INITIALIZE:'Initialize a new target-species EpiZooX from an ordered peak BED or genomic features of a matrix, official EpiZoo and target genome SEAM embeddings. Apply selected mapped or de novo transfer without optimizer updates.',
                 species_models.POSTTRAIN:'Post-train an initialized or previously post-trained EpiZooX on single-species or joint anchor and partner cells using native sr_cca, starting a new optimizer.',
                 ko.SIMULATE:'Simulate selected cCRE knockout by paired deletion in human EpiAgent CLS inputs. Accept real Query or synthetic Query from a continuous reference. Optionally compose UFE training.',
                 ko.REFERENCE:'Build a reusable continuous synthetic reference from two researcher-defined populations in measured human scATAC data.',
                 ko.SHIFT:'Score accepted knockout scenarios against a selected continuous reference and quantify paired shifts toward state A or B.',
                 ko.EVALUATE:'Compare an accepted knockout with measured perturbation populations by exact Euclidean Wasserstein distance.',
                 owner.PT_TRAIN:'Train human EpiAgent PT on a measured genetic perturbation panel. Use the selected Reference directly for supervision splits. held_out_genes remain graph targets. Only compose subset_cells for separately requested physical row filtering.',
                 owner.PT_PREDICT:'Predict independent single-gene responses from Query controls with an attached or accepted EpiAgent PT panel. No measured perturbation truth is needed.',
                 owner.OSP_TRAIN:'Train an OSP stimulation-response model from compatible human hg38 EpiAgent weights. Use one resting and stimulated Reference contrast, stratified by reference cell type unless global OT is explicitly selected.',
                 owner.OSP_PREDICT:'Predict stimulated continuous TF-IDF for resting Query cells with optional cell-type annotations using an attached or accepted OSP model. Only resting cells enter inference. For requested evaluation compose evaluate_cell_predictions with perturbation_response and the measured mixed Query or another selected reference.',
                 owner.QDM:'Map human hg38 query cells via a linked RDI model or separate reference and weights. Reuse existing X_epiagent_qdm without a model. query_task=infer needs only a model and query. For joint views use query_task=joint on the mapped query and reference then Scanpy neighbors and UMAP once on X_epiagent_qdm. Optional L2 and cosine votes. Evaluate predictions separately with evaluate_cell_predictions.',
                 owner.RDI_TRAIN:'Fine-tune EpiAgent_BC on merged human hg38 reference batches. For integration use this model with infer_reference_embeddings on the original cells. The dataset output contains prepared sentences and X_epiagent_initial for direct analysis, plotting or evaluation.',
                 owner.RDI_INFER:'Infer integrated reference embeddings using an attached EpiAgent_BC or train_rdi_model output. To add only a missing pretrained baseline, use zero_shot on an existing reference. Use the model output for map_query_data and dataset for evaluate_reference_integration.',
                 owner.TRAIN:'Fine-tune on observed accessibility. For EpiZooCancer select model_type=epizoo_cancer and human hg38 cells. Use an actual cancer observation field and selected labels. Transfer a compatible EpiZoo or restore EpiZooCancer weights with their label mapping. Leave unknown selections to Preparation.',
                 owner.EMBED:'Extract cell embeddings using EpiAgent, EpiZoo or a selected EpiZooCancer or EpiZooX model. EpiZooCancer uses an observed cancer field or an explicitly shared trained label. EpiZooX inherits its target species and assembly. Mapped initialization uses mapped accessible tokens only. Post-trained models use the full target vocabulary.',
                 owner.CLASSIFIER:'Train a supervised cell type classifier on labeled reference scATAC cells.',
                 owner.PREDICT:'Predict query cell types with a trained classifier or official EpiAgent-B (brain) or NT (other human tissue).',
                 owner.DI:'Train a continuous accessibility imputation model on observed native TF-IDF and CCA.',
                 owner.IMPUTE:'Reconstruct continuous TF-IDF accessibility with the selected trained imputation model. '
                 'For computed output features, bind the upstream filtered dataset to feature_axis and keep the complete '
                 'unfiltered input on dataset. The feature_axis port supplies explicit output identities in order.'}[name],
                'Use selected cells. Fragment-backed selected cells use native SnapATAC2 region counting inside the selected capability. '
                'Accept a cCRE matrix or project peak signals by all positive interval overlaps. Compose downstream analyses only when requested.', capability_ids=('species_adaptation',) if name in species_models.MODELS else ('embedding_analysis',) if name == owner.EMBED else ()),
            semantic_planning=SemanticToolSpec(consumer_ports=tuple(ports),producer_ports=producers)))
    return (*specs, evaluation_spec(), integration_evaluation_spec())


_RESPONSE_PRODUCERS = (owner.PT_PREDICT, owner.OSP_PREDICT)


def projection_spec(operation):
    pub = operation.publication
    evaluation = evaluation_spec()
    required = dict(output_dir=arg((str,Path), 'Managed projection directory.'),
                    input_path=arg((str,Path), 'Supplied or published PT or OSP prediction H5AD.',
                        source=Source.REQUEST_INPUT_OR_UPSTREAM_RESULT, artifacts=(Artifact.RAW_SCATAC,)))
    optional = {key:evaluation.optional_arguments[key] for key in
                ('reference_path','reference_label','stimulated_label','reference_assembly','reference_matrix_semantics')}
    optional['include_measured'] = arg((bool,), 'Include an additional measured outcome population.',
        scientific_parameter=True)
    optional['seed'] = arg((int,), 'Joint UMAP seed, default zero. Does not change embedding extraction.', minimum=0, scientific_parameter=True)
    ports = [Consumer('predictions', (member('dataset','input_path'),), True,
                      request_sources=(request('input_path',rm('dataset','input_path')),),
                      accepted_upstream_types=('native_matrix_h5ad.v1',), accepted_producers=_RESPONSE_PRODUCERS),
             next(p for p in evaluation.semantic_planning.consumer_ports if p.name == 'reference')]
    ports.extend(scalar(k, required=k in required) for k in ('output_dir',*optional) if k!='reference_path')
    output = Producer('dataset','cell_embedding_h5ad.v1',(member('dataset','analysis_path'),),
                      accepted_file_sha256_field='analysis_sha256')
    return ToolSpec(name=operation.TOOL, function=owner.project_response_umap,
        required_arguments=required, optional_arguments=optional,
        preparation_owner=owner.prepare_projection,
        application_inputs=frozenset(('reference_assembly','reference_matrix_semantics','reference_label','stimulated_label')),
        source_encodings=dict.fromkeys(('predictions','reference'), ('h5ad',)),
        source_input_types=dict.fromkeys(('predictions','reference'), ('h5ad',)),
        scientific_contract=lambda args:ScientificContract(inputs={'predictions':{'format':'h5ad'},'reference':{'format':'h5ad'}},
            outputs={'dataset':{'format':'h5ad','x':False,'obsm.X_umap':True,'obsm.X_epiagent':True}},
            effects={'dataset_focus':'preserve'}, parameters={'reference_lineage':{'reference':'predictions'},
                'required_ports': ('reference',) if args.get('include_measured') or args.get('reference_path') else ()}),
        scientific_delivery=delivery_spec(operation,'scientific_native_result',figures=operation.FIGURES,h5ad_roles=('states.h5ad',)),
        result_contract=ResultContract(operation.TOOL,operation.RESULT_FIELDS,planning_fields={k:_planning_result(
            'Shared response coordinates.',artifact=Artifact.CELL_EMBEDDING if k=='analysis_path' else None,bindable=True) for k in ('analysis_path','analysis_sha256','manifest_path','manifest_sha256')}),
        durable_hooks=DurableToolHooks(operation.execute,pub.recover), exception_classifier=classify,
        recovery_policy_version=pub.contract, scientific_authority=ScientificAuthorityHooks(kind=pub.kind,
            producer_ports=('dataset',),describe=pub.describe, publication_record=pub.publication_record,
            reuse_result=pub.reuse_result, proof_metadata=pub.proof_metadata, independent_active_publications=True),
        planning=_tool_planning(PlanningToolRole.OPERATION,
            'Joint UMAP for PT or OSP response and input embeddings in a supplied or published H5AD. '
            'For measured outcomes use the supplied include_measured setting or an explicit reference. Only include a reference for measured outcomes. No performance evaluation. '
            'Recolor saved coordinates by state or condition without a new fit.'),
        semantic_planning=SemanticToolSpec(consumer_ports=tuple(ports),producer_ports=(output,)))


def cross_species_spec(operation):
    name, pub = operation.TOOL, operation.publication
    required = {'output_dir':arg((str,Path),'Managed output directory.')}
    optional, ports = {}, []
    for role in ('anchor','partner'):
        key = role+'_path'
        required[key] = arg((str,Path),'Raw joint-model embedding H5AD for the '+role+' species.',
            source=Source.REQUEST_INPUT_OR_UPSTREAM_RESULT, artifacts=(Artifact.CELL_EMBEDDING,))
        ports.append(Consumer(role,(member('dataset',key),),True,
            request_sources=(request(key,rm('dataset',key)),),
            accepted_upstream_types=('cell_embedding_h5ad.v1','native_matrix_h5ad.v1')))
        optional[role+'_label'] = arg((str,), 'Exact '+role+' annotation column for coloring or reference votes.',
            scientific_parameter=True, conversational_exact_string=True, observation_source=role)
    choice = dict(scientific_parameter=True, conversational_choice=True)
    if name == owner.cross.COMPARE:
        optional.update(project=arg((bool,), 'Fit and draw umap-learn projections of the requested representations.', scientific_parameter=True),
            representation=arg((str,), 'Raw by default. Request harmony or both for species-batch adjustment.',
            choices=('raw','harmony','both'), **choice), seed=arg((int,), 'UMAP and Harmony seed.',scientific_parameter=True))
        description = 'Combine raw joint EpiZooX embeddings. Request harmony or both for species adjustment. Use project=true for raw and/or Harmony UMAP colored by species and available labels.'
    else:
        optional.update(direction=arg((str,), 'Direction of reference-to-query transfer.',
            choices=tuple(owner.cross.DIRECTIONS), **choice),
            k=arg((int,), 'Number of reference neighbors, default 20.',minimum=1,scientific_parameter=True))
        description = 'Transfer labels in either or both directions using separately centered raw joint EpiZooX embeddings and cosine neighbor majority votes. For separate classification evaluation select epizoo_prediction, query_role and a query reference field.'
    ports.extend(scalar(k,required=k in required) for k in ('output_dir',*optional))
    output = Producer('dataset','cell_embedding_h5ad.v1',(member('dataset','analysis_path'),),
                      accepted_file_sha256_field='analysis_sha256')
    return ToolSpec(name=name,function=getattr(owner,name),required_arguments=required,optional_arguments=optional,
        preparation_owner=partial(owner.cross.prepare,name),
        source_encodings=dict.fromkeys(('anchor','partner'), ('h5ad',)),
        source_input_types=dict.fromkeys(('anchor','partner'), ('h5ad',)),
        scientific_contract=lambda args:ScientificContract(inputs={role:{'obsm.X_epizoo':True} for role in ('anchor','partner')},
            outputs={'dataset':{'format':'h5ad','x':False,'obsm.X_epizoo':True,
                **({'obsm.X_epizoo_harmony':True} if name==owner.cross.COMPARE and args.get('representation') in ('harmony','both') else {})}}),
        scientific_delivery=delivery_spec(operation,'scientific_native_result',figures=operation.FIGURES,h5ad_roles=('cells.h5ad',)),
        result_contract=ResultContract(name,operation.RESULT_FIELDS,planning_fields={k:_planning_result('Joint cell analysis.',artifact=Artifact.CELL_EMBEDDING if k=='analysis_path' else None,
            bindable=True) for k in ('analysis_path','analysis_sha256','manifest_path','manifest_sha256')}),
        durable_hooks=DurableToolHooks(operation.execute,pub.recover),exception_classifier=classify,recovery_policy_version=pub.contract,
        scientific_authority=ScientificAuthorityHooks(kind=pub.kind,producer_ports=('dataset',),describe=pub.describe,
            publication_record=pub.publication_record,reuse_result=pub.reuse_result,proof_metadata=pub.proof_metadata,
            independent_active_publications=True),planning=_tool_planning(PlanningToolRole.OPERATION,description,
            'Bind anchor and partner H5ADs with X_epizoo from the same joint checkpoint and token space.', capability_ids=('embedding_analysis',)),
        semantic_planning=SemanticToolSpec(consumer_ports=tuple(ports),producer_ports=(output,)))


def evaluation_plots():
    return dict(plot=arg((bool,), 'Draw applicable figures (default true). False returns numbers and tables only.', scientific_parameter=True),
                plot_umap=arg((bool,), 'Include available UMAP comparisons when plotting (default true).', scientific_parameter=True),
                umap_seed=arg((int,), 'Random seed for new layouts only.', scientific_parameter=True))


def integration_evaluation_spec():
    from agent.tools.analysis import integration_evaluation as ev
    pub = ev.publication
    required = dict(
        input_path=arg((str, Path), 'Integrated reference H5AD or saved comparison with the selected embeddings.',
                       source=Source.REQUEST_INPUT_OR_UPSTREAM_RESULT, artifacts=(Artifact.RAW_SCATAC,)),
        output_dir=arg((str, Path), 'Managed evaluation output directory.'),
        metrics=arg((str, list, tuple), 'Requested integration scores.',
                    scientific_parameter=True, conversational_exact_string=True,
                    operand_message='preparation.integrationMetrics', selection_options=ev.METRICS))
    exact = dict(scientific_parameter=True, conversational_exact_string=True)
    optional = dict(
        **evaluation_plots(),
        representations=arg((str, list, tuple), 'Named embeddings. Default integrated. Reuse stored PCA before fitting.',
                            **exact, operand_message='preparation.integrationRepresentations', selection_options=tuple(ev.KEYS)),
        use_rep=arg((str,), 'Exact existing obsm embedding slot instead of named representations.', **exact),
        neighbors_key=arg((str,), 'Reuse the selected Scanpy graph for Leiden on its recorded embedding.', **exact),
        batch_label=arg((str,), 'Batch field for mixing scores. Defaults to the recorded reference batch.',
                        observation_source='dataset', **exact),
        label_key=arg((str,), 'Biological annotation for clustering agreement or stratified kBET.',
                      operand_message='preparation.referenceAnnotationField', observation_source='dataset', **exact),
        resolution=arg((float, int), 'Fixed Leiden resolution (default 1.0).', scientific_parameter=True),
        target_cluster_count=arg((int,), 'Explicit independent target for the reference Leiden resolution scan.',
                                 minimum=1, scientific_parameter=True),
        seed=arg((int,), 'Scanpy seed. Defaults to the recorded reference seed.', scientific_parameter=True))
    ports = (Consumer('dataset', (member('dataset', 'input_path'),), True,
                      request_sources=(request('input_path', rm('dataset', 'input_path')),),
                      accepted_upstream_types=('native_matrix_h5ad.v1','cell_embedding_h5ad.v1','scatac_matrix_h5ad.v1','raw_scatac_dataset.v1')),
             *(scalar(k, required=k in required) for k in ('output_dir', 'metrics', *optional)))
    outputs = (Producer('evaluation', ev.CONTRACT, (member('path', 'manifest_path'), member('sha256', 'manifest_sha256')),
                        publication_output_field='metrics_path'),
               Producer('dataset', 'native_matrix_h5ad.v1', (member('dataset', 'analysis_path'),
                        member('sha256', 'analysis_sha256')), lineage_from_port='dataset'))
    return ToolSpec(name=ev.TOOL, function=ev.evaluate_reference_integration,
        required_arguments=required, optional_arguments=optional, preparation_owner=ev.prepare_operation,
        source_encodings={'dataset': ('h5ad',)}, source_input_types={'dataset': ('h5ad',)},
        scientific_contract=lambda _: ScientificContract(inputs={'dataset': {'format': 'h5ad'}},
            outputs={'dataset': {'format': 'h5ad', 'x': False}}, effects={'dataset_focus': 'preserve'}),
        scientific_delivery=delivery_spec(ev, 'scientific_native_result', figures=ev.FIGURES, h5ad_roles=('comparison.h5ad',),
            complete_output=('metrics_path', 'Reference integration evaluation')),
        result_contract=ResultContract(ev.TOOL, ev.RESULT_FIELDS, planning_fields={
            k: _planning_result('Integration comparison publication.', bindable=True)
            for k in ev.RESULT_FIELDS if k.endswith(('_path', '_sha256'))}),
        durable_hooks=DurableToolHooks(ev.execute, pub.recover), exception_classifier=classify,
        recovery_policy_version=pub.contract, scientific_authority=ScientificAuthorityHooks(kind=pub.kind,
            producer_ports=('evaluation', 'dataset'), describe=pub.describe, publication_record=pub.publication_record,
            reuse_result=pub.reuse_result, proof_metadata=pub.proof_metadata, independent_active_publications=True),
        planning=_tool_planning(PlanningToolRole.OPERATION,
            'Only on request evaluate or compare fixed EpiAgent RDI embeddings. Use a saved dataset, including initial on train_rdi_model or integrated on infer_reference_embeddings. For a new pretrained comparison set zero_shot on inference. Never repeat training for evaluation.',
            'Use metrics for requested analyses only. NMI, ARI, AMI and homogeneity compare Leiden clusters to label_key. Native scIB kBET needs label_key, iLISI needs only batches. Reuse a selected neighbors_key for Leiden.',
            'Evaluation draws scores and available independent UMAPs by default. Set plot or plot_umap false to disable. For ordinary PCA or Leiden use native analysis. For an existing fixed partition use evaluate_cell_clustering.'),
        semantic_planning=SemanticToolSpec(consumer_ports=ports, producer_ports=outputs))


def evaluation_spec():
    from agent.tools.analysis import prediction_evaluation as ev
    from agent.tools.analysis.annotation_evaluation import MODES
    from agent.tools.analysis.categorical import QDM_METHODS
    required = dict(output_dir=arg((str,Path),'Managed evaluation output directory.'),
        evaluation=arg((str,), 'Evaluate or summarize fixed predictions, or analyze ordered label correspondence.',
                       choices=('classification','label_correspondence','imputation','perturbation_response',
                                'class_probability','imputation_distribution','response_summary'),scientific_parameter=True,conversational_choice=True,planner_choice=True))
    ports = []
    inputs = {}
    for port, key in [('predictions','input_path'),('reference','reference_path')]:
        inputs[key] = arg((str,Path),'Selected '+port+' H5AD or, for classification, a cell-ID label table.',
                          waiting_on=('input_path',) if port == 'reference' else (),
                          source=Source.REQUEST_INPUT_OR_UPSTREAM_RESULT, artifacts=(Artifact.RAW_SCATAC,))
        ports.append(Consumer(port,(member('dataset',key),),port == 'predictions',
            request_sources=(request(key,rm('dataset',key)),),
            accepted_upstream_types=('native_matrix_h5ad.v1', 'raw_scatac_dataset.v1', 'scatac_matrix_h5ad.v1',
                                     'hierarchical_annotation_h5ad.v1', 'cell_annotation.v1', 'cell_embedding_h5ad.v1'),
            upstream_member_names=(('cell_annotation.v1', 'dataset', 'annotation'),)))
    required['input_path'] = inputs['input_path']
    optional = dict(reference_path=inputs['reference_path'],
        reference_label=arg((str,), 'Measured labels or OSP stimulation condition column. For PT, select the column containing the control and single-gene perturbation labels.',
                           operand_message='preparation.referenceAnnotationField', scientific_parameter=True, conversational_exact_string=True, observation_source='reference',
                           provenance=PlanningProvenanceRole.REFERENCE),
        probability_slot=arg((str,), 'Exact obsm probability matrix for a maximum class probability histogram.',
                             scientific_parameter=True, conversational_exact_string=True),
        query_role=arg((str,), 'Evaluate transferred labels on this query population with usable original annotations.',
                       choices=('anchor','partner'), scientific_parameter=True, conversational_choice=True),
        label_correspondence=arg((dict,), 'Exact predicted-to-reference label mapping for the selected query role.',
                                 scientific_parameter=True, conversational_json_object=True),
        prediction_method=arg((str,), 'Optional published prediction role when the exact prediction_label is unknown.',
            choices=QDM_METHODS, scientific_parameter=True, planner_choice=True),
        prediction_label=arg((str,), 'Predicted cell type names or PT target gene column (PT default target_gene).',
                            operand_message='preparation.predictionField', scientific_parameter=True, conversational_exact_string=True, observation_source='predictions'),
        reference_model_resource_id=arg((str,), 'Optional exact declaration of measured preprocessing. Use the prediction’s preprocessing provenance by default.',
                                        scientific_parameter=True,conversational_exact_string=True))
    optional.update(**evaluation_plots(),
        use_rep=arg((str,), 'Existing label comparison embedding slot.', scientific_parameter=True, conversational_exact_string=True),
        neighbors_key=arg((str,), 'Existing Scanpy graph for label comparison.', scientific_parameter=True, conversational_exact_string=True),
        reference_matrix_semantics=arg((str,), 'Measurement of X in the evaluation reference.',
        choices=(*owner.MEASUREMENTS, 'native_tfidf'), scientific_parameter=True, conversational_choice=True),
        reference_assembly=arg((str,), 'Assembly of the measured reference.', choices=('hg38', 'mm10'),
        scientific_parameter=True, conversational_choice=True),
        control_label=arg((str,), 'Exact measured control or resting label for population evaluation.',
        category_field='reference_label', operand_message='preparation.controlCategory',
        scientific_parameter=True, conversational_exact_string=True),
        stimulated_label=arg((str,), 'Exact measured stimulated label for OSP evaluation.',
            category_field='reference_label', operand_message='preparation.stimulatedCategory',
            scientific_parameter=True, conversational_exact_string=True),
        ot_max_iterations=arg((int,), 'OSP evaluation only. Maximum POT iterations for Wasserstein distance, default 2000000.',
            minimum=1, scientific_parameter=True, operand_message='preparation.otMaxIterations'),
        context_column=arg((str,), 'Shared observation column identifying matched experimental contexts in both PT inputs.', operand_message='preparation.contextField',
        scientific_parameter=True, conversational_exact_string=True, observation_source='reference'))
    optional.update(classification_mode=arg((str,), 'Original label metrics by default. Standardized adds verified identities. Hierarchical also adds directional CL relationships.',
                        choices=MODES, scientific_parameter=True, conversational_choice=True, planner_choice=True),
        label_mappings=arg((dict,), 'Researcher-confirmed exact label equivalences scoped to evaluation, keyed by prediction or reference.',
                           scientific_parameter=True, conversational_json_object=True),
        incompatible_pairs=arg((dict,), 'Researcher-supplied incompatibility evidence for this hierarchical evaluation; maps exact prediction labels to exact reference labels.',
                               scientific_parameter=True, conversational_json_object=True),
        label_stages=arg((str,list,tuple), 'Ordered exact observation fields for label correspondence. Use an unqualified field on the primary H5AD, reference.field on the selected reference H5AD, or source.N:field on a captured H5AD.',
                         scientific_parameter=True, conversational_exact_string=True),
        stage_sources=arg((Mapping,), 'Exact file identities for selected captured stages.'),
        umap_slot=arg((str,), 'Exact existing UMAP coordinate slot. Defaults to X_umap.',
                      scientific_parameter=True, conversational_exact_string=True),
        coordinates_path=arg((str,Path), 'Shared UMAP for aligned labels or a saved states.h5ad for this exact response prediction.',
                             source=Source.REQUEST_INPUT_OR_UPSTREAM_RESULT, artifacts=(Artifact.RAW_SCATAC,)))
    ports.append(Consumer('coordinates', (member('dataset', 'coordinates_path'),), False,
        request_sources=(request('coordinates_path', rm('dataset', 'coordinates_path')),),
        accepted_upstream_types=('native_matrix_h5ad.v1', 'hierarchical_annotation_h5ad.v1', 'cell_embedding_h5ad.v1')))
    for side in ('prediction', 'reference'):
        for field, description in (
                ('cell_id_column', 'Exact cell identifier column in a selected external label table.'),
                ('status_column', 'Explicit annotation status field when it records abstention.')):
            purpose = {'prediction': 'preparation.predictionCellId', 'reference': 'preparation.referenceCellId'}
            optional[side + '_' + field] = arg((str,), description, scientific_parameter=True,
                operand_message=purpose[side] if field == 'cell_id_column' else None, conversational_exact_string=True)
        for field, description in (
                ('abstentions', 'Explicit categorical labels declared as abstentions for this operand.'),
                ('abstention_statuses', 'Exact values of the selected status field that indicate abstention.')):
            optional[side + '_' + field] = arg((str,list,tuple), description,
                scientific_parameter=True, conversational_exact_string=True)
    ports.extend(scalar(k,required=k in required) for k in ('output_dir','evaluation',*optional)
                 if k not in ('reference_path', 'coordinates_path', 'stage_sources'))
    pub = ev.publication
    output = Producer('evaluation',ev.CONTRACT,(member('path','manifest_path'),member('sha256','manifest_sha256')))
    return ToolSpec(name=ev.TOOL,function=ev.evaluate_cell_predictions,required_arguments=required,optional_arguments=optional,
        preparation_owner=ev.prepare_operation, application_inputs=frozenset(('reference_path', 'reference_matrix_semantics', 'reference_model_resource_id', 'stage_sources', 'ot_max_iterations', 'reference_label', 'control_label', 'stimulated_label', 'reference_assembly')),
        scientific_contract=lambda args: ScientificContract(effects={'dataset_focus': 'preserve'}) if args.get('evaluation') in ('classification', 'class_probability')
            else ScientificContract(inputs={k: {'format': 'h5ad'} for k in ('predictions', 'reference')},
                                    effects={'dataset_focus': 'preserve'},
                                    parameters={'required_ports': ('label_stages',) if args.get('evaluation') == 'label_correspondence' else ()})
            if args.get('evaluation') in ('label_correspondence','response_summary')
            else ScientificContract(inputs={k: {'format': 'h5ad'} for k in ('predictions', 'reference')},
                                    effects={'dataset_focus': 'preserve'} if args.get('evaluation') in ('imputation','imputation_distribution') else {},
                                    selection={'source_producers': {'predictions': (owner.IMPUTE,)
                                        if args.get('evaluation') in ('imputation','imputation_distribution') else _RESPONSE_PRODUCERS}},
                                    parameters={'required_ports': ('reference',),
                                                'reference_lineage': {'reference': 'predictions'}}),
        source_encodings={'predictions': ('h5ad','csv','tsv'), 'reference': ('h5ad','csv','tsv'), 'coordinates': ('h5ad',)},
        source_input_types={'predictions': ('h5ad','attachment'), 'reference': ('h5ad','attachment'), 'coordinates': ('h5ad',)},
        scientific_delivery=delivery_spec(ev, 'scientific_native_result', figures=ev.FIGURES,
            h5ad_roles=('layout.h5ad', 'states.h5ad'),
            tables=tuple((prefix + role, 'tsv') for prefix in ('', 'standardized-')
                         for role in ev.CLASSIFICATION_TABLES) + (('probability.tsv','tsv'), ('signal-distributions.tsv','tsv'),
                         ('means.tsv.gz','tsv.gz'), ('change-summary.tsv','tsv'), ('largest-changes.tsv','tsv'), ('sankey.tsv', 'tsv'), ('osp-means.tsv.gz','tsv.gz'), ('da_ccres.tsv.gz', 'tsv.gz'), ('pt-comparisons.tsv', 'tsv'), ('pt-da.tsv.gz', 'tsv.gz'))),
        result_contract=ResultContract(ev.TOOL,ev.RESULT_FIELDS,planning_fields={k:_planning_result('Fixed prediction evaluation.',
            bindable=True) for k in ('metrics_path','metrics_sha256','manifest_path','manifest_sha256')}),
        durable_hooks=DurableToolHooks(ev.execute,pub.recover),exception_classifier=classify,recovery_policy_version=pub.contract,
        scientific_authority=ScientificAuthorityHooks(kind=pub.kind,producer_ports=('evaluation',),describe=pub.describe,
            publication_record=pub.publication_record,reuse_result=pub.reuse_result,proof_metadata=pub.proof_metadata,
            independent_active_publications=True),
        planning=_tool_planning(PlanningToolRole.OPERATION,'Evaluate fixed cell annotations from any method, imputation, OSP stimulation or PT single-gene perturbation response predictions against measured reference data.',
            'Classification uses exact cell IDs and observation fields or external label tables. If the reference labels are in the prediction H5AD, a separate reference source is optional. Published annotation fields can resolve in Preparation.',
            'Prefer exact prediction_label and reference_label fields. If only a neighbor method is specified, use the registered prediction_method role L2 or cosine. For both use two steps on the same mapping. Only an independent query reference can assess accuracy.',
            'For cross-species transfer evaluate one query_role at a time on the joint H5AD with prediction_label epizoo_prediction and an original reference_label. Optional flat label_correspondence applies to this direction.',
            'Use class_probability for a maximum probability histogram, imputation_distribution for aligned measured and reconstructed histograms, or response_summary for predicted PT or OSP means. Supply the original measured input to response_summary for change tables and plots. These descriptive views require no performance assessment.',
            'Classification delivers confusion matrices, per-class metrics, composition, Sankey and a shared UMAP when coordinates, graph or an embedding are available. Set plot or plot_umap false to disable.',
            'Use label_correspondence with ordered label_stages to compare categorical stages aligned by cell IDs independently of classification metrics.',
            'Imputation assessment produces native Pearson correlations for fixed reconstructed and measured cell profiles and cCREs. It selects the exact original measured source when available. Cell-type labels are optional and add a comparison to measured cell-type means. Keep PCA and clustering independent.',
            'Use perturbation_response for fixed OSP or PT predictions. OSP uses pooled measured resting and stimulated populations, fitted mean and change R², direction accuracy and Wasserstein distance. Use project_response_umap separately to include measured outcome embeddings. Reuse the original mixed Query contrast unless a different measured reference is selected.',
            'For PT, match cCREs and experimental populations by target and context. Compare mean signals and direction accuracy without paired cells. For classification and imputation align individual cells.'),
        semantic_planning=SemanticToolSpec(consumer_ports=tuple(ports),producer_ports=(output,)))
