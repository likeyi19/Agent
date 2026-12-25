"""Semantic ports for sequence input, accessibility models and prediction evidence."""
from pathlib import Path
from agent.tools.analysis import epizoo_sequence as seq, sequence_prediction as owner
from agent.tools.analysis.epizoo_sequence_inputs import RAW_PEAK_MEASUREMENTS
from functools import partial


def classify(exception):
    from .registry import ErrorClassification
    from agent.schemas import ErrorCategory
    from agent.schemas.verification_authority import AuthorityError
    if isinstance(exception, AuthorityError):
        return ErrorClassification(ErrorCategory.VERIFICATION_ERROR, 'SEQUENCE_PUBLICATION_INVALID')
    if isinstance(exception, (ValueError, FileNotFoundError)):
        return ErrorClassification(ErrorCategory.USER_INPUT_ERROR, 'SEQUENCE_INPUT_INVALID')
    return ErrorClassification(ErrorCategory.TOOL_EXECUTION_ERROR, 'SEQUENCE_EXECUTION_FAILED')


def tool_specs():
    from .registry import (ToolSpec, ResultContract, DurableToolHooks, ScientificAuthorityHooks,
        ArtifactSemanticKind as A, PlanningToolRole, PlanningSourceEligibility as S,
        SemanticToolSpec, SemanticConsumerPortSpec as Consumer, SemanticProducerPortSpec as Producer,
        _planning_argument as argument, _planning_result, _tool_planning,
        _semantic_member as member, _semantic_argument_port as scalar)

    def bundle(port, prefix, artifact, required=False, upstream=()):
        args = {prefix+'_path':argument((str, Path), 'Exact captured scientific source or explicitly selected accepted output.',
                                      artifacts=(artifact,), source=S.REQUEST_INPUT_OR_UPSTREAM_RESULT),
                prefix+'_sha256':argument((str,), 'Exact source digest, bound by Agent.', source=S.REQUEST_INPUT_OR_UPSTREAM_RESULT)}
        source = Consumer.supplied(port, (member('path', prefix+'_path'),member('sha256',prefix+'_sha256')), required,
            accepted_upstream_types=upstream)
        return args, source

    def exact(description):
        return argument((str,), description, scientific_parameter=True, conversational_exact_string=True)

    def number(types, description, minimum=0):
        return argument(types, description, scientific_parameter=True, minimum=minimum)

    def listed(description):
        return argument((str, list, tuple), description + ' Exact comma-separated values or a structured list.',
                        scientific_parameter=True, conversational_exact_string=True)

    model, model_port = bundle('sequence_model', 'sequence_model', A.EPIZOO_CHECKPOINT,
                               upstream=(seq.MODEL_TYPE,))
    library_model = dict(sequence_model_resource=exact('Exact installed complete EpiZooSeq model name or ID.'))
    run_options = dict(
        batch_size=number((int,), 'Native DataLoader batch size.', minimum=1),
        max_tokens=number((int,), 'Maximum tokenizer tokens, including special tokens.', minimum=2),
        device=exact('Native torch device; omit to follow the available runtime.'))
    sequences, source = bundle('sequences','sequence',A.DNA_SEQUENCES,upstream=('dna_sequences.v1',))
    optional = dict(sequences)
    for name, description in (
        ('sequence', 'One DNA sequence quoted exactly from the researcher utterance. Never invent, truncate or rewrite bases; no upload is needed. Model-specific normalization belongs to the scientific owner.'),
        ('condition', 'One exact DHS64 biosample or EpiZooSeq model group. Omit for the complete ordered output axis.'),
        ('assembly', 'Explicit assembly of BED coordinates, matching a qualified library genome. Not required for supplied DNA/FASTA.')):
        optional[name] = argument((str,), description, scientific_parameter=True, conversational_exact_string=True)
    optional['head'] = argument((str,), 'Omit for continuous transformed DNase signal. Binary is the distinct sigmoid peak-call task, not enhancer functionality.',
        choices=('continuous','binary'), scientific_parameter=True, conversational_choice=True)
    optional['sequence_index'] = argument((int,), 'Select one 1-based candidate from the exact source sequence order. Omit to consume all records.', scientific_parameter=True)
    optional.update(model, **library_model, **run_options,
        method=argument((str,), 'Select native DHS64 (default) or a trained EpiZooSeq model.',
                        choices=('dhs64', 'epizooseq'), scientific_parameter=True, planner_choice=True),
        species=exact('Species providing queried DNA, independent of the model cell context.'),
        genome_resource=exact('Exact installed genome resource for the selected assembly.'),
        groups=listed('Exact ordered subset of the trained model group names.'),
        region=exact('Exact zero-based half-open chrom:start-end interval for the aggregated native genomic track.'),
        window_size=number((int,), 'Size of each centered sequence window in bases. Native default 2114.', minimum=1),
        step_size=number((int,), 'Distance between window centers in bases. Native default 100.', minimum=1),
        coverage_radius=number((int,), 'Window contribution radius in bases. Native default is floor(window size / 4).'),
        plot=argument((bool,), 'Draw the score heatmap or genomic track only when requested.', scientific_parameter=True),
        use_amp=argument((bool,), 'Native automatic mixed precision for EpiZooSeq.', operand_message='preparation.useAmp', scientific_parameter=True))
    output = argument((str,Path), 'Managed result destination.')

    def spec(name, function, required, optional, fields, ports, producers, kind, execute, description, notes, policy=owner.POLICY, source_input_types=None, source_encodings=None, preparation_owner=None, application_inputs=frozenset(), *, scientific_contract, products=None):
        from agent.tools.analysis import sequence_attribution, regulatory_motifs
        from agent.tools.analysis import sequence_optimization, sequence_generation
        if name in (sequence_optimization.TOOL,sequence_generation.TOOL):
            from .model_inputs import model_inputs
            optional = dict(optional)
            extension = 'h5' if name == sequence_optimization.TOOL else 'safetensors'
            files = model_inputs(optional,ports,labels='Conditions in model index order.',weights=(extension,))
            source_encodings = {**(source_encodings or {}),**files}
            source_input_types = {**(source_input_types or {}),**dict.fromkeys(files,('attachment',))}
        if name in (seq.TRAIN, owner.TOOL, sequence_attribution.TOOL):
            from .model_inputs import model_inputs
            optional = dict(optional, model_measurement=exact('Measurement predicted by the supplied sequence model.'))
            ports.append(scalar('model_measurement',required=False))
            files = model_inputs(optional,ports,labels='Group names in embedding order.',
                                 weights=('pt','pth','bin','zip','h5') if name == owner.TOOL else ('pt','pth','bin','zip'),group_embeddings=('npy',),
                                 **({'seam_weights':('pt','pth','bin')} if name == seq.TRAIN else {}))
            source_encodings = {**source_encodings,**files}
            source_input_types = {**source_input_types,**dict.fromkeys(files,('attachment',))}
        result_artifact = (A.SCATAC_REGULATORY_REGIONS if kind == 'scatac_regulatory_sequences' else
                           A.SEQUENCE_GENERATION if kind == 'regulatory_sequence_generation' else
                           A.SEQUENCE_ATTRIBUTION if kind == sequence_attribution.KIND else
                           A.REGULATORY_MOTIF_ANNOTATION if kind == regulatory_motifs.KIND else
                           A.EPIZOO_CHECKPOINT if kind == seq.TRAIN_KIND else A.SEQUENCE_PREDICTIONS)
        from agent.tools.analysis.cell_representation import training_parameters, unchanged_training_default
        return ToolSpec(confirm_parameters=training_parameters if name == seq.TRAIN else None,
                        confirmed_default=unchanged_training_default if name == seq.TRAIN else None,
                        additional_products=products or {}, scientific_contract=scientific_contract, application_inputs=application_inputs, preparation_owner=preparation_owner, source_encodings=source_encodings, source_input_types=source_input_types or {}, name=name, function=function, required_arguments=required, optional_arguments=optional,
            result_contract=ResultContract('RegulatorySequenceResult', fields,
                planning_fields={k:_planning_result('Exact sequence publication and model-specific scientific result.',
                    bindable=True, artifact=A.DNA_SEQUENCES if k.startswith('sequences_') else result_artifact)
                    for k in fields if k.endswith(('_path','_sha256'))}),
            durable_hooks=DurableToolHooks(execute,owner.recover), exception_classifier=classify,
            recovery_policy_version=policy,
            scientific_authority=ScientificAuthorityHooks(kind=kind, producer_ports=tuple(p.name for p in producers),
                describe=owner.describe, publication_record=owner.publication_record,
                reuse_result=owner.reuse_result, proof_metadata=owner.proof_metadata),
            planning=_tool_planning(PlanningToolRole.OPERATION,description,*notes),
            semantic_planning=SemanticToolSpec(consumer_ports=tuple(ports),producer_ports=tuple(producers)))

    predict = spec(owner.TOOL, owner.predict_regulatory_sequences, {'output_dir':output}, optional,
        seq.PREDICT_FIELDS, [source, model_port, scalar('output_dir',required=True),
            *(scalar(k,required=False) for k in optional if k not in sequences and k not in model)],
        [Producer('sequences','dna_sequences.v1',(member('path','sequences_path'),member('sha256','sequences_sha256'))),
         Producer('predictions','regulatory_predictions.v1',(member('path','manifest_path'),member('sha256','manifest_sha256')))],
        owner.KIND, owner.execute, 'Predict regulatory DNA accessibility with native DHS64 or a selected trained EpiZooSeq model.',
        ('DHS64 uses released human DNase models, uppercase ACGT, 1–500 bases and native trailing zero padding. Continuous predictions are fold means; binary peak calls are a separate head.',
         'EpiZooSeq returns nonnegative continuous accessibility for its fixed cell groups. Reuse a trained model and preserve the tokenizer limit in tokens. Supply DNA, FASTA or BED for discrete scores. A genomic interval invokes bidirectional native aggregation. Omit window size, step and radius to use their native defaults. Admit these settings as numeric declarations only if explicitly given. The DNA species can differ from the model cell context.',
         'EpiZooSeq plot defaults to false. Prediction needs no observations. Use evaluate_regulatory_predictions independently with compatible measurements.'),
        products={'scores': 'scores_path'}, scientific_contract=owner.prediction_contract, preparation_owner=owner.prepare_operation,
        application_inputs=frozenset({'assembly', 'species'}),
        source_input_types={'sequences':('fasta','attachment','h5ad')}, source_encodings={'sequences':('fasta','bed')})

    prediction, prior = bundle('predictions','prediction_manifest',A.SEQUENCE_PREDICTIONS,True,('regulatory_predictions.v1',))
    observed, truth = bundle('observations','observations',A.SEQUENCE_OBSERVATIONS,True)
    evaluation_options = {field: exact(description) for field, description in (
        ('observed_assembly', 'Exact assembly of observed coordinates. Omit when recorded in the observed H5AD.'),
        ('observed_measurement', 'Exact signal measurement for a BigWig or when absent from the observed table. Use the stored measurement when available.'),
        ('observed_group', 'One actual trained model group corresponding to an observed genomic track.'),
        ('observed_group_key', 'Actual field identifying observed H5AD groups. Omit to use its index.'),
        ('observed_peak_set_key', 'Optional field identifying peak sets in the observed H5AD.'),
        ('observed_coordinate_system', 'The observed H5AD coordinate convention.'))}
    evaluation_options['plot'] = argument((bool,), 'Draw evaluation figures (default true).', scientific_parameter=True)
    evaluate = spec(owner.EVALUATE, owner.evaluate_regulatory_predictions,
        dict(prediction, **observed, output_dir=output), evaluation_options, owner.EVAL_FIELDS,
        [prior, truth, scalar('output_dir',required=True),
         *(scalar(k,required=False) for k in evaluation_options)],
        [Producer('evaluation','regulatory_prediction_evaluation.v1',(member('path','manifest_path'),member('sha256','manifest_sha256')))],
        owner.EVAL_KIND, owner.execute_evaluation, 'Evaluate accepted regulatory predictions against measured accessibility with exact sequence and group correspondence.',
        ('Reuse accepted predictions without inference. For DHS64 use an identified DNase TSV and the actual continuous or binary measurement.',
         'EpiZooSeq uses group-by-region H5AD or identified TSV for window/peak PCC. For accepted genomic tracks, use a base-position TSV or BigWig with the exact assembly, observed signal and matching group. Track Pearson uses log1p on matched positions.'),
        products={'metrics': 'metrics_path'}, scientific_contract=owner.evaluation_contract, source_input_types={'observations':('attachment','h5ad')},
        source_encodings={'observations':('tsv','h5ad','bw','bigwig')})

    measured = dict(input_path=argument((str,Path), 'Original measured scATAC count H5AD.',
                                  artifacts=(A.RAW_SCATAC,), source=S.REQUEST_INPUT_OR_UPSTREAM_RESULT))
    measured_port = Consumer.supplied('dataset', (member('dataset','input_path'),), False,
        accepted_upstream_types=('raw_scatac_dataset.v1','native_matrix_h5ad.v1',
                                 'scatac_matrix_h5ad.v1','hierarchical_annotation_h5ad.v1'))
    accessibility, accessibility_port = bundle('accessibility','accessibility',A.SEQUENCE_OBSERVATIONS)
    specialization, specialization_port = bundle('specialization','specialization',A.SEQUENCE_OBSERVATIONS)
    embedding = dict(embedding_path=argument((str,Path),'EpiZoo H5AD with X_epizoo, exact cell IDs and matching groups.',
                                  artifacts=(A.CELL_EMBEDDING,), source=S.REQUEST_INPUT_OR_UPSTREAM_RESULT))
    embedding_port = Consumer.supplied('embedding', (member('dataset','embedding_path'),), False,
                             accepted_upstream_types=('cell_embedding_h5ad.v1',))
    from agent.tools.analysis import cell_representation as rep
    representation, representation_port = bundle('representation_model','representation_trained_model',
        A.EPIZOO_CHECKPOINT, upstream=tuple(rep.OWNERS[k].CONTRACT for k in (*rep.model_sources(rep.EMBED), *rep.species_models.MODELS)))
    train_options = dict(measured, **accessibility, **specialization, **embedding, **model, **library_model,
                         **representation, **run_options)
    train_options.update({key: exact(description) for key, description in (
        ('group_key','Actual cell observation field shared by the embedding and peak-count branches.'),
        ('accessibility_group_key','Prepared matrix group identity field; default is observation index.'),
        ('measurement','Exact prepared signal measurement. Ordinary peak counts use pseudobulk CPM.'),
        ('matrix_semantics','Actual source matrix measurement, such as peak_counts for ordinary scATAC.'),
        ('count_slot','Measured matrix slot, X by default, or a named count layer.'),
        ('species','Species of cells supplying EpiZoo embeddings.'),
        ('assembly','Genome assembly of the accessibility peak axis.'),
        ('representation_assembly','Assembly of the cell source when using separate group-level accessibility targets.'),
        ('sequence_species','Species providing the training region reference DNA, if explicitly declared.'),
        ('coordinate_system','Region coordinate convention; defaults to zero_based_half_open.'),
        ('feature_chrom_key','Explicit chromosome column.'), ('feature_start_key','Explicit start column.'),
        ('feature_end_key','Explicit end column.'), ('split_key','Actual split annotation field; defaults to split.'),
        ('specialization_key','Feature annotation selecting group-specific training peaks.'),
        ('seam_resource','Exact qualified pretrained SEAM name or ID.'),
        ('representation_model_resource_id','Optional explicit override. Omit for the applicable installed official EpiZoo model. Do not request an identifier for the default.'),
        ('representation_device','Device for the representation branch; default uses CUDA for native EpiZoo.'),
        ('representation_model_dtype','Explicit official EpiZoo model weight precision: float32 or float16.'))})
    train_options['matrix_semantics'] = argument((str,), 'Declare the source matrix measurement. Ordinary inputs use raw peak_counts.',
        choices=RAW_PEAK_MEASUREMENTS, scientific_parameter=True, conversational_choice=True)
    train_options.update({key: listed(description) for key, description in (
        ('groups','Exact ordered groups participating in both branches.'),
        ('validation_chromosomes','Chromosomes assigned to validation.'),
        ('test_chromosomes','Chromosomes assigned to test.'),
        ('region_ids','Exact ordered subset of measured regions after calculating the full count denominator.'))})
    train_options.update({key: number((int,), description, minimum=minimum) for key, description, minimum in (
        ('epochs','Standard native training epochs; default 20.',1), ('warmup_epochs','Frozen SEAM epochs; default 1 for SEAM or 0 for a trained predictor.',0),
        ('specialization_epochs','Additional native training epochs for the explicitly selected peaks.',1),
        ('seed','Native random seed.',0), ('representation_batch_size','EpiZoo embedding batch size.',1),
        ('representation_max_length','EpiZoo cell sentence limit in tokens.',2))})
    train_options.update({key: number((int,float), description) for key, description in (
        ('lr_head_warmup','Head warm-up learning rate; default 1e-4.'), ('lr_head','Head learning rate; default 1e-4.'),
        ('lr_backbone','Joint SEAM learning rate; default 1e-5.'))})
    train_options.update(
        genome_resource=optional['genome_resource'],
        split_mode=argument((str,), 'Use provided annotations, named held-out chromosomes, or explicitly use all regions.',
            choices=('annotated','chromosome','all'), scientific_parameter=True, conversational_choice=True),
        coordinate_source=argument((str,), 'Choose explicit feature names or coordinate columns.',
            choices=('feature_names','var_columns'), scientific_parameter=True, conversational_choice=True),
        specialization_value=argument((str, int, float, bool), 'Exact selected specialization annotation value.',
                                      scientific_parameter=True),
        normalize_peaks=argument((bool,), 'Explicitly request native CREsted peak normalization.', operand_message='preparation.normalizePeaks', scientific_parameter=True),
        shuffle=argument((bool,), 'Shuffle training samples in the native DataLoader.', operand_message='preparation.shuffle', scientific_parameter=True),
        training_options=argument((dict,), 'Explicit advanced EpiZooSeqTrainConfig fields.',
                                  scientific_parameter=True, conversational_json_object=True))
    bound = set(measured) | set(accessibility) | set(specialization) | set(embedding) | set(model) | set(representation)
    training = spec(seq.TRAIN, seq.train_regulatory_sequence_model, {'output_dir':output}, train_options,
        seq.TRAIN_FIELDS, [measured_port, accessibility_port, specialization_port, embedding_port, model_port, representation_port,
                           scalar('output_dir',required=True),
                           *(scalar(k,required=False) for k in train_options if k not in bound)],
        [Producer('model',seq.MODEL_TYPE,(member('path','manifest_path'),member('sha256','manifest_sha256')))],
        seq.TRAIN_KIND, partial(seq.execute, seq.TRAIN_KIND),
        'Train native EpiZooSeq to predict continuous group-level accessibility from regulatory DNA.',
        ('Use a supplied or accepted EpiZoo embedding or extract from the original scATAC source. Omit the representation model resource ID for the installed official model. Use one observation field and group selection for both branches.',
         'Use measured group-level targets as supplied, or sparse pseudobulk peak counts normalized to CPM before region splits. Use exact reference DNA. Holdouts come from existing annotations or declared chromosomes. Train on all only if requested.',
         'Start from selected SEAM weights or a compatible EpiZooSeq model with fixed groups. Optional specialization uses selected training peaks. The reusable output includes the fixed group embeddings and checkpoint.'),
        scientific_contract=seq.training_contract, preparation_owner=seq.prepare_training,
        application_inputs=frozenset({'assembly','species','representation_assembly','representation_model_resource_id','max_tokens'}),
        source_input_types={'dataset':('h5ad',), 'embedding':('h5ad',), 'accessibility':('h5ad',), 'specialization':('h5ad',)},
        source_encodings={'dataset':('h5ad',), 'embedding':('h5ad',), 'accessibility':('h5ad',), 'specialization':('h5ad',)})
    from agent.tools.analysis import sequence_optimization as design
    options = dict(sequences)
    options['sequence_index'] = optional['sequence_index']
    for key, description in (
        ('sequence', 'Exact researcher-supplied DNA, 2,114 real A/C/G/T bases. No fabricated flanks, truncation or padding.'),
        ('assembly', 'Explicit assembly for BED coordinates and qualified human genome; not required for FASTA or direct DNA.'),
        ('comparison_conditions', 'Comma-separated exact DeepPBMC condition names quoted from user intent. Omit to penalize increases in all six non-target conditions. This does not bound absolute changes.'),
        ('protected_regions', 'User-specified protected 0-based half-open sequence intervals in start:end,start:end notation. Unchanged positions are verified in the returned DNA.')):
        options[key] = argument((str,),description,scientific_parameter=True,conversational_exact_string=True)
    for key, types, description in (
        ('max_changes',(int,), 'Maximum final changed bases versus the starting sequence (1–100; default 5). Actual Hamming distance is verified, not inferred from iterations.'),
        ('iterations',(int,), 'Native substitution steps, at most max_changes; default max_changes. Native search can revisit positions and can worsen the objective.'),
        ('edit_start',(int,), 'First editable position, 0-based in supplied oriented DNA, default 0.'),
        ('edit_end',(int,), 'Exclusive end of editable interval, default 2114. No edits outside the interval.'),
        ('comparison_weight',(int,float), 'Nonnegative penalty for comparison-cell score increases, default 1. Native objective is target score minus one seventh weighted comparison scores; decreases improve it. Zero maximizes target alone.')):
        options[key] = argument(types,description,scientific_parameter=True)
    target = argument((str,), 'Exact supported DeepPBMC target condition from the selected model, required. Never substitute unsupported cell types.',scientific_parameter=True,conversational_exact_string=True)
    optimize = spec(design.TOOL,design.optimize_regulatory_sequences,dict(output_dir=output,condition=target),options,
        design.RESULT_FIELDS,[source,scalar('output_dir',required=True),scalar('condition',required=True),
            *(scalar(k,required=False) for k in options if k not in sequences)],
        [Producer('sequences','dna_sequences.v1',(member('path','sequences_path'),member('sha256','sequences_sha256'))),
         Producer('design','regulatory_sequence_design.v1',(member('path','manifest_path'),member('sha256','manifest_sha256')))],
        design.KIND,design.execute,'Optimize existing human regulatory DNA for a supported PBMC accessibility objective using native CREsted DeepPBMC in silico evolution.',
        ('No DHS64 prerequisite or score reuse. Supply direct DNA, ordinary FASTA, exact 2114-base BED3–6 with qualified human assembly, or explicitly selected accepted DNA sequences. No arbitrary cell conditions or gene-expression/enhancer-activity claims.',
         'One final candidate per starting sequence (up to 32 inputs); deterministic native search does not promise distinct alternatives. No de novo generation. Native weighted difference penalizes comparison increases, not absolute changes or hard score bounds. Clarify incompatible objectives.',
         'Return original and candidate scores under the same model, actual substitutions, constraints, native trajectory and reusable candidate sequences. Preserve explicit edit/protection coordinates and budget; do not invent user preferences. Biological improvement is unvalidated.'), products={'mutations': 'mutations_path', 'scores': 'scores_path'}, scientific_contract=design.scientific_contract, policy=design.POLICY, preparation_owner=design.prepare_operation, source_input_types={'sequences':('fasta','attachment','h5ad')}, source_encodings={'sequences':('fasta','bed')})
    from agent.tools.analysis import sequence_generation as generation
    generation_options = {
        'number_of_sequences': argument((int,), 'Requested number of synthetic candidates, 1–1000; default 20. Return exactly this count, retaining duplicates.', scientific_parameter=True),
        'seed': argument((int,), 'Explicit random seed, 0–4294967295. Omit for a freshly sampled recorded seed; batching and environment also affect reproducibility.', scientific_parameter=True),
        'guidance_scale': argument((int,float), 'Native nonnegative classifier-free guidance weight; default 1. Not predicted activity. Fixed pretrained 50-step schedule.', scientific_parameter=True),
    }
    generate = spec(generation.TOOL,generation.generate_regulatory_sequences,
        dict(output_dir=output,condition=argument((str,), 'Exact DNA-Diffusion condition from the selected model. No arbitrary tissue substitution.', scientific_parameter=True, conversational_exact_string=True)),
        generation_options,generation.RESULT_FIELDS,
        [scalar('output_dir',required=True),scalar('condition',required=True),*(scalar(k,required=False) for k in generation_options)],
        [Producer('sequences','dna_sequences.v1',(member('path','sequences_path'),member('sha256','sequences_sha256'))),
         Producer('generation','regulatory_sequence_generation.v1',(member('path','manifest_path'),member('sha256','manifest_sha256')))],
        generation.KIND,generation.execute,'Generate de novo 200-base synthetic regulatory DNA candidates using pretrained native DNA-Diffusion.',
        ('No DNA upload, scATAC input or genomic reference is required. Use the selected model. A new batch or changed supported condition is an independent generation request.',
         'Return exact count, GC, entropy, homopolymers, duplicates, pairwise Hamming diversity, model/condition/sampling provenance, FASTA and figure. These descriptors do not establish biological function or training-set novelty.',
         'Retain sequences and generation results for later comparison and reuse. Optional explicitly requested DHS64 prediction can consume these 200-base sequences with its own native 500-position padding and actual conditions. Never invent 2114-base context for DeepPBMC.'), products={'characteristics': 'characteristics_path'}, scientific_contract=generation.scientific_contract, policy=generation.POLICY, preparation_owner=generation.prepare_operation)
    from agent.tools.analysis import sequence_attribution as attribution, regulatory_motifs as motifs
    track_fields, track_port = bundle('track', 'track_manifest', A.SEQUENCE_PREDICTIONS,
                                      upstream=('regulatory_predictions.v1',))
    track_port = Consumer('track', track_port.members, False, accepted_upstream_types=track_port.accepted_upstream_types)
    attribution_scalars = {key: optional[key] for key in (
        'sequence', 'assembly', 'species', 'genome_resource', 'groups', 'max_tokens', 'device')}
    attribution_scalars.update(library_model,
        region=exact('Exact zero-based half-open genomic DNA interval chrom:start-end. Keep the supplied interval.'),
        strand=argument((str,), 'Orientation of an explicit genomic interval. Defaults to +.',
                        choices=('+', '-'), scientific_parameter=True, conversational_choice=True),
        sequence_ids=listed('Select explicitly named DNA records. Omit to offer records if available; use all only if requested.'),
        track_windows=listed('Select windows with explicit DNA orientation from an accepted continuous prediction.'),
        pairs=argument((dict,), 'Explicit independent sequence and group pairs. Ground each exact sequence and group label in its pair using the matching numbered members, or accept a literal object with a pairs list. Preserve only the requested pairs.',
                       scientific_parameter=True, conversational_json_object=True,
                       conversational_members=tuple((f'{key}_{index}', 'string')
                           for index in range(1, 17) for key in ('sequence', 'group'))),
        pair_mode=argument((str,), 'Use independent only for a request to choose distinct DNA record and group pairs. For multiple records across the same groups leave this omitted.',
                           choices=('independent',), scientific_parameter=True, planner_choice=True),
        pair_choices=listed('Exact combinations returned by the collection editor. Never invent these selections.'),
        crop=argument((dict,), 'Explicit display and motif-analysis crop on the full input DNA. Use start and end in a zero-based half-open interval.',
                      scientific_parameter=True, conversational_json_object=True,
                      conversational_members=(('start', 'number'), ('end', 'number'))),
        n_steps=number((int,), 'Captum integration steps. Native default 50.', minimum=2),
        smooth_sigma=number((float, int), 'Native Gaussian smoothing sigma. Default 1. Zero disables smoothing.'),
        internal_batch_size=number((int,), 'Captum interpolation steps per internal batch.', minimum=1))
    interpret = spec(attribution.TOOL, attribution.interpret_regulatory_sequences, {'output_dir':output},
        dict(sequences, **model, **track_fields, **attribution_scalars), attribution.FIELDS,
        [source, model_port, track_port, scalar('output_dir',required=True),
         *(scalar(key,required=False) for key in attribution_scalars)],
        [Producer('attribution', attribution.TYPE, (member('path','manifest_path'), member('sha256','manifest_sha256')))],
        attribution.KIND, attribution.execute,
        'Interpret exact oriented DNA with native EpiZooSeq signed nucleotide Integrated Gradients for selected model cell groups.',
        ('Reuse an accepted or installed trained EpiZooSeq model. No observed signal or training is needed. DNA species and model cell-context species are independent.',
         'Supply inline DNA, FASTA, BED, a declared genomic interval or the DNA output of an accepted discrete prediction, scATAC selection or generated or optimized sequence. For an accepted continuous track, select the exact oriented DNA windows through the track port.',
         'Use only declared sequence and group labels. Multiple selected records and groups form all combinations unless the researcher requests exact pairs. Leave unresolved choices to deterministic preparation. Crop controls the returned region while the full sequence is supplied to the model.',
         'To identify candidate motifs, compose annotate_regulatory_motifs with the attribution output in the same plan. Use existing attribution directly for new extract or Tomtom settings.'),
        products={'scores': 'scores_path'}, scientific_contract=attribution.scientific_contract, preparation_owner=attribution.prepare_operation,
        application_inputs=frozenset({'assembly', 'species'}),
        source_input_types={'sequences':('fasta','attachment')}, source_encodings={'sequences':('fasta','bed')})

    attr_fields, attr_port = bundle('attribution', 'attribution_manifest', A.SEQUENCE_ATTRIBUTION,
                                    upstream=(attribution.TYPE,))
    attr_port = Consumer('attribution', attr_port.members, False, accepted_upstream_types=attr_port.accepted_upstream_types)
    query_fields, query_port = bundle('motif_query', 'motif_query', A.DNA_MOTIFS)
    reference_fields, reference_port = bundle('motif_reference', 'motif_reference', A.DNA_MOTIFS)
    motif_scalars = dict(
        attribution_ids=listed('Exact attribution labels to annotate. Omit for all combinations in the exact selected publication, or use all when explicitly requested.'),
        attribution_scope=argument((str,), 'Offer actual attribution combinations if the researcher asks to choose them.',
            choices=('select',), scientific_parameter=True, planner_choice=True),
        motifs=listed('Exact independent motif DNA consensus strings using IUPAC.'),
        motif_collection=exact('Select an installed motif reference collection by exact name or identifier.'),
        species=optional['species'],
        top_k=number((int,), 'Native candidate count per sequence, group and direction. Default 5.', minimum=1),
        window_size=number((int,), 'Native candidate window setting in bases. Default 15.', minimum=1),
        mode=argument((str,), 'Positive (activator), negative (repressor), or both native modes separately.',
            choices=('activator','repressor','both'), scientific_parameter=True, conversational_choice=True),
        tomtom_options=argument((dict,), 'Explicit native Tomtom overrides, including distance, significance threshold and alignment options.',
            scientific_parameter=True, conversational_json_object=True))
    annotate = spec(motifs.TOOL, motifs.annotate_regulatory_motifs, {'output_dir':output},
        dict(attr_fields, **query_fields, **reference_fields, **motif_scalars), motifs.FIELDS,
        [attr_port, query_port, reference_port, scalar('output_dir',required=True),
         *(scalar(key,required=False) for key in motif_scalars)],
        [Producer('annotation', motifs.TYPE, (member('path','manifest_path'), member('sha256','manifest_sha256')))],
        motifs.KIND, motifs.execute,
        'Annotate candidate DNA motif similarity with MEME Suite Tomtom from accepted native attribution or independent query motifs.',
        ('Select relevant accepted sequence and group attributions and reuse scores. Native extraction defaults to five positive candidates with window setting 15. Use separate native modes for positive and negative contributions.',
         'Independent candidate queries can be inline IUPAC DNA strings, FASTA, a text motif list or native MEME position matrices. Select a motif reference by library name or supply a native MEME reference.',
         'Report native matches and significance values. Positive and negative predicted contributions and Tomtom similarities do not establish TF binding or experimental activity. No candidates or no listed matches are valid outcomes.'),
        products={'matches': 'matches_path'}, scientific_contract=motifs.scientific_contract, preparation_owner=motifs.prepare_operation,
        application_inputs=frozenset({'motif_collection', 'species', *attr_fields}),
        source_input_types={'motif_query':('fasta','attachment'), 'motif_reference':('attachment',)},
        source_encodings={'motif_query':('fasta','meme','txt'), 'motif_reference':('meme','txt')})

    from .scatac_sequence_registry import tool_spec
    return predict,evaluate,training,optimize,generate,tool_spec(spec, output),interpret,annotate
