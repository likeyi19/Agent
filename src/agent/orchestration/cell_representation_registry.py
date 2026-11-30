"""Representation learning operations and their typed dataset/model dependencies."""
from pathlib import Path
from agent.tools.analysis import cell_representation as owner
from .native_delivery import delivery_spec
from .native_callable_registry import classify
from .registry import (ToolSpec, ResultContract, DurableToolHooks, ScientificAuthorityHooks,
    SemanticToolSpec, SemanticConsumerPortSpec as Consumer, SemanticProducerPortSpec as Producer,
    PlanningSourceEligibility as Source, PlanningToolRole, ArtifactSemanticKind as Artifact,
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


def tool_specs():
    specs = []
    for name, operation in owner.OWNERS.items():
        training = name == owner.TRAIN
        pub = operation.publication
        direct_choice = dict(scientific_parameter=True, conversational_choice=True)
        required = dict(input_path=arg((str,Path),'Selected cell-by-cCRE or cell-by-peak H5AD.',
                                        source=Source.REQUEST_INPUT_OR_UPSTREAM_RESULT,artifacts=(Artifact.RAW_SCATAC,)),
                        output_dir=arg((str,Path),'Managed scientific output directory.'),
                        method=arg((str,),'Selected representation learning method.',choices=('epiagent','epizoo'),**direct_choice),
                        species=arg((str,),'Model feature space.',choices=('human','mouse'),**direct_choice),
                        assembly=arg((str,),'Genomic assembly of the selected matrix.',choices=('hg38','mm10'),**direct_choice))
        optional = dict(matrix_semantics=arg((str,), 'Measurement of the selected matrix before model preprocessing.', choices=owner.MEASUREMENTS, **direct_choice), model_resource_id=arg((str,),'Installed representation resource identity when selecting a specific version.',
                                              scientific_parameter=True,conversational_exact_string=True),
                        batch_size=arg((int,),'DataLoader batch size.',minimum=1,scientific_parameter=True),
                        max_length=arg((int,),'Maximum token sequence length including special tokens.',minimum=2,scientific_parameter=True),
                        device=arg((str,),'Native execution device.',scientific_parameter=True,conversational_exact_string=True),
                        seed=arg((int,),'Sampling and training seed.',scientific_parameter=True,minimum=0))
        ports = [Consumer('dataset',(member('dataset','input_path'),),True,
            request_sources=(request('input_path',rm('dataset','input_path')),),
            accepted_upstream_types=('raw_scatac_dataset.v1','native_matrix_h5ad.v1','scatac_matrix_h5ad.v1','hierarchical_annotation_h5ad.v1'))]
        if training:
            required['steps'] = arg((int,),'Requested training-loop iterations. AMP can skip an optimizer update.',minimum=1,scientific_parameter=True)
            optional.update(strategy=arg((str,),'EpiZoo embedding / MoE transformer / signal decoder. Default FFT/LoRA/LoRA.',
                                         choices=owner.STRATEGIES,**direct_choice),
                            learning_rate=arg((float,int),'Native optimizer learning rate.',scientific_parameter=True),
                            log_steps=arg((int,),'Native logging interval in steps.',scientific_parameter=True,minimum=1),
                            warmup_steps=arg((int,),'Native scheduler warmup steps.',scientific_parameter=True,minimum=1))
            port = Producer('model','trained_foundation_model.v1',(member('path','manifest_path'),member('sha256','manifest_sha256')))
            outputs = ('model_path','model_sha256')
        else:
            for key in ('trained_model_path','trained_model_sha256'):
                optional[key] = arg((str,), 'Exact trained model publication identity.',source=Source.REQUEST_INPUT_OR_UPSTREAM_RESULT)
            ports.append(Consumer('model',(member('path','trained_model_path'),member('sha256','trained_model_sha256')),False,
                                  request_sources=(request('trained_model_path',rm('path','trained_model_path'),rm('sha256','trained_model_sha256')),),
                                  accepted_upstream_types=('trained_foundation_model.v1',)))
            port = Producer('dataset','cell_embedding_h5ad.v1',(member('dataset','analysis_path'),),
                            accepted_file_sha256_field='analysis_sha256')
            outputs = ('analysis_path','analysis_sha256')
        ports.extend(scalar(k,required=k in required) for k in (*required,*optional)
                     if k not in ('input_path','trained_model_path','trained_model_sha256'))
        specs.append(ToolSpec(name=name,function=getattr(owner,name),required_arguments=required,optional_arguments=optional,
            preparation_owner=owner.prepare_operation, application_inputs=frozenset(('model_resource_id', 'matrix_semantics')),
            source_encodings={'dataset':('h5ad',)},source_input_types={'dataset':('h5ad',)},
            scientific_contract=(lambda _: ScientificContract(inputs={'dataset':{'format':'h5ad'}})) if training else embedding_contract,
            scientific_delivery=delivery_spec(operation,'scientific_native_result',h5ad_roles=() if training else ('embedding.h5ad',)),
            result_contract=ResultContract(name, operation.RESULT_FIELDS,planning_fields={k:_planning_result('Model or representation publication.',bindable=True, artifact=Artifact.CELL_EMBEDDING if k=='analysis_path' else None)
                for k in (*outputs,'manifest_path','manifest_sha256')}),
            durable_hooks=DurableToolHooks(operation.execute,pub.recover),exception_classifier=classify,
            recovery_policy_version=pub.contract, scientific_authority=ScientificAuthorityHooks(kind=pub.kind,
                producer_ports=(port.name,),describe=pub.describe,publication_record=pub.publication_record,
                reuse_result=pub.reuse_result,proof_metadata=pub.proof_metadata,independent_active_publications=True),
            planning=_tool_planning(PlanningToolRole.OPERATION,
                'Fine-tune pretrained EpiAgent human or EpiZoo human/mouse on observed accessibility and publish a reusable model.'
                if training else 'Extract ordered cell embeddings from pretrained or selected fine-tuned EpiAgent human or EpiZoo human/mouse.',
                'Use selected cells. Fragment-backed selected cells use native SnapATAC2 region counting inside the selected capability. '
                'Accept a cCRE matrix or project peak signals by all positive interval overlaps. Compose downstream analyses only when requested.'),
            semantic_planning=SemanticToolSpec(consumer_ports=tuple(ports),producer_ports=(port,))))
    return tuple(specs)
