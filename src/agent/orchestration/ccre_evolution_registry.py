"""Typed Registry ports for accepted EpiZoo-Evo regulatory artifacts."""
from collections.abc import Mapping
from functools import partial
from pathlib import Path

from agent.tools.analysis import ccre_evolution as evo
from .native_callable_registry import classify
from .native_delivery import delivery_spec
from .registry import (ArtifactSemanticKind as Artifact, DurableToolHooks, PlanningSourceEligibility as Source,
    PlanningToolRole, ResultContract, ScientificAuthorityHooks, SemanticConsumerPortSpec as Consumer,
    SemanticProducerPortSpec as Producer, SemanticToolSpec, ToolSpec, _planning_argument as arg, _planning_result,
    _semantic_argument_port as scalar, _semantic_member as member, _semantic_request as request,
    _semantic_request_member as rm, _tool_planning)

TYPES = {evo.EXTRACT: Artifact.CCRE_IDENTITY_EMBEDDINGS, evo.LANDSCAPE: Artifact.CCRE_REGULATORY_LANDSCAPE,
         evo.MACRO: Artifact.MACRO_CCRE_CANDIDATES,
         evo.MERGE: Artifact.CCRE_REGULATORY_LANDSCAPE}
PARENT_TYPES = {evo.EXTRACT: ('model', 'posttrained_species_model.v1', Artifact.EPIZOO_CHECKPOINT),
                evo.LANDSCAPE: ('embeddings', evo.OWNERS[evo.EXTRACT].CONTRACT, TYPES[evo.EXTRACT]),
                **{tool: ('landscape', evo.OWNERS[evo.LANDSCAPE].CONTRACT, TYPES[evo.LANDSCAPE])
                   for tool in (evo.MACRO, evo.MERGE)}}
DESCRIPTIONS = {
    evo.EXTRACT: 'Read every learned cCRE identity parameter row from an accepted post-trained two-species joint EpiZooX checkpoint. Preserve exact tokens, categories and genomic members. This concerns regulatory elements and requires no cells.',
    evo.LANDSCAPE: 'Build a Scanpy neighborhood graph directly from accepted high-dimensional cCRE identity embeddings. Run native Louvain and UMAP and report shared and species-specific joint token composition per cluster. Optionally check strand-aware upstream promoters.',
    evo.MERGE: 'Review a cCRE landscape and propose merging groups for researcher confirmation. Apply only the confirmed structured cluster mapping.',
    evo.MACRO: 'Use selected actual groups from the accepted cCRE regulatory landscape. Generate exact directed cosine top-K candidate macro-cCREs and matched random pairs within each cluster. Optionally associate nearest TSSs and test cross-species gene relationships via Fisher exact.',
}
INSTRUCTIONS = {
    evo.EXTRACT: 'Bind only the joint post-trained model publication. Reuse existing training without composing model training, mapping, or cell embedding steps.',
    evo.LANDSCAPE: 'Use the accepted cCRE embeddings when available. Promoter analysis prepares reference gene annotations only when requested.',
    evo.MERGE: 'Select this operation alone when the objective is refinement of an already accepted landscape. The application collects the confirmed mapping and records its proposal. Never propose a mapping in the plan.',
    evo.MACRO: 'Use the accepted cCRE landscape whenever available. Use clusters=all only for an explicit all-clusters request. Omit clusters when the researcher wants to choose after viewing results. Gene and homology resources apply only to the corresponding optional analyses.',
}


def tool_specs():
    for tool, owner in evo.OWNERS.items():
        port, contract, artifact = PARENT_TYPES[tool]
        prefix = evo.PARENT[tool]
        operands = [(key, prefix + '_' + key) for key in ('path', 'sha256')]
        required = {'output_dir': arg((str, Path), 'Managed scientific output directory.')}
        required.update({field: arg((str, Path) if key == 'path' else (str,), 'Exact accepted ' + port + ' publication.',
            source=Source.REQUEST_INPUT_OR_UPSTREAM_RESULT, artifacts=(artifact,) if key == 'path' else ())
            for key, field in operands})
        scientific = dict(scientific_parameter=True)
        analysis_choice = dict(choices=('include', 'omit'), conversational_choice=True, **scientific)
        exact = dict(scientific, conversational_exact_string=True)
        optional = {}
        if tool in (evo.LANDSCAPE, evo.MACRO):
            optional['seed'] = arg((int,), 'Random seed, default 0.', minimum=0, **scientific)
            for role in evo.ROLES:
                optional[role + '_annotation_id'] = arg((str,), 'Exact reusable ' + role + ' gene annotation.', **exact)
        if tool == evo.LANDSCAPE:
            optional.update(n_neighbors=arg((int,), 'Neighborhood size, default 15.', minimum=2, **scientific),
                metric=arg((str,), 'Native neighborhood distance metric, default euclidean.', **exact),
                resolution=arg((float, int), 'Louvain resolution, default 1.0.', minimum=0, **scientific),
                umap_dimensions=arg((int,), 'Number of UMAP coordinates, default 2.', minimum=1, **scientific),
                promoter_analysis=arg((bool,), 'Check shared cCRE member midpoints against upstream promoters in both species.', operand_message='preparation.promoterAnalysis', **scientific))
        if tool == evo.MERGE:
            required['mapping'] = arg((dict,), 'Researcher-confirmed original-to-final category mapping.',
                                      conversational_json_object=True, **scientific)
            optional['proposal'] = arg((Mapping, type(None)), 'Application-owned evidence and original proposal.')
        if tool == evo.MACRO:
            optional.update(clusters=arg((str, list, tuple), 'Exact selected grouping IDs or all for every cluster.', **exact),
                direction=arg((str,), 'Direction of species-specific cCRE pairing.', choices=(
                    'anchor_to_partner', 'partner_to_anchor', 'bidirectional'), conversational_choice=True, **scientific),
                k=arg((int,), 'Candidate count per query, default 5.', minimum=1, **scientific),
                gene_association=arg((str,), 'Include or omit association of cCRE midpoints with nearest annotated TSSs.', **analysis_choice),
                homology_analysis=arg((str,), 'Include or omit homologous-gene enrichment relative to random pairs.', **analysis_choice),
                gene_relationship_id=arg((str,), 'Exact reusable cross-species gene relationships resource.', **exact))
        pub = owner.publication
        producer = Producer({evo.EXTRACT: 'embeddings', evo.LANDSCAPE: 'landscape', evo.MACRO: 'candidates', evo.MERGE: 'landscape'}[tool],
            pub.contract, (member('path', 'manifest_path'), member('sha256', 'manifest_sha256')))
        consumers = (Consumer(port, tuple(member(k, f) for k, f in operands), tool != evo.EXTRACT,
            request_sources=(request(prefix + '_path', *(rm(k, f) for k, f in operands)),),
            accepted_upstream_types=(contract, evo.OWNERS[evo.MERGE].CONTRACT)
                if tool in (evo.MERGE, evo.MACRO) else (contract,)), *(scalar(k, required=k in required) for k in ('output_dir', *(['mapping'] if tool == evo.MERGE else []), *optional)))
        uploads = {}
        if tool == evo.EXTRACT:
            from .model_inputs import model_inputs
            from agent.tools.analysis.species_model import FORMATS
            consumers = list(consumers)
            for _,field in operands:
                optional[field] = required.pop(field)
            uploads = model_inputs(optional,consumers,**{key:FORMATS[key] for key in
                                   ('model_vocabulary','anchor_vocabulary','joint_members')})
        yield ToolSpec(name=tool,source_input_types=dict.fromkeys(uploads,('attachment',)),source_encodings=uploads, function=getattr(evo, tool), required_arguments=required, optional_arguments=optional,
            preparation_owner=partial(evo.prepare, tool), application_inputs=frozenset([*(['mapping'] if tool == evo.MERGE else []), *(field for _, field in operands),
                                         *(key for key in optional if key.endswith('_id') or key in (*evo.ANALYSIS_CHOICES, 'mapping', 'proposal'))]),
            result_contract=ResultContract(tool, owner.RESULT_FIELDS, planning_fields={key: _planning_result(
                DESCRIPTIONS[tool], artifact=TYPES[tool] if key == 'manifest_path' else None, bindable=True)
                for key in ('manifest_path', 'manifest_sha256')}),
            planning=_tool_planning(PlanningToolRole.OPERATION, DESCRIPTIONS[tool], INSTRUCTIONS[tool],
                capability_ids=('embedding_analysis',)),
            semantic_planning=SemanticToolSpec(consumer_ports=tuple(consumers), producer_ports=(producer,)),
            scientific_delivery=delivery_spec(owner, 'scientific_native_result', figures=owner.FIGURES,
                h5ad_roles=tuple(name for name in owner.DELIVERY_FILES if name.endswith('.h5ad'))),
            durable_hooks=DurableToolHooks(owner.execute, pub.recover), recovery_policy_version=pub.contract,
            exception_classifier=classify, scientific_authority=ScientificAuthorityHooks(kind=pub.kind,
                producer_ports=(producer.name,), describe=pub.describe, publication_record=pub.publication_record,
                reuse_result=pub.reuse_result, proof_metadata=pub.proof_metadata, independent_active_publications=True))
