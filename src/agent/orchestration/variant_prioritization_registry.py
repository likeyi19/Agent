"""Accepted-score entry points for native downstream mutation analysis."""

from collections.abc import Mapping
from pathlib import Path

from agent.tools.analysis import dna_variants, variant_prioritization as analysis
from .native_callable_registry import classify
from .native_delivery import delivery_spec
from .registry import (
    ArtifactSemanticKind as A, DurableToolHooks, PlanningSourceEligibility as S, PlanningToolRole,
    ResultContract, ScientificAuthorityHooks, SemanticConsumerPortSpec as Consumer,
    SemanticProducerPortSpec as Producer, SemanticToolSpec, ToolSpec, _planning_argument as arg,
    _planning_result, _semantic_argument_port as scalar, _semantic_member as member, _tool_planning,
)


def tool_specs():
    return tuple(_tool_spec(owner) for owner in analysis.OWNERS.values())


def _tool_spec(owner):
    scientific = dict(scientific_parameter=True)
    exact = dict(scientific_parameter=True, conversational_exact_string=True)
    required = {'output_dir': arg((str, Path), 'Managed scientific output directory.')}
    options = dict(
        comparison_mode=arg((str,), 'Use pair to select and compare two exact accepted scoring publications.',
                            choices=('single', 'pair'), conversational_choice=True, **scientific),
        population_scope=arg((str,), 'Use all recorded reference populations by default or select a subset.',
                             choices=('all', 'selected'), conversational_choice=True, **scientific),
        populations=arg((str, list, tuple), 'Exact recorded reference population labels.', **exact),
        mutation_cancers=arg((str, list, tuple), 'Optional exact cancer labels observed in the evaluated mutations.', **exact),
        stratify_mutation_cancer=arg((bool,), 'Threshold mutation cancer labels independently within each reference population.', operand_message='preparation.stratifyMutationCancer', **scientific),
        top_fraction=arg((float, int), 'Inclusive upper directional LoA quantile fraction. Native default 0.025.',
                         minimum=0, **scientific),
        gene_annotation_id=arg((str,), 'Exact compatible installed gene annotation GTF.', **exact),
        resource_binding=arg((Mapping,), 'Application-bound exact gene annotation and census release identities.'),
        figure_limit=arg((int,), 'Maximum shown items per figure panel.', minimum=1, **scientific),
    )
    if owner.is_enrichment:
        options['driver_census_id'] = arg((str,), 'Exact compatible installed COSMIC Cancer Gene Census release.', **exact)
    else:
        options['gene_assignment'] = arg((str,), 'Associate evaluated genomic mutations to their nearest gene body.',
                                        choices=('none', 'nearest'), conversational_choice=True, **scientific)
    ports = []
    operands = set()
    for role in (*analysis.INPUT_ROLES, 'plot_source'):
        path, sha = role + '_path', role + '_sha256'
        artifact = A.VARIANT_PRIORITIZATION if role == 'plot_source' else A.DNA_VARIANT_EFFECTS
        contract = owner.CONTRACT if role == 'plot_source' else dna_variants.CONTRACT
        options[path] = arg((str, Path), 'Exact accepted ' + role.replace('_', ' ') + ' publication.',
                            artifacts=(artifact,), source=S.UPSTREAM_RESULT_ONLY)
        options[sha] = arg((str,), 'Exact accepted publication checksum.', source=S.UPSTREAM_RESULT_ONLY)
        ports.append(Consumer(role, (member('path', path), member('sha256', sha)), False,
                              accepted_upstream_types=(contract,)))
        operands.update((path, sha))
    publication = owner.publication
    title = 'COSMIC driver-gene enrichment' if owner.is_enrichment else 'Variant prioritization'
    description = ('Test Tier 1 COSMIC driver gene enrichment at the mutation level in accepted EpiZoo scoring results.'
                   if owner.is_enrichment else
                   'Prioritize evaluated mutation–cCRE matches from accepted EpiZoo scores and optionally annotate candidates.')
    return ToolSpec(name=owner.TOOL, function=owner.function, required_arguments=required,
        optional_arguments=options, preparation_owner=owner.prepare,
        application_inputs=frozenset((*analysis.PLOT_SOURCE, 'populations', 'gene_annotation_id', 'resource_binding',
                                      *(['driver_census_id'] if owner.is_enrichment else []))),
        result_contract=ResultContract(owner.TOOL, owner.RESULT_FIELDS, planning_fields={
            'manifest_path': _planning_result('Exact downstream mutation analysis publication.',
                                             bindable=True, artifact=A.VARIANT_PRIORITIZATION),
            'manifest_sha256': _planning_result('Exact publication checksum.', bindable=True),
            'genes_path': _planning_result('Exact reusable candidate gene membership table when annotated.',
                                           bindable=True, artifact=A.GENE_SET),
            'genes_sha256': _planning_result('Exact candidate gene membership table checksum.', bindable=True),
        }),
        planning=_tool_planning(PlanningToolRole.OPERATION, description,
            'Bind accepted scores_path and scores_sha256. For two results, bind the comparison_scores port or '
            'set comparison_mode to pair to request a second accepted result. Existing results supply directional LoA and '
            'exact reference populations. Use all recorded populations independently unless the researcher chooses a subset. '
            'No extra mutation model call is needed for accepted scores.',
            ('Requires compatible gene annotation and licensed COSMIC Cancer Gene Census. Use remaining evaluated '
             'mutation–cCRE rows as background. Compare candidate memberships separately from mutation-level Fisher tests.'
             if owner.is_enrichment else
             'Select nearest gene assignment for candidate gene analysis. Directional LoA uses the inclusive native 97.5th percentile '
             'by default. Each publication retains the evaluated variants and model and population controls.'),
            capability_ids=(owner.KIND,)),
        semantic_planning=SemanticToolSpec(consumer_ports=(*ports, *(scalar(key, required=key in required)
            for key in (*required, *options) if key not in operands)),
            producer_ports=(
                Producer('analysis', owner.CONTRACT, (member('path', 'manifest_path'), member('sha256', 'manifest_sha256'))),
                Producer('candidate_genes', 'variant_candidate_genes.v1', (member('path', 'genes_path'),),
                         accepted_file_sha256_field='genes_sha256'),
            )),
        scientific_delivery=delivery_spec(owner, 'scientific_native_result', figures=owner.FIGURES,
                                          complete_output=('manifest_path', title)),
        durable_hooks=DurableToolHooks(owner.execute, publication.recover), recovery_policy_version=owner.CONTRACT,
        exception_classifier=classify, scientific_authority=ScientificAuthorityHooks(kind=owner.KIND,
            producer_ports=('analysis',), describe=publication.describe, publication_record=publication.publication_record,
            reuse_result=publication.reuse_result, proof_metadata=publication.proof_metadata,
            independent_active_publications=True))
