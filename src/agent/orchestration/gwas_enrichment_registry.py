"""Registry contract for GWAS interval enrichment in AI Research."""
from collections.abc import Mapping
from pathlib import Path

from agent.tools.analysis import ccre_evolution as ccre, gwas_enrichment as owner, gwas_inputs
from .native_callable_registry import classify
from .native_delivery import delivery_spec
from .registry import (
    ArtifactSemanticKind as Artifact, DurableToolHooks, PlanningSourceEligibility as Source,
    PlanningToolRole, ResultContract, ScientificAuthorityHooks, SemanticConsumerPortSpec as Consumer,
    SemanticProducerPortSpec as Producer, SemanticToolSpec, ToolSpec, _planning_argument as arg,
    _planning_result, _semantic_argument_port as scalar, _semantic_member as member,
    _semantic_request as request, _semantic_request_member as rm, _tool_planning,
)


def tool_spec():
    scientific = dict(scientific_parameter=True)
    exact = dict(scientific, conversational_exact_string=True)
    structured = dict(scientific, conversational_json_object=True)
    options = dict(
        species=arg((str,), 'Actual shared species when explicitly declared; otherwise bind each source.', **exact),
        assembly=arg((str,), 'Actual shared assembly if explicitly declared; do not guess.', **exact),
        coordinate_system=arg((str,), 'Shared input coordinate convention. BED uses zero_based_half_open by default.',
            choices=('zero_based_half_open', 'one_based_closed'), conversational_choice=True, **scientific),
        input_options=arg((dict,), 'Metadata per target, background or snps: species, assembly, coordinate_system, '
            'group_column (including unstratified), and label.', **structured),
        source_declarations=arg((dict,), 'Application-bound coordinates from selected producer metadata.'),
        target_groups=arg((str, list, tuple), 'Exact target group names, or explicit all.', **exact),
        population_pools=arg((dict,), 'Explicit named pools of selected population/projection IDs; same species, '
            'assembly and reference only. Omit to test populations independently.', **structured),
        landscape_populations=arg((dict,), 'Explicit combinations under entries, each with cluster, category '
            '(shared, species_specific, or all for whole cluster), and species for species_specific only.', **structured),
        population_ids=arg((str, list, tuple), 'Exact original cCRE population identities from deterministic selection.', **exact),
        catalog_resource=arg((str,), 'Exact installed GWAS Catalog release identity.', **exact),
        catalog_traits=arg((str, list, tuple), 'Actual exact Catalog trait labels or ontology IDs; no inferred trait substitutions.', **exact),
        association_selections=arg((dict,), 'Exact installed association resource and indexed trait selections by scope.',
                                   **structured),
        catalog_binding=arg((Mapping,), 'Application-bound installed releases and exact trait scopes.'),
        ontology_scope=arg((str,), 'Exact trait annotations (default) or explicitly include ontology descendants.',
                           choices=('exact', 'descendants'), conversational_choice=True, **scientific),
        trait_unions=arg((dict,), 'Explicit named unions of selected trait IDs in one coordinate scope. '
            'Omit to test traits independently.', **structured),
        association_p_max=arg((int, float), 'Optional inclusive P-value filter on Catalog associations before locus deduplication.',
                              minimum=0, **scientific),
        trait_bindings=arg((dict,), 'Explicit population to trait correspondence, by exact scientific identities.', **structured),
        chain_resources=arg((str, list, tuple), 'Qualified directed same-species liftOver chain resource IDs for SNP assembly conversion.', **exact),
        seed=arg((int,), 'Nonnegative researcher seed, default 0.', minimum=0, **scientific),
        permutations=arg((int,), 'Number of random draws per eligible test, default 1000.', minimum=1, **scientific),
        significance_measure=arg((str,), 'Figure significance measure only.', choices=('raw', 'bh'),
                                 conversational_choice=True, **scientific),
        figure_page=arg((int,), 'Figure page only; does not restrict analysis.', minimum=1, **scientific),
    )
    required = {'output_dir': arg((str, Path), 'Managed GWAS publication destination.')}
    ports, operands = [], set()
    for role in gwas_inputs.ROLES:
        path, sha = role + '_path', role + '_sha256'
        options[path] = arg((str, Path), 'Selected ' + role + ' scientific file.',
                            source=Source.REQUEST_INPUT_OR_UPSTREAM_RESULT, artifacts=(Artifact.SCATAC_PEAKS,))
        options[sha] = arg((str,), 'Exact captured scientific source checksum.', source=Source.REQUEST_INPUT_OR_UPSTREAM_RESULT)
        ports.append(Consumer(role, (member('dataset', path),), False,
            request_sources=(request(path, rm('dataset', path)),),
            accepted_upstream_types=('native_genomic_table.v1',) if role != 'snps' else ()))
        operands.add(path)
    landscape_types = tuple(ccre.OWNERS[tool].CONTRACT for tool in (ccre.LANDSCAPE, ccre.MERGE))
    for role, accepted, artifact in (('landscape', landscape_types, Artifact.CCRE_REGULATORY_LANDSCAPE),
                                       ('plot_source', (owner.CONTRACT,), Artifact.GWAS_ENRICHMENT)):
        path, sha = role + '_path', role + '_sha256'
        options[path] = arg((str, Path), 'Exact accepted ' + role.replace('_', ' ') + ' publication.',
                            source=Source.UPSTREAM_RESULT_ONLY, artifacts=(artifact,))
        options[sha] = arg((str,), 'Exact accepted source checksum.', source=Source.UPSTREAM_RESULT_ONLY)
        ports.append(Consumer(role, (member('path', path), member('sha256', sha)), False, accepted_upstream_types=accepted))
        operands.update((path, sha))
    publication = owner.publication
    return ToolSpec(name=owner.TOOL, function=owner.analyze_gwas_enrichment, required_arguments=required,
        optional_arguments=options, preparation_owner=gwas_inputs.prepare,
        application_inputs=frozenset(('source_declarations', 'catalog_binding', *owner.PLOT_SOURCE,
                                      *(role + '_sha256' for role in gwas_inputs.ROLES))),
        source_input_types={role: ('attachment',) for role in gwas_inputs.ROLES},
        source_encodings={role: ('bed', 'tsv', 'csv') + (('vcf',) if role == 'snps' else ())
                          for role in gwas_inputs.ROLES},
        result_contract=ResultContract(owner.TOOL, owner.RESULT_FIELDS, planning_fields={
            'manifest_path': _planning_result('Exact GWAS publication.', bindable=True, artifact=Artifact.GWAS_ENRICHMENT),
            'manifest_sha256': _planning_result('Exact GWAS publication checksum.', bindable=True),
        }),
        planning=_tool_planning(PlanningToolRole.OPERATION,
            'Test empirical GWAS association-locus overlap enrichment of original genomic interval populations against a reference.',
            'Standalone analyses require exact target and reference interval sources and either supplied loci or an installed '
            'compatible indexed association resource. A landscape supplies original intervals and its exact original species vocabulary background. '
            'No macro-cCRE pairing, genes or model execution is necessary.',
            'Preserve exact explicitly requested population entries, trait names, coordinate declarations and scope; do not '
            'build a Cartesian selection from separately listed clusters and species. Shared populations do not specify a '
            'species until the trait is bound. Leave unspecified resources and traits for deterministic selection.',
            capability_ids=('gwas_enrichment',)),
        semantic_planning=SemanticToolSpec(consumer_ports=(*ports, *(
            scalar(key, required=key in required) for key in (*required, *options) if key not in operands)),
            producer_ports=(Producer('enrichment', owner.CONTRACT,
                (member('path', 'manifest_path'), member('sha256', 'manifest_sha256'))),)),
        scientific_delivery=delivery_spec(owner, 'scientific_native_result', figures=owner.FIGURES,
            tables=(('gwas-enrichment.tsv.gz', 'tsv.gz'),),
                                          complete_output=('manifest_path', 'GWAS enrichment')),
        durable_hooks=DurableToolHooks(owner.execute, publication.recover), recovery_policy_version=owner.CONTRACT,
        exception_classifier=classify, scientific_authority=ScientificAuthorityHooks(kind=owner.KIND,
            producer_ports=('enrichment',), describe=publication.describe, publication_record=publication.publication_record,
            reuse_result=publication.reuse_result, proof_metadata=publication.proof_metadata,
            independent_active_publications=True))
