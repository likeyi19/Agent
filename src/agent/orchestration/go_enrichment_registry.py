"""Planner and publication contract for independent GO enrichment."""
from collections.abc import Mapping
from pathlib import Path

from agent.tools.analysis import ccre_evolution, go_enrichment as go, go_inputs
from agent.tools.data.go_resources import NAMESPACES
from .native_callable_registry import classify
from .native_delivery import delivery_spec
from .scientific_inputs import ScientificContract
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
    choices = dict(scientific, conversational_choice=True)
    structured = dict(scientific, conversational_json_object=True)
    composable = Source.REQUEST_INPUT_OR_UPSTREAM_RESULT
    options = dict(
        study_path=arg((str, Path), 'Uploaded gene list or selected accepted gene table.', source=composable,
                       artifacts=(Artifact.GENE_SET,)),
        study_sha256=arg((str,), 'Exact study file checksum.'),
        background_path=arg((str, Path), 'Uploaded experimental background gene list or table.', source=composable,
                            artifacts=(Artifact.GENE_SET,)),
        background_sha256=arg((str,), 'Exact background file checksum.'),
        macro_path=arg((str, Path), 'Only an accepted macro-cCRE publication with homologous-gene evidence.',
                       source=composable, artifacts=(Artifact.MACRO_CCRE_CANDIDATES,)),
        macro_sha256=arg((str,), 'Exact associated macro-cCRE manifest checksum.', source=composable),
        plot_source_path=arg((str, Path), 'Application-bound accepted GO enrichment for a figure-only edit.',
                             source=composable, artifacts=(Artifact.GO_ENRICHMENT,)),
        plot_source_sha256=arg((str,), 'Exact accepted GO enrichment checksum.', source=composable),
        genes=arg((str, list, tuple), 'Exact inline study gene identifiers (list or comma/newline separated).', **exact),
        gene_sets=arg((dict,), 'Named sets with explicit genes, optional species, identifier_namespace and background.',
                      **structured),
        background=arg((str, list, tuple), 'Exact inline custom study universe, including genes without GO associations.', **exact),
        background_identifier_namespace=arg((str,), 'Identifier namespace of the shared custom background when '
            'the selected file does not declare it.', choices=NAMESPACES, **choices),
        study_format=arg((str,), 'Headered CSV or TSV, or a plain headerless list.', choices=go_inputs.FORMATS, **choices),
        background_format=arg((str,), 'Headered CSV or TSV, or a plain headerless list.', choices=go_inputs.FORMATS, **choices),
        gene_table_schema=arg((Mapping,), 'Application-bound gene table format and producer column identities.'),
        species=arg((str,), 'Declared species name or numeric NCBI taxonomy ID.', **exact),
        identifier_namespace=arg((str,), 'The actual input gene identifier namespace.', choices=NAMESPACES, **choices),
        gene_column=arg((str,), 'Exact study table identifier column. Standard header gene_id can be omitted.', **exact),
        group_column=arg((str,), 'Exact study table column identifying independent gene sets.', **exact),
        background_column=arg((str,), 'Exact custom background table identifier column.', **exact),
        go_clusters=arg((str, list, tuple), 'Actual clusters from the accepted macro-cCRE result. Use all only if explicitly requested.', **exact),
        go_species=arg((str, list, tuple), 'Actual species from the accepted macro-cCRE result. Use all only if explicitly requested.', **exact),
        go_directions=arg((str, list, tuple), 'Actual paired directions. Omit for all directions in each selected group.', **exact),
        pool=arg((bool,), 'Pool selected gene sets within species only by explicit request.', operand_message='preparation.pool', **scientific),
        namespaces=arg((str,), 'GO namespaces. Pick BP (biological process), MF (molecular function), '
                       'CC (cellular component) or a listed combination. Default BP.',
                       choices=('BP', 'MF', 'CC', 'BP,MF', 'BP,CC', 'MF,CC', 'BP,MF,CC'), **choices),
        propagate_counts=arg((bool,), 'Native propagation to ontology ancestors, default enabled.', operand_message='preparation.propagateCounts', **scientific),
        alpha=arg((float, int), 'Significance boundary on BH-adjusted P-values, default 0.05.', minimum=0, **scientific),
        ranking_metric=arg((str,), 'Figure ordering and horizontal axis, default adjusted P-value.',
                           choices=go.METRICS, **choices),
        top_terms=arg((int,), 'Maximum displayed positive significant terms per group, default 20.', minimum=1, **scientific),
        ontology_resource=arg((str,), 'Installed versioned GO ontology.', **exact),
        annotation_resources=arg((dict,), 'Installed species-specific GO annotation selections.', **structured),
        mapping_resources=arg((dict,), 'Installed same-species gene identifier mapping selections.', **structured),
    )
    table_types = ('gene_set_table.v1', 'native_genomic_table.v1')
    source_ports = tuple(Consumer(port if port == 'study' else 'background_file', (member('dataset', port + '_path'),), False,
            request_sources=(request(port + '_path', rm('dataset', port + '_path')),),
            accepted_upstream_types=table_types) for port in ('study', 'background'))
    macro = Consumer('macro', (member('path', 'macro_path'), member('sha256', 'macro_sha256')), False,
                     accepted_upstream_types=(ccre_evolution.OWNERS[ccre_evolution.MACRO].CONTRACT,))
    plot_source = Consumer('plot_source', (member('path', 'plot_source_path'), member('sha256', 'plot_source_sha256')),
                           False, accepted_upstream_types=(go.CONTRACT,))
    required = {'output_dir': arg((str, Path), 'Managed scientific publication destination.')}
    publication = go.publication
    description = 'Test Gene Ontology enrichment for independent, named or accepted gene sets with GOATOOLS classic, using species-specific annotations and optional experimental backgrounds.'
    return ToolSpec(name=go.TOOL, function=go.enrich_gene_ontology, required_arguments=required, optional_arguments=options,
        scientific_contract=lambda _: ScientificContract(resolve_output=go_inputs.planned_output),
        preparation_owner=go_inputs.prepare, application_inputs=frozenset(
            ('ontology_resource', 'annotation_resources', 'mapping_resources', 'study_sha256', 'background_sha256',
             'gene_table_schema', *go.PLOT_SOURCE)),
        source_input_types={port: ('attachment',) for port in ('study', 'background_file')},
        source_encodings={port: ('tsv', 'csv', 'txt') for port in ('study', 'background_file')},
        result_contract=ResultContract(go.TOOL, go.RESULT_FIELDS, planning_fields={
            'manifest_path': _planning_result('Exact GO enrichment publication.', bindable=True, artifact=Artifact.GO_ENRICHMENT),
            'manifest_sha256': _planning_result('Exact GO enrichment publication checksum.', bindable=True),
            'study_table_path': _planning_result('Exact effective study gene table.', bindable=True, artifact=Artifact.GENE_SET),
            'study_table_sha256': _planning_result('Exact effective study gene table checksum.', bindable=True),
        }),
        planning=_tool_planning(PlanningToolRole.OPERATION, description,
            'Choose independent gene sets directly. Bind exact explicit inline identifiers through the genes parameter, '
            'or request uploaded study and background roles. Choose the macro port only for requested homologous-gene '
            'analysis using the accepted macro-cCRE result; when absent, compose pairing with homology analysis included '
            'from the compatible landscape.',
            'A planned macro-cCRE result can supply group and species options from '
            'its selected accepted landscape and exact pairing. If the requested choice depends on an as-yet unknown '
            'upstream publication, deliver that prerequisite and explain the accepted-result continuation. '
            'Never substitute nearest genes or infer pooling, species, cluster names or IDs.',
            capability_ids=('gene_ontology',)),
        semantic_planning=SemanticToolSpec(consumer_ports=(*source_ports, macro, plot_source, *(
            scalar(key, required=key in required) for key in (*required, *options)
            if key not in ('study_path', 'background_path', 'macro_path', 'macro_sha256', *go.PLOT_SOURCE))),
            producer_ports=(
                Producer('enrichment', publication.contract, (member('path', 'manifest_path'), member('sha256', 'manifest_sha256'))),
                Producer('study_genes', 'gene_set_table.v1', (member('dataset', 'study_table_path'),),
                         observation_sha256_field='study_table_sha256'),
            )),
        scientific_delivery=delivery_spec(go, 'scientific_native_result', figures=go.FIGURES,
            tables=(('go-enrichment.tsv.gz', 'tsv.gz'),),
                                          complete_output=('manifest_path', 'Gene Ontology enrichment')),
        durable_hooks=DurableToolHooks(go.execute, publication.recover),
        recovery_policy_version=publication.contract, exception_classifier=classify,
        scientific_authority=ScientificAuthorityHooks(kind=publication.kind, producer_ports=('enrichment', 'study_genes'),
            describe=publication.describe, publication_record=publication.publication_record,
            reuse_result=publication.reuse_result, proof_metadata=publication.proof_metadata,
            independent_active_publications=True))
