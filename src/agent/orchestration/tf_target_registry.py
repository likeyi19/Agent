"""One research operation for exact list preparation and Metascape result adoption."""

from collections.abc import Mapping
from pathlib import Path

from agent.tools.analysis import go_inputs, tf_target_enrichment as owner, tf_target_inputs as inputs
from .native_callable_registry import classify
from .native_delivery import delivery_spec
from .registry import (
    ArtifactSemanticKind as A, DurableToolHooks, PlanningSourceEligibility as Source, PlanningToolRole,
    ResultContract, ScientificAuthorityHooks, SemanticConsumerPortSpec as Consumer,
    SemanticProducerPortSpec as Producer, SemanticToolSpec, ToolSpec, _planning_argument as arg,
    _planning_result, _semantic_argument_port as scalar, _semantic_member as member,
    _semantic_request as request, _semantic_request_member as rm, _tool_planning,
)


def tool_spec():
    exact = dict(scientific_parameter=True, conversational_exact_string=True)
    choice = dict(scientific_parameter=True, conversational_choice=True)
    structured = dict(scientific_parameter=True, conversational_json_object=True)
    required = {'output_dir': arg((str, Path), 'Managed TF target publication destination.')}
    options = dict(
        action=arg((str,), 'Run official MSBio, prepare exact lists, or import a Metascape archive.',
                   choices=('native', 'prepare', 'import'), **choice),
        mode=arg((str,), 'Use candidates or compare two separate accepted candidate publications.',
                 choices=('candidates', 'compare_candidates'), **choice),
        genes=arg((str, list, tuple), 'Exact inline identifiers for one gene list.', **exact),
        gene_sets=arg((dict,), 'Named independent lists of exact genes, with optional species and identifier_namespace.', **structured),
        species=arg((str,), 'Declared input species.', **exact),
        identifier_namespace=arg((str,), 'Declared identifier namespace.', **exact),
        study_format=arg((str,), 'Gene table or list format.', choices=go_inputs.FORMATS, **choice),
        gene_column=arg((str,), 'Exact gene identifier column for a gene table.', **exact),
        group_column=arg((str,), 'Exact list-label column for a grouped gene table.', **exact),
        model_scope=arg((str,), 'Use all recorded model results or request a selection.',
                        choices=('all', 'selected'), **choice),
        mutation_cancer_scope=arg((str,), 'Use all recorded mutation-cancer strata or request a selection.',
                                  choices=('all', 'selected'), **choice),
        population_scope=arg((str,), 'Use all recorded reference populations or request a selection.',
                             choices=('all', 'selected'), **choice),
        model_results=arg((str, list, tuple), 'Exact recorded model, model state or result labels.', **exact),
        populations=arg((str, list, tuple), 'Exact recorded reference population labels.', **exact),
        mutation_cancers=arg((str, list, tuple), 'Exact recorded mutation-cancer strata if stratified.', **exact),
        metascape_details=arg((dict,), 'Researcher-reported Metascape versions, source and target species, settings or job reference.',
                              **structured),
        msbio_resource=arg((str,), 'Selected installed official MSBio release.', **exact),
        msbio_resource_id=arg((str,), 'Application-bound scientific resource identity.'),
        msbio_parameters=arg((dict,), 'Optional native source_tax_id, target_tax_id, id_type, min_overlap, min_enrichment or p_cutoff.', **structured),
        submission_format=arg((str,), 'Delimiter of the original submitted file. Default CSV.',
                              choices=('csv', 'tsv'), **choice),
        top_terms=arg((int,), 'Maximum terms displayed in the native-result figure. Default 20.',
                      minimum=1, scientific_parameter=True),
        gene_table_schema=arg((Mapping,), 'Application-bound gene table format and columns.'),
        candidate_bindings=arg((Mapping,), 'Checked provenance of the exact accepted candidate files.'),
    )
    ports, operands, managed = [], set(), {'msbio_resource', 'msbio_resource_id', 'candidate_bindings', 'study_format', 'gene_table_schema', *inputs.FILTERS}
    descriptions = {'study': 'Standalone gene list or a compatible gene table.',
                    'archive': 'Original manually downloaded Metascape report ZIP.',
                    'submitted': 'Exact CSV or tab-delimited input submitted for the supplied report.'}
    for role in inputs.FILES:
        path, sha = role + '_path', role + '_sha256'
        types = ('gene_set_table.v1', 'native_genomic_table.v1') if role == 'study' else ()
        source = Source.REQUEST_INPUT_OR_UPSTREAM_RESULT if types else Source.REQUEST_INPUT_ONLY
        options[path] = arg((str, Path), descriptions[role], source=source,
                            artifacts=(A.METASCAPE_REPORT if role == 'archive' else A.GENE_SET,))
        options[sha] = arg((str,), 'Application-bound exact input checksum.')
        ports.append(Consumer(role, (member('dataset', path),), False,
                              request_sources=(request(path, rm('dataset', path)),), accepted_upstream_types=types))
        operands.add(path)
        managed.add(sha)
    for role in inputs.CANDIDATE_PORTS:
        path = role + '_path'
        options[path] = arg((str, Path), 'Exact accepted D2-B candidate gene result.',
                            source=Source.UPSTREAM_RESULT_ONLY, artifacts=(A.GENE_SET,))
        ports.append(Consumer(role, (member('path', path),), False, accepted_upstream_types=('variant_candidate_genes.v1',)))
        operands.add(path)
    publications = {
        'prepared': 'An accepted enrich_transcription_factor_targets export with the exact submitted lists.',
        'plot_source': 'Application-bound TF statistics for figure-only edit; unavailable to a new preparation or import.',
    }
    for role, description in publications.items():
        path, sha = role + '_path', role + '_sha256'
        options[path] = arg((str, Path), description,
                            source=Source.UPSTREAM_RESULT_ONLY, artifacts=(A.TF_TARGET_ENRICHMENT,))
        options[sha] = arg((str,), 'Exact accepted TF target publication checksum.', source=Source.UPSTREAM_RESULT_ONLY)
        ports.append(Consumer(role, (member('path', path), member('sha256', sha)), False,
                              accepted_upstream_types=(owner.CONTRACT,)))
        operands.update((path, sha))
    publication = owner.publication
    return ToolSpec(name=owner.TOOL, function=owner.enrich_transcription_factor_targets, required_arguments=required,
        optional_arguments=options, preparation_owner=inputs.prepare,
        application_inputs=frozenset((*managed, *owner.PLOT_SOURCE)),
        source_input_types={role: ('attachment',) for role in inputs.FILES},
        source_encodings={'study': ('tsv', 'csv', 'txt'), 'archive': ('zip',), 'submitted': ('csv', 'tsv', 'txt')},
        result_contract=ResultContract(owner.TOOL, owner.RESULT_FIELDS, planning_fields={
            'manifest_path': _planning_result('Exact TF target publication.', bindable=True, artifact=A.TF_TARGET_ENRICHMENT),
            'manifest_sha256': _planning_result('Exact TF target publication checksum.', bindable=True),
        }),
        planning=_tool_planning(PlanningToolRole.OPERATION,
            'Run official MSBio Transcription Factor Targets for one or multiple gene lists, export input lists or import Metascape reports.',
            'Bind variant_candidate_genes.v1 from analyze_variant_prioritization or analyze_driver_gene_enrichment '
            'to candidates. Only bind comparison_candidates for a distinct second candidate publication. '
            'One accepted comparison publication can supply both models. Keep each model, reference population and recorded '
            'stratum separate.',
            'Use mode candidates when candidate source selection is unresolved. The plot_source port is reserved '
            'for result-scoped figure edits by the application.',
            'Use population_scope, model_scope or mutation_cancer_scope selected when the researcher explicitly '
            'asks to choose from the recorded labels.',
            'Bind standalone attachments through the study role '
            'or use exact inline genes or named gene_sets.',
            'For a manual import use action import, bind the prepared port when continuing an accepted export, '
            'and bind the original report ZIP and actual submitted input through archive and submitted roles.',
            'For TF enrichment computation select action native, the official MSBio category 16 and default background. '
            'Use action prepare only for input export and import for an existing report. Preserve separate lists and treat '
            'missing reported terms as unreported. TF target significance does not test TF activity.',
            capability_ids=(owner.KIND,)),
        semantic_planning=SemanticToolSpec(
            consumer_ports=(*ports, *(scalar(key, required=key in required) for key in (*required, *options) if key not in operands)),
            producer_ports=(Producer('enrichment', owner.CONTRACT, (member('path', 'manifest_path'), member('sha256', 'manifest_sha256'))),)),
        scientific_delivery=delivery_spec(owner, 'scientific_native_result', figures=owner.FIGURES,
                                          complete_output=('manifest_path', 'TF target gene lists and available Metascape results')),
        durable_hooks=DurableToolHooks(owner.execute, publication.recover), recovery_policy_version=owner.CONTRACT,
        exception_classifier=classify, scientific_authority=ScientificAuthorityHooks(kind=owner.KIND,
            producer_ports=('enrichment',), describe=publication.describe, publication_record=publication.publication_record,
            reuse_result=publication.reuse_result, proof_metadata=publication.proof_metadata,
            independent_active_publications=True))
