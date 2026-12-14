"""Semantic sources and scientific publication for native motif analysis."""
from pathlib import Path

from agent.tools.analysis import ccre_evolution as ccre, motif_enrichment as owner, motif_inputs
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
    options = {}
    ports = []
    operands = set()
    encodings = {}
    input_types = {}
    for role in motif_inputs.ROLES:
        path, sha = role + '_path', role + '_sha256'
        options[path] = arg((str, Path), 'FASTA or genomic intervals for the ' + role + ' population.',
            source=Source.REQUEST_INPUT_OR_UPSTREAM_RESULT, artifacts=(Artifact.DNA_SEQUENCES, Artifact.SCATAC_PEAKS))
        options[sha] = arg((str,), 'Exact captured source checksum.', source=Source.REQUEST_INPUT_OR_UPSTREAM_RESULT)
        ports.append(Consumer(role, (member('path', path), member('sha256', sha)), False,
            request_sources=(request(path, rm('path', path), rm('sha256', sha)),),
            accepted_upstream_types=('dna_sequences.v1', 'scatac_peaks.v2')))
        encodings[role] = ('fasta', 'bed', 'tsv', 'csv')
        input_types[role] = ('fasta', 'attachment')
        table = role + '_table_path'
        options[table] = arg((str, Path), 'Compatible accepted genomic interval table.',
            source=Source.UPSTREAM_RESULT_ONLY, artifacts=(Artifact.SCATAC_PEAKS,))
        ports.append(Consumer(role + '_table', (member('dataset', table),), False,
                              accepted_upstream_types=('native_genomic_table.v1',)))
        operands.update((path, sha, table))

    for port, contract, artifacts, description in (
        ('landscape', tuple(ccre.OWNERS[tool].CONTRACT for tool in (ccre.LANDSCAPE, ccre.MERGE)),
         Artifact.CCRE_REGULATORY_LANDSCAPE, 'Exact accepted or planned cCRE landscape or refined grouping.'),
        ('plot_source', (owner.CONTRACT,), Artifact.MOTIF_ENRICHMENT, 'Accepted motif analysis for display-only edits.'),
    ):
        path, sha = port + '_path', port + '_sha256'
        options[path] = arg((str, Path), description, source=Source.UPSTREAM_RESULT_ONLY, artifacts=(artifacts,))
        options[sha] = arg((str,), 'Exact publication checksum.', source=Source.UPSTREAM_RESULT_ONLY)
        ports.append(Consumer(port, (member('path', path), member('sha256', sha)), False, accepted_upstream_types=contract))
        operands.update((path, sha))

    options.update(
        species=arg((str,), 'Declared primary species or NCBI taxonomy ID. Optional for FASTA with a selected panel.', **exact),
        assembly=arg((str,), 'Exact primary interval assembly. FASTA sequences do not require an assembly.', **exact),
        coordinate_system=arg((str,), 'Primary interval coordinates. BED defaults to zero-based, half-open.',
                              choices=motif_inputs.COORDINATES, conversational_choice=True, **scientific),
        group_column=arg((str,), 'Exact primary interval table column with group labels, or unstratified.', **exact),
        input_options=arg((dict,), 'Metadata for primary, second and control independently. Keys within each role: '
            'species, assembly, coordinate_system, group_column, strand_column, label, exact group selection in groups, '
            'or exact FASTA record ID to label mapping in fasta_groups.', conversational_json_object=True, **scientific),
        genome_resource=arg((str,), 'Exact compatible genome resource for a single reference.', **exact),
        genome_resources=arg((dict,), 'Compatible versioned genome selections for selected interval scopes.',
                             conversational_json_object=True, **scientific),
        source_declarations=arg((dict,), 'Application-bound coordinate declarations of the selected producer.'),
        motif_collection=arg((str,), 'Requested known motif collection name or identity.', **exact),
        motif_collection_id=arg((str,), 'Qualified known motif collection identity.', **exact),
        motif_clusters=arg((str, list, tuple), 'Actual landscape groups. Use all only on explicit request.', **exact),
        motif_species=arg((str, list, tuple), 'Actual landscape species or explicitly all.', **exact),
        motif_category=arg((str,), 'Landscape regulatory populations to select.', choices=motif_inputs.CATEGORIES,
                           conversational_choice=True, **scientific),
        pool=arg((bool,), 'Pool primary groups only when explicitly requested. Default independent groups.', operand_message='preparation.pool', **scientific),
        compare_known=arg((bool,), 'Compare an exact common known motif panel through native SEA, default enabled for multiple groups.', operand_message='preparation.compareKnown', **scientific),
        compare_de_novo=arg((bool,), 'Compare independently discovered motifs through native Tomtom, default enabled for multiple groups.', operand_message='preparation.compareDeNovo', **scientific),
        tomtom_qvalue=arg((int, float), 'Native Tomtom comparison q-value threshold, default 0.05.', minimum=0, **scientific),
        ranking_metric=arg((str,), 'Figure metric, default negative log10 native SEA P-value.',
            choices=owner.motif_figures.METRICS, conversational_choice=True, **scientific),
        top_motifs=arg((int,), 'Number of motifs displayed per plot, default 20.', minimum=1, **scientific),
    )
    for role in ('second', 'control'):
        options[role + '_group_column'] = arg((str,), f'Exact {role} grouping field or unstratified.', **exact)
        options[role + '_coordinate_system'] = arg((str,), f'Coordinate convention for {role} intervals.',
            choices=motif_inputs.COORDINATES, conversational_choice=True, **scientific)
    for role in ('primary', 'second'):
        options[role + '_groups'] = arg((list, tuple, str,), f'Exact {role} population choices or explicit all.', **exact)
    options['motif_member_ids'] = arg((dict,), 'Optional explicit original member IDs in selected landscape groups '
        'by source role (anchor or partner). Omit to use all original members in the selected population.',
        conversational_json_object=True, **scientific)
    options['control_bindings'] = arg((dict,), 'Map each selected primary population to an actual control population '
        'or native_shuffle. Exact population IDs are resolved from observed inputs; unique explicit names also bind.',
        conversational_json_object=True, **scientific)
    for name, types, message, minimum in (
        ('shuffle_order', (int,), 'Native DNA shuffle and Markov order, default 2.', 0),
        ('seed', (int,), 'Native seed, default 0.', 0),
        ('min_width', (int,), 'Native minimum discovery width, default 6.', 3),
        ('max_width', (int,), 'Native maximum discovery width, default 15.', 3),
        ('enrichment_evalue', (float, int), 'XSTREME reporting E-value, default 0.05.', 0),
        ('meme_nmotifs', (int,), 'Explicit native MEME motif count; omit to use native E-value stopping.', 0),
        ('streme_nmotifs', (int,), 'Explicit native STREME motif count; omit to use native E-value stopping.', 0),
        ('meme_evalue', (float, int), 'Optional MEME discovery E-value override.', 0),
        ('streme_evalue', (float, int), 'Optional STREME discovery E-value override.', 0),
    ):
        options[name] = arg(types, message, minimum=minimum, **scientific)
    options['meme_model'] = arg((str,), 'Native MEME site distribution, default zoops.', choices=('oops', 'zoops', 'anr'),
                               conversational_choice=True, **scientific)
    required = {'output_dir': arg((str, Path), 'Managed scientific publication directory.')}
    publication = owner.publication
    name = 'Motif discovery and enrichment'
    purpose = ('Discover and compare DNA sequence motifs using native MEME Suite XSTREME, SEA and Tomtom. '
               'Accept standalone FASTA or genomic intervals and exact published regulatory populations.')
    return ToolSpec(name=owner.TOOL, function=owner.analyze_motif_enrichment,
        required_arguments=required, optional_arguments=options,
        preparation_owner=motif_inputs.prepare,
        application_inputs=frozenset(('genome_resources', 'motif_collection_id', 'source_declarations', *owner.PLOT_SOURCE,
                                      *(role+'_sha256' for role in motif_inputs.ROLES))),
        source_input_types=input_types, source_encodings=encodings,
        result_contract=ResultContract(owner.TOOL, owner.RESULT_FIELDS, planning_fields={
            'manifest_path': _planning_result(name, bindable=True, artifact=Artifact.MOTIF_ENRICHMENT),
            'manifest_sha256': _planning_result('Exact motif analysis publication checksum.', bindable=True)}),
        planning=_tool_planning(PlanningToolRole.OPERATION, purpose,
            'Bind the primary and optional second populations from FASTA, BED or compatible interval tables. '
            'Use control only for explicitly supplied controls. Preserve explicitly named groups or all-group intent, explicit '
            'unstratified input and pooling. Leave group and control correspondences unresolved when the researcher asks to choose.',
            'Use an accepted or planned landscape for analysis of its original cCRE members. Respect the exact requested '
            'cluster grouping, species, and category. If a selection depends on unknown future groups, publish the upstream '
            'landscape before continuing with its actual groups. No model or macro-cCRE pairing is needed for standalone inputs.',
            capability_ids=('motif_enrichment',)),
        semantic_planning=SemanticToolSpec(consumer_ports=(*ports, *(
            scalar(key, required=key in required) for key in (*required, *options) if key not in operands)),
            producer_ports=(Producer('enrichment', owner.CONTRACT,
                (member('path', 'manifest_path'), member('sha256', 'manifest_sha256'))),)),
        scientific_delivery=delivery_spec(owner, 'scientific_native_result', figures=owner.FIGURES,
            tables=(('motif-enrichment.tsv.gz', 'tsv.gz'),),
                                          complete_output=('manifest_path', name)),
        durable_hooks=DurableToolHooks(owner.execute, publication.recover), recovery_policy_version=owner.CONTRACT,
        exception_classifier=classify,
        scientific_authority=ScientificAuthorityHooks(kind=owner.KIND, producer_ports=('enrichment',),
            describe=publication.describe, publication_record=publication.publication_record,
            reuse_result=publication.reuse_result, proof_metadata=publication.proof_metadata,
            independent_active_publications=True))
