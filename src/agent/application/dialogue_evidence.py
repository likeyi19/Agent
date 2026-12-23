"""Read accepted presentation evidence without entering scientific verification.

This is a trusted-local, ephemeral view, not authority or a provider prompt. The
accepted session completion pins the evidence bytes; the accepted RunStore pins
their source. Optional reviewed sidecars are resolved only through that accepted
result's pinned publication. No discovery or scientific fallback is permitted.
In particular, do not call build/verify_analysis_evidence here.
"""
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
from agent.tools.analysis import archr as _ARCHR
from agent.tools.analysis import monalisa as _MONALISA
from agent.tools.analysis import cicero_cds as _CICERO_CDS
from agent.tools.analysis.native_tables import PACKAGES as _NATIVE_TABLE_PACKAGES
from agent.tools.analysis.native_matrix import PACKAGES as _NATIVE_MATRIX_PACKAGES
from agent.tools.data import chromap_native as _CHROMAP_NATIVE
from typing import Literal, Mapping

from agent.report.evidence import (
    ANALYSIS_EVIDENCE_ARTIFACT_TYPE, ANALYSIS_EVIDENCE_FILENAME,
    ANALYSIS_EVIDENCE_SCHEMA_VERSION, RDI_REPRESENTATION_MEANINGS, _TOOL_PROJECTIONS,
    _reject_duplicate_keys, _reject_constant, tool_projection,
)
from agent.schemas import PriorOutputRef, StepOutputRef
from agent.schemas.orchestration import _JsonModel, _serialize, freeze_json_mapping
from agent.schemas.verification_authority import VerifiedArtifactAuthority
from .session_state import digest, text
from .sequence_result_details import DETAIL_SECTIONS as SEQUENCE_SECTIONS, SECTIONS as SEQUENCE_DETAILS

MAX_EVIDENCE_BYTES = 8 * 1024 * 1024
MAX_FACT_BYTES = 16 * 1024
MAX_VIEW_BYTES = 64 * 1024
MAX_FIELDS = 128
MAX_DETAIL_BYTES = 8 * 1024 * 1024
EVIDENCE_SCOPE_LIMITATIONS = (
    'This view is not scientific authority or fresh artifact verification.',
    'Facts describe the accepted source result, not current artifact validity.',
    'A compact summary is not the complete scientific result; missing detail is not scientific absence.',
    'Detailed sidecars and raw artifacts are not read.',
    'Active status is relative to the captured session generation.',
)


# Reviewed scope explanations only, not new scores, biological interpretations,
# or method implementations. Values and method parameters remain evidence facts.
RESULT_LIMITATIONS = {
    'evaluate_cell_predictions': 'Classification compares the selected fields by cell identity. Check evaluation_fields for both roles. Agreement with another prediction does not establish accuracy against independent truth.',
    'evaluate_reference_integration': 'Clustering agreement uses the selected annotation. Scaled scIB kBET measures batch mixing within labels and iLISI measures mixing without labels. Higher scaled values indicate better mixing. Independently fitted UMAP axes cannot be compared pointwise.',
    'map_query_data': 'Reference labels supply the neighbor votes. Agreement compares L2 and cosine predictions and does not measure accuracy. Only historical mappings may include inline evaluation against a selected query annotation.',
    'inspect_scATAC_fragments': 'Structural observations cover only the inspected prefix unless reached_eof is true. Distinct barcode strings are not cells. Reference compatibility, processing history, index correspondence and QC readiness are not established.',
    'compute_scATAC_qc': 'QC describes observed barcodes; it does not select barcodes or statistically call cells.',
    'select_scATAC_cells': 'QC selection applies explicit thresholds. Selected barcodes are candidate cells, not a statistical cell-calling result. These historical Agent thresholds use the recorded custom QC method; they are not SnapATAC2 defaults, universal biological optima or ArchR-equivalent scores. An empty selection means no barcode met these criteria; thresholds are not automatically lowered.',
    'call_scATAC_peaks': 'Native MACS3 discovers experimental accessible regions in the exact selected fragment-backed H5AD population, using SnapATAC2 native fragment export. Count each native exported fragment record once, not original read-pair support. No second Tn5 shift. narrowPeak/BED are zero-based half-open; XLS positions are one-based closed. Native p/q fields are minus-log10 probabilities, fold enrichment and pileup are not cell-by-peak counts. Peak-calling q-values do not establish differential accessibility between conditions; that requires experimental replicates and the separate statistical method. Accepted peaks retain exact native BED files and source/population provenance. SnapATAC2 peak-matrix construction accepts these regions, installed reference regions or a supplied BED directly; existing regions do not require peak calling.',
    **{p.TOOL: 'Native results retain their recorded measurement semantics; computational outputs alone do not establish biological validity.' for p in (*_NATIVE_MATRIX_PACKAGES, *_NATIVE_TABLE_PACKAGES, _CICERO_CDS, _MONALISA, _ARCHR)},
    _CHROMAP_NATIVE.TOOL: _CHROMAP_NATIVE.LIMITATIONS,
    'run_chromvar': 'Native chromVAR functions preserve their distinct output semantics: computeExpectations returns peak expectations with native norm/group behavior; count accessors return totals of the supplied measurement; computeVariability returns motif z-score variability with native chi-square/BH statistics and optional bootstrap bounds. These are not replicate-level differential tests or TF binding evidence. kwargs are exact supplied parameters; omitted arguments use native defaults. Counts require no genome or motif scan. Existing deviations are reused without upstream computation.',
    'run_motifmatchr': 'Native motifmatchr::matchMotifs scans all supplied genomic peaks against the selected motif collection. Native matches output is boolean; scores output retains matches/scores/counts, while positions output retains 1-based closed genomic hits with strands and scores. n_matches counts peak/motif incidences for matrices and is null for positions; n_positions counts native genomic hits. Ordered peaks and motif metadata remain available. Counts, clustering, chromVAR backgrounds and deviations are not computed. parameters.kwargs contains exact supplied native arguments; omitted optional arguments use native defaults, not invented user instructions. Sequence matches are not expression, binding, enrichment or causal evidence. The actual mode-specific files and ordered metadata are downloadable from the accepted result.',
    'compute_motif_accessibility': 'Native chromVAR measures motif-associated accessibility with GC/accessibility-matched backgrounds. X is bias-corrected deviation; z-scores are separate. High variability or group mean is descriptive, not motif enrichment, expression, uniquely identified TF activity, physical binding, causality or replicate-level condition significance. Related TF motifs may be indistinguishable. Supplied groups, including vendor clusters, are not validated cell types. Preserve undefined values, original axes, actual source count semantics, collection and genome identities. Downloads and the native heatmap are available from accepted results without repeating science.',
    'prepare_scatac_regulatory_sequences': 'Observed scATAC region selection and exact reference extraction, without model inference. Detection fractions and differences are descriptive, never statistical significance or FDR. DA statistics retain the actual group and numerator-versus-denominator condition contrast, never inferred cell-type comparisons. Source peaks and real extracted windows are distinct. Midpoint anchors are not measured summits. Unstranded regions use reference plus orientation. Exact FASTA, BED and evidence downloads are available. An annotation is not automatically a supported model target; model predictions and observed ATAC remain separate, with no enhancer-function or experimental-validation claim.',
    'generate_regulatory_sequences': 'Synthetic regulatory DNA candidates, not verified enhancers or functional cCREs. Exact condition is a training label, not predicted or measured activity. GC fractions, entropy in bits (maximum 2), homopolymers and all-pairs position-wise Hamming describe batch composition; they do not establish training novelty, repeat-family annotation or biological diversity. Duplicate sequences are retained; duplicate_sequences is total minus unique. Compare sets only using pinned descriptors with exact result attribution. Optional DHS64 predictions are separate padded in silico evidence, not generator validation. Never fabricate genomic coordinates or flanks.',
    'optimize_regulatory_sequences': 'DeepPBMC predicts human PBMC peak accessibility, not enhancer activity or gene expression. Native weighted difference is target minus the weighted comparison sum divided by seven, even with a single comparison condition. It penalizes comparison score increases and rewards decreases; it does not bound absolute changes. Use recorded comparison_scores directly when available, never mistake the scaled penalty for the comparison score. Actual changed bases differ from iterations. Improved model objective is not biological validation. Exact candidate examples contain original and candidate scores, actual substitutions, protected-region satisfaction and non-improving steps. Never compare these scores numerically to DHS64 scores.',
    'interpret_regulatory_sequences': 'Native signed Integrated Gradients describes model-predicted accessibility contributions for the recorded orientation and fixed group. Unknown tokens, unencoded bases and reference padding carry no informative nucleotide evidence.',
    'annotate_regulatory_motifs': 'Tomtom reports similarity between query and reference motif matrices. Each row retains its own p, E and q values and belongs to the recorded reporting rule. Candidate windows and aligned segments have distinct coordinates. Enrichment, TF binding and causal activity are separate experimental or statistical questions.',
    'train_regulatory_sequence_model': 'EpiZooSeq fits observed group-level accessibility using fixed EpiZoo group embeddings and DNA. Interpret losses and optimizer updates as training observations. Preserve the recorded measurement and held-out partitions.',
    'predict_regulatory_sequences': 'EpiZooSeq returns nonnegative continuous accessibility in its fixed trained cell-group context. The queried DNA species can differ from the model cell-context species. DHS64 predicts human DNase accessibility. Continuous scores are transformed signal and may be negative; sigmoid scores predict peak calls, not enhancer functionality. Fold spread is disagreement, not calibrated uncertainty. Sequences are not cells. Scores are not measured biology or gene expression. All values and examples retain exact sequence/condition identity.',
    'evaluate_regulatory_predictions': 'Metrics compare exactly matched supplied observations in the prediction target measurement. EpiZooSeq uses log1p(1000 × max(x, 0)) for peak/window PCC. Genomic-position track evaluation uses log1p(x) per matched group. DHS64 reports head-specific DNase metrics. No inferred assay equivalence, training independence or experimental validation.',
    'annotate_scATAC_cell_types': 'Cell-type assignments are computational predictions, not independently validated biological identities or calibrated confidence.',
    'build_scATAC_cell_by_ccre': 'Matrix dimensions and count summaries describe structure and value semantics, not biological quality.',
    'build_scATAC_cell_by_features': 'Matrix dimensions and count summaries describe structure and value semantics, not biological quality.',
    'extract_ccre_embeddings': 'Observations are unique joint cCRE tokens. The vectors are learned identity checkpoint rows, excluding special tokens. A shared token may represent several original genomic intervals.',
    'analyze_ccre_evolution': 'Shared and species-specific refer to the accepted joint coordinate map. Each token contributes once to composition. Promoter fractions use shared-token and all-token denominators. A cluster without shared tokens has an undefined shared-token fraction.',
    'analyze_variant_prioritization': 'The evaluated unit is one mutation–cCRE score row within each selected reference population and optional mutation cancer label. Directional LoA is negative mean local log2 fold change. The inclusive linear quantile retains all ties and applies no sign filter. Nearest gene is positional evidence. Candidate genes are deduplicated by gene ID. Comparison coverage labels complete, partial, disjoint, or missing operand. Blank counterpart memberships and unavailable exclusive proportions carry no negative evidence. Observed candidates and shared hits remain reportable. Model-control differences are recorded separately.',
    'analyze_driver_gene_enrichment': 'The four cells count evaluated mutation–cCRE rows. Background is the remaining evaluated rows. Unmapped rows are outside Tier 1. Fisher is two-sided. A nearest Tier 1 gene does not establish regulation or clinical relevance. Additional-hit percentages divide mutation hits assigned to model-specific Tier 1 genes by that model’s total high-impact Tier 1 hits. Exclusive counts and proportions require complete paired mutation coverage. In incomplete comparisons, only observed memberships and supported sharing may be interpreted.',
    'score_dna_variants': 'Native score is the absolute mean local log2 fold change among cells selected by full-decoder global impact. Signed local effect gives accessibility direction. Directional LoA is its negative. Use the recorded summary ranking_metric: directional_loa ranks descending within each population; historical summaries without this field ranked by absolute score. Effective inputs marked identical cannot distinguish the two sequences in SEAM. Coverage describes which altered bases reached informative tokens. A zero effect with represented input remains a model prediction. Each population selects sensitive cells independently. EpiZooCancer conditions each cell using the saved cancer label and embedding index, independently of the population used to select sensitive cells.',
    'enrich_transcription_factor_targets': 'Prepared results contain exact gene lists for manual submission. Imported results are researcher-supplied Metascape reports. A native_completed result was computed by official MSBio. LogP and Log(q-value) are base-10 logarithms with nonpositive sign. Unreported cells do not supply a P-value or known evaluation status. Differing enrichment significance does not test TF activity change.',
    'analyze_gwas_enrichment': 'N and n count original reference and target intervals; K and O count intervals intersecting at least one trait-associated locus. Catalog inputs are curated association sites, not independently revalidated molecular SNP types. Expected overlap is the mean of stored equal-size null draws. Empirical P is the upper tail with the plus-one correction; BH applies only to the recorded family of valid tests. No risk, causal mechanism, or difference between independently tested groups is established.',
    'analyze_motif_enrichment': 'MEME Suite XSTREME analyzes the exact sequence groups. Separate common-panel SEA evidence is comparable by exact accession and version. Tomtom q-values measure matrix similarity. Independent enrichment values do not test group differences. Motifs provide sequence evidence without demonstrated TF binding, activity, or functional conservation. Report any partial or empty outcome explicitly.',
    'enrich_gene_ontology': 'GOATOOLS classic two-sided Fisher tests with BH correction separately within each gene set and namespace. Use exact annotated or custom denominators and retain depleted and non-significant terms. Independent species results do not test between-species differences.',
    'identify_macro_ccres': 'Candidates are directed cosine neighbors within actual Louvain clusters. Gene relationships use transcript-start proximity and explicit identifiers. Fisher comparisons exclude unresolved evidence. Repeated elements or genes can make pairs dependent. These are candidates for functional analogy.',
    'initialize_epizoo_joint_model': 'The complete anchor vocabulary and all partner memberships are retained. Multiple partner cCREs may share one joint token. Initialization performs zero optimizer updates.',
    'compare_cross_species_cells': 'Harmony uses species as the batch covariate. UMAP is descriptive. Alignment alone does not establish conserved cell identities.',
    'transfer_cross_species_cell_labels': 'Each species is centered independently before cosine search and majority voting. Winning neighbor fractions measure agreement. Only a separately established comparison with original query annotations assesses accuracy.',
    'initialize_epizoo_species_model': 'Mapping coverage measures target intervals inheriting retained reference identity and decoder rows. Initialization records zero optimizer updates.',
    'posttrain_epizoo_model': 'Post-training warm-starts the selected EpiZooX checkpoint with a fresh optimizer and scheduler. Attempted steps, applied optimizer updates and AMP skips are distinct. Finite losses and completed updates do not establish biological convergence or better embeddings. Independent UMAP layouts cannot establish improvement.',


    'inspect_scATAC': 'Inspection reports stored matrix structure and observed metadata. Stored labels and associations do not establish biological identities or processing history.',
}


def _unsafe_fact_field(field):
    return field == 'path' or field.endswith('_path') or field in {
        'workspace_root', 'authority_payload', 'api_key', 'credentials',
        'provider_endpoint', 'base_url', 'provider_prompt',
    }


def _unsafe_fact_value(value):
    """Omit a whole unsafe field; never rewrite or reinterpret scientific values."""
    if isinstance(value, Mapping):
        return any(_unsafe_fact_field(k) or _unsafe_fact_value(child) for k, child in value.items())
    if isinstance(value, (tuple, list)):
        return any(_unsafe_fact_value(child) for child in value)
    return isinstance(value, str) and (value.startswith(('/', '~/', 'file://'))
        or len(value) > 2 and value[0].isalpha() and value[1:3] in (':\\', ':/'))


@dataclass(frozen=True)
class DetailRequest:
    """Exact reviewed section, optional subject, and owner-order record bound."""
    CATEGORICAL_SECTIONS = ('categorical_fields', 'category_counts', 'category_association')
    MAX_LIMIT = 32
    section: str
    subject: str | None = None
    limit: int = 8
    candidate: str | None = None
    field: str | None = None
    other_field: str | None = None
    offset: int = 0
    comparison: Mapping | None = None

    def __post_init__(self):
        from .turn_decisions import protocol_integer
        object.__setattr__(self, 'offset', protocol_integer(self.offset))
        object.__setattr__(self, 'limit', protocol_integer(self.limit))
        if (type(self.section) is not str or not 0 < len(self.section) <= 128
                or self.subject is not None and (type(self.subject) is not str or not 0 < len(self.subject) <= 128)
                or self.candidate is not None and (type(self.candidate) is not str or not 0 < len(self.candidate) <= 128)
                or not 1 <= self.limit <= self.MAX_LIMIT):
            raise ValueError('Invalid bounded detail request.')
        if (type(self.offset) is not int or self.offset < 0
                or any(v is not None and (type(v) is not str or not 0 < len(v) <= 256)
                       for v in (self.field, self.other_field))):
            raise ValueError('Invalid categorical detail operands.')
        categorical = self.section in self.CATEGORICAL_SECTIONS
        if categorical:
            if self.subject is not None or self.candidate is not None:
                raise ValueError('Categorical fields are distinct from annotation group subjects.')
            if self.section != 'categorical_fields' and self.field is None:
                raise ValueError('Select an exact categorical field.')
            if self.section == 'category_association' and self.other_field is None:
                raise ValueError('Select both categorical fields.')
        elif self.section in ('qdm_predictions', 'grouped_results'):
            if any(v is not None for v in (self.field, self.other_field, self.candidate, self.comparison)):
                raise ValueError('This detail uses an optional exact subject and a bounded page.')
        elif self.section in SEQUENCE_SECTIONS:
            if (self.comparison is not None or self.other_field is not None
                    or self.section != 'motif_matches' and (self.field is not None or self.candidate is not None)):
                raise ValueError('Sequence detail uses a recorded profile or candidate and a bounded page.')
        elif self.field is not None or self.other_field is not None or self.offset or self.comparison is not None:
            raise ValueError('Unsupported detail operands.')
        if self.section != 'category_association' and (self.other_field is not None or self.comparison is not None):
            raise ValueError('Only association reads accept a second source.')
        if self.comparison is not None:
            object.__setattr__(self, 'comparison', freeze_json_mapping(self.comparison, 'comparison'))

    @classmethod
    def categorical_schema(cls, *, second_target=False, comparison=False):
        """Current categorical operands; evidence availability stays downstream.

        A two-target question can request independent counts. Execution delivery
        comparisons always name two qualified fields and a comparison section.
        """
        from .turn_decisions import _object
        field = dict(type='string', minLength=1, maxLength=256)
        if comparison:
            field = dict(field, pattern=r'^(source:|result:).+')
        optional = {'anyOf': [field, {'type': 'null'}]}
        variants = []
        descriptions = dict(categorical_fields='List field names and roles only.',
            category_counts='Read observed labels and counts for one field.',
            category_association='Read paired counts, correspondence and actual label agreement for two fields.')
        for section in cls.CATEGORICAL_SECTIONS:
            if comparison and section == 'categorical_fields':
                continue
            variants.append(_object(dict(
                section=dict(type='string', enum=[section], description=descriptions[section]),
                field=optional if section == 'categorical_fields' else field,
                other_field=(field if comparison or section == 'category_association' else
                             optional if section == 'category_counts' and second_target else {'type': 'null'}),
                offset=dict(type='integer', minimum=0),
                limit=dict(type='integer', minimum=1, maximum=cls.MAX_LIMIT))))
        return {'anyOf': variants}


@dataclass(frozen=True)
class EvidenceFact(_JsonModel):
    """A whole field, never a silently sliced list. Available null is a value."""
    field: str
    status: Literal['available', 'unavailable', 'omitted']
    value: object = None
    source_pointer: str | None = None
    reason: str | None = None
    artifact_sha256: str | None = None
    artifact_name: str | None = None
    derivation: Mapping | None = None

    def __post_init__(self):
        object.__setattr__(self, 'value', freeze_json_mapping({'value': self.value}, 'fact')['value'])
        if self.derivation is not None:
            object.__setattr__(self, 'derivation', freeze_json_mapping(self.derivation, 'derivation'))


@dataclass(frozen=True)
class EvidenceSource(_JsonModel):
    output_locator: Mapping
    source_run_result_sha256: str
    tool_name: str
    result_contract: str
    recovery_identity: str
    evidence_sha256: str
    evidence_schema_version: int
    step_pointer: str
    verification_checks: tuple[str, ...]
    authority_sha256: str | None
    authority_scope: str | None
    depends_on: tuple[str, ...]
    prior_outputs: tuple[Mapping, ...]

    def __post_init__(self):
        object.__setattr__(self, 'output_locator', freeze_json_mapping(self.output_locator, 'locator'))
        object.__setattr__(self, 'prior_outputs', tuple(
            freeze_json_mapping(item, 'prior_output') for item in self.prior_outputs))


@dataclass(frozen=True)
class DialogueEvidence(_JsonModel):
    session_id: str
    revision_id: str
    output_name: str
    status: Literal['available', 'unavailable', 'unsupported']
    reason: str | None = None
    generation: int | None = None
    is_active: bool | None = None
    source: EvidenceSource | None = None
    facts: tuple[EvidenceFact, ...] = ()
    coverage: tuple[EvidenceFact, ...] = ()
    unselected_fields: tuple[str, ...] = ()
    evidence_scope: str = 'accepted_persisted_summary'
    detail: tuple[EvidenceFact, ...] = ()
    limitations: tuple[str, ...] = EVIDENCE_SCOPE_LIMITATIONS


class _Unavailable(ValueError):
    pass


class _Unsupported(ValueError):
    pass


def _one(items):
    if len(items) != 1:
        raise _Unavailable('missing_or_ambiguous_binding')
    return items[0]


def _bytes(value):
    return json.dumps(_serialize(value), ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode('utf-8')


def _accepted(sessions, state, revision, output):
    sessions._validate_revision(revision)
    run, value, evidence_sha = _accepted_run(sessions, state, output.run_id)
    step, planned = _run_step(run, output.step_id)
    if (step.result is None or digest(step.to_dict()) != output.accepted_step_sha256
            or output.output_key not in step.result):
        raise _Unavailable('source_step_not_accepted')
    return run, step, planned, value, evidence_sha


def _run_step(run, step_id):
    step = _one([s for s in run.steps if s.step_id == step_id])
    planned = _one([s for s in run.plan.steps if s.step_id == step_id])
    if (step.status.value != 'SUCCEEDED' or step.result is None or step.error is not None
            or step.tool_name != planned.tool_name or step.verification is None
            or not step.verification.passed or step.verification.target_type != 'step'
            or step.verification.target_id != step.step_id):
        raise _Unavailable('source_step_not_accepted')
    return step, planned


def _accepted_run(sessions, state, run_id):
    app = sessions._application
    run = app.run_store.load(run_id).to_run_result()
    turn = _one([t for t in state.turns if t.run_id == run_id and t.completion_files])
    run_sha = digest(run.to_dict())
    if (turn.status not in {'activated', 'stale'} or run.status.value != 'SUCCEEDED'
            or run.planning_only or run.plan is None or run.verification is None
            or not run.verification.passed or run.verification.target_type != 'run'
            or run.verification.target_id != run.plan.plan_id or run.errors
            or run_sha != turn.run_result_sha256):
        raise _Unavailable('source_run_not_accepted')

    # run_paths() creates missing directories; derive this existing canonical path
    # using the workspace's identity function instead. Reads must not repair state.
    workspace = app._workspace
    path = workspace.runs / workspace.run_digest(run.run_id) / 'evidence' / ANALYSIS_EVIDENCE_FILENAME
    completion = _one([f for f in turn.completion_files if f.path == str(path)])
    workspace.require_regular_file(path)
    if path.resolve(strict=True) != path:
        raise _Unavailable('unsafe_evidence_path')
    evidence_limit = MAX_EVIDENCE_BYTES
    if any(s.tool_name == 'annotate_scATAC_cell_types' for s in run.steps):
        # Complete native parameter arrays can exceed the generic envelope bound.
        # The envelope is shared by every step in this accepted run, including
        # its UMAP. It retains its hash and the selected step's compact fact caps.
        from agent.tools.analysis.hierarchical_annotation import EVIDENCE_MAX_BYTES
        evidence_limit = EVIDENCE_MAX_BYTES
    with path.open('rb') as stream:
        raw = stream.read(evidence_limit + 1)
    if len(raw) > evidence_limit:
        raise _Unavailable('evidence_size_limit')
    if hashlib.sha256(raw).hexdigest() != completion.sha256:
        raise _Unavailable('evidence_digest_mismatch')
    value = json.loads(raw, object_pairs_hook=_reject_duplicate_keys, parse_constant=_reject_constant)
    if (type(value) is not dict or type(value.get('schema_version')) is not int
            or value['schema_version'] != ANALYSIS_EVIDENCE_SCHEMA_VERSION
            or value.get('artifact_type') != ANALYSIS_EVIDENCE_ARTIFACT_TYPE):
        raise _Unsupported('unsupported_evidence_contract')
    if (value.get('status') != 'success' or value.get('run') != dict(
            run_id=run.run_id, request_id=run.request_id, plan_id=run.plan.plan_id,
            planner_name=run.plan.planner_name, source_run_status=run.status.value,
            plan_sha256=digest(run.plan.to_dict()), source_run_result_sha256=run_sha)):
        raise _Unavailable('evidence_source_mismatch')
    if (value['provenance']['evidence_projection_version'] != ANALYSIS_EVIDENCE_SCHEMA_VERSION
            or value['provenance']['trace_sha256'] != digest([e.to_dict() for e in run.trace])):
        raise _Unavailable('evidence_provenance_mismatch')
    return run, value, completion.sha256


def _step_summary(sessions, run, step, planned, value):
    """Read one exact accepted step summary, including a named same-run source."""
    projection = tool_projection(step.tool_name, step.result)
    if projection is None:
        raise _Unsupported('unsupported_tool')
    spec = sessions._application.registry.get(step.tool_name)
    if (frozenset(spec.result_contract.required_fields) != projection.contract_fields
            or spec.recovery_policy_version != projection.recovery_identity):
        raise _Unsupported('unsupported_result_contract')
    identities = {_bytes(i): i for i in value['provenance']['registry_tool_identities']
                  if i['tool_name'] == step.tool_name}
    # A tool can legitimately occur more than once in a run; its contract must
    # still have exactly one identity. Steps are resolved separately by exact ID.
    identity = _one(list(identities.values()))
    if identity != dict(tool_name=step.tool_name, result_contract=spec.result_contract.name,
                        recovery_identity=projection.recovery_identity):
        raise _Unsupported('unsupported_result_contract')
    index, evidence = _one([(i, s) for i, s in enumerate(value['steps']) if s['step_id'] == step.step_id])
    if (evidence['tool_name'] != step.tool_name or evidence['recovery_identity'] != projection.recovery_identity
            or evidence['attempt_count'] != step.attempt_count
            or evidence['verification']['passed'] is not True
            or evidence['verification']['freshly_verified'] is not True
            or not all(type(c) is str for c in evidence['verification']['check_names'])
            or type(evidence['facts']) is not dict):
        raise _Unavailable('evidence_step_mismatch')
    facts = evidence['facts']
    # Base projected fields must agree with the exact accepted lightweight result.
    # Additional facts are the already-reviewed derived projection in the pinned
    # evidence, not fields discovered in arbitrary result payloads or raw files.
    if any(k not in facts or k not in step.result or _bytes(facts[k]) != _bytes(step.result[k])
           for k in projection.fact_fields):
        raise _Unavailable('evidence_fact_mismatch')
    if len(facts) > MAX_FIELDS:
        raise _Unavailable('evidence_field_limit')
    workflow = _one([s for s in value['workflow']['ordered_steps'] if s['step_id'] == step.step_id])
    if workflow != dict(step_id=step.step_id, tool_name=step.tool_name, depends_on=list(planned.depends_on)):
        raise _Unavailable('evidence_lineage_mismatch')
    return spec, projection, index, evidence








def _selection_parameter_facts(sessions, run, step, planned, evidence):
    """Attribute the pinned owner's exact thresholds without inventing defaults."""
    if step.tool_name != 'select_scATAC_cells':
        return ()
    from agent.tools.data.scatac_selection_profile import REQUIRED, OPTIONAL, thresholds
    names = (*REQUIRED, *OPTIONAL)
    effective = evidence['facts'].get('effective_thresholds')
    # Historical summaries can omit the owner threshold projection. They remain
    # readable, but cannot establish the additional parameter-origin facts.
    if not isinstance(effective, Mapping) or set(effective) != set(names):
        return ()
    spec = sessions._application.registry.get(step.tool_name)
    try:
        for name in names:
            declaration = name in planned.arguments
            if declaration != (name in step.resolved_arguments):
                raise ValueError('Threshold argument presence differs.')
            if declaration:
                argument = (spec.required_arguments | spec.optional_arguments)[name]
                argument.validate(name, planned.arguments[name])
                argument.validate(name, step.resolved_arguments[name])
                if _bytes(planned.arguments[name]) != _bytes(step.resolved_arguments[name]):
                    raise ValueError('Threshold argument differs.')
        # The existing owner performs exact decimal/rational normalization and
        # optional omission handling. No conversational threshold rules exist.
        if _bytes(thresholds(step.resolved_arguments)) != _bytes(effective):
            raise ValueError('Effective owner threshold differs.')
    except (ValueError, TypeError, KeyError) as exc:
        raise _Unavailable('selection_arguments_mismatch') from exc
    run_index = _one([i for i, item in enumerate(run.steps) if item.step_id == step.step_id])
    return (EvidenceFact('selection_threshold_origins', 'available',
        {name: 'explicit_execution_argument' if name in step.resolved_arguments
         else 'existing_owner_default' for name in names},
        f'/steps/{run_index}/resolved_arguments', reason='accepted_execution_argument_presence',
        artifact_sha256=digest(run.to_dict()), artifact_name='accepted_run_result'),)


def _explicit_user_parameter_facts(sessions, state, run, step, planned):
    """A Session declaration proves user origin only for its exact admitted run.

    Execution argument presence alone never establishes how a historical value
    was supplied. Follow only recorded continuation links; conversation order or
    matching values in unrelated turns confer no attribution.
    """
    turn = _one([t for t in state.turns if t.run_id == run.run_id])
    matches = [i for i in state.interactions if i.turn_id == turn.turn_id]
    if not matches:
        return ()
    interaction = _one(matches)
    admitted = interaction.admitted or {}
    if (admitted.get('kind') != 'execute' or admitted.get('operation') != 'plan'
            or admitted.get('request_id') != run.request_id):
        return ()
    from .dialogue_execution import _argument_fields, _check_parameter_plan, _bind_arguments
    from .turn_decisions import _scientific_arguments, ExplicitArgument
    indices = {item.turn_id: n for n, item in enumerate(state.interactions)}
    linked, current = [], interaction
    while current is not None:
        if len(linked) >= MAX_FIELDS:
            raise _Unavailable('session_parameter_record_limit')
        linked.append(current)
        record = current.admitted or {}
        continuation = record.get('parameter_continuation', record.get('continuation'))
        canonical = current.preparation
        if canonical is not None:
            parent_id = canonical['previous']
        elif continuation is not None:
            parent_id = continuation.get('binding_turn_id', continuation.get('origin_turn_id'))
        else:
            parent_id = None
        if parent_id is None:
            break
        parent = _one([i for i in state.interactions if i.turn_id == parent_id])
        if (indices[parent.turn_id] >= indices[current.turn_id]
                or (canonical is None and (parent.base_generation != interaction.base_generation
                    or parent.base_revision_id != interaction.base_revision_id))
                or (canonical is not None and (parent.preparation is None
                    or parent.preparation['task_id'] != canonical['task_id']))):
            raise _Unavailable('session_parameter_binding_mismatch')
        current = parent
    linked.reverse()
    structured = False
    scope_origins = []
    try:
        functions = []
        for current in linked:
            record = current.admitted or {}
            arguments = ([] if record.get('argument') is None else [record['argument']])
            arguments += list(record.get('arguments', ()))
            arguments = _scientific_arguments(_serialize(arguments))
            fields = _argument_fields(sessions._application.registry, current, declarations=arguments)
            from .preparation_state import argument_origin
            source = argument_origin(state.interactions, current)
            while (source.admitted or {}).get('scope_selection') is not None:
                source = _one([i for i in state.interactions if i.turn_id == source.admitted['scope_selection']])
                if source not in scope_origins:
                    scope_origins.append(source)
            if not fields and source is not current:
                fields = _argument_fields(sessions._application.registry, source, declarations=arguments)
            # Validate each original declaration without rebinding siblings into
            # one flat input map. The shared binder owns their distinct scopes.
            for declaration in arguments:
                _bind_arguments(sessions._application.registry, source.utterance, {},
                    (declaration,), field_choices=fields)
                structured = structured or isinstance(declaration, ExplicitArgument)
                if declaration.argument == 'function_name':
                    functions.append(_serialize(vars(declaration)))
        from .structured_parameters import (bound_records, matches, effective_value,
                                            preparation_parameter_values, project_species_parameter)
        registry = sessions._application.registry
        from .structured_parameters import parameter_projection
        from .pt_preparation import PT_TRAIN, TOOL
        from agent.tools.analysis.cell_representation import PT_DECLARATIONS
        projected = parameter_projection(admitted, state.interactions, registry, interaction=interaction)
        # Attribute literal settings only. A derived positive list is a scientific result.
        if any(s.tool_name == PT_TRAIN for s in run.plan.steps):
            projected = [r for r in projected if not (
                r['tool'] == PT_TRAIN and r['argument'] in PT_DECLARATIONS
                or r['tool'] == TOOL and not any(s.tool_name == TOOL and r.get('step_id') in (None, s.step_id)
                                                  for s in run.plan.steps))]
        consumers = _check_parameter_plan(registry, run.plan, admitted, state.interactions,
                                          interaction=interaction, rows=projected)
        rows = bound_records(admitted, state.interactions, registry, interaction=interaction)
        resolved = step.resolved_arguments
        # The terminal worker invocation starts with the entry operation.
        # Its own native parameters live in the explicitly identified successor.
        successors = resolved.get('continuous_operations', ())
        if successors and successors[-1].get('step_id') == step.step_id:
            from agent.tools.analysis.native_matrix import HANDOFF_ARGUMENTS
            resolved = {**{key: value for key, value in resolved.items() if key not in HANDOFF_ARGUMENTS},
                        **successors[-1]}
        prepared = {row['argument']: row['value']
                    for row in preparation_parameter_values(interaction, state.interactions, registry)
                    if row['step_id'] == step.step_id and row['tool'] == step.tool_name
                    and row['native_function'] == planned.arguments.get('function_name')}
        names = {}
        for row in rows + functions:
            name = row['argument']
            if (row['tool'] != step.tool_name or (step.step_id, name) not in consumers
                    or step.step_id not in {candidate.step_id for candidate in matches(run.plan, row, registry, admitted)}):
                continue
            expected = row['value'] if name == 'function_name' else effective_value(row, rows, admitted['inputs'], registry)
            declared = row['value']
            if name in prepared:
                if name != 'kwargs':
                    # The scoped answer owns the final value, including removal.
                    continue
                declared = {k: v for k, v in declared.items() if k not in prepared[name]}
            planned_value = planned.arguments.get(name)
            resolved_value = resolved.get(name)
            if step.tool_name == 'annotate_scATAC_cell_types' and name in ('species', 'tissue'):
                # The shared plan check above qualifies the canonical projection.
                # Keep the quoted value exact and require the plan and execution
                # to agree on the selected annotation scope.
                if _bytes(expected) != _bytes(declared) or _bytes(resolved_value) != _bytes(planned_value):
                    raise ValueError('Declaration differs from exact accepted execution.')
            elif name == 'kwargs':
                for value in (expected, planned_value, resolved_value):
                    if not isinstance(value, Mapping) or any(k not in value or _bytes(value[k]) != _bytes(v)
                                                           for k, v in declared.items()):
                        raise ValueError('Declaration differs from exact accepted execution.')
            else:
                projected = project_species_parameter(registry, step.tool_name, name, declared, planned_value)
                if (_bytes(expected) != _bytes(declared) or _bytes(projected) != _bytes(planned_value)
                        or _bytes(planned_value) != _bytes(resolved_value)):
                    raise ValueError('Declaration differs from exact accepted execution.')
            names[name] = 'explicit_user_instruction'
        for name, expected in prepared.items():
            for arguments in (planned.arguments, resolved):
                value = arguments.get(name)
                if name == 'kwargs' and isinstance(value, Mapping):
                    value = {k: value[k] for k in expected if k in value}
                if _bytes(value) != _bytes(expected):
                    raise ValueError('Preparation answer differs from exact accepted execution.')
            if expected is not None:
                names[name] = 'explicit_user_instruction'
        if prepared:
            from .preparation_state import active_answers
            structured = structured or any(
                answer['step_id'] == step.step_id and answer['kind'] in ('scalar', 'resource')
                and answer['provenance'] == 'exact_submission'
                for answer, _ in active_answers(state.interactions, interaction.preparation))
    except (ValueError, TypeError, KeyError) as exc:
        raise _Unavailable('session_parameter_binding_mismatch') from exc
    if not names:
        return ()
    # Presentation/status completion does not change an admitted declaration.
    # Pin only the immutable received text, admitted binding and captured scope.
    captured = linked + [i for i in scope_origins if i not in linked]
    records = {'interactions': [dict(turn_id=i.turn_id, utterance=i.utterance,
        base_revision_id=i.base_revision_id, base_generation=i.base_generation,
        admitted=_serialize(i.admitted), **({} if i.preparation is None else dict(preparation=_serialize(i.preparation))),
        **({} if not structured else dict(
            structured_submission={k: _serialize(i.submission[k]) for k in ('parameter_overrides', 'clarification_choice')
                                   if k in (i.submission or {})}))) for i in captured]}
    return (EvidenceFact('explicit_user_parameters', 'available',
        dict(tool=step.tool_name, step_id=step.step_id, parameters=names), '/interactions',
        reason='accepted_structured_session_declarations' if structured else 'accepted_utterance_bound_session_declarations',
        artifact_sha256=digest(records), artifact_name='accepted_session_interactions'),)


def _historical_group_summary(run, step, cache):
    """Read a missing legacy summary only from the exact surviving grouping slot."""
    from agent.tools.analysis import categorical, cell_result
    from agent.tools._file_identity import snapshot
    if 'grouping_summary' in step.result['parameters']:
        return None
    owner = step
    if unit_id := step.result.get('execution_unit'):
        owner, _ = _run_step(run, unit_id)
    result = owner.result
    descriptor = cell_result.describe(step.tool_name, dict(
        step.result, contract_version=result['contract_version'], matrix_path=result['matrix_path']))
    if descriptor is None or not descriptor['grouping']:
        return None
    field = descriptor['grouping']
    slot = 'obs.' + field
    operations = result.get('scientific_operations', ())
    if operations:
        # The aggregate can retain earlier slots. Attribute the observation to
        # its last writer only, with an unchanged population through publication.
        writers = [i for i, operation in enumerate(operations) if slot in operation['result_slots']]
        if not writers or slot not in result['result_slots']:
            return None
        index = writers[-1]
        from agent.orchestration.executor import PlanExecutor
        unit = PlanExecutor.recorded_unit({p.step_id: p for p in run.plan.steps}, owner)
        if (len(unit) == len(operations) and unit[index].step_id != step.step_id
                or len(unit) != len(operations) and index != len(operations) - 1):
            return None
        if any(op['n_cells'] != step.result['n_cells']
               or not cell_result.describe(step.tool_name, dict(op,
                   contract_version=result['contract_version'], matrix_path=result['matrix_path']))['preserves_cell_identity']
               for op in operations[index + 1:]):
            return None
    path, sha = result['matrix_path'], result['matrix_sha256']
    try:
        observed = snapshot(path)
        key = (path, sha, field, observed)
        if key not in cache:
            _, values = categorical.observations(path, sha, field)
            cache[key] = categorical.grouping_summary(
                values, field, dbscan=step.result['function_name'] == 'snapatac2.tl.dbscan')
        summary = cache[key]
        if snapshot(path) != observed or summary['n_observations'] != step.result['n_cells']:
            raise ValueError('Accepted grouping population or artifact changed.')
    except (ValueError, OSError, KeyError, TypeError):
        return EvidenceFact('grouping_summary', 'unavailable', reason='accepted_grouping_unavailable')
    return EvidenceFact('grouping_summary', 'available', summary, '/obs/' + field,
        artifact_name='accepted_categorical_observations', artifact_sha256=sha,
        derivation=dict(read_version=categorical.READ_VERSION, sources=[dict(
            artifact_sha256=sha, field=field, location='result', role='computational_assignment',
            run_id=run.run_id, step_id=owner.step_id, accepted_step_sha256=digest(owner.to_dict()))]))


def _publication_model_facts(run, step, run_sha):
    """Read model roles from the accepted publication, including pre-existing Runs."""
    authority = step.verification.artifact_authority or {}
    manifest = authority.get('resources', {}).get('manifest_identity', {})
    index = next(i for i, item in enumerate(run.steps) if item.step_id == step.step_id)
    pointer = f'/steps/{index}/verification/artifact_authority/resources/manifest_identity/'
    if manifest.get('provenance', {}).get('model_source') == 'external':
        yield EvidenceFact('model_source', 'available', 'external', pointer + 'provenance/model_source',
                           artifact_name='accepted_run_result', artifact_sha256=run_sha)
    if step.tool_name == 'infer_reference_embeddings' and manifest.get('reference'):
        from agent.report.evidence import reference_models
        roles = reference_models(manifest)
        if roles:
            yield EvidenceFact('representation_models', 'available', roles, pointer + 'reference',
                               artifact_name='accepted_run_result', artifact_sha256=run_sha)


def _project(sessions, state, revision, locator, fields, detail, *, accepted,
             historical_counts=None, operation=None):
    run, step, planned, value, evidence_sha = accepted
    spec, projection, index, evidence = _step_summary(sessions, run, step, planned, value)
    facts, step_pointer, parameters = evidence['facts'], f'/steps/{index}', {}
    operation_pointer = None
    if operation is None:
        parameters.update((fact.field, fact) for fact in (
            *_selection_parameter_facts(sessions, run, step, planned, evidence),
            *_explicit_user_parameter_facts(sessions, state, run, step, planned)))
    else:
        operation_index, record = operation
        facts = {key: record[key] for key in projection.fact_fields}
        run_index = next(i for i, item in enumerate(run.steps) if item.step_id == step.step_id)
        operation_pointer = f'/steps/{run_index}/result/scientific_operations/{operation_index}'
    if (operation is None and historical_counts is not None
            and step.tool_name in ('run_snapatac2', 'run_scanpy', 'run_episcanpy')):
        grouping = _historical_group_summary(run, step, historical_counts)
        if grouping is not None:
            parameters[grouping.field] = grouping
    if operation is None and (step.tool_name == 'infer_reference_embeddings' and 'representation_models' not in facts
                              or step.tool_name == 'score_dna_variants' and 'model_source' not in facts):
        for fact in _publication_model_facts(run, step, value['run']['source_run_result_sha256']):
            if fact.field not in facts:
                parameters[fact.field] = fact
    if len(set(facts) | set(parameters)) > MAX_FIELDS:
        raise _Unavailable('evidence_field_limit')
    authority = None if step.verification.artifact_authority is None else VerifiedArtifactAuthority(
        step.verification.artifact_authority)
    prior = tuple(dict(argument=k, run_id=r.binding.run_id, step_id=r.binding.step_id,
                       output_key=r.output_key, accepted_step_sha256=r.binding.accepted_step_sha256,
                       authority_sha256=r.binding.authority_sha256)
                  for k, r in planned.arguments.items() if isinstance(r, PriorOutputRef))
    source = EvidenceSource(locator, value['run']['source_run_result_sha256'], step.tool_name,
        spec.result_contract.name, projection.recovery_identity, evidence_sha,
        value['schema_version'], step_pointer, tuple(evidence['verification']['check_names']),
        None if authority is None else authority.identity_sha256,
        None if authority is None else authority.record['scope'], planned.depends_on, prior)

    def fact(key):
        if key in parameters:
            parameter = parameters[key]
            if parameter.status == 'available' and len(_bytes(parameter.value)) > MAX_FACT_BYTES:
                return replace(parameter, status='omitted', value=None, reason='field_size_limit')
            return parameter
        if key not in facts:
            return EvidenceFact(key, 'unavailable', reason='not_in_accepted_summary')
        pointer = (operation_pointer or f'{step_pointer}/facts') + '/' + key.replace('~', '~0').replace('/', '~1')
        if len(_bytes(facts[key])) > MAX_FACT_BYTES:
            return EvidenceFact(key, 'omitted', source_pointer=pointer, reason='field_size_limit')
        return EvidenceFact(key, 'available', facts[key], pointer,
            artifact_name=None if operation_pointer is None else 'accepted_run_result',
            artifact_sha256=None if operation_pointer is None else source.source_run_result_sha256)

    selected = tuple(sorted(set(facts) | set(parameters))) if fields is None else fields
    # Preserve the existing annotation coverage counter even for field-selected
    # access. No group lookup or annotation semantics are implemented here.
    coverage = (fact('branches_omitted'),) if step.tool_name == 'annotate_scATAC_cell_types' else ()
    result = DialogueEvidence(state.session_id, revision.revision_id, locator.get('name', step.step_id), 'available',
        generation=state.generation, is_active=state.active_revision_id == revision.revision_id,
        source=source, facts=tuple(fact(k) for k in selected), coverage=coverage,
        unselected_fields=tuple(sorted((set(facts) | set(parameters)) - set(selected))))
    if step.tool_name in RESULT_LIMITATIONS:
        result = replace(result, limitations=result.limitations + (RESULT_LIMITATIONS[step.tool_name],))
    if (step.tool_name == 'compute_motif_accessibility'
            and facts.get('parameters', {}).get('p_cutoff') == 0):
        result = replace(result, limitations=result.limitations + (
            'Known historical receipt recording defect: p_cutoff=0 was rounded during JSON serialization. '
            'It is not the actual motifmatchr cutoff and must not be described as the executed threshold. '
            'The actual cutoff cannot be recovered from this accepted summary field. '
            'The recorded value and accepted scientific arrays remain unchanged; do not invent a corrected historical record.',))
    if detail is not None:
        from .result_reading import read
        if detail.section not in detail_sections(step.tool_name):
            raise _Unsupported('unsupported_detail_section')
        categorical = detail.section in ('categorical_fields', 'category_counts', 'category_association')
        result = replace(result, detail=(
            read(sessions, state, run, step, detail, output_key=locator.get('output_key'))
            if categorical
            else _detail(sessions, step, detail)),
            evidence_scope=('accepted_summary_and_on_demand_facts' if categorical or detail.section == 'qdm_predictions'
                            else 'accepted_summary_and_published_detail'),
            limitations=tuple(x for x in result.limitations if x != 'Detailed sidecars and raw artifacts are not read.') + (
                'Detail is a bounded owner-order subset, not a ranking; omissions are not scientific absence.',) + (
                ('Categorical metadata and statistics are read after acceptance; derived statistics were not part of the original historical publication.',)
                if categorical else ()) + (
                ('Annotation detail is bounded by branch, recorded marker and candidate evidence. Complete tests and source evidence remain in the accepted sidecars.',)
                if detail.section == 'annotation_rationale' and detail.subject is None else ()))
    if len(_bytes(result)) > MAX_VIEW_BYTES:
        raise _Unavailable('evidence_view_size_limit')
    return result


def completion_views(sessions, state, targets, current, historical_counts):
    """Project the data dependencies of this completion's newly accepted outputs.

    Load each pinned run summary once. A scheduling edge alone does not consume
    a scientific result. A prior reference resolves in its producing revision.
    """
    revisions = {r.revision_id: r for r in state.revisions}
    origins = {r.run_id: r for r in state.revisions}
    envelopes, views, selected, pending, limitations, internal = {}, [], [], [], [], []
    seen, traversed = set(), set()

    def envelope(run_id):
        if run_id not in envelopes:
            envelopes[run_id] = _accepted_run(sessions, state, run_id)
        return envelopes[run_id]

    def visit(revision, run_id, step_id, expected, *, output=None, target=None, reference=None):
        run, value, sha = envelope(run_id)
        step, planned = _run_step(run, step_id)
        step_sha = digest(step.to_dict())
        if ((expected is not None and step_sha != expected)
                or (output is not None and (step_sha != output.accepted_step_sha256
                                            or output.output_key not in step.result))):
            raise _Unavailable('source_step_not_accepted')
        if reference is not None and reference.output_key not in step.result:
            raise _Unavailable('source_step_not_accepted')
        key = (run_id, step_id)
        traverse = key not in traversed and (target is None or run_id == current)
        if traverse:
            traversed.add(key)
            for ref in dict.fromkeys(r for r in planned.arguments.values()
                                    if isinstance(r, (StepOutputRef, PriorOutputRef))):
                if isinstance(ref, PriorOutputRef):
                    pending.append((ref.binding.run_id, ref.binding.step_id,
                                    ref.binding.accepted_step_sha256, ref))
                elif ref.step_id in planned.depends_on:
                    pending.append((run_id, ref.step_id, None, None))
        if target is None and key in seen:
            return
        seen.add(key)
        locator = (asdict(output) if output is not None else
            dict(run_id=run_id, step_id=step_id, accepted_step_sha256=step_sha))
        view = _project(sessions, state, revision, locator, None, None,
            accepted=(run, step, planned, value, sha), historical_counts=historical_counts)
        views.append(view)
        selected.append(target or dict(revision_id=revision.revision_id, output_name=view.output_name,
                                      accepted_step_sha256=step_sha, subject=None))
        # Explicit native sequences have one plan step. In a compiler-formed
        # unit the earlier operations already have independent plan step IDs.
        operations = planned.arguments.get('continuous_operations')
        if traverse and operations and len(step.result.get('scientific_operations', ())) > 1:
            internal.append((revision, locator, (run, step, planned, value, sha)))

    for target in targets:
        revision = revisions[target['revision_id']]
        output = _one([o for o in revision.outputs if o.name == target['output_name']])
        visit(revision, output.run_id, output.step_id, target['accepted_step_sha256'],
              output=output, target=target)
    for run_id, step_id, expected, reference in pending:
        try:
            origin = origins[run_id]
            run, value, _ = envelope(run_id)
            if origin.run_result_sha256 != value['run']['source_run_result_sha256']:
                raise _Unavailable('source_revision_not_accepted')
            if reference is not None:
                step, _ = _run_step(run, step_id)
                if step.tool_name != reference.binding.tool_name:
                    raise _Unavailable('source_step_not_accepted')
            output = min((o for o in origin.outputs if o.run_id == run_id and o.step_id == step_id),
                         key=lambda o: (o.name, o.output_key), default=None)
            visit(origin, run_id, step_id, expected, output=output, reference=reference)
        except (ValueError, TypeError, KeyError, RuntimeError, OSError):
            limitations.append(f'Accepted summary unavailable for dependency {step_id} in {run_id}.')
    for origin, locator, accepted in internal:
        operations = accepted[1].result['scientific_operations']
        for index, operation in enumerate(operations[:-1]):
            producing = {k: locator[k] for k in ('run_id', 'step_id', 'accepted_step_sha256')}
            producing['operation_index'] = index
            op_name = f"{locator['step_id']} operation {index + 1}"
            view = _project(sessions, state, origin, producing, None, None,
                            accepted=accepted, operation=(index, operation))
            views.append(replace(view, output_name=op_name))
            selected.append(dict(revision_id=origin.revision_id, output_name=op_name,
                accepted_step_sha256=locator['accepted_step_sha256'], subject=None))
    return selected, views, {key: value[0] for key, value in envelopes.items()}, limitations


def completion_fields(view, run, values, method_fields):
    """Keep receipt fields usable without sending native search diagnostics."""
    locator = view.source.output_locator
    step, _ = _run_step(run, locator['step_id'])
    owner_id = step.result.get('execution_unit', step.step_id)
    shared_dimensions = False
    later_slots = set()
    if owner_id != step.step_id or 'operation_index' in locator:
        from agent.orchestration.executor import PlanExecutor
        from agent.tools.analysis.cell_result import describe
        owner, _ = _run_step(run, owner_id)
        publications = owner.result['scientific_operations']
        scope = dict(contract_version=owner.result['contract_version'], matrix_path=owner.result['matrix_path'])
        descriptors = (describe(step.tool_name, dict(record, **scope)) for record in publications)
        shared_dimensions = all(d is not None and d['preserves_counts'] for d in descriptors)
        position = locator.get('operation_index')
        if position is None:
            unit = PlanExecutor.recorded_unit({p.step_id: p for p in run.plan.steps}, owner)
            position = next(i for i, member in enumerate(unit) if member.step_id == step.step_id)
        later_slots = {slot for record in publications[position + 1:] for slot in record['result_slots']}
    for key, value, pointer in values:
        if key in ('n_cells', 'n_features', 'measurement') and shared_dimensions:
            continue  # The terminal receipt describes the same matrix throughout this unit.
        if key in ('limitations', 'software_versions'):
            scope = view.source.tool_name if key == 'limitations' else (run.run_id, owner_id)
            identity = key, scope, _bytes(value)
            if identity in method_fields:
                continue
            method_fields.add(identity)
        if key != 'parameters' or not isinstance(value, Mapping):
            yield key, value, pointer
            continue
        for field, item in value.items():
            child = pointer + '/' + field.replace('~', '~0').replace('/', '~1')
            if field in ('kwargs', 'agent_selected_parameters') and 'effective_native_parameters' in value:
                continue
            if field in ('graph_inputs', 'cell_subset'):
                # Graph identity stays in the accepted receipt. The effective
                # representation, dimensions and selection criterion are below.
                continue
            if field == 'parameter_selection' and isinstance(item, Mapping):
                for name in ('origin', 'status', 'parameter', 'criterion', 'sample_count',
                             'selected_value', 'native_method_parameters', 'strategy', 'search_method', 'target_count',
                             'target_source', 'actual_count', 'matched', 'trial_count', 'nearest', 'accepted_trial'):
                    if name in item and item[name] is not None:
                        yield 'parameters.parameter_selection.' + name, item[name], child + '/' + name
                representation = (item.get('input') or {}).get('representation')
                if representation is not None:
                    yield ('parameters.parameter_selection.representation', representation,
                           child + '/input/representation')
                if item.get('status') == 'selected':
                    for i, candidate in enumerate(item['candidates']):
                        if candidate['value'] == item['selected_value']:
                            yield 'parameters.parameter_selection.selected_candidate', candidate, f'{child}/candidates/{i}'
                            break
            elif field == 'grouping_summary':
                if 'obs.' + item['field'] not in later_slots:
                    yield 'grouping_summary', item, child
            else:
                yield 'parameters.' + field, item, child


def detail_sections(tool):
    """One section inventory for application answering and interactive clients."""
    from .result_reading import CATEGORICAL_TOOLS
    return (SEQUENCE_DETAILS.get(tool, ()) + {'map_query_data': ('qdm_predictions',),
             'annotate_scATAC_cell_types': ('annotation_rationale',),
             'enrich_transcription_factor_targets': ('grouped_results',),
             'compare_cross_species_cells': ('representation_context',),
             'transfer_cross_species_cell_labels': ('representation_context',),
             'compute_scATAC_qc': ('length_histogram',)}.get(tool, ())
            + (('categorical_fields', 'category_counts', 'category_association')
               if tool in CATEGORICAL_TOOLS else ()))


def detail_request(view, subject):
    """Reviewed result shapes only; no language/intent routing or scientific work."""
    if view.source.tool_name == 'annotate_scATAC_cell_types':
        if subject is None:
            return DetailRequest('annotation_rationale')
        rows = next((f.value for f in view.facts if f.field == 'branch_summary' and f.status == 'available'), ())
        labels = [row.get('label') for row in rows if row['branch_id'] == subject]
        return DetailRequest('annotation_rationale', subject, candidate=labels[0] if len(labels) == 1 else None)
    if view.source.tool_name == 'compute_scATAC_qc' and subject is None:
        return DetailRequest('length_histogram')
    if subject is None:
        for section in ('grouped_results', 'representation_context'):
            if section in detail_sections(view.source.tool_name):
                return DetailRequest(section)
        # Use the existing categorical reader for an actual written grouping slot.
        if 'category_counts' in detail_sections(view.source.tool_name):
            function = next((f.value for f in view.facts if f.field == 'function_name' and f.status == 'available'), '')
            slots = next((f.value for f in view.facts if f.field == 'result_slots' and f.status == 'available'), ())
            if function.rsplit('.', 1)[-1] in ('leiden', 'louvain', 'kmeans', 'hc', 'dbscan'):
                fields = [slot.removeprefix('obs.') for slot in slots if slot.startswith('obs.')]
                if len(fields) == 1:
                    return DetailRequest('category_counts', field='result:' + fields[0])

    return None


def _qdm_predictions(result, request):
    """Read the original observation axis and selected label columns from this publication."""
    import h5py
    import pandas as pd
    from agent.tools._file_identity import checked_file, snapshots, unchanged
    from agent.tools.analysis.categorical import qdm_columns, selected_observations
    from agent.tools.analysis.cell_representation import OWNERS, QDM

    owner = OWNERS[QDM]
    path, sha = result['manifest_path'], result['manifest_sha256']
    manifest, _ = owner.load(path, sha)
    publication = owner.result(manifest, path, sha)
    query = publication['analysis_path']
    pin = publication['analysis_sha256']
    if (query, pin) != (result['analysis_path'], result['analysis_sha256']):
        raise _Unavailable('detail_result_binding_mismatch')
    provenance = manifest['provenance']
    if provenance.get('transfer_status') != 'performed':
        raise _Unavailable('qdm_predictions_unavailable')
    columns = qdm_columns(provenance['k'])
    left, right = columns['L2'], columns['cosine']
    truth = provenance.get('query_truth_label') or None
    if truth in (left, right):
        raise _Unavailable('detail_result_binding_mismatch')
    before = snapshots((path, query))
    with h5py.File(checked_file(query, pin), 'r') as handle:
        frame = selected_observations(handle, [left, right] + ([truth] if truth else []))
    unchanged(before)
    if (len(frame) != provenance['n_query'] or not frame.index.is_unique
            or frame[[left, right]].isna().any().any()):
        raise _Unavailable('invalid_detail_records')
    # Different categorical dictionaries may encode the same exact label.
    different = frame[left].astype(object) != frame[right].astype(object)
    differing = int(different.sum())
    selected = frame.loc[different] if request.subject is None else frame.loc[frame.index == request.subject]
    page = selected.iloc[request.offset:request.offset + request.limit]
    records = []
    for cell, row in zip(page.index, page.itertuples(index=False, name=None)):
        l2, cosine = row[:2]
        record = dict(query_cell_id=cell, predicted_label_L2=l2, predicted_label_cosine=cosine)
        if 'query_truth_label' in provenance:
            observed = row[2] if truth else None
            if pd.isna(observed) or isinstance(observed, str) and not observed.strip():
                observed = None
            record.update(observed_query_label=observed,
                          l2_matches_observed_label=None if observed is None else l2 == observed,
                          cosine_matches_observed_label=None if observed is None else cosine == observed)
        records.append(record)
    fields = dict(predicted_label_L2=left, predicted_label_cosine=right)
    if 'query_truth_label' in provenance:
        fields['observed_query_label'] = truth
    value = dict(n_query=len(frame), n_matching=len(frame) - differing, n_differing=differing,
                 columns=fields,
                 requested_cell=request.subject, offset=request.offset, total_selected=len(selected),
                 records=records, omitted_records=len(selected)-len(records))
    if len(_bytes(value)) > MAX_FACT_BYTES:
        raise _Unavailable('field_size_limit')
    return (EvidenceFact('qdm_predictions', 'available', value, '/obs',
                         artifact_name='query.h5ad', artifact_sha256=pin),)


def _grouped_records(rows, *, key_fields, group_field, fields, subject, offset, limit):
    """Page exact recorded rows together by result identifier across groups."""
    grouped = {}
    group_names = {}
    for record, row in enumerate(rows, 1):
        key = tuple(row[field] for field in key_fields)
        group = row[group_field]
        group_names[group] = None
        members = grouped.setdefault(key, {})
        if group in members:
            raise _Unavailable('duplicate_grouped_result')
        members[group] = (record, {field: row[field] for field in fields if row.get(field) not in (None, '')})
    matching = [(key, members) for key, members in grouped.items() if subject is None or key[0] == subject]
    # Favor cross-group coverage; preserve owner order within equal coverage.
    def reported(entry):
        return sum(row.get('status') == 'reported' for _, row in entry[1].values())
    matching.sort(key=lambda entry: -reported(entry))
    return tuple(group_names), matching[offset:offset + limit], len(matching), sum(
        reported(entry) >= 2 for entry in matching)


def _representation_context(manifest, pin, *, transfer):
    """Read bounded observation metadata and the representation used in the publication."""
    import h5py
    from agent.tools._file_identity import checked_file, snapshots, unchanged
    from agent.tools.analysis.categorical import selected_observations

    provenance = manifest['provenance']
    populations = provenance['populations']
    source_pins = {row['path']: row['sha256'] for row in manifest['sources']}
    arguments = manifest['arguments']
    fields = {role: arguments.get(role + '_label') for role in populations}
    for role, field in fields.items():
        if field is not None:
            fields[role] = populations[role].get('source_column_renames', {}).get(field, field)
    optional = ('tissue', 'organ', 'anatomical_region', 'cortical_lobe')
    path = pin['path']
    before = snapshots((path,))
    if Path(path).resolve(strict=True) != Path(path):
        raise _Unavailable('unsafe_detail_path')
    with h5py.File(checked_file(path, pin['sha256']), 'r') as handle:
        present = [name for name in optional if name in handle['obs']]
        selected = list(dict.fromkeys(('epizoo_role', *present,
                                      *(name for name in fields.values() if name is not None))))
        frame = selected_observations(handle, selected)
    unchanged(before)
    result, vocabularies = {}, {}
    for role in populations:
        rows = frame[frame.epizoo_role == role]
        value = dict(n_cells=len(rows))
        for name in present:
            values = rows[name].dropna().astype(str).value_counts()
            if len(values) and len(values) <= 32:
                value[name] = {label: int(count) for label, count in values.items()}
        if field := fields[role]:
            labels = rows[field].dropna().astype(str)
            counts = labels[labels.str.strip().ne('')].value_counts()
            value['original_label_column'] = arguments[role + '_label']
            value['n_original_labels'] = len(counts)
            value['original_label_counts'] = {label: int(count) for label, count in counts.iloc[:32].items()}
            vocabularies[role] = set(counts.index)
        result[role] = value
    if sum(row['n_cells'] for row in result.values()) != manifest['result']['n_cells']:
        raise _Unavailable('detail_population_mismatch')
    info = dict(checkpoint_sha256=provenance['checkpoint_sha256'], populations={
        role: dict(species=p['species'], assembly=p['assembly'], source_sha256=p['source_sha256'],
                   input_embedding_sha256=source_pins[arguments[role + '_path']])
        for role, p in populations.items()})
    if transfer:
        correspondence = arguments.get('label_correspondence') or {}
        info.update({key: provenance[key] for key in ('representation', 'centering', 'normalizing', 'similarity')})
        if any('evaluation' in row for row in provenance['directions'].values()):
            info['evaluation_reference'] = 'selected original query annotations'
            info['provided_label_correspondence'] = {
                name: bool(correspondence.get(name)) for name in provenance['directions']}
        if len(vocabularies) == 2:
            shared = sorted(set.intersection(*vocabularies.values()))
            result['label_vocabulary_overlap'] = dict(count=len(shared), examples=shared[:32])
    else:
        info.update(representations=provenance['representations'],
                    batch_covariate=provenance['batch_covariate'], umap=provenance['umap'])
    return info, result


def _detail(sessions, step, request):
    if request.section not in detail_sections(step.tool_name):
        raise _Unsupported('unsupported_detail_section')
    if request.section == 'qdm_predictions':
        return _qdm_predictions(step.result, request)
    if request.section in SEQUENCE_SECTIONS:
        from .sequence_result_details import evidence
        return evidence(step, request)
    if request.section not in ('annotation_rationale', 'grouped_results') and request.subject is not None:
        raise _Unsupported('unsupported_detail_subject')
    if (request.section != 'annotation_rationale' or request.subject is None) and request.candidate is not None:
        raise _Unsupported('unsupported_detail_candidate')
    result = step.result

    def read(path, sha, size=None, *, limit=MAX_DETAIL_BYTES):
        path = Path(path)
        if not path.is_absolute() or path.resolve(strict=True) != path:
            raise _Unavailable('unsafe_detail_path')
        import stat
        if not stat.S_ISREG(path.stat().st_mode):
            raise _Unavailable('unsafe_detail_path')
        # Read at most the declared bound, including corrupt/enlarged files.
        with path.open('rb') as stream:
            raw = stream.read(limit + 1)
        if len(raw) > limit:
            raise _Unsupported('detail_artifact_size_limit')
        if (size is not None and len(raw) != size) or hashlib.sha256(raw).hexdigest() != sha:
            raise _Unavailable('detail_digest_mismatch')
        return raw

    def parse(raw):
        return json.loads(raw, object_pairs_hook=_reject_duplicate_keys, parse_constant=_reject_constant)

    path = Path(result['manifest_path'])
    authority = step.verification.artifact_authority
    if authority is not None:
        authority = VerifiedArtifactAuthority(authority).record
        if (authority['publication_path'] != str(path)
                or authority['manifest_sha256'] != result['manifest_sha256']):
            raise _Unavailable('detail_authority_binding_mismatch')
    section = request.section
    owner = None
    if section == 'grouped_results':
        from agent.tools.analysis.tf_target_enrichment import publication as owner
        if result['status'] not in ('imported', 'native_completed'):
            raise _Unavailable('grouped_results_unavailable')
    elif section == 'representation_context':
        from agent.tools.analysis.cell_representation import OWNERS
        owner = OWNERS[step.tool_name].publication
    elif section == 'annotation_rationale':
        from agent.tools.analysis.hierarchical_annotation import publication as owner
    if owner is not None:
        if (authority is not None and authority['artifact_contract'] != owner.contract
                or result.get('contract_version', owner.contract) != owner.contract):
            raise _Unavailable('detail_authority_binding_mismatch')
        manifest, _ = owner.load(path, result['manifest_sha256'])
    else:
        if authority is not None and authority['artifact_contract'] != result['contract_version']:
            raise _Unavailable('detail_authority_binding_mismatch')
        manifest = parse(read(path, result['manifest_sha256']))
        if (type(manifest['schema_version']) is not int
                or manifest['contract_version'] != result['contract_version']
                or manifest['artifact_type'] != result['artifact_type']
                or manifest['schema_version'] != result['artifact_schema_version']):
            raise _Unavailable('detail_result_binding_mismatch')
    facts = []

    def sidecar(name, binding):
        # Names come only from reviewed contracts below, never filesystem discovery.
        if authority is not None:
            entry = _one([f for f in authority['files'] if f['path'] == str(path.parent / name)])
            if entry['sha256'] != binding['sha256'] or entry['size_bytes'] != binding['size_bytes']:
                raise _Unavailable('detail_authority_binding_mismatch')
        limit = MAX_DETAIL_BYTES
        if request.section == 'annotation_rationale':
            from agent.tools.analysis.hierarchical_annotation import EVIDENCE_MAX_BYTES
            limit = EVIDENCE_MAX_BYTES
        raw = read(path.parent / name, binding['sha256'], binding['size_bytes'], limit=limit)
        return raw

    def emit(field, value, name, sha, pointer):
        if len(_bytes(value)) > MAX_FACT_BYTES:
            facts.append(EvidenceFact(field, 'omitted', source_pointer=pointer,
                reason='field_size_limit', artifact_sha256=sha, artifact_name=name))
        else:
            facts.append(EvidenceFact(field, 'available', value, pointer,
                artifact_sha256=sha, artifact_name=name))

    if section == 'grouped_results':
        import csv
        import io
        from agent.tools.analysis.metascape_results import STATISTICS
        name = 'tf-target-statistics.tsv'
        pin = _one([row for row in manifest['files'] if Path(row['path']).name == name])
        table = csv.DictReader(io.StringIO(sidecar(name, pin).decode('utf-8'), newline=''),
                               delimiter='\t', strict=True)
        keys = ('term_id', 'resource', 'category', 'category_id', 'description')
        fields = ('list_name', 'status', *STATISTICS, 'target_gene_ids', 'target_gene_symbols')
        if not set((*keys, *fields)) <= set(table.fieldnames or ()):
            raise _Unavailable('invalid_grouped_result_columns')
        groups, records, count, shared = _grouped_records(table, key_fields=keys, group_field='list_name',
            fields=fields, subject=request.subject, offset=request.offset, limit=request.limit)
        if not groups:
            groups = [row['name'] for row in manifest['result']['summary']['lists']]
        emit('grouped_results.coverage', dict(groups=groups, terms=count, terms_reported_in_multiple_groups=shared,
             offset=request.offset, returned=len(records), scope='Recorded group rows; statistics are native table values. '
             'Unreported entries have unknown test status. Gene entries belong to their recorded rows. '
             'Record numbers are one-based data rows.'),
             name, pin['sha256'], '/')
        for index, (key, rows) in enumerate(records):
            value = dict(zip(keys, key))
            value['groups'] = []
            for record, row in rows.values():
                # The native table preserves exact probability text, including
                # values smaller than a binary float can represent.
                value['groups'].append(dict(record=record, **row))
            emit(f'grouped_results.{index}', value, name, pin['sha256'],
                 'records:' + ','.join(str(record) for record, _ in rows.values()))
        return tuple(facts)
    if section == 'representation_context':
        name = 'cells.h5ad'
        pin = _one([row for row in manifest['files'] if Path(row['path']).name == name])
        if (pin['path'], pin['sha256']) != (result['analysis_path'], result['analysis_sha256']):
            raise _Unavailable('detail_result_binding_mismatch')
        method, observations = _representation_context(
            manifest, pin, transfer=step.tool_name == 'transfer_cross_species_cell_labels')
        # The method joins provenance, arguments and pinned input identities.
        emit('representation_context', method, path.name, result['manifest_sha256'], '/')
        emit('population_observations', observations, name, pin['sha256'], '/obs')
        return tuple(facts)

    if section == 'annotation_rationale':
        pins = {Path(p['path']).name:p for p in manifest['files']}
        hierarchy = parse(sidecar('hierarchy.json', pins['hierarchy.json']))
        annotations = parse(sidecar('annotations.json', pins['annotations.json']))
        from agent.tools.analysis.hierarchical_annotation import annotation_records
        shared_backgrounds = annotations.get('schema') == 'annotation-evidence.v1'
        recorded_rounds = annotations['rounds'] if shared_backgrounds else annotations
        table_rounds = {key for key, value in recorded_rounds.items()
                        if value.get('schema') == 'marker-candidates.v2'}
        annotations = annotation_records(annotations)
        rows = [(i,r) for i,r in enumerate(hierarchy['branches'])
                if request.subject is None or r['branch_id'] == request.subject]
        if request.subject is not None and len(rows) != 1:
            raise _Unavailable('unknown_or_ambiguous_detail_subject')
        for index, (position, row) in enumerate(rows[:request.limit]):
            value = {k:row[k] for k in ('branch_id','parent','level','n_cells','annotation','stopping_reason')}
            emit('assignment.' + str(index), value, 'hierarchy.json', pins['hierarchy.json']['sha256'],
                 '/branches/' + str(position))
            round_id = row['annotation_round']
            clusters = annotations.get(round_id, {}).get('clusters', [])
            matches = [(i,c) for i,c in enumerate(clusters) if c['cluster']==row['cluster']]
            if not matches:
                continue  # Native unassigned group has no marker comparison.
            ci, cluster = _one(matches)
            prefix = ('/rounds' if shared_backgrounds else '') + '/' + round_id.replace('~','~0').replace('/','~1') + '/clusters/' + str(ci)
            if annotations[round_id].get('schema') == 's0-m4-d3.v1':
                label = row['branch_id']
                emit(f'd3.{index}', dict(branch_id=label, **cluster['decision']),
                     'annotations.json', pins['annotations.json']['sha256'], prefix + '/decision')
                ranking = [(i, item) for i, item in enumerate(cluster['ranking'])
                           if request.candidate is None or request.candidate == item[0]]
                if request.candidate is not None and not ranking:
                    raise _Unavailable('unknown_or_ambiguous_detail_candidate')
                for n, (i, (agcell, rank, score)) in enumerate(ranking[:request.limit]):
                    emit(f'candidate.{index * request.limit+n}',
                         dict(branch_id=label, agcell=agcell, rank=rank, score=score),
                         'annotations.json', pins['annotations.json']['sha256'], f'{prefix}/ranking/{i}')
                emit(f'candidate.records_omitted.{index}', max(0,len(ranking)-request.limit),
                     'annotations.json', pins['annotations.json']['sha256'], prefix + '/ranking')
                continue
            key = 'candidates' if 'decision' in cluster else 'tests'
            tests = [(i,t) for i,t in enumerate(cluster[key]) if request.candidate is None
                     or (request.candidate in (t['id'], t['name']) if key=='candidates'
                         else t['candidate']['cell_name'] == request.candidate)]
            if request.candidate is not None and len(tests)!=1:
                raise _Unavailable('unknown_or_ambiguous_detail_candidate')
            for n,(i,test) in enumerate(tests[:request.limit]):
                emit(f'candidate.{index * request.limit+n}', dict(branch_id=row['branch_id'], **test),
                    'annotations.json', pins['annotations.json']['sha256'],f'{prefix}/{key}/{i}')
            emit(f'candidate.records_omitted.{index}', max(0,len(tests)-request.limit),
                'annotations.json', pins['annotations.json']['sha256'],f'{prefix}/{key}')
            markers = [(i,m) for i,m in enumerate(cluster['markers']) if m['positive']]
            marker_pointer = prefix + '/markers' + ('/rows' if round_id in table_rounds else '')
            for n,(i,marker) in enumerate(markers[:request.limit]):
                emit(f'marker.{index * request.limit+n}', dict(branch_id=row['branch_id'], **marker),
                    'annotations.json', pins['annotations.json']['sha256'],marker_pointer+'/'+str(i))
            emit(f'marker.records_omitted.{index}', max(0,len(markers)-request.limit),
                'annotations.json', pins['annotations.json']['sha256'],marker_pointer)
        emit('assignment.records_omitted', max(0,len(rows)-request.limit), 'hierarchy.json', pins['hierarchy.json']['sha256'], '/branches')

    else:
        from agent.tools.data._barcode_qc_contract import CONTRACT
        from agent.tools.data.scatac_qc_profile import PROFILE_SHA256
        if manifest['contract_version'] != CONTRACT or manifest['science_profile_sha256'] != PROFILE_SHA256:
            raise _Unsupported('unsupported_detail_profile')
        import gzip
        import io
        name = 'lengths.tsv.gz'
        binding = manifest['histogram']
        if binding['path'] != name:
            raise _Unavailable('detail_result_binding_mismatch')
        with gzip.GzipFile(fileobj=io.BytesIO(sidecar(name, binding))) as stream:
            raw = stream.read(65537)
        if len(raw) > 65536:
            raise _Unsupported('detail_decoded_size_limit')
        rows = raw.decode('ascii').splitlines()
        if len(rows) != 1001:
            raise _Unavailable('invalid_detail_records')
        for i, row in enumerate(rows):
            key, count = row.split('\t')
            if key != str(i+1) or not count.isascii() or not count.isdecimal():
                raise _Unavailable('invalid_detail_records')
            if i < request.limit:
                emit(f'length_histogram.{key}', dict(length_bin=key, fragment_records=int(count)),
                     name, binding['sha256'], f'line:{i+1}')
        facts.append(EvidenceFact('length_histogram.records_omitted', 'available', len(rows)-request.limit,
            reason='presentation_coverage_count', artifact_name=name, artifact_sha256=binding['sha256']))
    return tuple(facts)




def read_evidence(sessions, session_id, revision_id, output_name, *, fields=None, detail=None):
    """Resolve an exact revision/output name; never search for a replacement.

    `fields` optionally selects whole top-level evidence fields. Missing fields
    are unavailable in this summary, not absent scientifically. IDs and active
    status refer to one captured session snapshot. Failure returns no facts.
    """
    for value in (session_id, revision_id, output_name):
        text(value)
    if detail is not None and not isinstance(detail, DetailRequest):
        raise ValueError('detail must be a DetailRequest.')
    if fields is not None:
        if (not isinstance(fields, (tuple, list)) or len(fields) > MAX_FIELDS
                or any(type(k) is not str or not k or len(k) > 256 for k in fields)
                or len(set(fields)) != len(fields)):
            raise ValueError('fields must be a bounded sequence of unique field names.')
        fields = tuple(fields)
    try:
        state = sessions.load(session_id)
        revision = _one([r for r in state.revisions if r.revision_id == revision_id])
        output = _one([o for o in revision.outputs if o.name == output_name])
        return _project(sessions, state, revision, asdict(output), fields, detail,
                        accepted=_accepted(sessions, state, revision, output))
    except _Unsupported as exc:
        return DialogueEvidence(session_id, revision_id, output_name, 'unsupported', str(exc))
    except _Unavailable as exc:
        return DialogueEvidence(session_id, revision_id, output_name, 'unavailable', str(exc))
    except (ValueError, RuntimeError, OSError, KeyError, TypeError, AttributeError, RecursionError):
        return DialogueEvidence(session_id, revision_id, output_name, 'unavailable', 'invalid_accepted_evidence')


def annotation_report_methods(sessions, session_id, revision_id, output_name):
    """Pinned technical methods under the report byte bound, not the chat fact bound.

    This is the same accepted evidence reader. It neither reconstructs methods
    from current defaults nor changes the bounded conversational projection.
    """
    from agent.report.annotation import METHOD_FIELDS
    state = sessions.load(session_id)
    revision = _one([r for r in state.revisions if r.revision_id == revision_id])
    output = _one([o for o in revision.outputs if o.name == output_name])
    run, step, planned, value, _ = _accepted(sessions, state, revision, output)
    if step.tool_name != 'annotate_scATAC_cell_types':
        raise ValueError('Technical annotation methods require an accepted annotation.')
    _, _, _, evidence = _step_summary(sessions, run, step, planned, value)
    facts = {key: evidence['facts'][key] for key in METHOD_FIELDS if key in evidence['facts']}
    # Project recorded method fields individually, so a private source path in
    # grouping provenance does not hide every native function and parameter.
    # Scientific values are retained exactly or explicitly omitted.
    methods = []
    for recorded in facts.get('native_methods', ()):
        row = dict(recorded)
        parameters = row.get('parameters', {})
        omitted = [key for key, value in parameters.items()
                   if _unsafe_fact_field(key) or _unsafe_fact_value(value)]
        row['parameters'] = {key: value for key, value in parameters.items() if key not in omitted}
        if omitted:
            row['privacy_omitted_parameter_fields'] = omitted
        # Keep exact scalar settings and identities in the bounded client report.
        # Large native feature arrays remain complete in the accepted sidecars;
        # explicitly locate and hash each omission rather than changing its value.
        report_omissions = []
        for key, value in tuple(row['parameters'].items()):
            fields = value.items() if isinstance(value, Mapping) else ((None, value),)
            projected = dict(value) if isinstance(value, Mapping) else None
            for field, child in fields:
                raw = _bytes(child)
                if len(raw) <= MAX_FACT_BYTES:
                    continue
                report_omissions.append(dict(parameter=key, field=field,
                    reason='report_field_size_limit', size_bytes=len(raw),
                    sha256=hashlib.sha256(raw).hexdigest(),
                    items=len(child) if isinstance(child, (tuple, list, Mapping)) else None,
                    complete_record='hierarchy.json: operations/native_result/parameters'))
                if projected is None:
                    row['parameters'].pop(key)
                else:
                    projected.pop(field)
            if projected is not None:
                row['parameters'][key] = projected
        if report_omissions:
            row['report_omitted_parameter_fields'] = report_omissions
        if not _unsafe_fact_value(row):
            methods.append(row)
    if 'native_methods' in facts:
        facts['native_methods_omitted'] = facts.get('native_methods_omitted', 0) + len(facts['native_methods']) - len(methods)
        facts['native_methods'] = methods
    facts = {key: value for key, value in facts.items() if not _unsafe_fact_value(value)}
    if len(_bytes(facts)) > 1_048_576:
        raise ValueError('Technical annotation methods exceed the report byte bound.')
    return facts


def annotation_field_semantics(field):
    """Reviewed native summary meanings; no values or duplicate result authority."""
    descriptions = {
        'n_cells': 'Original cells retained in the hierarchical result; not a count of independently validated labels.',
        'n_branches': 'All actual hierarchy branches, including internal branches.',
        'levels_reached': 'Maximum annotation level actually reached; distinct from the configured depth budget.',
        'terminal_populations': 'Populations with residual final cells, including residual parents after partial subdivision.',
        'population_summary': 'Final population and cell counts by current-round evidence status; assigned, ambiguous, unresolved, insufficient evidence and native unassigned are distinct.',
        'inherited_label_cells': 'Cells retaining an assigned ancestor label without a newly assigned finer label at their final depth.',
        'branch_summary': 'Bounded branch membership, current-round candidate label, evidence status and actual stopping outcome. Labels are computational candidates, not biological validation.',
        'branches_omitted': 'Branch records omitted from the bounded display; complete evidence remains downloadable.',
        'maximum_levels': 'Configured maximum hierarchy depth, including the initial annotation level.',
        'limitations': 'Recorded scientific interpretation limits.',
    }
    description = descriptions.get(field)
    return None if description is None else dict(kind='summary_coverage' if field=='branches_omitted' else 'scientific_result', description=description)



# Recorded method/settings fields in the reviewed accepted projections. These
# support descriptive comparison, never common cells or biological equivalence.
METHOD_FIELDS = frozenset(('parameters', 'function_name', 'software_versions',
    'method', 'representation', 'embedding_dim', 'embedding_dtype', 'device',
    'species', 'assembly', 'matrix_semantics',
    'n_neighbors', 'metric', 'neighbors_method', 'transformer', 'random_seed',
    'resolution', 'algorithm', 'clustering_parameters.resolution',
    'clustering_parameters.random_seed', 'clustering_resolution_origin',
    'min_dist', 'spread', 'n_components', 'coordinate_dtype', 'clustering_present'))


EXECUTION_DURATION_FIELDS = frozenset(('runtime_seconds',))


def metric_dimension_label(tool, field):
    if tool == 'evaluate_reference_integration' and field.startswith('integration_metrics.'):
        return field.split('.')[1]
    if tool == 'evaluate_cell_predictions' and field.startswith('metrics.'):
        from agent.tools.analysis.prediction_evaluation import CORRELATION_TITLES
        metric, *subgroups = field.split('.')[1:]
        if title := CORRELATION_TITLES.get(metric):
            return ' / '.join((title, *(name.replace('_', ' ').capitalize() for name in subgroups)))
    return None


def field_semantics(registry, tool, field, *, function=None):
    """Shared reviewed meanings for R5 and interactive evidence; no new facts."""
    from agent.report.analysis_report import _FIELD_LABELS, _REPORT_FIELDS
    spec = registry.get(tool)
    semantics = {}
    if field in ('model_source', 'representations', 'representation_models'):
        semantics.update(kind='scientific_method', description_source='accepted_model_publication',
            description={'model_source': 'External means the supplied model was used for this operation. Training history and performance are separate questions.',
                         'representations': 'Embedding slots published for the accepted cells.',
                         'representation_models': 'Verified model and source used for each published embedding.'}[field])
    if field in EXECUTION_DURATION_FIELDS:
        semantics.update(kind='execution_duration', unit='seconds')
    if field == 'study_metrics' or field.startswith('study_metrics.'):
        descriptions = {
            'simulate_ccre_knockout': 'Paired CLS displacement measures magnitude in model space. Affected cells experienced actual token deletions. Repeat zero is the target scenario. Positive repeat indices are count-matched random controls.',
            'build_cell_state_reference': 'State B labels are requested synthetic mixing fractions. Matched source cells and realized contributions are recorded separately.',
            'analyze_knockout_state_shift': 'Change is after minus before in mean neighbor mixing fraction. Positive points toward State B and negative toward State A on this reference.',
            'evaluate_ccre_knockout': 'Change is knockout-to-observed minus original-to-observed Wasserstein distance. Negative means closer in CLS space under Euclidean cost. Repeat zero is the target deletion and positive repeat indices are random controls.'}
        if tool in descriptions:
            semantics.update(kind='study_metrics', description_source='accepted_knockout_study',
                             description=descriptions[tool])
    if tool == 'evaluate_cell_predictions' and (field == 'metrics' or field.startswith('metrics.')):
        semantics.update(kind='prediction_evaluation', description_source='accepted_prediction_metrics',
            description='For PT, Pearson compares per-cCRE mean predicted and measured perturbed TF-IDF. For OSP, fitted R² compares mean stimulated signals or their changes from the same measured resting baseline, across all or the top 1000 measured DA cCREs. Wasserstein uses the latter space. '
            'Response layouts show input and predicted states. Only a measured extension adds observed outcomes. A separate reference supplies its own resting mean for both changes. '
            'DA ranks use measured populations. Direction accuracy compares the signs after subtracting the measured control mean.')
        parts = field.split('.')
        dimension = metric_dimension_label(tool, field if len(parts) <= 2 else field.rsplit('.', 1)[0])
        if dimension is not None:
            semantics.update(label=dimension if len(parts) == 2 else f"{dimension} · {parts[-1].replace('_', ' ').capitalize()}",
                             label_source='accepted_prediction_metrics', description=dimension + '.')
    if tool in ('integrate_reference_data', 'evaluate_reference_integration') and field.startswith('integration_metrics.'):
        representation = field.split('.')[1]
        if representation in RDI_REPRESENTATION_MEANINGS:
            semantics.update(kind='integration_evaluation', description_source='reviewed_rdi_representation',
                             description=f'{representation}: {RDI_REPRESENTATION_MEANINGS[representation]}')
    if field in METHOD_FIELDS:
        semantics.update(kind='recorded_method_configuration',
            description_source='accepted_method_record',
            description='Recorded method, configuration or output representation of this exact accepted step. Compare settings descriptively with attribution; this does not establish common cells, comparable biological measurements or equivalence. Omitted historical values remain unknown; current installed defaults are not evidence.')
    if tool in ('initialize_epizoo_joint_model','initialize_epizoo_species_model', 'posttrain_epizoo_model') and field in (
            'model_state', 'strategy', 'mapped_features', 'mapped_fraction', 'unique_reference_features', 'lifted_targets', 'selected_overlap_bp_median'):
        semantics.update(kind='scientific_method', description_source='reviewed_model_lifecycle',
            description='Accepted native model lifecycle evidence. Initialization has zero target optimizer updates; post-training warm-starts its selected initialized or post-trained parent. strategy is the method actually selected. mapped_fraction records measured retained-vocabulary correspondence; its coverage denominator is all target features. Unavailable assessment is not measured zero coverage. Neither mapping coverage nor finite training establishes biological superiority or convergence.')
    parameter_labels = {'clustering_parameters': 'Clustering parameters',
                        'selection_threshold_origins': 'Selection threshold origins',
                        'explicit_user_parameters': 'Explicit user parameters',
                        'clustering_parameters.resolution': 'Leiden resolution',
                        'clustering_parameters.random_seed': 'Leiden random seed',
                        'clustering_resolution_origin': 'Leiden resolution origin'}
    if field in parameter_labels:
        semantics['label'] = parameter_labels[field]
        semantics['label_source'] = 'reviewed_clustering_parameter_projection'
    if field == 'clustering_resolution_origin':
        semantics['description'] = ('This origin is established by accepted execution arguments. '
            'An explicit execution argument alone does not establish how a historical user supplied it. '
            'The effective value comes from the accepted clustering owner result, not current defaults.')
        semantics['description_source'] = 'reviewed_clustering_parameter_projection'
    if field == 'clustering_neighbors_consumption':
        semantics['description'] = ('The accepted clustering argument consumed a qualified neighbors publication. '
            'same_plan_qualified_output records a direct output binding in its plan; '
            'qualified_historical_output records an exact accepted PriorOutputRef. '
            'This does not report cumulative scientific-owner call counts.')
        semantics['description_source'] = 'reviewed_clustering_input_projection'
    if tool == 'map_query_data' and field == 'detail.qdm_predictions':
        semantics.update(kind='on_demand_prediction_comparison', description_source='accepted_qdm_observations',
            description='Two predictions from the same published query row. Only historical mappings may identify an observed query label. '
                        'Match flags use the selected annotation as evaluation reference; null means unavailable.')
    sequence_meanings = {
        'detail.attribution_profiles': 'Recorded signed extrema describe informative bases in each selected crop. Compare group profiles on the same sequence and position axis.',
        'detail.motif_candidates': 'Candidate extraction windows retain sequence-relative coordinates and physical genomic overlap. Match counts are counts of native report rows.',
        'detail.motif_matches': 'P, E and Q are the exact values from each reported Tomtom match. The reporting rule is recorded separately. The aligned segment is distinct from the full candidate window.',
    }
    if tool in SEQUENCE_DETAILS and field in sequence_meanings:
        semantics.update(kind='accepted_sequence_detail', description_source='accepted_sequence_publication',
                         description=sequence_meanings[field])
    if field in ('detail.category_counts', 'detail.category_association'):
        semantics.update(kind='on_demand_descriptive_statistic',
            description='Read after acceptance from exact pinned observation fields. Denominators, missing values, unused categories and pagination are explicit. Source observations retain their publisher/source attribution and are not ground truth. No native scientific analysis was rerun.',
            description_source='scientific_categorical_reader')
    if field == 'detail.categorical_fields':
        semantics.update(kind='observation_field_inventory',
            description='Bounded eligible field-name metadata, not category statistics or biological facts. offset/next_offset page field names. Selecting a field still requires exact source-byte and owner type checks.',
            description_source='scientific_categorical_reader')
    if field.startswith('selection_threshold_origins.'):
        argument_name = field.split('.', 1)[1]
        argument = {**spec.required_arguments, **spec.optional_arguments}.get(argument_name)
        if argument is not None:
            semantics['label'] = argument_name + ' origin'
            semantics['label_source'] = 'registry_argument_identity'
            semantics['description'] = ('The origin comes from exact accepted execution argument presence. '
                f'The accepted effective_thresholds.{argument_name} records the owner-effective value: '
                'a non-null threshold is enabled, including a native default when the argument was omitted; '
                'null denotes a disabled optional filter. Use that accepted value, not current defaults. '
                'This origin alone does not establish a user instruction.')
            semantics['description_source'] = 'reviewed_selection_parameter_projection'
    if field.startswith('explicit_user_parameters.parameters.'):
        semantics['label'] = field.rsplit('.', 1)[1] + ' user origin'
        semantics['label_source'] = 'registry_argument_identity'
        semantics['description'] = ('An exact utterance-bound Session declaration, its admitted input, '
            'and the accepted planned and resolved operation argument agree. '
            'This records an explicit user instruction; effective scientific values remain owner evidence facts.')
        semantics['description_source'] = 'reviewed_session_parameter_projection'
    if field in _REPORT_FIELDS.get(tool, ()) and field in _FIELD_LABELS:
        semantics['label'] = _FIELD_LABELS[field]
        semantics['label_source'] = 'reviewed_report_field'
    if tool == 'compute_motif_accessibility' and field == 'parameters':
        semantics['label'] = 'Applied motif method parameters'
        semantics['description'] = ('Native execution settings. A historical p_cutoff of zero is a known '
            'JSON precision recording defect, not an actual executed threshold. Preserve it as a recorded '
            'value with that discrepancy; never infer the actual historical cutoff from current defaults.')
        semantics['description_source'] = 'reviewed_native_motif_parameter_meaning'
    description = spec.result_contract.planning_fields.get(field)
    if description is not None:
        semantics['description'] = description.description
        semantics['description_source'] = 'registry_result_contract'
    if tool == 'annotate_scATAC_cell_types':
        reviewed = annotation_field_semantics(field)
        if reviewed is not None:
            semantics.update(reviewed, description_source='reviewed_native_annotation_summary')
    meaning = None
    if field == 'n_cells' and function in ('snapatac2.pp.import_fragments', 'snapatac2.metrics.tsse'):
        meaning = ('Observation count of the exact barcode population at this operation. '
                   'A barcode observation in an uncalled population does not establish a cell.')
    elif field == 'n_cells' and function == 'snapatac2.pp.filter_cells':
        meaning = 'Observations retained as cells by the applied native QC filters for this population.'
    elif field == 'parameters.effective_native_parameters':
        meaning = 'Effective native invocation settings recorded for this operation, including defaults and applied choices.'
    elif field.startswith('parameters.parameter_selection.'):
        meaning = ('Recorded native clustering parameter selection for the exact population. Target-count search uses only '
                   'the observed number of clusters. An unmatched search may offer retained trials and establishes no impossibility. '
                   'ASW measures internal separation. Neither criterion establishes biological correctness.')
    elif field == 'grouping_summary':
        meaning = ('Observed group sizes for the named native assignment on this operation’s exact cell axis. '
                   'Missing labels are counted separately. Groups are computational assignments.')
    if meaning is not None:
        semantics.update(description=meaning, description_source='reviewed_operation_evidence')
    semantics.setdefault('kind', 'execution_parameter' if field in spec.optional_arguments
                         else 'unclassified_accepted_field')
    return semantics


def public_citation_source(source):
    """Project the actual R5 citation contract, never arbitrary owner payloads."""
    keys = ('revision_id', 'evidence_sha256', 'source_run_result_sha256', 'artifact_name',
            'artifact_sha256', 'pointer', 'session_id')
    result = {k:_serialize(source[k]) for k in keys if k in source}
    if 'output_locator' in source:
        result['output_locator'] = {k:source['output_locator'][k] for k in
            ('name','run_id','step_id','output_key','accepted_step_sha256')}
    if 'producing_step' in source:
        result['producing_step'] = _serialize(source['producing_step'])
    if 'derivation' in source:
        value = source['derivation']
        result['derivation'] = {k:_serialize(value[k]) for k in ('read_version','cell_order_sha256') if k in value}
        result['derivation']['sources'] = [{k:s[k] for k in (
            'artifact_sha256','field','location','role','accepted_step_sha256','run_id','step_id',
            'source_sha256','neighbors_identity_sha256') if k in s} for s in value.get('sources', ())]
        for key, allowed in (('request', ('section','field','other_field','offset','limit')),
                             ('comparison', ('revision_id','output_name','accepted_step_sha256','subject'))):
            child = value.get(key)
            result['derivation'][key] = None if child is None else {k:child[k] for k in allowed if k in child}
    return result


def figure_metadata(record, *, manifest_sha256, run_id=None, revision=None, publisher=None):
    """One safe projection for historical Run and Interaction figure owners."""
    sources = []
    composite = (record.get('presentation', {}).get('delivery') in ('accepted_cell_overlay', 'accepted_marker_activity_umap')
        or any(item.get('role') == 'qc' and 'accepted_output' in item for item in record['source_artifacts']))
    for item in record['source_artifacts']:
        source = {k:item[k] for k in ('tool_name', 'artifact_kind', 'result_field', 'field', 'role',
                  'source_sha256', 'neighbors_identity_sha256', 'observation_role', 'accepted_step_sha256', 'coordinate_method') if k in item}
        if 'accepted_output' in item:
            locator = item['accepted_output']
            source['output'] = {k:locator[k] for k in ('name', 'run_id', 'step_id', 'output_key',
                                                     'accepted_step_sha256', 'revision_id')}
            if source['output']['revision_id'] is None and revision is not None and locator['run_id'] == run_id:
                source['output']['revision_id'] = revision.revision_id
            source.update(run_id=locator['run_id'], step_id=locator['step_id'], sha256=item['integrity']['sha256'])
        elif 'registered_source' in item:
            source['registered_source'] = {k:item['registered_source'][k]
                for k in ('resource_id', 'record_sha256', 'source_sha256')}
            source['sha256'] = item['integrity']['sha256']
        else:
            source.update(run_id=item.get('run_id', run_id), step_id=item['producing_step_id'])
        sources.append(source)
    outputs = () if revision is None else revision.outputs
    if composite:
        label = next((s.get('output') for s in sources if s.get('role') in ('categories', 'qc', 'activity') and s.get('output')), None)
        names = [] if label is None else [o.name for o in outputs if all(getattr(o, k) == label[k]
            for k in ('run_id', 'step_id', 'accepted_step_sha256'))]
    else:
        names = [o.name for o in outputs if o.run_id == run_id and o.step_id in record['source_step_ids']]
    public = dict(kind=record['figure_kind'], figure_id=record['figure_id'], manifest_sha256=manifest_sha256,
        revision_id=None if revision is None else revision.revision_id,
        step_ids=record['source_step_ids'], output_names=names, sources=sources)
    if 'requested_plot_indices' in record.get('presentation', {}):
        public['requested_plot_indices'] = record['presentation']['requested_plot_indices']
    if 'compatible_umap_available' in record.get('presentation', {}):
        public['compatible_umap_available'] = record['presentation']['compatible_umap_available']
    if 'ambiguous_marker_names' in record.get('presentation', {}):
        public['ambiguous_marker_count'] = len(record['presentation']['ambiguous_marker_names'])
    if 'annotation_level' in record.get('presentation', {}):
        public['annotation_level'] = record['presentation']['annotation_level']
        public['levels_omitted'] = record['presentation']['levels_omitted']
    if run_id is not None:
        public['run_id'] = run_id
    if publisher is not None:
        public['publisher'] = {k:publisher[k] for k in ('kind', 'session_id', 'turn_id')}
    if record.get('presentation', {}).get('delivery') in ('accepted_cell_overlay', 'accepted_marker_activity_umap'):
        public['coordinate_reused'] = True
        coordinate = next((s for s in sources if s.get('role') == 'coordinates'), None)
        if coordinate and 'sha256' in coordinate and 'field' in coordinate:
            public['coordinates'] = {k:coordinate[k] for k in ('sha256', 'field', 'coordinate_method') if k in coordinate}
        public['correspondence'] = {k:record['presentation']['correspondence'][k]
            for k in ('basis', 'n_cells', 'cell_order_sha256')}
    presentation = record.get('presentation', {})
    numeric = [panel for panel in presentation.get('panels', (presentation,)) if 'continuous_field' in panel]
    if numeric:
        public['continuous_colorings'] = [{key: panel[key] for key in ('continuous_field', 'finite_count', 'nonfinite_count')}
                                         for panel in numeric]
    if record['figure_kind'] == 'marker_activity_umap':
        public['activity'] = {k:record['presentation'][k] for k in
            ('measurement', 'transformation', 'normalization', 'genes', 'marker_selection', 'dependent_evidence', 'n_cells')}
    if record.get('presentation', {}).get('delivery') == 'accepted_native_qc':
        public['qc'] = {k:record['presentation'][k] for k in ('n_cells', 'selected_cells', 'thresholds')}
    return public


def figure_inventory(sessions, turn, revision=None):
    """Distinct accepted figures from pinned manifests, including report copies.

    This replaces file-suffix accounting and the Interactive-only manifest reader.
    Internal manifest storage metadata is never copied to the public projection.
    """
    from agent.report.visualization import ANALYSIS_VISUALIZATION_MANIFEST_FILENAME
    workspace = sessions._application._workspace
    pinned = {f.path:f.sha256 for f in turn.completion_files}
    figures = {}
    for file in turn.completion_files:
        path = Path(file.path)
        if path.name != ANALYSIS_VISUALIZATION_MANIFEST_FILENAME:
            continue
        workspace.require_regular_file(path)
        if path.stat().st_size > MAX_EVIDENCE_BYTES:
            raise ValueError('Unbounded accepted figure manifest.')
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != file.sha256:
            raise ValueError('Changed accepted figure manifest.')
        manifest = json.loads(raw, object_pairs_hook=_reject_duplicate_keys, parse_constant=_reject_constant)
        if manifest['source']['run_id'] != turn.run_id:
            raise ValueError('Changed figure publishing identity.')
        for record in manifest['figures']:
            target = path.parent / record['relative_path']
            target.relative_to(path.parent)
            workspace.require_regular_file(target)
            if (target.resolve() != target or pinned.get(str(target)) != record['png_sha256']):
                raise ValueError('Changed accepted figure bytes.')
            public = figure_metadata(record, manifest_sha256=file.sha256, run_id=turn.run_id, revision=revision)
            identity = (file.sha256, record['figure_id'])
            figures[identity] = dict(path=str(target), sha256=record['png_sha256'], metadata=public)
    from .native_delivery import accepted_figures
    for figure in accepted_figures(sessions, turn, revision):
        metadata = figure['metadata']
        figures[(metadata['manifest_sha256'], metadata['figure_id'])] = figure
    return tuple(figures.values())
