"""Bounded turn interpretation and exact, utterance-grounded scalar admission."""
from dataclasses import dataclass, field, replace
from collections.abc import Mapping
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    pass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import json
import logging
import math
import re
import sys
import unicodedata
from agent.schemas.orchestration import freeze_json_mapping, _serialize
from agent.orchestration.native_parameters import is_exact_string_argument, is_json_object_argument
from agent.orchestration.planning_diagnostics import log_operation_event

logger = logging.getLogger(__name__)

PARAMETER_CLARIFICATION_REASONS = (
    'missing_parameter_value', 'ambiguous_parameter', 'invalid_parameter_value',
    'ungrounded_operand', 'conflicting_scientific_parameter')


def protocol_integer(value, *, exact=None):
    """Return the exact finite integer represented by a JSON number."""
    if type(value) is int:
        return value
    if type(value) is float:
        if exact is not None:
            # The wire token can contain precision already lost by float (or
            # underflow to zero). Inspect the original token when available.
            if type(exact) is Decimal and exact.is_finite() and exact == exact.to_integral_value():
                # Match the existing JSON integer decoder's digit limit before
                # expanding exponent notation into a potentially huge integer.
                digits = sys.get_int_max_str_digits()
                if not exact.is_zero() and digits and exact.adjusted() >= digits:
                    raise ValueError('Protocol integer exceeds the JSON decoder bound.')
                return int(exact)
        elif math.isfinite(value) and value.is_integer():
            return int(value)
    raise ValueError('Expected an exact finite protocol integer.')


def _validate_choice_value(literal, value):
    if (not literal.strip() or type(value) is not str or not value.strip()):
        raise ValueError('Invalid scalar choice declaration.')


class IntentError(ValueError):
    def __init__(self, reason, *, diagnostic_reason=None, operand=None, parameters=()):
        self.reason = reason
        self.diagnostic_reason = diagnostic_reason
        self.operand = operand
        self.parameters = parameters
        super().__init__(reason)


class DeclarationGroundingError(IntentError):
    """A structurally valid decision whose exact textual evidence is unresolved."""

    def __init__(self, reason, raw, parameters=()):
        super().__init__(reason, parameters=parameters)
        self.raw = raw


@dataclass(frozen=True)
class ScopedArgument:
    """An operation-qualified scalar declaration at an exact utterance span."""

    tool: str
    argument: str
    literal: str
    start: int
    end: int

    def __post_init__(self):
        if (type(self.tool) is not str or not self.tool or not self.tool.isidentifier()
                or type(self.argument) is not str or not self.argument or not self.argument.isidentifier()
                or type(self.literal) is not str or not self.literal
                or type(self.start) is not int or type(self.end) is not int
                or not 0 <= self.start < self.end):
            raise ValueError('Invalid scoped scientific argument declaration.')




@dataclass(frozen=True)
class ScalarChoiceArgument(ScopedArgument):
    """An LLM-normalized reviewed choice with its verbatim declaration span."""

    value: str

    def __post_init__(self):
        super().__post_init__()
        _validate_choice_value(self.literal, self.value)


@dataclass(frozen=True)
class SourceFieldArgument(ScalarChoiceArgument):
    """An explicit field and source selection for a Registry-owned dataset port."""

    source: str
    mode: str

    def __post_init__(self):
        ScopedArgument.__post_init__(self)
        # Offered field names keep their exact captured domain. Literal fields
        # and unrelated normalized scalar choices retain the ordinary bound.
        _validate_choice_value(self.literal, self.value)
        if (type(self.source) is not str or re.fullmatch(r'source\.[\w.-]+', self.source) is None
                or self.mode not in ('offered', 'literal')):
            raise ValueError('Invalid source-qualified observation field.')


def _validate_operand(port, source):
    if not isinstance(port, str) or not port.isidentifier() or not isinstance(source, str) or not source:
        raise ValueError('A source-scoped parameter requires a port and file identity.')


@dataclass(frozen=True)
class SourceScopedArgument(ScopedArgument):
    """A scalar for the operation consuming one explicit Registry dataset port."""

    port: str
    source: str

    def __post_init__(self):
        super().__post_init__()
        _validate_operand(self.port, self.source)


@dataclass(frozen=True)
class SourceScopedChoiceArgument(ScalarChoiceArgument):
    """The same source scope for a reviewed categorical scalar."""

    port: str
    source: str

    def __post_init__(self):
        super().__post_init__()
        _validate_operand(self.port, self.source)


@dataclass(frozen=True)
class ArgumentMember:
    """One object member or indexed list item, grounded in the same utterance."""

    name: str
    kind: str
    literal: str
    start: int
    end: int

    def __post_init__(self):
        ScopedArgument('member', 'value', self.literal, self.start, self.end)
        if (type(self.name) is not str or not self.name
                or self.kind not in ('string', 'number', 'boolean', 'json')):
            raise ValueError('Invalid structured argument member.')


@dataclass(frozen=True)
class StructuredArgument(ScopedArgument):
    """An ordinary scientific declaration with individually grounded members."""

    members: tuple[ArgumentMember, ...]

    def __post_init__(self):
        super().__post_init__()
        if (type(self.members) is not tuple or not self.members
                or any(not isinstance(m, ArgumentMember) or not self.start <= m.start < m.end <= self.end
                       for m in self.members)
                or len({m.name for m in self.members}) != len(self.members)):
            raise ValueError('Invalid or conflicting structured argument members.')


@dataclass(frozen=True)
class SourceScopedStructuredArgument(StructuredArgument, SourceScopedArgument):
    """Structured values keep the existing exact dataset source scope."""


@dataclass(frozen=True, kw_only=True)
class NativeFunctionScope:
    native_function: str

    def __post_init__(self):
        super().__post_init__()
        if type(self.native_function) is not str or not self.native_function:
            raise ValueError('Invalid native function scope')


@dataclass(frozen=True)
class NativeArgument(NativeFunctionScope, ScopedArgument):
    pass


@dataclass(frozen=True)
class NativeChoiceArgument(NativeFunctionScope, ScalarChoiceArgument):
    pass


@dataclass(frozen=True)
class NativeStructuredArgument(NativeFunctionScope, StructuredArgument):
    pass


@dataclass(frozen=True)
class NativeSourceArgument(NativeFunctionScope, SourceScopedArgument):
    pass


@dataclass(frozen=True)
class NativeSourceChoiceArgument(NativeFunctionScope, SourceScopedChoiceArgument):
    pass


@dataclass(frozen=True)
class NativeSourceStructuredArgument(NativeFunctionScope, SourceScopedStructuredArgument):
    pass


@dataclass(frozen=True, kw_only=True)
class SelectedStepScope:
    """Application-selected member of a captured plan, never a provider guess."""
    step_id: str

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.step_id, str) or not self.step_id:
            raise ValueError('Invalid selected step.')


@dataclass(frozen=True)
class SelectedArgument(SelectedStepScope, ScopedArgument): pass
@dataclass(frozen=True)
class SelectedChoiceArgument(SelectedStepScope, ScalarChoiceArgument): pass
@dataclass(frozen=True)
class SelectedFieldArgument(SelectedStepScope, SourceFieldArgument): pass
@dataclass(frozen=True)
class SelectedStructuredArgument(SelectedStepScope, StructuredArgument): pass
@dataclass(frozen=True)
class SelectedSourceArgument(SelectedStepScope, SourceScopedArgument): pass
@dataclass(frozen=True)
class SelectedSourceChoiceArgument(SelectedStepScope, SourceScopedChoiceArgument): pass
@dataclass(frozen=True)
class SelectedSourceStructuredArgument(SelectedStepScope, SourceScopedStructuredArgument): pass
@dataclass(frozen=True)
class SelectedNativeArgument(SelectedStepScope, NativeArgument): pass
@dataclass(frozen=True)
class SelectedNativeChoiceArgument(SelectedStepScope, NativeChoiceArgument): pass
@dataclass(frozen=True)
class SelectedNativeStructuredArgument(SelectedStepScope, NativeStructuredArgument): pass
@dataclass(frozen=True)
class SelectedNativeSourceArgument(SelectedStepScope, NativeSourceArgument): pass
@dataclass(frozen=True)
class SelectedNativeSourceChoiceArgument(SelectedStepScope, NativeSourceChoiceArgument): pass
@dataclass(frozen=True)
class SelectedNativeSourceStructuredArgument(SelectedStepScope, NativeSourceStructuredArgument): pass


@dataclass(frozen=True)
class BooleanArgument(ScopedArgument):
    """A complete researcher directive and the setting it explicitly acts on."""

    value: bool
    intent: str
    subject: str

    def __post_init__(self):
        super().__post_init__()
        if (type(self.value) is not bool or type(self.subject) is not str
                or self.intent not in ('enable', 'disable', 'ambiguous', 'conflicting')):
            raise ValueError('Invalid boolean declaration.')


@dataclass(frozen=True)
class SourceBooleanArgument(BooleanArgument, SourceScopedArgument): pass
@dataclass(frozen=True)
class NativeBooleanArgument(NativeFunctionScope, BooleanArgument): pass
@dataclass(frozen=True)
class NativeSourceBooleanArgument(NativeFunctionScope, SourceBooleanArgument): pass
@dataclass(frozen=True)
class SelectedBooleanArgument(SelectedStepScope, BooleanArgument): pass
@dataclass(frozen=True)
class SelectedSourceBooleanArgument(SelectedStepScope, SourceBooleanArgument): pass
@dataclass(frozen=True)
class SelectedNativeBooleanArgument(SelectedStepScope, NativeBooleanArgument): pass
@dataclass(frozen=True)
class SelectedNativeSourceBooleanArgument(SelectedStepScope, NativeSourceBooleanArgument): pass


@dataclass(frozen=True)
class ExplicitArgument:
    """Researcher-entered value, with no invented utterance or text spans."""

    tool: str
    argument: str
    value: object
    native_function: str | None = None
    step_id: str | None = None
    port: str | None = None
    source: str | None = None
    resource_id: str | None = None
    origin: str = 'structured'

    def __post_init__(self):
        if (self.origin != 'structured' or type(self.tool) is not str or type(self.argument) is not str
                or not self.tool.isidentifier() or not self.argument.isidentifier()):
            raise ValueError('Invalid explicit parameter identity.')
        for value in (self.native_function, self.step_id):
            if value is not None and (type(value) is not str or not value.strip()):
                raise ValueError('Invalid explicit parameter scope.')
        if self.resource_id is not None and (type(self.resource_id) is not str
                or re.fullmatch(r'local-[0-9a-f]{64}', self.resource_id) is None):
            raise ValueError('Invalid explicit source identity.')
        if self.port is None and (self.source is not None or self.resource_id is not None):
            raise ValueError('Incomplete explicit source scope.')
        if self.port is not None:
            if self.source is not None:
                _validate_operand(self.port, self.source)
            elif self.resource_id is None or type(self.port) is not str or not self.port.isidentifier():
                raise ValueError('Incomplete explicit source scope.')
        # Reuse the ordinary JSON representation; native owners validate science.
        freeze_json_mapping({'value': self.value}, 'explicit parameter')


def argument_identity(item):
    return (item.tool, item.argument, getattr(item, 'port', None), getattr(item, 'source', None), getattr(item, 'native_function', None), getattr(item, 'step_id', None), getattr(item, 'resource_id', None), isinstance(item, ExplicitArgument))


def _validate_arguments(arguments):
    if (type(arguments) is not tuple
            or any(not isinstance(item, (ScopedArgument, ExplicitArgument)) for item in arguments)):
        raise ValueError('Invalid scientific arguments.')
    identities = [argument_identity(item) for item in arguments]
    if len(identities) != len(set(identities)):
        raise ValueError('Duplicate scoped scientific argument.')


def visualization_operands(drawing):
    """Yield the containing record, key and scientific role of each reference."""
    kind = drawing.get('kind')
    if kind in ('qc', 'evaluation_plot'):
        yield drawing, 'source', kind
        return
    yield drawing, 'coordinates', 'coordinates'
    if kind == 'coordinate_plot':
        for coloring in drawing['colorings']:
            yield coloring, 'labels', 'labels'
    elif kind == 'marker_activity_umap':
        yield drawing, 'activity', 'activity'
    else:
        yield drawing, 'labels', 'labels'


def _validate_visualization(value, *, planned=True):
    def result(handle):
        return type(handle) is str and (re.fullmatch(r'g[0-9a-f]+(?:_[0-9]+)?', handle) or planned and handle == 'new')

    def validate_field(labels, field):
        source = type(labels) is str and re.fullmatch(r'source\.[\w.-]+', labels)
        if (not (result(labels) or source) or type(field) is not str or not field
                or not field.startswith(('source:', 'result:')) or not field.split(':', 1)[1]
                or source and not field.startswith('source:')):
            raise ValueError('Invalid explicit cell visualization operands.')

    if isinstance(value, Mapping) and value.get('kind') == 'coordinate_plot':
        _shape(_serialize(value), ('kind', 'coordinates', 'layout', 'colorings'))
        coordinate = value['coordinates']
        uploaded = type(coordinate) is str and re.fullmatch(r'source\.[\w.-]+:[^/]+', coordinate)
        accepted = type(coordinate) is str and re.fullmatch(r'g[0-9a-f]+(?:_[0-9]+)?:[^/]+', coordinate)
        if (not (result(coordinate) or uploaded or accepted) or value['layout'] not in ('separate', 'panels')
                or not isinstance(value['colorings'], (tuple, list))
                or value['layout'] == 'panels' and len(value['colorings']) < 2):
            raise ValueError('Invalid coordinate plot request.')
        for coloring in value['colorings']:
            _shape(_serialize(coloring), ('labels', 'fields'))
            fields = coloring['fields']
            if (not isinstance(fields, (list, tuple)) or not fields
                    or any(type(f) is not str or not f for f in fields) or len(set(fields)) != len(fields)):
                raise ValueError('Invalid coordinate coloring fields.')
            labels = coordinate.partition(':')[0] if coloring['labels'] == 'coordinates' else coloring['labels']
            for field in fields:
                if field in ('@grouping', '@reference') and coloring['labels'] == 'coordinates' and not uploaded:
                    continue
                validate_field(labels, field)
        return
    if isinstance(value, Mapping) and value.get('kind') == 'marker_activity_umap':
        _shape(_serialize(value), ('kind', 'coordinates', 'activity'))
        if any(type(value[k]) is not str or re.fullmatch(r'g[0-9a-f]+(?:_[0-9]+)?', value[k]) is None
                for k in ('coordinates', 'activity')):
            raise ValueError('Select exact accepted UMAP and native activity sources.')
        return
    if isinstance(value, Mapping) and value.get('kind') == 'evaluation_plot':
        fields = _serialize(value)
        declaration = fields.pop('confusion_input', None)
        _shape(fields, ('kind', 'source', 'views'))
        if declaration is not None:
            _shape(declaration, ('value', 'evidence'))
            if (declaration['value'] not in ('counts', 'fractions')
                    or not isinstance(declaration['evidence'], str) or not declaration['evidence'].strip()):
                raise ValueError('Identify the supplied confusion values and quote the declaration.')
        views = value['views']
        if (not isinstance(value['source'], str) or not re.fullmatch(r'(g[0-9a-f]+(?:_[0-9]+)?|source\.[\w.-]+)', value['source'])
                or not isinstance(views, (tuple, list)) or not views
                or any(type(v) is not str or not v for v in views) or len(set(views)) != len(views)):
            raise ValueError('Select the data and requested evaluation views.')
        return
    if isinstance(value, Mapping) and value.get('kind') == 'qc':
        _shape(_serialize(value), ('kind', 'source'))
        if type(value['source']) is not str or re.fullmatch(r'g[0-9a-f]+(?:_[0-9]+)?', value['source']) is None:
            raise ValueError('Select an exact accepted QC source.')
        return
    _shape(_serialize(value), ('coordinates', 'labels', 'field'))
    if not result(value['coordinates']):
        raise ValueError('Invalid coordinate source.')
    validate_field(value['labels'], value['field'])


def _validate_comparison(value):
    value = _serialize(value)
    _shape(value, ('left', 'right', 'detail'))
    if any(type(value[k]) is not str or re.fullmatch(r'g[0-9a-f]+(?:_[0-9]+)?|new', value[k]) is None
           for k in ('left', 'right')):
        raise ValueError('Invalid exact comparison operands.')
    detail = value['detail']
    if detail is not None:
        detail = value['detail'] = validate_scientific_detail(detail, value['right'])
        if (detail['section'] not in ('category_counts', 'category_association')
                or any(type(detail[k]) is not str or not detail[k].startswith(('source:', 'result:'))
                       or not detail[k].split(':', 1)[1] for k in ('field', 'other_field'))):
            raise ValueError('Select both exact comparison fields.')
    if value['left'] == value['right'] and (detail is None or detail['field'] == detail['other_field']):
        raise ValueError('A same-result comparison requires two distinct exact fields.')
    return value


def _validate_export(value):
    """One selection of accepted fields, never an export program."""
    value = _serialize(value)
    _shape(value, ('measurement', 'observations', 'representations'))
    accepted = lambda item: type(item) is str and re.fullmatch(r'g[0-9a-f]+(?:_[0-9]+)?', item) is not None
    measurement = value['measurement']
    if not (accepted(measurement) or type(measurement) is str
            and re.fullmatch(r'source\.[\w.-]+', measurement) is not None):
        raise ValueError('Select an exact accepted measurement source.')
    total = 0
    for slot, prefixes in (('observations', ('result:', 'source:')), ('representations', ('obsm:',))):
        rows = value[slot]
        if type(rows) is not list:
            raise ValueError('Invalid accepted export fields.')
        total += len(rows)
        destinations = set()
        for row in rows:
            _shape(row, ('output', 'field', 'destination'))
            field, destination = row['field'], row['destination']
            if (not accepted(row['output']) or type(field) is not str or not field
                    or not field.startswith(prefixes) or not field.split(':', 1)[1]
                    or type(destination) is not str or not destination.strip()
                    or destination in ('.', '..', '_index', '__categories')
                    or '/' in destination or '\\' in destination
                    or any(ord(c) < 32 or ord(c) == 127 for c in destination)
                    or destination in destinations):
                raise ValueError('Select exact export fields and distinct safe destination names.')
            destinations.add(destination)
    if not total:
        raise ValueError('Select at least one accepted export field.')


def _validate_input_results(values):
    if (type(values) is not tuple
            or any(type(h) is not str or re.fullmatch(r'g[0-9a-f]+(?:_[0-9]+)?', h) is None for h in values)
            or len(set(values)) != len(values)):
        raise ValueError('Invalid accepted scientific input selection.')


def _normalize_research_intent(decision):
    """The same downstream intent survives execution prerequisites."""
    if (type(decision.references) is not tuple
            or any(type(h) is not str or re.fullmatch(r'g[0-9a-f]+(?:_[0-9]+)?', h) is None for h in decision.references)
            or len(set(decision.references)) != len(decision.references)
            or type(decision.delivery) is not tuple or len(set(decision.delivery)) != len(decision.delivery)
            or any(k not in ('explanation', 'comparison', 'visualization', 'cluster_refinement', 'files_only') for k in decision.delivery)
            or 'files_only' in decision.delivery and len(decision.delivery) != 1
            or type(decision.unfulfilled) is not tuple
            or any(type(t) is not str or not t.strip() for t in decision.unfulfilled)
            or len(set(decision.unfulfilled)) != len(decision.unfulfilled)):
        raise ValueError('Invalid research intention.')
    _validate_input_results(decision.input_results)
    requested = list(decision.delivery)
    if decision.comparison is not None:
        comparison = _validate_comparison(decision.comparison)
        object.__setattr__(decision, 'comparison', freeze_json_mapping(comparison, 'comparison'))
        if 'comparison' not in requested:
            requested.append('comparison')
    if decision.visualization is not None:
        _validate_visualization(decision.visualization)
        object.__setattr__(decision, 'visualization', freeze_json_mapping(decision.visualization, 'visualization'))
        if 'visualization' not in requested:
            requested.append('visualization')
    object.__setattr__(decision, 'delivery', tuple(requested))


@dataclass(frozen=True)
class Execute:
    target: str
    candidates: tuple[str, ...] = field(default=(), kw_only=True)
    input_files: tuple[str, ...] | None = field(default=None, kw_only=True)
    arguments: tuple[ScopedArgument, ...] = ()
    context: str = 'none'
    task_id: str | None = field(default=None, kw_only=True)
    choice: str | None = field(default=None, kw_only=True)
    step_id: str | None = field(default=None, kw_only=True)
    input_results: tuple[str, ...] = field(default=(), kw_only=True)
    references: tuple[str, ...] = ()
    delivery: tuple[str, ...] = ()
    unfulfilled: tuple[str, ...] = ()
    visualization: object = None
    comparison: object = None

    embedding_evidence: str | None = field(default=None, kw_only=True)
    implementation_evidence: str | None = field(default=None, kw_only=True)

    def __post_init__(self):
        _normalize_research_intent(self)
        if self.input_files is not None and (not all(isinstance(key, str) and key for key in self.input_files)
                                             or len(set(self.input_files)) != len(self.input_files)):
            raise ValueError('Select each file handle once.')
        if self.context not in ('none', 'current', 'new'):
            raise ValueError('Invalid execution context.')
        if self.embedding_evidence is not None and (
                not isinstance(self.embedding_evidence, str) or not self.embedding_evidence.strip()):
            raise ValueError('Existing embedding intent needs exact wording.')
        if self.implementation_evidence is not None and (
                not isinstance(self.implementation_evidence, str) or not self.implementation_evidence.strip()):
            raise ValueError('An explicit implementation needs exact wording.')
        _validate_arguments(self.arguments)


@dataclass(frozen=True)
class ExecuteCandidate:
    candidate: str
    evidence: str
    arguments: tuple = ()

    def __post_init__(self):
        if (type(self.candidate) is not str or not self.candidate
                or type(self.evidence) is not str or not self.evidence):
            raise ValueError('Invalid explicit candidate selection.')
        _validate_arguments(self.arguments)


@dataclass(frozen=True)
class Navigate:
    relation: str


@dataclass(frozen=True)
class Clarify:
    reason: str
    choices: tuple[str, ...] = ()
    value_required: bool = False


ANSWER_INTENTS = ('scientific', 'guidance')

@dataclass(frozen=True)
class ScientificTarget:
    output: str
    subject: str | None = None

    def __post_init__(self):
        if (type(self.output) is not str or not self.output
                or self.subject is not None and (type(self.subject) is not str or not self.subject)):
            raise ValueError('Invalid scientific target.')


@dataclass(frozen=True)
class ScientificQuestion:
    target: ScientificTarget
    comparison: ScientificTarget | None = None
    focus: str = 'question'
    detail: dict | None = None
    visualization: object = None
    export: object = None

    def __post_init__(self):
        if (not isinstance(self.target, ScientificTarget)
                or self.comparison is not None and not isinstance(self.comparison, ScientificTarget)
                or self.focus not in ('question', 'continue')):
            raise ValueError('Invalid scientific question.')
        if self.detail is not None:
            object.__setattr__(self, 'detail', validate_scientific_detail(self.detail, self.comparison))
        if self.visualization is not None:
            _validate_visualization(self.visualization, planned=False)
            object.__setattr__(self, 'visualization', freeze_json_mapping(self.visualization, 'visualization'))
        if self.export is not None:
            _validate_export(self.export)
            object.__setattr__(self, 'export', freeze_json_mapping(self.export, 'export'))


def validate_scientific_detail(detail, comparison):
    """Validate the existing two-target selection, not a list of read queries."""
    from .dialogue_evidence import DetailRequest, SEQUENCE_SECTIONS
    if isinstance(detail, dict) and detail.get('section') in SEQUENCE_SECTIONS:
        _shape(detail, ('section', 'subject', 'candidate', 'field', 'offset', 'limit'))
        if comparison is not None:
            raise ValueError('Sequence detail describes one accepted publication.')
        normalized = DetailRequest(**detail)
        return dict(detail, offset=normalized.offset, limit=normalized.limit)
    if isinstance(detail, dict) and detail.get('section') == 'qdm_predictions':
        _shape(detail, ('section', 'subject', 'offset', 'limit'))
        if comparison is not None:
            raise ValueError('QDM prediction detail belongs to a single accepted result.')
        normalized = DetailRequest(**detail)
        return dict(detail, offset=normalized.offset, limit=normalized.limit)
    _shape(detail, ('section', 'field', 'other_field', 'offset', 'limit'))
    if detail['section'] not in DetailRequest.CATEGORICAL_SECTIONS:
        raise ValueError('Unsupported scientific detail request.')
    single = dict(detail)
    if detail['section'] == 'category_counts' and detail['other_field'] is not None:
        if comparison is None:
            raise ValueError('Independent second counts require a second accepted target.')
        single['other_field'] = None  # Each owner count read still has one field.
    normalized = DetailRequest(**single)
    return dict(detail, offset=normalized.offset, limit=normalized.limit)


@dataclass(frozen=True)
class GuidanceQuestion:
    targets: tuple[ScientificTarget, ...] = ()
    candidate: str | None = None
    capability_details: tuple[str, ...] = ()

    def __post_init__(self):
        if (type(self.capability_details) is not tuple
                or any(type(t) is not str or not t.isidentifier() for t in self.capability_details)
                or len(set(self.capability_details)) != len(self.capability_details)
                or type(self.targets) is not tuple
                or any(not isinstance(t, ScientificTarget) for t in self.targets)
                or self.candidate is not None and (type(self.candidate) is not str or not self.candidate)
                or self.candidate is not None and self.targets):
            raise ValueError('Invalid guidance question.')


@dataclass(frozen=True)
class Answer:
    intent: str
    scientific: ScientificQuestion | None = None
    guidance: GuidanceQuestion | None = None

    def __post_init__(self):
        if self.intent not in ANSWER_INTENTS:
            raise ValueError('Invalid answer request.')
        if (self.intent == 'scientific') != isinstance(self.scientific, ScientificQuestion):
            raise ValueError('Scientific answers require a structured question.')
        if (self.intent == 'guidance') != isinstance(self.guidance, GuidanceQuestion):
            raise ValueError('Guidance answers require a structured question.')


TurnDecision = Execute | ExecuteCandidate | Navigate | Clarify | Answer
RELATIONS = ('current', 'parent', 'previous_active', 'previous')
REASONS = ('missing_parameter_value', 'ambiguous_parameter', 'ambiguous_revision',
           'unsupported_intent', 'unavailable_model_condition', 'invalid_parameter_value', 'ungrounded_operand',
           'unavailable_context', 'invalid_decision', 'planning_failed', 'ambiguous_subject',
           'ambiguous_predecessor', 'incompatible_comparison', 'requires_execution',
           'missing_species', 'ambiguous_species', 'unsupported_species',
           'conflicting_species', 'invalid_reference', 'missing_reference', 'missing_resources', 'invalid_prerequisite', 'conflicting_scientific_parameter')


def _shape(value, keys):
    if type(value) is not dict or set(value) != set(keys):
        raise IntentError('invalid_decision')


def _scientific_arguments(value):
    if type(value) is not list:
        raise IntentError('invalid_decision')
    result = []
    for item in value:
        if item.get('origin') == 'structured':
            result.append(ExplicitArgument(**item))
            continue
        cls, keys = _argument_shape(item)
        _shape(item, keys + ('start', 'end'))
        if 'members' in item:
            if type(item['members']) not in (list, tuple):
                raise IntentError('invalid_decision')
            item = dict(item, members=tuple(ArgumentMember(**m)
                                           for m in item['members']))
        result.append(cls(**item))
    return tuple(result)


def _argument_shape(value):
    cls, keys = _ordinary_argument_shape(value)
    if type(value) is dict and 'native_function' in value:
        variants = {BooleanArgument: NativeBooleanArgument, SourceBooleanArgument: NativeSourceBooleanArgument,
            ScopedArgument: NativeArgument, ScalarChoiceArgument: NativeChoiceArgument,
            StructuredArgument: NativeStructuredArgument, SourceScopedArgument: NativeSourceArgument,
            SourceScopedChoiceArgument: NativeSourceChoiceArgument,
            SourceScopedStructuredArgument: NativeSourceStructuredArgument}
        if cls not in variants:
            raise IntentError('invalid_decision')
        cls, keys = variants[cls], keys + ('native_function',)
    if type(value) is dict and 'step_id' in value:
        variants = {BooleanArgument: SelectedBooleanArgument, SourceBooleanArgument: SelectedSourceBooleanArgument,
            NativeBooleanArgument: SelectedNativeBooleanArgument, NativeSourceBooleanArgument: SelectedNativeSourceBooleanArgument,
            ScopedArgument: SelectedArgument, ScalarChoiceArgument: SelectedChoiceArgument,
            SourceFieldArgument: SelectedFieldArgument,
            StructuredArgument: SelectedStructuredArgument, SourceScopedArgument: SelectedSourceArgument,
            SourceScopedChoiceArgument: SelectedSourceChoiceArgument, SourceScopedStructuredArgument: SelectedSourceStructuredArgument,
            NativeArgument: SelectedNativeArgument, NativeChoiceArgument: SelectedNativeChoiceArgument,
            NativeStructuredArgument: SelectedNativeStructuredArgument, NativeSourceArgument: SelectedNativeSourceArgument,
            NativeSourceChoiceArgument: SelectedNativeSourceChoiceArgument, NativeSourceStructuredArgument: SelectedNativeSourceStructuredArgument}
        if cls not in variants:
            raise IntentError('invalid_decision')
        cls, keys = variants[cls], keys + ('step_id',)
    return cls, keys


def _ordinary_argument_shape(value):
    choice = type(value) is dict and 'value' in value
    source = type(value) is dict and 'source' in value
    scoped = type(value) is dict and 'port' in value
    if type(value) is dict and 'members' in value:
        keys = ('tool', 'argument', 'literal', 'members')
        return ((SourceScopedStructuredArgument, keys + ('source', 'port')) if scoped
                else (StructuredArgument, keys))
    keys = ('tool', 'argument', 'literal') + (('value',) if choice else ())
    if choice and 'intent' in value:
        keys += ('intent', 'subject')
        return (SourceBooleanArgument, keys + ('source', 'port')) if scoped else (BooleanArgument, keys)
    if scoped:
        return (SourceScopedChoiceArgument if choice else SourceScopedArgument), keys + ('source', 'port')
    if source:
        return SourceFieldArgument, keys + ('source', 'mode')
    return (ScalarChoiceArgument if choice else ScopedArgument), keys


def _word_continuation(character):
    # Unspaced scripts do not use Latin identifier boundaries. Keep digits,
    # combining marks and identifier letters protected (including non-ASCII).
    return (character.isalnum() and unicodedata.category(character) != 'Lo'
            or unicodedata.category(character).startswith('M'))


def _choice_token_span(text, start, end):
    """Protect identifier words while admitting transitions to unspaced prose."""
    joins = _word_continuation
    return not (start > 0 and joins(text[start - 1]) and joins(text[start])
                or end < len(text) and joins(text[end - 1]) and joins(text[end]))


def _numeric_token_span(text, start, end):
    """Lexical numeric identity shared by quote location and scalar admission."""
    alnum = _word_continuation
    if start and (alnum(text[start - 1]) or text[start - 1] in '.+-/_%％'):
        return False
    if end < len(text):
        following = text[end]
        modifier = (following == '-'
                    and end + 1 < len(text) and text[end + 1].isalpha())
        sentence_period = (following == '.'
            and (end + 1 == len(text) or not text[end + 1].isdigit()))
        if (alnum(following) or following in '+-/_%％' and not modifier
                or following == '.' and not sentence_period):
            return False
    return True


_NUMBER_TOKEN = r'[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?(?:/[+-]?\d+)?'


def _native_member_declaration(item, registry):
    """Lower a flat literal to the Registry's existing native kwargs form."""
    if (not isinstance(item, dict) or 'evidence' not in item or set(item) - {
            'tool', 'argument', 'literal', 'evidence', 'native_function', 'port', 'source'}):
        return item
    tool_name, name = item.get('tool'), item.get('argument')
    if tool_name not in registry.names():
        return item
    tool = registry.get(tool_name)
    if not isinstance(name, str) or name in tool.required_arguments or name in tool.optional_arguments:
        return item
    function = item.get('native_function')
    if not function or not tool.native_functions or name not in tool.native_functions.functions.get(function, ()):
        return item
    literal = item['literal']
    if type(literal) is not str:
        raise IntentError('invalid_decision')
    if re.fullmatch(_NUMBER_TOKEN, literal):
        kind = 'number'
    elif literal.casefold() in ('true', 'false'):
        kind = 'boolean'
    elif literal.startswith(('[', '{')) or literal == 'null':
        kind = 'json'
    else:
        kind = 'string'
    return {k: v for k, v in item.items() if k not in ('literal', 'evidence')} | dict(
        argument='kwargs', native_function=function,
        members=[dict(name=name, kind=kind, literal=literal, evidence=item['evidence'])])


def normalize_native_declarations(arguments, registry):
    """Keep one member declaration per already identified native parameter scope."""
    declarations = {}
    for index, item in enumerate(arguments):
        row = _native_member_declaration(item, registry)
        if row.get('members') and row['argument'] == 'kwargs' and 'literal' not in row:
            key = tuple(row.get(k) for k in ('tool', 'argument', 'native_function', 'port', 'source'))
            if key in declarations:
                declarations[key]['members'] = [*declarations[key]['members'], *row['members']]
            else:
                declarations[key] = dict(row)
        else:
            declarations[index] = row
    return tuple(declarations.values())


def _ground_list(item, utterance):
    """Locate an ordered sequence inside one exact clause, without interpreting separators."""
    values = item['items']
    if ('evidence' not in item or 'literal' in item or type(values) is not list or not values or len(values) > len(utterance)
            or any(type(v) is not str or not v.strip() for v in values)):
        raise IntentError('invalid_decision')
    clause = _ground_declaration({k: v for k, v in item.items() if k != 'items'} |
                                 dict(literal=item['evidence']), utterance)
    text = clause['literal']
    # Earliest and latest ordered placements must agree, even for repeated labels.
    offsets = []
    start = 0
    for value in values:
        index = text.find(value, start)
        if index < 0:
            raise IntentError('ungrounded_operand')
        offsets.append(index)
        start = index + len(value)
    end = len(text)
    for index, value in reversed(list(zip(offsets, values))):
        if text.rfind(value, 0, end) != index:
            raise IntentError('ambiguous_parameter')
        end = index
    return dict(clause, members=[
        dict(name=str(i), kind='string', literal=value, start=clause['start'] + offset,
             end=clause['start'] + offset + len(value))
        for i, (offset, value) in enumerate(zip(offsets, values))])


def ground_registered_argument(item, utterance, registry):
    """Use the same registry operand semantics during initial capture and partial correction."""
    from .dialogue_execution import _parameter_input
    item = _native_member_declaration(item, registry)
    try:
        _, spec = _parameter_input(registry, item['tool'], item['argument'])
    except IntentError:
        spec = None  # Structural parsing does not authorize an unknown tool.
    if spec and spec.planning.selection_options and isinstance(item.get('value'), list):
        # The existing scalar wire record also represents a comma-separated selection.
        if not item['value'] or any(v not in spec.planning.selection_options for v in item['value']):
            raise IntentError('invalid_parameter_value')
        item = dict(item, value=','.join(item['value']))
    if 'items' in item:
        if not spec or not is_exact_string_argument(spec) or list not in spec.accepted_types:
            raise IntentError('invalid_parameter_value')
        return _ground_list(item, utterance)
    return _ground_declaration(item, utterance,
        _string_literal=spec is not None and is_exact_string_argument(spec),
        _kind=('boolean' if spec.accepted_types == (bool,) else
               'json' if is_json_object_argument(spec) else
               'number' if any(t in spec.accepted_types for t in (int,float)) else None) if spec else None,
        _choices=() if spec is None else spec.choices,
        _percentage=spec is not None and spec.planning.conversational_percentage)


def _ground_declaration(value, utterance, *, _string_literal=False,
                        _kind=None, _choices=(), _percentage=False):
    """Locate provider-selected text; persisted declarations remain strict spans.

    Association belongs to the interpreter. An exact context quote can distinguish
    repeated literals, but neither offsets nor first-match search resolve a new
    ambiguous declaration. This boundary is never used to reload Session records.
    """
    if value is None:
        return None
    if type(value) is dict and value.get('native_function', True) is None:
        value = {k: v for k, v in value.items() if k != 'native_function'}
    cls, keys = _argument_shape(value)
    def members():
        if type(value['members']) not in (list, tuple) or not value['members']:
            raise IntentError('invalid_decision')
        grounded = []
        for member in value['members']:
            _shape(member, ('name', 'kind', 'literal', 'evidence'))
            span = _ground_declaration(dict(tool=value['tool'], argument=value['argument'],
                literal=member['literal'], evidence=member['evidence']), utterance, _kind=member['kind'])
            result = dict(name=member['name'], kind=member['kind'],
                **{k: span[k] for k in ('literal', 'start', 'end')})
            grounded.append(result)
        return grounded
    if 'members' in value and 'literal' not in value:
        _shape(value, tuple(k for k in keys if k != 'literal'))
        grounded = members()
        start = min(m['start'] for m in grounded)
        end = max(m['end'] for m in grounded)
        return dict(value, members=grounded, literal=utterance[start:end], start=start, end=end)
    quoted = type(value) is dict and 'evidence' in value
    _shape(value, keys + (('evidence',) if quoted else ('start', 'end')))
    literal = value['literal']
    if type(literal) is not str or not literal:
        raise IntentError('invalid_decision')
    if not quoted:
        # Validate the legacy wire before normalization, including offset types.
        cls(**value)
        if utterance[value['start']:value['end']] == literal:
            return value
    evidence = value['evidence'] if quoted else literal
    if type(evidence) is not str or not evidence:
        raise IntentError('invalid_decision')
    def unique(text, token, *, numeric=False, string=False):
        matches = [m.start() for m in re.finditer('(?=' + re.escape(token) + ')', text)
                   if not numeric or _numeric_token_span(text, m.start(), m.start() + len(token))]
        if string and len(matches) > 1:
            quotes = {'"':'"', "'":"'", '`':'`', '“':'”', '‘':'’', '「':'」', '『':'』'}
            quoted = [i for i in matches if i > 0 and i+len(token) < len(text)
                      and quotes.get(text[i-1]) == text[i+len(token)]]
            if quoted:
                matches = quoted
        if not matches:
            raise IntentError('ungrounded_operand')
        if len(matches) != 1:
            raise IntentError('ambiguous_parameter')
        return matches[0]
    suffix = r'[%％]?' if _percentage else ''
    numeric = (re.fullmatch(
        r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?(?:/[+-]?\d+)?' + suffix, literal) is not None)
    origin = unique(utterance, evidence, numeric=numeric and evidence == literal)
    number_pattern = _NUMBER_TOKEN + suffix
    if quoted and (numeric or _kind == 'number'):
        tokens = [m for m in re.finditer(number_pattern, evidence)
                  if _numeric_token_span(evidence, *m.span())]
        if len(tokens) > 1:
            raise IntentError('ambiguous_parameter')
    try:
        offset = unique(evidence, literal, numeric=numeric, string=_string_literal)
    except IntentError as exc:
        if exc.reason != 'ungrounded_operand' or not quoted or issubclass(cls, BooleanArgument):
            raise
        # Recover only a single mechanically identifiable value inside the exact
        # association quote. Never search the whole request for a replacement.
        candidates = []
        if numeric or _kind == 'number':
            for match in re.finditer(number_pattern, evidence):
                if _numeric_token_span(evidence, *match.span()):
                    candidates.append((match.start(), match.group()))
        elif _string_literal or _kind == 'string':
            for match in re.finditer(r'"([^"\n]+)"|“([^”\n]+)”|‘([^’\n]+)’|`([^`\n]+)`', evidence):
                group = next(i for i in range(1, 5) if match.group(i) is not None)
                candidates.append((match.start(group), match.group(group)))
        elif _choices:
            for choice in _choices:
                if not isinstance(choice, str):
                    continue
                for match in re.finditer(re.escape(choice), evidence):
                    if _choice_token_span(evidence, *match.span()):
                        candidates.append((match.start(), choice))
        elif _kind == 'boolean':
            for token in BOOLEAN_LITERALS:
                for match in re.finditer(re.escape(token), evidence, re.I):
                    if (not match.start() or not _word_continuation(evidence[match.start()-1])) and (
                            match.end() == len(evidence) or not _word_continuation(evidence[match.end()])):
                        candidates.append((match.start(), match.group()))
        elif _kind == 'json':
            decoder = json.JSONDecoder()
            for index, char in enumerate(evidence):
                if char not in '[{tf' or index and _word_continuation(evidence[index-1]):
                    continue
                try:
                    parsed, size = decoder.raw_decode(evidence[index:])
                except ValueError:
                    continue
                if type(parsed) in (bool, list, dict):
                    candidates.append((index, evidence[index:index+size]))
            # Nested values are part of the enclosing value, not alternatives.
            candidates = [(i, v) for i, v in candidates if not any(j < i < j+len(w) for j,w in candidates)]
        if len(candidates) != 1:
            raise IntentError('ambiguous_parameter' if candidates else 'ungrounded_operand') from exc
        offset, literal = candidates[0]
    start = origin + offset
    result = {key: value[key] for key in keys} | dict(start=start, end=start + len(literal))
    result['literal'] = literal
    if 'value' in result and literal in _choices:
        result['value'] = literal
    if 'members' in result:
        result['members'] = members()
    return result


def parse_decision(raw, *, utterance=None, authoritative=(), include_language=False, registry=None):
    def pairs(items):
        result = {}
        for k, v in items:
            if k in result: raise IntentError('invalid_decision')
            result[k] = v
        return result
    try:
        if type(raw) is not str: raise IntentError('invalid_decision')
        envelope = json.loads(raw, object_pairs_hook=pairs)
        language = None
        if isinstance(envelope, dict) and 'language' in envelope:
            from .responses import language_tag
            language = language_tag(envelope.pop('language'))
        _shape(envelope, ('turn_schema_version', 'decision'))
        precise = json.loads(raw, parse_float=Decimal)
        if protocol_integer(envelope['turn_schema_version'], exact=precise['turn_schema_version']) != 1:
            raise IntentError('invalid_decision')
        value = envelope['decision']
        exact_decision = precise['decision']
        # Preserve the exact wire value of pagination and numeric taxonomy IDs.
        # Scientific kwargs, counts, thresholds and span coordinates retain the
        # existing decoder and validation semantics.
        def pagination(detail, exact_detail):
            if isinstance(detail, dict):
                for key in ('offset', 'limit'):
                    if key in detail:
                        detail[key] = protocol_integer(detail[key], exact=exact_detail[key])
        pagination(value.get('detail'), exact_decision.get('detail'))
        if isinstance(value.get('comparison'), dict):
            pagination(value['comparison'].get('detail'), exact_decision['comparison'].get('detail'))
        if utterance is not None:
            if type(utterance) is not str or not utterance:
                raise IntentError('invalid_decision')
            failure = None
            failed_parameters = []
            from agent.orchestration.registry import build_default_tool_registry
            registry = registry or build_default_tool_registry()
            def ground(item):
                nonlocal failure
                try:
                    if item.get('step_id') is not None:
                        raise IntentError('invalid_decision')  # Only a captured plan selection may add this.
                    return ground_registered_argument(item, utterance, registry)
                except IntentError as exc:
                    if exc.reason not in {'ungrounded_operand', 'ambiguous_parameter'}:
                        raise
                    failure = exc.reason
                    failed_parameters.append(item['tool'] + '.' + item['argument'])
                    # Structural validation only; these placeholders never leave
                    # this parser or become admitted parameter evidence.
                    placeholder = {k: v for k, v in item.items() if k not in {'evidence', 'start', 'end'}} | dict(start=0, end=1)
                    if placeholder.get('native_function', True) is None:
                        placeholder.pop('native_function')
                    if 'items' in placeholder:
                        del placeholder['items']
                        placeholder['literal'] = '?'
                    if 'members' in placeholder:
                        placeholder.setdefault('literal', '?')
                        placeholder['members'] = [dict(name=m['name'], kind=m['kind'], literal=m['literal'],
                            start=0, end=1)
                            for m in placeholder['members']]
                    return placeholder
            if 'arguments' in value:
                if type(value['arguments']) is not list:
                    raise IntentError('invalid_decision')
                value['arguments'] = [ground(item) for item in normalize_native_declarations(value['arguments'], registry)]
            if value.get('kind') == 'set_arguments' and 'choice' in value:
                evidence = value.get('evidence')
                if not isinstance(evidence, str) or not evidence.strip() or evidence not in utterance:
                    raise IntentError('ungrounded_operand')
            parsed = parse_decision(json.dumps(envelope))
            if failure:
                raise DeclarationGroundingError(failure, raw, tuple(dict.fromkeys(failed_parameters)))
            return (parsed, language) if include_language else parsed
        if any(item.get('origin') == 'structured' for item in value.get('arguments', ())):
            raise IntentError('invalid_decision')
        kind = value.get('kind')
        if kind == 'execute_candidate':
            _shape(value, ('kind', 'candidate', 'evidence'))
            return ExecuteCandidate(value['candidate'], value['evidence'])
        if kind == 'answer_guidance':
            _shape(value, ('kind', 'targets', 'candidate') + (('capability_details',) if 'capability_details' in value else ()))
            if type(value.get('capability_details', [])) is not list: raise IntentError('invalid_decision')
            if type(value['targets']) is not list: raise IntentError('invalid_decision')
            for target in value['targets']: _shape(target, ('output', 'subject'))
            return Answer('guidance', guidance=GuidanceQuestion(
                tuple(ScientificTarget(**t) for t in value['targets']), value['candidate'],
                tuple(value.get('capability_details', ()))))
        # Branch identity determines these internal facts. Accept the complete
        # historical wire only with matching assertions, never partial forms.
        if kind == 'answer_scientific':
            if 'intent' in value:
                if value['intent'] != 'scientific': raise IntentError('invalid_decision')
            else:
                _shape(value, ('kind', 'target', 'comparison', 'focus')
                       + tuple(k for k in ('detail', 'visualization', 'export') if k in value))
            value = dict(value, kind='answer', intent='scientific')
            kind = 'answer'
        elif kind == 'set_arguments':
            if 'choice' in value:
                _shape(value, ('kind', 'task_id', 'step_id', 'tool', 'choice', 'evidence'))
                if not all(type(v) is str and v.strip() for v in value.values()):
                    raise IntentError('ungrounded_operand')
                return Execute(value['tool'], task_id=value['task_id'], step_id=value['step_id'], choice=value['choice'])
            _shape(value, ('kind', 'task_id', 'step_id', 'arguments'))
            declarations = _scientific_arguments(value['arguments'])
            if not declarations or not value['task_id'] or not value['step_id']:
                raise IntentError('invalid_decision')
            return Execute(declarations[0].tool, declarations, task_id=value['task_id'], step_id=value['step_id'])
        elif kind in ('execute_plan', 'update_task'):
            if {'kind', 'target'} <= set(value) <= {'kind', 'target', 'arguments', 'context', 'task_id', 'input_results', 'references', 'delivery', 'unfulfilled', 'visualization', 'comparison', 'embedding_evidence', 'implementation_evidence', 'candidates', 'input_files'}:
                if type(value['target']) is not str:
                    raise IntentError('invalid_decision')
                if any(type(value[k]) is not list for k in ('input_results', 'references', 'delivery', 'unfulfilled', 'input_files') if k in value):
                    raise IntentError('invalid_decision')
                candidates = value.get('candidates', [])
                if not isinstance(candidates, list) or any(type(name) is not str for name in candidates):
                    raise IntentError('invalid_decision')
                if (kind == 'update_task') != bool(value.get('task_id')):
                    raise IntentError('invalid_decision')
                return Execute(value['target'],
                               _scientific_arguments(value.get('arguments', [])),
                               value.get('context', 'none'),
                               tuple(value.get('references', [])), tuple(value.get('delivery', [])),
                               tuple(value.get('unfulfilled', [])), value.get('visualization'), value.get('comparison'),
                               input_results=tuple(value.get('input_results', [])),
                               task_id=value.get('task_id'),
                               candidates=tuple(candidates), input_files=tuple(value['input_files']) if 'input_files' in value else None,
                               embedding_evidence=value.get('embedding_evidence'),
                               implementation_evidence=value.get('implementation_evidence'))
            raise IntentError('invalid_decision')
        if kind == 'clarify':
            _shape(value, ('kind', 'reason') + (('choices',) if 'choices' in value else ()))
            if value['reason'] not in REASONS: raise IntentError('invalid_decision')
            choices = value.get('choices', [])
            if (not isinstance(choices, list) or len(set(choices))!=len(choices)
                    or any(not isinstance(v,str) or not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*\.[A-Za-z_][A-Za-z_0-9]*',v) for v in choices)
                    or choices and value['reason'] not in PARAMETER_CLARIFICATION_REASONS):
                raise IntentError('invalid_decision')
            return Clarify(value['reason'], tuple(choices), value_required=value['reason'] == 'missing_parameter_value')
        if kind == 'answer':
            if value.get('intent') == 'scientific':
                _shape(value, ('kind', 'intent', 'target', 'comparison', 'focus')
                       + tuple(k for k in ('detail', 'visualization', 'export') if k in value))
                def target(v):
                    _shape(v, ('output', 'subject'))
                    return ScientificTarget(**v)
                return Answer('scientific', scientific=ScientificQuestion(target(value['target']),
                    None if value['comparison'] is None else target(value['comparison']), value['focus'],
                    value.get('detail'), value.get('visualization'), value.get('export')))
            raise IntentError('invalid_decision')
        if kind == 'navigate':
            _shape(value, ('kind', 'relation'))
            if value['relation'] not in RELATIONS: raise IntentError('invalid_decision')
            return Navigate(value['relation'])
        raise IntentError('invalid_decision')
    except (ValueError, TypeError, AttributeError, KeyError, InvalidOperation) as exc:
        if isinstance(exc, IntentError): raise
        raise IntentError('invalid_decision') from exc


def _object(properties):
    return dict(type='object', properties=properties, required=list(properties), additionalProperties=False)


def decision_schema(public=None, *, utterance=None, include_language=False, projection=None):
    """Shared proposal grammar, specialized to current captured offers.

    With no context this remains the historical structural grammar. Live calls
    always supply context; independent admission still owns scope and freshness.
    """
    def text():
        return dict(type='string', minLength=1)
    def enum(values):
        return dict(type='string', enum=list(values))
    def optional(value):
        return {'anyOf': [value, {'type': 'null'}]}
    def array(value, minimum=0):
        return dict(type='array', items=value, minItems=minimum)
    def ref(name):
        return {'$ref': '#/$defs/' + name}
    definitions = {}
    identity = dict(tool=text(), argument=text())
    quote = dict(
        literal=dict(text(), description='Verbatim substring of the current utterance, even for a normalized API choice.'),
        evidence=dict(text(), description='Unique verbatim utterance clause containing literal once.'))
    definitions['member'] = _object(dict(name=text(), kind=enum(('string', 'number', 'boolean', 'json')), **quote))
    boolean = dict(value={'type': 'boolean'}, intent=enum(('enable', 'disable', 'ambiguous', 'conflicting')),
        subject=dict(text(), description='Verbatim setting or action within literal. For natural boolean intent literal is the full directive including negation.'))
    forms = [identity | quote | boolean, identity | quote, identity | quote | dict(value=text()),
             identity | dict(members=array(ref('member'), 1)),
             identity | dict(items=array(text(), 1),
                             evidence=dict(text(), description='One unique verbatim clause containing every list item in order.'))]
    variants = []
    for form in forms:
        form = form | dict(native_function=dict(optional(text()), description='Registered function scope; function_name uses the same canonical value. Null only without a function.'))
        variants.extend((_object(form), _object(form | dict(source=text(), port=text()))))
    variants.append(_object(identity | quote | dict(source=text(), mode=enum(('offered', 'literal')), value=text())))
    definitions['declaration'] = {'anyOf': variants}
    declarations = array(ref('declaration'))
    definitions['target'] = _object(dict(output=text(), subject=optional(text())))
    from .dialogue_evidence import DetailRequest, SEQUENCE_SECTIONS
    definitions['detail'] = DetailRequest.categorical_schema()
    definitions['qdm_detail'] = _object(dict(section=enum(('qdm_predictions',)), subject=optional(text()),
        offset=dict(type='integer', minimum=0), limit=dict(type='integer', minimum=1)))
    definitions['detail']['anyOf'].append(ref('qdm_detail'))
    definitions['sequence_detail'] = _object(dict(section=enum(SEQUENCE_SECTIONS), subject=optional(text()),
        candidate=optional(text()), field=optional(text()),
        offset=dict(type='integer', minimum=0), limit=dict(type='integer', minimum=1)))
    definitions['detail']['anyOf'].append(ref('sequence_detail'))
    definitions['two_target_detail'] = DetailRequest.categorical_schema(second_target=True)
    definitions['comparison_detail'] = DetailRequest.categorical_schema(comparison=True)
    definitions['coordinate_coloring'] = _object(dict(labels=text(), fields=array(text(), 1)))
    definitions['accepted_coordinate_coloring'] = _object(dict(labels=text(), fields=array(text(), 1)))
    definitions['visualization'] = {'anyOf': [
        _object(dict(kind=enum(('coordinate_plot',)), coordinates=text(), layout=enum(('separate', 'panels')),
                     colorings=array(ref('coordinate_coloring')))),
        _object(dict(coordinates=text(), labels=text(), field=text())),
        _object(dict(kind=enum(('marker_activity_umap',)), coordinates=text(), activity=text())),
        _object(dict(kind=enum(('evaluation_plot',)), source=text(), views=array(text(), 1),
                     confusion_input=optional(_object(dict(value=enum(('counts', 'fractions')), evidence=text()))))),
        _object(dict(kind=enum(('qc',)), source=text()))]}
    definitions['comparison'] = _object(dict(left=text(), right=text(), detail=optional(ref('comparison_detail'))))
    definitions['export_field'] = _object(dict(output=text(), field=text(), destination=text()))
    # At least one field must be selected across the two arrays.
    definitions['export'] = {'anyOf': [
        _object(dict(measurement=text(), observations=array(ref('export_field'), 1),
                     representations=array(ref('export_field')))),
        _object(dict(measurement=text(), observations=dict(array(ref('export_field')), maxItems=0),
                     representations=array(ref('export_field'), 1)))]}
    definitions['delivery_intentions'] = {'anyOf': [
        array(enum(('explanation', 'comparison', 'visualization', 'cluster_refinement'))),
        array(enum(('files_only',)), 1)]}
    definitions['result_selection'] = array(text())
    definitions['unfulfilled'] = array(text())
    delivery = dict(input_results=ref('result_selection'), references=ref('result_selection'),
        delivery=ref('delivery_intentions'),
        unfulfilled=ref('unfulfilled'), visualization=optional(ref('visualization')),
        comparison=optional(ref('comparison')))
    execution = dict(target=text(),
                     context=enum(('none', 'current', 'new')), **delivery)
    variants = [
        _object(dict(kind=enum(('clarify',)), reason=enum(PARAMETER_CLARIFICATION_REASONS),
                     choices=array(dict(text(), pattern=r'^[A-Za-z_][A-Za-z_0-9]*\.[A-Za-z_][A-Za-z_0-9]*$')))),
        _object(dict(kind=enum(('clarify',)), reason=enum(r for r in REASONS if r not in PARAMETER_CLARIFICATION_REASONS),
                     choices=dict(array(text()), maxItems=0))),
        _object(dict(kind=enum(('navigate',)), relation=enum(RELATIONS))),
        _object(dict(kind=enum(('answer_scientific',)), target=ref('target'), comparison={'type': 'null'},
                     focus=enum(('question', 'continue')), detail=optional(ref('detail')),
                     visualization=optional(ref('visualization')), export=optional(ref('export')))),
        _object(dict(kind=enum(('answer_scientific',)), target=ref('target'), comparison=ref('target'),
                     focus=enum(('question', 'continue')), detail=optional(ref('two_target_detail')),
                     visualization=optional(ref('visualization')), export=optional(ref('export')))),
        _object(dict(kind=enum(('answer_guidance',)), targets=array(ref('target')), candidate={'type': 'null'}, capability_details=array(text()))),
        _object(dict(kind=enum(('answer_guidance',)), targets=dict(array(ref('target')), maxItems=0), candidate=text())),
        _object(dict(kind=enum(('execute_plan',)), **execution, candidates=array(text(), 1),
                     embedding_evidence=optional(text()), implementation_evidence=optional(text()))),
        _object(dict(kind=enum(('execute_candidate',)), candidate=text(), evidence=text())),
    ]
    fields = dict(turn_schema_version=dict(type='integer', enum=[1]), decision={'anyOf': variants})
    if include_language:
        fields['language'] = {'type': 'string'}
    result = _object(fields) | {'$defs': definitions}
    return (result if public is None
            else _offered_schema(result, public, utterance, projection if projection is not None else _interpretation_public(public, utterance or "")))


def parameter_choice_offers(public):
    """Only a captured pending question offers parameter clarification identities."""
    pending = public.get('dialogue', {}).get('pending_prerequisite') or {}
    if pending.get('field') != 'parameters':
        return ()
    offered = []
    for row in pending.get('missing', ()):
        if isinstance(row, Mapping):
            tool, argument = row.get('tool_name'), row.get('argument')
            if tool and argument:
                offered.append(tool + '.' + argument)
        elif isinstance(row, str) and ('.' in row or pending.get('tool')):
            offered.append(row if '.' in row else pending['tool'] + '.' + row)
    return tuple(dict.fromkeys(offered))


def _offered_schema(schema, public, utterance, projection):
    """Specialize shared definitions, not a Registry parameter cross product.

    Empty arrays/nulls express absence; unavailable decisions are removed. Shared
    enum definitions avoid multiplying provider enum budgets across references.
    Association, source integrity, task/version and literal grounding stay with
    admission, including when a provider ignores this schema.
    """
    d = public.get('dialogue', {})
    defs = schema['$defs']
    projection = projection.get('dialogue', {})
    d = d | {key: projection.get(key, []) for key in d if key.endswith('_resources') or key in ('selected_sources', 'source_fields')}
    def finite(values, *, enum=True):
        if enum and len(values) <= 200:
            return dict(type='string', enum=values)
        # Equal-length groups make $ strict even for a final newline, without
        # lookarounds outside common provider regex grammars. No offer is lost.
        return {'anyOf': [dict(type='string', minLength=n, maxLength=n,
            pattern=r'^(?:' + '|'.join(re.escape(v) for v in values if len(v) == n) + r')$')
            for n in sorted({len(v) for v in values})]}
    def exact(name, values):
        values = list(dict.fromkeys(values))
        if not values:
            return {'type': 'null'}
        defs[name] = finite(values)
        return {'$ref': '#/$defs/' + name}
    def nullable(value):
        return value if value == {'type': 'null'} else {'anyOf': [value, {'type': 'null'}]}
    def items(value):
        return dict(type='array', items=value, **({'maxItems': 0} if value == {'type': 'null'} else {}))
    sources = [r['source'] for r in d.get('selected_sources', ())]
    layouts = list(d.get('coordinate_slots', ()))
    source = exact('offered_source', sources)
    tools = list(d.get('tools', d.get('capabilities', {})))
    tool = exact('offered_tool', tools)
    ports = {'type':'string'}
    # Tool-specific declarations are grounded against the selected Registry
    # argument at admission. Avoid a cross-product of unrelated keyword domains.
    argument = {'type':'string', 'minLength':1} if tools and d.get('scientific_parameters') != [] else {'type':'null'}
    functions = {'type':'string', 'minLength':1}
    member = argument
    defs['member']['properties']['name'] = member
    outputs = [r['handle'] for r in d.get('outputs', ())]
    groups = [r['handle'] for r in d.get('result_groups', ())]
    accepted_layouts = [row['handle'] + ':' + slot for row in d.get('result_groups', ())
                        for slot in row.get('cell_capabilities', {}).get('coordinate_slots', ())]
    targets = outputs + groups + [k for k,v in d.get('result_referents', {}).items() if len(v.get('targets', ())) == 1]
    predecessor = d.get('predecessor') or {}
    if predecessor.get('target'):
        targets.append('@focus')
    if predecessor.get('previous'):
        targets.append('@previous')
    target = exact('offered_target', targets)
    result = exact('offered_result', groups)
    measurement = exact('offered_measurement', groups + sources)
    subject_values = [v for row in d.get('result_groups', ())
                      for candidate in row.get('subjects', {}).get('candidates', ())
                      for v in [candidate.get('id'), *candidate.get('references', ())] if isinstance(v, str)]
    if (predecessor.get('target') or {}).get('subject') is not None:
        subject_values.extend(('@focus', '@other'))
    defs['target']['properties'].update(output=target, subject=nullable(exact('offered_subject', subject_values)))
    # Scoped declarations still admit arbitrary *grounded* values and member
    # names. Exact tool/source selections cannot name absent context entities.
    declaration_forms = []
    for form in defs['declaration']['anyOf']:
        props = form['properties']
        props['tool'] = tool
        props['argument'] = argument
        if 'native_function' in props:
            props['native_function'] = dict(nullable(functions), description=props['native_function']['description'])
        if 'value' in props and not {'intent', 'mode','source'}.intersection(props):
            declaration_forms.append(_object(dict(props, value=dict(type='array', items=argument, minItems=1))))
        if 'source' in props:
            if not sources:
                continue
            props['source'] = source
        if 'port' in props:
            if ports == {'type': 'null'}:
                continue
            props['port'] = ports
        if 'mode' in props:
            from copy import deepcopy
            offered_fields = [field for row in d.get('source_fields', ())
                              for group in (row, *row.get('axes', {}).values()) for field in group.get('fields', ())]
            if offered_fields:
                offered = deepcopy(form)
                offered['properties']['mode'] = dict(type='string', enum=['offered'])
                offered['properties']['value'] = exact('offered_field', offered_fields)
                declaration_forms.append(offered)
            props['mode'] = dict(type='string', enum=['literal'])
        declaration_forms.append(form)
    defs['declaration']['anyOf'] = declaration_forms
    for form in defs['export']['anyOf']:
        form['properties']['measurement'] = measurement
    defs['export_field']['properties']['output'] = result
    defs['comparison']['properties'].update(left=exact('offered_comparison', groups + ['new']),
                                           right={'$ref': '#/$defs/offered_comparison'})
    # Required accepted operands cannot become null choices when offers vanish.
    # Planned categorical operands retain their supported `new` selections.
    defs['visualization']['anyOf'] = [form for form in defs['visualization']['anyOf']
                                     if groups or {'labels', 'colorings'} & form['properties'].keys()
                                     or sources and 'views' in form['properties']]
    for form in defs['visualization']['anyOf']:
        props = form['properties']
        if 'labels' in props:
            props['coordinates'] = exact('offered_coordinates', groups + ['new'])
            props['labels'] = exact('offered_labels', groups + sources + ['new'])
        elif 'colorings' in props:
            props['coordinates'] = exact('offered_layout', groups + accepted_layouts + layouts + ['new'])
        elif 'views' in props:
            props['source'] = measurement
        else:
            for key in ('source', 'coordinates', 'activity'):
                if key in props:
                    props[key] = result
    defs['coordinate_coloring']['properties']['labels'] = exact(
        'offered_coloring_labels', groups + sources + ['new', 'coordinates'])
    defs['accepted_coordinate_coloring']['properties']['labels'] = exact(
        'offered_accepted_coloring_labels', groups + sources + ['coordinates'])
    from copy import deepcopy
    defs['accepted_visualization'] = deepcopy(defs['visualization'])
    for form in defs['accepted_visualization']['anyOf']:
        props = form['properties']
        if 'labels' in props:
            props['coordinates'] = result
            props['labels'] = measurement
        elif 'colorings' in props:
            props['coordinates'] = exact('existing_layout', groups + accepted_layouts + layouts)
            props['colorings']['items'] = {'$ref': '#/$defs/accepted_coordinate_coloring'}
    candidates = [r['candidate'] for r in d.get('execution_candidates', ())]
    candidate = exact('offered_candidate', candidates)
    from .scientific_guidance import quoted_reference
    guidance = [v for r in d.get('guidance_predecessor', ()) for v in r.get('references', ())
                if utterance is None or quoted_reference(v, utterance)]
    if len(d.get('guidance_predecessor', ())) == 1:
        guidance.append('@candidate')
    guidance_candidate = exact('offered_guidance', guidance)
    parameters = parameter_choice_offers(public)
    parameter = exact('offered_parameter_choice', parameters)
    qdm_detail = any(group.get('prediction_detail') for group in d.get('result_groups', ()))
    sequence_sections = sorted({section for group in d.get('result_groups', ())
                                for section in group.get('sequence_detail', ())})
    if not qdm_detail:
        defs['detail']['anyOf'].remove({'$ref': '#/$defs/qdm_detail'})
    if sequence_sections:
        defs['sequence_detail']['properties']['section']['enum'] = sequence_sections
    else:
        defs['detail']['anyOf'].remove({'$ref': '#/$defs/sequence_detail'})
    variants = []
    for variant in schema['properties']['decision']['anyOf']:
        p = variant['properties']
        kind = p['kind']['enum'][0]
        if kind == 'request_resources':
            continue  # Ordinary resource Requirements follow Candidate acquisition.
        if kind == 'clarify' and p['reason']['enum'][0] in PARAMETER_CLARIFICATION_REASONS:
            if not parameters:
                continue
            p['choices'] = dict(items(parameter), minItems=1)
        if kind == 'navigate':
            relations = [r for r in public.get('relations', ()) if r in RELATIONS]
            if not groups and not outputs and not public.get('bases'):
                relations = []
            if not relations:
                continue
            p['relation'] = exact('offered_relation', relations)
        if kind == 'answer_scientific':
            if not any(group.get('categorical') for group in d.get('result_groups', ())):
                details = [{'$ref': '#/$defs/' + name} for name, offered in
                           (('qdm_detail', qdm_detail), ('sequence_detail', sequence_sections)) if offered]
                p['detail'] = ({'anyOf': [*details, {'type': 'null'}]}
                               if details and p['comparison'] == {'type': 'null'} else {'type': 'null'})
            if (layouts or sources) and p['comparison'] == {'type': 'null'}:
                p['target'] = _object(dict(output=exact('plot_target', targets + layouts + sources),
                                           subject=defs['target']['properties']['subject']))
            elif not targets:
                continue
            p['visualization'] = (nullable({'$ref': '#/$defs/accepted_visualization'})
                                  if groups or layouts or sources else {'type': 'null'})
        if kind == 'answer_guidance':
            if 'capability_details' in p:
                p['capability_details'] = items(tool)
            if p['candidate'] != {'type': 'null'}:
                if not guidance:
                    continue
                p['candidate'] = guidance_candidate
            if not targets:
                p['targets'] = items({'type': 'null'})
        if kind == 'execute_candidate':
            if not candidates:
                continue
            p['candidate'] = candidate
        if kind == 'execute_plan':
            if not tools:
                continue
            p['target'] = tool
        if 'arguments' in p and argument == {'type': 'null'}:
            if p['arguments'].get('minItems', 0):
                continue
            p['arguments']['maxItems'] = 0
        for key in ('input_results', 'references'):
            if key in p:
                p[key] = items(result)
        if 'context' in p and not groups and not sources:
            p['context'] = dict(type='string', enum=['none'])
        if kind == 'execute_plan':
            p['candidates'] = dict(type='array', items=tool, minItems=1)
            # The same decision already supports omission of declarations.
            brief = {key:p[key] for key in ('kind', 'target', 'candidates')}
            variants.append(_object(brief))
            files = [r['source'] for r in d.get('session_files', ())]
            selection = dict(input_files=items(exact('offered_file', files + sources)), input_results=items(result))
            variants.append(_object(dict(brief, **selection)))
            variants.append(_object(dict(p, **selection)))
        variants.append(variant)
    task = d.get('current_task', {})
    task_ids = list(dict.fromkeys(row['task_id'] for row in
        (task, *d.get('pending_tasks', ()), *d.get('result_groups', ())) if row.get('task_id')))
    if task_ids and tools:
        pending = [op['step_id'] for op in task.get('operations', ()) if op['status'] == 'pending']
        if pending:
            variants.append(_object(dict(kind={'type':'string','enum':['set_arguments']},
                task_id={'type':'string','enum':[task['task_id']]}, step_id=exact('pending_operation',pending),
                arguments=dict(items({'$ref':'#/$defs/declaration'}), minItems=1))))
            if choices := task.get('choices'):
                variants.append(_object(dict(kind={'type':'string','enum':['set_arguments']},
                    task_id={'type':'string','enum':[task['task_id']]}, step_id=exact('pending_operation',pending),
                    tool=tool, choice=exact('argument_choice',[c['handle'] for c in choices]), evidence=dict(type='string',minLength=1))))
        update = dict(kind={'type':'string','enum':['update_task']},
            task_id=exact('offered_task',task_ids), target=tool,
            candidates=items(tool), input_files=items(exact('offered_update_file',
                sources + [r['source'] for r in d.get('session_files', ())])), input_results=items(result))
        variants.append(_object(update))
        variants.append(_object(dict(update, delivery={'$ref': '#/$defs/delivery_intentions'})))
    if tools:
        from agent.orchestration.semantic_prompt import inspection_schema
        variants.append(inspection_schema(tool, [*groups, *sources, *(r['source'] for r in d.get('session_files', ()))],
            operations=[op['step_id'] for op in task.get('operations', ())]))
    schema['properties']['decision']['anyOf'] = variants
    # Remove unused definitions, including raw/answer-only types whose branches
    # are unavailable. Never leave dangling references or empty anyOf/enum.
    used = set()
    def collect(node):
        if isinstance(node, dict):
            if '$ref' in node:
                name = node['$ref'].rsplit('/', 1)[1]
                if name not in used:
                    used.add(name)
                    collect(defs[name])
            for key, value in node.items():
                if key != '$defs':
                    collect(value)
        elif isinstance(node, list):
            for value in node:
                collect(value)
    collect(schema)
    schema['$defs'] = {k:v for k,v in defs.items() if k in used}
    def enum_count(node):
        if isinstance(node, dict):
            return len(node.get('enum', ())) + sum(enum_count(v) for v in node.values())
        if isinstance(node, list):
            return sum(enum_count(v) for v in node)
        return 0
    # Structured Outputs counts enum values globally, including repeated sets.
    # Preserve every identity while reducing only the encoding of large sets.
    for name, definition in sorted(schema['$defs'].items(),
            key=lambda row: len(row[1].get('enum', ())), reverse=True):
        if enum_count(schema) <= 1000:
            break
        if name.startswith('offered_') and 'enum' in definition:
            schema['$defs'][name] = finite(definition['enum'], enum=False)
    return schema


def _intent_instructions(dialogue=None):
    """Keep first-pass decisions about intent and explicit researcher constraints."""
    dialogue = dialogue or {}
    instructions = [
        'Identify the objective. For execution use execute_plan with a primary target and all candidate tools '
        'in candidates, including possible prerequisites. Use just kind, target and candidates for a fresh task '
        'without declarations. Leave operations, input bindings and relationships for planning with the selected '
        'definitions. Use the detailed form only for explicit constraints or references. Preserve explicit '
        'methods, exclusions and delivery. Use implementation_evidence only for an explicitly requested implementation.',
        'Use clarify for unclear intent. Missing inputs for a clear task can be resolved after planning. '
        'Assign settings, including native keyword members and requests to review parameters, '
        'on the corresponding operation during detailed planning. Preserve explicit defaults by omission.',
        'Use answer_guidance for advice or readiness with relevant tools in capability_details. '
        'Questions and discussion alone never authorize computation.']
    if dialogue.get('session_files') or dialogue.get('selected_sources') or dialogue.get('result_groups'):
        instructions.append('Identify candidate files and results together with tools. Use input_files for file handles '
            'and input_results for result group handles, in requested order. Use empty arrays for unused categories. '
            'Use references for results needed only for past settings or fields. Bind those values to individual operations during detailed planning.')
    if dialogue.get('current_task'):
        instructions.append('Use set_arguments with grounded declarations to supply or change known settings on one pending operation. '
            'When the user answers a current argument choice in prose, supply its exact choice handle and quote the evidence. '
            'Use update_task with the task_id of the current task, pending task or historical result to edit it. '
            'For changes to a completed calculation select its task, then specify just the edits. Select the relevant '
            'tools, files and results for the change. Existing operations and bindings remain unless explicitly '
            'edited in the detailed decision. For an independent objective use execute_plan.')
    if dialogue.get('execution_candidates'):
        instructions.append('Use execute_candidate only with the exact ID and an explicit command as evidence.')
    if dialogue.get('outputs') or dialogue.get('result_groups'):
        instructions.append('Answer read-only questions and downloads with answer_scientific and exact targets. '
                            'Choose the relevant results in input_results alongside candidate tools. Prior use alone does not select an input. Preserve the chosen population, method and settings. '
                            'Select exact operands for comparison, export or visualization. A new calculation needs a plan.')
    if dialogue.get('ordinary_clarification'):
        instructions.append('Use ordinary_clarification to resolve a follow-up to the previous question.')
    return instructions


def _interpretation_public(public, utterance):
    """Discover methods without trying to classify a request by API spelling."""
    dialogue = public.get('dialogue')
    if dialogue is None:
        return public
    projected = {k: v for k, v in dialogue.items()
                 if k not in ('tools', 'scientific_parameters')}
    return public | {'dialogue': projected}


def interpret(model, utterance, public, *, diagnostic_context=None, authoritative=(),
              include_language=False, inherited_language=None, registry=None, object_details=None):
    from .responses import INTERACTION_LANGUAGE
    from agent.orchestration.semantic_prompt import INSPECT_INSTRUCTION, inspection_request, capability_details
    from agent.orchestration.registry import build_default_tool_registry
    registry = registry or build_default_tool_registry()
    projected = _interpretation_public(public, utterance)
    payload = {'turn_schema_version': 1, 'utterance': utterance, **projected,
        'instructions': [INSPECT_INSTRUCTION, *_intent_instructions(projected.get("dialogue"))]}
    response_schema = decision_schema(public, utterance=utterance, projection=projected, include_language=include_language)
    if include_language:
        payload['instructions'] = (*payload['instructions'], INTERACTION_LANGUAGE)
        payload['conversation_language'] = inherited_language
    offered = projected.get('dialogue', {}).get('capabilities', {})
    selections = {}
    if object_details:
        payload['instructions'] = (*payload['instructions'],
            'Use inspect_capabilities with {"object": handle} alongside tool requests for needed file fields '
            'or result details. Request {"operation": step_id} to inspect a current operation. Use mode=offered for a field returned for that source, mode=literal for a quoted name.')
    while True:
        if selections:
            payload['details'] = capability_details(registry, selections)
        else:
            payload.pop('details', None)
        prompt = json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
        log_operation_event(logger, 'interpreter.preparation_completed', context=diagnostic_context,
                            prompt=prompt, schema=response_schema)
        response = model.complete(prompt=prompt, response_schema=response_schema)
        try:
            objects = [] if object_details else None
            if not inspection_request(response, registry, offered, selections, version='turn_schema_version', objects=objects):
                break
            if objects:
                payload['object_details'] = object_details(objects)
                fields = [r for r in payload['object_details'] if r.get('source', '').startswith('source.')]
                if fields:
                    slots = [row['source'] + ':' + slot for row in fields
                             for slot in row.get('axes', {}).get('obsm', {}).get('fields', ())]
                    dialogue = dict(public['dialogue'], source_fields=fields, coordinate_slots=slots)
                    response_schema = decision_schema(dict(public, dialogue=dialogue), utterance=utterance,
                                                      include_language=include_language)
        except (ValueError, KeyError) as exc:
            raise IntentError('invalid_decision') from exc
    parsed = parse_decision(response, utterance=utterance, authoritative=authoritative, registry=registry,
                            include_language=include_language)
    decision = parsed[0] if include_language else parsed
    log_operation_event(logger, 'interpreter.parse_completed', context=diagnostic_context,
                        kind=type(decision).__name__,
                        reason=decision.reason if isinstance(decision, Clarify) and decision.reason in REASONS else None)
    return parsed

BOOLEAN_LITERALS = {'true': True, 'false': False, 'yes': True, 'no': False,
                   '开启': True, '关闭': False, '是': True, '否': False}


def admit_scientific_argument(declaration, utterance, argument_spec, *, observation_fields=None,
                              recorded_value=None):
    """Check one semantic declaration's literal identity, then delegate its science."""
    if not isinstance(declaration, ScopedArgument):
        raise IntentError('invalid_decision')
    literal, start, end = declaration.literal, declaration.start, declaration.end
    if (type(utterance) is not str or end > len(utterance)
            or utterance[start:end] != literal):
        raise IntentError('ungrounded_operand')
    if isinstance(declaration, BooleanArgument):
        if argument_spec.accepted_types != (bool,):
            raise IntentError('invalid_parameter_value')
        if declaration.intent in ('ambiguous', 'conflicting'):
            raise IntentError('ambiguous_parameter')
        subject = declaration.subject
        # The directive can itself be the action. Its polarity belongs to the
        # interpreter, not a second lexical test for surrounding verbs.
        if (not subject.strip() or not _choice_token_span(utterance, start, end)
                or not any(_choice_token_span(literal, *match.span())
                           for match in re.finditer(re.escape(subject), literal))
                or literal.casefold() == declaration.argument.casefold()
                or declaration.value != (declaration.intent == 'enable')):
            raise IntentError('ungrounded_operand')
        # An explicit literal in the directive cannot be reversed by normalization.
        for token in re.findall(r'\w+', literal.casefold()):
            if token in BOOLEAN_LITERALS and BOOLEAN_LITERALS[token] != declaration.value:
                raise IntentError('ambiguous_parameter')
        try:
            argument_spec.validate(declaration.argument, declaration.value)
        except (ValueError, TypeError) as exc:
            raise IntentError('invalid_parameter_value') from exc
        return declaration.value
    if isinstance(declaration, StructuredArgument) and not is_json_object_argument(argument_spec):
        if not is_exact_string_argument(argument_spec) or list not in argument_spec.accepted_types:
            raise IntentError('invalid_parameter_value')
        value = []
        previous = start
        scalar_spec = replace(argument_spec, accepted_types=(str,))
        for i, member in enumerate(declaration.members):
            if member.kind != 'string' or member.name != str(i) or member.start < previous:
                raise IntentError('invalid_parameter_value')
            scalar = ScopedArgument(declaration.tool, declaration.argument, member.literal, member.start, member.end)
            value.append(admit_scientific_argument(scalar, utterance, scalar_spec))
            previous = member.end
        argument_spec.validate(declaration.argument, value)
        return value
    if is_json_object_argument(argument_spec):
        if (str in argument_spec.accepted_types and recorded_value == literal
                and not isinstance(declaration, StructuredArgument)):
            # An older admission may already have stored an exact string.
            return literal
        # One exact utterance span remains the declaration. JSON is data, never
        # evaluated code; the selected scientific owner reviews native keys.
        def pairs(items):
            result = {}
            for key, value in items:
                if key in result:
                    raise ValueError('Duplicate JSON key')
                result[key] = value
            return result
        def invalid_constant(value):
            raise ValueError('Non-finite JSON value')
        try:
            if isinstance(declaration, StructuredArgument):
                planning = argument_spec.planning
                if planning.conversational_member_pattern is None:
                    allowed = dict(planning.conversational_members)
                    if any(m.name not in allowed for m in declaration.members):
                        raise ValueError('Unregistered structured member')
                value = {}
                for member in declaration.members:
                    if utterance[member.start:member.end] != member.literal:
                        raise IntentError('ungrounded_operand')
                    if member.kind == 'json':
                        value[member.name] = json.loads(member.literal, object_pairs_hook=pairs,
                                                       parse_constant=invalid_constant)
                    else:
                        # Reuse scalar lexical admission. These temporary specs
                        # add no scientific choices, defaults or range rules.
                        numeric = member.kind == 'number'
                        types = ((int,) if member.literal.lstrip('+-').isdigit() else (float,)) if numeric else ((bool,) if member.kind == 'boolean' else (str,))
                        scalar = replace(argument_spec, accepted_types=types, planning=replace(
                            argument_spec.planning, conversational_json_object=False,
                            conversational_members=(), conversational_member_pattern=None,
                            conversational_exact_string=member.kind == 'string'))
                        value[member.name] = admit_scientific_argument(ScopedArgument(
                            declaration.tool, declaration.argument, member.literal, member.start, member.end),
                            utterance, scalar)
            else:
                value = json.loads(literal, object_pairs_hook=pairs, parse_constant=invalid_constant)
            if type(value) is not dict:
                raise ValueError('Expected a JSON object')
            freeze_json_mapping(value, 'scientific argument')
            argument_spec.validate(declaration.argument, value)
        except (ValueError, TypeError, RecursionError) as exc:
            raise IntentError('invalid_parameter_value') from exc
        return value
    if isinstance(declaration, ScalarChoiceArgument):
        if not _choice_token_span(utterance, start, end):
            raise IntentError('ungrounded_operand')
        count = argument_spec.planning is not None and argument_spec.planning.conversational_count
        column = argument_spec.planning is not None and argument_spec.planning.observation_source is not None
        if isinstance(declaration, SourceFieldArgument) and not column:
            raise IntentError('invalid_reference', diagnostic_reason='unoffered_source_field',
                              operand='parameter.field')
        if column:
            if isinstance(declaration, SourceFieldArgument) and declaration.mode == 'literal':
                if declaration.value != declaration.literal:
                    raise IntentError('invalid_reference', diagnostic_reason='source_field_literal_mismatch',
                                      operand='parameter.field')
                # An explicitly supplied exact name may lie outside the bounded
                # metadata offer. Never manufacture that value from a phrase.
                return admit_scientific_argument(ScopedArgument(declaration.tool, declaration.argument,
                    declaration.literal, declaration.start, declaration.end), utterance, argument_spec)
            if observation_fields is None or declaration.value not in observation_fields:
                raise IntentError('invalid_reference', diagnostic_reason='unoffered_source_field',
                                  operand='parameter.field')
        elif options := argument_spec.planning.selection_options:
            selected = declaration.value.split(',')
            if any(item not in options for item in selected):
                raise IntentError('invalid_parameter_value')
            # Exact identifiers take precedence over a conflicting normalization.
            names = {name.casefold(): name for name in options}
            exact = [names.get(item.strip().casefold()) for item in literal.split(',')]
            if all(exact):
                selected = exact
            return selected[0] if len(selected) == 1 else selected
        elif count:
            # Only a quoted verbal count can carry an interpreted decimal value.
            # Digit literals must use normal numeric grounding.
            if (any(c.isdecimal() for c in literal) or not any(c.isalpha() for c in literal)
                    or not re.fullmatch('[0-9]+', declaration.value)):
                raise IntentError('ungrounded_operand')
        elif (not argument_spec.planning or not argument_spec.planning.conversational_choice
                or str not in argument_spec.accepted_types or not argument_spec.choices):
            raise IntentError('unsupported_intent')
        try:
            value = literal if literal in argument_spec.choices else declaration.value
            if count:
                value = int(value)
            argument_spec.validate(declaration.argument, value)
        except (ValueError, TypeError) as exc:
            raise IntentError('invalid_parameter_value') from exc
        return value
    if is_exact_string_argument(argument_spec):
        if not literal.strip():
            raise IntentError('invalid_parameter_value')
        # Quotation delimiters belong to the utterance, not the column value.
        # These are lexical span checks, not natural-language interpretation.
        quotes = {'"': '"', "'": "'", '`': '`', '“': '”', '‘': '’', '「': '」', '『': '』'}
        if len(literal) >= 2 and quotes.get(literal[0]) == literal[-1]:
            raise IntentError('invalid_parameter_value')
        before = utterance[start - 1] if start else ''
        after = utterance[end] if end < len(utterance) else ''
        if (before in quotes or after in quotes.values()) and quotes.get(before) != after:
            raise IntentError('ungrounded_operand')
        if before not in quotes:
            # A directly paired span already identifies the complete quoted
            # value, including inside quoted prose. Otherwise reject an interior
            # fragment of quoted content. Scan families independently so an
            # unrelated unmatched delimiter cannot conceal that content.
            for opener, closer in quotes.items():
                opening = None
                for index, character in enumerate(utterance):
                    if opening is None:
                        if character != opener:
                            continue
                        if opener == "'" and index and utterance[index - 1].isalnum():
                            continue
                        opening = index
                    elif character == closer:
                        if opening < start and end <= index:
                            raise IntentError('ungrounded_operand')
                        opening = None
                if opening is not None:
                    raise IntentError('ungrounded_operand')
        sentence_period = (after == '.'
            and (end + 1 == len(utterance) or utterance[end + 1].isspace()))
        if (before and _word_continuation(before) or before in ('.', '_', '+', '-', '/')
                or after and _word_continuation(after) or after in ('_', '+', '-', '/')
                or after == '.' and not sentence_period
                or any(c and unicodedata.category(c).startswith('M') for c in (before, after))):
            raise IntentError('ungrounded_operand')
        try:
            value = literal
            if (list in argument_spec.accepted_types and literal.startswith('[')
                    and before not in quotes and recorded_value != literal):
                value = json.loads(literal)
                freeze_json_mapping({'items': value}, 'scientific argument')
            argument_spec.validate(declaration.argument, value)
        except (ValueError, TypeError, RecursionError) as exc:
            raise IntentError('invalid_parameter_value') from exc
        return value
    if argument_spec.accepted_types == (bool,):
        # Bounded conventional boolean words, independent of scientific tools.
        if (start and _word_continuation(utterance[start-1])
                or end < len(utterance) and _word_continuation(utterance[end])):
            raise IntentError('ungrounded_operand')
        if literal.casefold() not in BOOLEAN_LITERALS:
            raise IntentError('ungrounded_operand')
        return BOOLEAN_LITERALS[literal.casefold()]
    if not any(t in argument_spec.accepted_types for t in (int, float)):
        raise IntentError('unsupported_intent')
    # These are numeric-token boundaries, not a classifier for scientific intent
    # or a language parser. The Interpreter owns both assignment and association.
    if not _numeric_token_span(utterance, start, end):
        raise IntentError('ungrounded_operand')
    try:
        as_percentage = (argument_spec.planning is not None and argument_spec.planning.conversational_percentage
                         and literal.endswith(('%', '％')))
        if as_percentage:
            literal = literal[:-1]
        if any(c not in '+-./0123456789eE' for c in literal):
            raise InvalidOperation
        types = argument_spec.accepted_types
        if float in types:
            number = Decimal(literal)
            if not number.is_finite():
                raise InvalidOperation
            value = float(number / 100 if as_percentage else number)
            if not Decimal(str(value)).is_finite():
                raise InvalidOperation
        elif int in types and literal.lstrip('+-').isdigit() and literal.lstrip('+-'):
            value = int(literal)
        elif str in types:
            # Preserve the exact lexical representation. The registered owner,
            # including its exact-ratio grammar, owns validity and range checks.
            if '/' in literal:
                Fraction(literal)
            elif not Decimal(literal).is_finite():
                raise InvalidOperation
            value = literal
        else:
            raise InvalidOperation
        argument_spec.validate(declaration.argument, value)
    except (InvalidOperation, ValueError, TypeError, OverflowError, ZeroDivisionError) as exc:
        raise IntentError('invalid_parameter_value') from exc
    return value


def clauses(utterance):
    if re.search(r"\b(?:not|never|don['’]t|if|unless|maybe|instead|rather|except)\b", utterance, re.I):
        raise IntentError('unsupported_intent')
    return tuple(x.strip().rstrip('.!?').strip() for x in re.split(r'\s+and\s+|;', utterance, flags=re.I) if x.strip())


def resolve_relation(relation, snapshot):
    mapping = snapshot['relations']
    if relation == 'previous':
        candidates = {mapping.get(k) for k in ('parent', 'previous_active')} - {None}
        if len(candidates) != 1: raise IntentError('ambiguous_revision')
        return candidates.pop()
    if relation not in mapping: raise IntentError('unavailable_context')
    return mapping[relation]
