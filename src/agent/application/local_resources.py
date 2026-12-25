"""Durable, byte-pinned local sources; registration confers no scientific authority.

Sources remain at their operator-approved locations. New consumption verifies the
pinned bytes; reading historical attribution does not require the source to exist.
This boundary shares the application's trusted-local filesystem lifetime contract.
"""
from contextlib import contextmanager
from collections.abc import Mapping
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile

from agent.schemas.orchestration import freeze_json_mapping, _serialize
from agent.locales import RESOURCE_ERROR_IDS, message
from .interactive_schemas import ClientError
from .session_state import canonical, digest
from .workspace import ManagedWorkspace, ApplicationWorkspaceError


_GROUP_COMPOSITION = 'scientific-files.v1'
def source_ports(registry=None):
    """Explicit source admission from the registered consumer owners."""
    if registry is None:
        from agent.orchestration.registry import build_default_tool_registry
        registry = build_default_tool_registry()
    return tuple((name, port) for name in registry.names() for port in registry.get(name).source_input_types)


_FORMAT = 'agent.local-resource.v1'
_ID = re.compile(r'local-[0-9a-f]{64}')
_SHA = re.compile(r'[0-9a-f]{64}')
FILE_TYPES = ('attachment', 'h5ad', 'external_fragments', 'bam', 'fastq', 'groups', 'fasta')
_INPUT_TYPES = (*FILE_TYPES, 'regulatory_reference', 'genome_reference', 'scientific_reference')
_OPERATION_TYPES = {
    'run_snapatac2': 'attachment',
    'inspect_scATAC': 'h5ad',
    'adopt_scATAC_cell_by_ccre': 'h5ad',
    'import_scATAC_fragments': 'external_fragments',
    'prepare_scATAC_bam_fragments': 'bam',
}
_COLLECTION_OPERATIONS = ('prepare_scATAC_fragments', 'run_chromap')
_H5AD_COMPOSITION = 'h5ad-science.v1'
_FRAGMENTS_COMPOSITION = 'external-fragments-science.v1'
_NATIVE_COMPOSITION = 'native-science.v1'
# These consumers may receive user parameters; only the planner binds matrix outputs.
def h5ad_companion_tools(registry):
    return tuple(name for name in registry.names() if any('h5ad' in types
        for types in registry.get(name).source_input_types.values()))
_H5AD_SOURCE_ARGUMENTS = {'input_path', 'path', 'output_dir', 'embedding_path',
                          'cell_ids_path', 'analysis_path', 'source_path', 'source_sha256',
                          'matrix_manifest_path', 'matrix_manifest_sha256'}


@dataclass(frozen=True)
class _PublishedUpload:
    """Exact upload snapshot from a closed writer or a verified existing member."""
    path: Path
    snapshot: tuple
    sha256: str

    def __fspath__(self):
        return str(self.path)


class ResourceConfigurationError(ValueError):
    """Invalid operator configuration; never returned as client diagnostics."""


class ResourceAdmissionError(ValueError):
    """A sanitized application failure, distinct from scientific qualification."""
    def __init__(self, code):
        self.code = code
        self.message = message('en', RESOURCE_ERROR_IDS[code])
        self.error = ClientError(code, self.message)
        super().__init__(self.message)


def _fail(code):
    return ResourceAdmissionError(code)


def _text(value, maximum, code, *, display=False):
    if (type(value) is not str or not value.strip() or maximum is not None and len(value) > maximum
            or any(not char.isprintable() for char in value)):
        raise _fail(code)
    if display and (value.startswith(('/', '~/', 'file://'))
                    or re.match(r'^[A-Za-z]:[\\/]', value)):
        raise _fail(code)
    return value


def _identifier(value):
    if type(value) is not str or _ID.fullmatch(value) is None:
        raise _fail('LOCAL_RESOURCE_RECORD_INVALID')
    return value


def _source_text(value):
    _text(value, 4096, 'LOCAL_RESOURCE_RECORD_INVALID')
    path = Path(value)
    if (not path.is_absolute() or str(path) != value or '..' in path.parts
            or '://' in value):
        raise _fail('LOCAL_RESOURCE_RECORD_INVALID')
    return path


def _input_mapping(values):
    try:
        # Import after module construction: the interactive facade imports this
        # owner but owns the existing safe structured-input boundary.
        from .interactive import _inputs
        return _inputs(values)
    except (ValueError, TypeError, RecursionError, UnicodeError) as exc:
        raise _fail('LOCAL_RESOURCE_BINDING_INVALID') from exc


def _fastq_member(values):
    """Typed read attribution, using only the existing owner's supported enums."""
    from agent.tools.data import _raw_fastq as owner
    try:
        if (not isinstance(values, Mapping)
                or set(values) != {'library_id', 'fastq_layout', 'role', 'lane', 'chunk', 'compression'}
                or type(values['library_id']) is not str
                or any(c in values['library_id'] for c in '/\\:')
                or values['fastq_layout'] not in (owner.FastqLayout.A.value, owner.FastqLayout.B.value)
                or any(type(values[key]) is not str or re.fullmatch(r'[0-9]{3}', values[key]) is None
                       for key in ('lane', 'chunk'))
                or values['compression'] not in ('plain', 'gzip')):
            raise ValueError('Invalid explicit read attribution.')
        _text(values['library_id'], None, 'FASTQ_COLLECTION_INVALID', display=True)
        role = owner.ReadRole(values['role'])
        if role not in owner.LAYOUT_ROLES[owner.FastqLayout(values['fastq_layout'])]:
            raise ValueError('Role conflicts with the declared layout.')
        return freeze_json_mapping(dict(values), 'fastq_member')
    except (ValueError, TypeError, KeyError) as exc:
        raise _fail('FASTQ_COLLECTION_INVALID') from exc


@dataclass(frozen=True)
class LocalResourceRecord:
    resource_id: str
    input_type: str
    label: str
    source_path: str
    source_sha256: str
    size_bytes: int
    attribution: str
    source_index: object | None = None
    fastq_member: object | None = None
    reference_qualification: object | None = None
    session_id: str | None = None

    def __post_init__(self):
        _identifier(self.resource_id)
        if self.session_id is not None:
            _text(self.session_id, None, 'LOCAL_RESOURCE_RECORD_INVALID', display=True)
        if self.input_type not in _INPUT_TYPES:
            raise _fail('LOCAL_RESOURCE_TYPE_UNSUPPORTED')
        _text(self.label, None, 'LOCAL_RESOURCE_RECORD_INVALID', display=True)
        _source_text(self.source_path)
        if type(self.source_sha256) is not str or _SHA.fullmatch(self.source_sha256) is None:
            raise _fail('LOCAL_RESOURCE_RECORD_INVALID')
        if type(self.size_bytes) is not int or self.size_bytes < 0:
            raise _fail('LOCAL_RESOURCE_RECORD_INVALID')
        _text(self.attribution, None, 'LOCAL_RESOURCE_RECORD_INVALID')
        if self.source_index is not None:
            if (self.input_type not in ('external_fragments', 'fasta', 'genome_reference') or not isinstance(self.source_index, Mapping)
                    or set(self.source_index) != {'path', 'sha256', 'size_bytes'}):
                raise _fail('LOCAL_RESOURCE_RECORD_INVALID')
            index = dict(self.source_index)
            _source_text(index['path'])
            if (index['path'] == self.source_path or type(index['sha256']) is not str
                    or _SHA.fullmatch(index['sha256']) is None
                    or type(index['size_bytes']) is not int or index['size_bytes'] < 0):
                raise _fail('LOCAL_RESOURCE_RECORD_INVALID')
            object.__setattr__(self, 'source_index', freeze_json_mapping(index, 'source_index'))
        if self.fastq_member is not None:
            if self.input_type != 'fastq':
                raise _fail('LOCAL_RESOURCE_RECORD_INVALID')
            object.__setattr__(self, 'fastq_member', _fastq_member(self.fastq_member))

        if self.reference_qualification is not None:
            from .reference_supplementation import validate_record
            validate_record(self)
            object.__setattr__(self, 'reference_qualification', freeze_json_mapping(self.reference_qualification, 'reference_qualification'))
        elif self.input_type in ('regulatory_reference', 'genome_reference', 'scientific_reference'):
            raise _fail('LOCAL_RESOURCE_RECORD_INVALID')

    def to_dict(self):
        """Private persistence/binding metadata; never a client representation."""
        # Old unpaired records retain their exact persistence and binding digest.
        return {name: _serialize(getattr(self, name)) for name in self.__dataclass_fields__
                if name not in {'source_index', 'fastq_member', 'reference_qualification', 'session_id'} or getattr(self, name) is not None}

    @property
    def record_sha256(self):
        return digest(self.to_dict())

    def public(self):
        choice = dict(resource_id=self.resource_id, input_type=self.input_type,
                      label=self.label, status='registered')
        if self.source_index is not None:
            choice['has_source_index'] = True
        if self.fastq_member is not None:
            choice['fastq_attribution'] = _serialize(self.fastq_member)
        return choice


@dataclass(frozen=True)
class RegisteredInput:
    resource_id: str
    record_sha256: str
    tool_name: str
    execution_inputs: object
    composition: str | None = None
    resource_selection_error: str | None = None
    resource_choice: object = None

    def __post_init__(self):
        if type(self.tool_name) is not str or self.tool_name not in _OPERATION_TYPES:
            raise _fail('LOCAL_RESOURCE_OPERATION_UNSUPPORTED')
        if (self.composition not in (None, _H5AD_COMPOSITION, _FRAGMENTS_COMPOSITION, _NATIVE_COMPOSITION)
                or (self.composition == _NATIVE_COMPOSITION and self.tool_name != 'run_snapatac2')
                or (self.composition == _H5AD_COMPOSITION and self.tool_name != 'inspect_scATAC')
                or (self.composition == _FRAGMENTS_COMPOSITION and self.tool_name != 'import_scATAC_fragments')
                or (self.resource_selection_error is not None
                    and not (self.composition == _FRAGMENTS_COMPOSITION
                             and self.resource_selection_error == 'FRAGMENTS_RESOURCE_AMBIGUOUS'))):
            raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
        try:
            _identifier(self.resource_id)
            if type(self.record_sha256) is not str or _SHA.fullmatch(self.record_sha256) is None:
                raise ValueError('Invalid record digest.')
            values = _input_mapping(self.execution_inputs)
            object.__setattr__(self, 'execution_inputs', freeze_json_mapping(values, 'execution_inputs'))
            object.__setattr__(self, 'resource_choice', _resource_choice(self.resource_choice))
        except (ValueError, TypeError) as exc:
            raise _fail('LOCAL_RESOURCE_BINDING_INVALID') from exc

    def attribution(self):
        result = dict(resource_id=self.resource_id, record_sha256=self.record_sha256,
                      tool_name=self.tool_name)
        if self.composition is not None:
            result['composition'] = self.composition
        if self.resource_selection_error is not None:
            result['resource_selection_error'] = self.resource_selection_error
        if self.resource_choice is not None:
            result['resource_choice'] = _serialize(self.resource_choice)
        return result


def _resource_choice(value):
    """Capture operator choice identity; this token grants no scientific authority.

    The trusted composition boundary supplies the definition digest. Scientific
    paths and resource pins remain in the existing typed execution inputs.
    """
    if value is None:
        return None
    if (not isinstance(value, Mapping)
            or set(value) != {'input_set_id', 'definition_sha256'}
            or type(value['input_set_id']) is not str
            or re.fullmatch(r'[a-z][a-z0-9_-]{0,63}', value['input_set_id']) is None
            or type(value['definition_sha256']) is not str
            or _SHA.fullmatch(value['definition_sha256']) is None):
        raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
    return freeze_json_mapping(dict(value), 'resource_choice')


@dataclass(frozen=True)
class RegisteredInputGroup:
    """Ordered independent records captured in the existing turn, not a library.

    Private source locators allow exact immutable replay without reopening files.
    Only detached opaque handles, positions and safe labels reach the Interpreter.
    """

    members: object
    execution_inputs: object
    composition: str = _GROUP_COMPOSITION
    resource_choice: object = None
    attachment_candidates: bool = False

    def __post_init__(self):
        try:
            if type(self.attachment_candidates) is not bool:
                raise ValueError('Invalid attachment candidate designation.')
            minimum = 0 if self.attachment_candidates else 1
            if self.composition != _GROUP_COMPOSITION or len(self.members) < minimum:
                raise ValueError('Invalid source selection.')
            members = []
            for member in self.members:
                if (not isinstance(member, Mapping) or set(member) - {'source_sha256', 'fastq_attribution', 'source_index'} != {
                        'resource_id', 'record_sha256', 'source_path', 'input_type', 'label'}):
                    raise ValueError('Invalid selected record.')
                _identifier(member['resource_id'])
                if type(member['record_sha256']) is not str or _SHA.fullmatch(member['record_sha256']) is None:
                    raise ValueError('Invalid record identity.')
                if member['input_type'] not in FILE_TYPES:
                    raise ValueError('Unsupported selected source kind.')
                if 'source_sha256' in member and (type(member['source_sha256']) is not str
                        or _SHA.fullmatch(member['source_sha256']) is None):
                    raise ValueError('Invalid selected source hash.')
                if 'fastq_attribution' in member:
                    _fastq_member(member['fastq_attribution'])
                _source_text(member['source_path'])
                _text(member['label'], None, 'LOCAL_RESOURCE_RECORD_INVALID', display=True)
                members.append(dict(member))
            if len({m['resource_id'] for m in members}) != len(members):
                raise ValueError('Repeated source selection.')
            object.__setattr__(self, 'members', tuple(freeze_json_mapping(m, 'member') for m in members))
            object.__setattr__(self, 'execution_inputs', freeze_json_mapping(
                _input_mapping(self.execution_inputs), 'execution_inputs'))
            object.__setattr__(self, 'resource_choice', _resource_choice(self.resource_choice))
        except (ValueError, TypeError, KeyError) as exc:
            raise _fail('LOCAL_RESOURCE_BINDING_INVALID') from exc

    def attribution(self):
        result = dict(composition=self.composition, members=_serialize(self.members))
        if self.attachment_candidates:
            result['attachment_candidates'] = True
        if self.resource_choice is not None:
            result['resource_choice'] = _serialize(self.resource_choice)
        return result

    def member(self, handle):
        for member in self.members:
            if file_handle(member) == handle:
                return member
        raise _fail('LOCAL_RESOURCE_BINDING_INVALID')


def file_handle(member):
    return 'source.' + member['resource_id']


def source_view(interaction):
    """The submitted group normally is the offer. Continuations can combine files."""
    view = getattr(interaction, 'snapshot', {}).get('dialogue', {}).get('source_view')
    if view == 'submission':
        return {key: interaction.submission[key] for key in ('registered_input', 'execution_inputs')}
    return view


def available_input_view(interaction, *, allow_empty=False):
    """Return the current file selection.

    """
    from dataclasses import replace
    submission = _serialize(interaction.submission or {})
    # New interactions capture one offered membership before interpretation.
    # Its replay is checked against received inputs and exact prior pointers by
    # the Session owner. Consumers never independently renumber those handles.
    view = source_view(interaction)
    if view is not None:
        if not isinstance(view, Mapping) or set(view) != {'execution_inputs', 'registered_input'}:
            raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
        binding = LocalResourceAdmission._submission_binding(view)
        if type(binding) is not RegisteredInputGroup:
            raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
        submission.pop('available_input', None)
        submission.pop('candidate_input', None)
        return replace(interaction, submission=dict(submission,
            execution_inputs=_serialize(binding.execution_inputs), registered_input=binding.attribution()))
    metadata = submission.get('available_input')
    if metadata is None:
        if (allow_empty and interaction.submission is not None
                and submission.get('registered_input') is None and not submission.get('execution_inputs')
                and not submission.get('available_input_overflow')):
            binding = RegisteredInputGroup((), {}, attachment_candidates=True)
            return replace(interaction, submission=dict(submission, execution_inputs={},
                registered_input=binding.attribution()))
        return interaction
    if submission.get('execution_inputs'):
        raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
    binding = RegisteredInputGroup(metadata['members'], {}, attachment_candidates=True)
    if binding.attribution() != metadata:
        raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
    current = submission.get('registered_input')
    if current is not None:
        selected = RegisteredInputGroup(current['members'], {}, attachment_candidates=True)
        if selected.attribution() != current or binding.members[:len(selected.members)] != selected.members:
            raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
    submission.pop('available_input')
    return replace(interaction, submission=dict(submission, registered_input=metadata))


def group_member(record):
    return dict(resource_id=record.resource_id, record_sha256=record.record_sha256,
                source_path=record.source_path, source_sha256=record.source_sha256,
                input_type=record.input_type, label=record.label,
                **({'fastq_attribution': record.fastq_member} if record.fastq_member else {}),
                **({'source_index': record.source_index} if record.source_index else {}))


def file_description(member):
    row = dict(source=file_handle(member), label=member['label'], input_type=member['input_type'])
    if 'fastq_attribution' in member:
        row['fastq_attribution'] = _serialize(member['fastq_attribution'])
    if 'source_index' in member:
        row['has_source_index'] = True
        if member['input_type'] == 'fasta':
            row['components'] = ['reference', 'chrom_sizes']
    return row


def group_sources(binding, selected=None):
    return [dict(file_description(m), position=i + 1)
            for i, m in enumerate(binding.members) if selected is None or m['resource_id'] in selected]


def source_field_choices(binding, *, slots=None, sources=None, observed=None):
    """Shallow H5AD observation and tabular field offers.

    Registration/consumption owns byte integrity. No values, categories or matrix
    arrays are read here; the selected scientific consumer checks their meaning.
    """
    from agent.tools.analysis.categorical import fields, is_label_table, table_fields
    from .dialogue_evidence import _unsafe_fact_field, _unsafe_fact_value
    rows = []
    for member in binding.members if isinstance(binding, RegisteredInputGroup) else binding:
        if sources is not None and file_handle(member) not in sources:
            continue
        if observed is not None and member['resource_id'] in observed:
            rows.append(dict(observed[member['resource_id']], source=file_handle(member)))
            continue
        row = dict(file_description(member), resource_id=member['resource_id'],
                   source_sha256=member.get('source_sha256'), fields=[], complete=False)
        if member['input_type'] == 'h5ad' and row['source_sha256'] is not None:
            try:
                descriptor = os.open(member['source_path'], os.O_RDONLY | os.O_NOFOLLOW)
                with os.fdopen(descriptor, 'rb') as stream:
                    if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                        raise ValueError('Observation source is not a regular file.')
                    import h5py
                    from agent.tools.analysis.peak_h5ad import inspect
                    from agent.tools.analysis.categorical import layout_slots
                    with h5py.File(stream, 'r') as data:
                        inspect(data, require_matrix=False, observation_fields=())
                        row['axes'] = {}
                        for axis in ('obs','var','uns','obsm'):
                            names = (layout_slots(data, ('UMAP', 't-SNE')) if axis == 'obsm'
                                     else fields(data, axis=axis, include_numeric=axis == 'obs'))
                            eligible = [name for name in names if type(name) is str and name.strip()
                                        and not _unsafe_fact_field(name) and not _unsafe_fact_value(name)]
                            target = row if axis == 'obs' else row['axes'].setdefault(axis, {})
                            target.update(fields=eligible, complete=len(names) == len(eligible))
                        from agent.tools.analysis.integration_evaluation import reference_slots
                        row.update(reference_slots(data))
                        if slots is not None:
                            names = (['X'] if 'X' in data else []) + ['layers/' + name for name in data.get('layers', {})
                                if not _unsafe_fact_field(name) and not _unsafe_fact_value(name)]
                            slots.append(dict(source=row['source'], values=names))
            except (ValueError, TypeError, OSError, KeyError, UnicodeError):
                pass
        if (member['input_type'] == 'attachment' and row['source_sha256'] is not None
                and Path(member['label']).suffix.lower() in ('.csv', '.tsv')):
            try:
                path = member['source_path']
                if is_label_table(path):
                    names = table_fields(path)
                    eligible = [name for name in names if name.strip()
                                and not _unsafe_fact_field(name) and not _unsafe_fact_value(name)]
                    row.update(fields=eligible, complete=len(names) == len(eligible))
            except (ValueError, TypeError, OSError, KeyError, UnicodeError):
                pass
        if observed is not None:
            observed[member['resource_id']] = row
        rows.append(row)
    return rows


def _group_declarations(registry):
    """Existing Registry companion fields; selected dataset paths are excluded."""
    aliases = set()
    for tool, port_name in source_ports(registry):
        port = registry.get(tool).input_ports[port_name]
        aliases.update(m.input_name for s in port.request_sources for m in s.members)
        aliases.update(m.field_name for m in port.members)
    declarations = {}
    # Adaptation consumes the explicitly adopted matrix and its qualified model
    # specification; it contributes companion parameters, not another file role.
    for tool in sorted({tool for tool, _ in source_ports(registry)}):
        spec = registry.get(tool)
        arguments = dict(spec.required_arguments) | dict(spec.optional_arguments)
        for port in spec.semantic_planning.consumer_ports:
            fields = {m.name: m.field_name for m in port.members}
            for source in port.request_sources:
                for member in source.members:
                    if member.input_name not in aliases and fields[member.name] != 'output_dir':
                        declarations.setdefault(member.input_name, []).append(arguments[fields[member.name]])
    # Reuse the typed parameter owner's reviewed scalar domain for downstream
    # consumers. A scalar declaration never authorizes another file/path role.
    from .dialogue_execution import parameter_inputs
    for _, _, name, argument in parameter_inputs(registry):
        if name not in aliases and argument not in declarations.get(name, ()):
            declarations.setdefault(name, []).append(argument)
    return declarations


def plan_source_path(value, steps, registry, *, retain_counts=False, group_column=None):
    from agent.schemas import StepOutputRef
    from .source_observations import count_preserving_sources, identity_source
    if not isinstance(value, StepOutputRef):
        return value
    selected = {s.step_id: (s.tool_name, s.arguments) for s in steps}
    if retain_counts and value is not None:
        value = tuple(count_preserving_sources(value, selected, registry, group_column=group_column))[-1]
    return identity_source(value, selected, registry)


def group_parameters(binding, registry):
    """Groups offer objects. Only scientific settings are request inputs."""
    values = _serialize(binding.execution_inputs)
    if values:
        declarations = _group_declarations(registry)
        for name, value in values.items():
            for spec in declarations.get(name, ()):
                try:
                    spec.validate(name, value)
                    break
                except (ValueError, TypeError):
                    continue
            else:
                raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
    return values


def _members(values):
    """Canonical exact references, without biological grouping or path discovery."""
    try:
        if type(values) not in (list, tuple) or not 1 <= len(values):
            raise ValueError('Invalid collection size.')
        members = []
        for value in values:
            if not isinstance(value, Mapping) or set(value) != {'resource_id', 'record_sha256'}:
                raise ValueError('Invalid member reference.')
            _identifier(value['resource_id'])
            sha = value['record_sha256']
            if type(sha) is not str or _SHA.fullmatch(sha) is None:
                raise ValueError('Invalid member digest.')
            members.append(dict(resource_id=value['resource_id'], record_sha256=sha))
        if len({member['resource_id'] for member in members}) != len(members):
            raise ValueError('Duplicate or conflicting member identity.')
        return sorted(members, key=lambda member: member['resource_id'])
    except (ValueError, TypeError, KeyError) as exc:
        raise _fail('LOCAL_RESOURCE_BINDING_INVALID') from exc


def _collection_sha256(members):
    return digest(dict(format='agent.local-resource-collection.v1', members=members))


@dataclass(frozen=True)
class LocalResourceCollectionRecord:
    """Durable choice in the same catalog, referencing existing byte records."""
    resource_id: str
    label: str
    members: object
    collection_sha256: str
    attribution: str
    input_type: str = 'fastq'

    def __post_init__(self):
        _identifier(self.resource_id)
        _text(self.label, None, 'LOCAL_RESOURCE_RECORD_INVALID', display=True)
        _text(self.attribution, None, 'LOCAL_RESOURCE_RECORD_INVALID')
        if self.input_type != 'fastq':
            raise _fail('LOCAL_RESOURCE_RECORD_INVALID')
        members = _members(self.members)
        if self.collection_sha256 != _collection_sha256(members):
            raise _fail('LOCAL_RESOURCE_RECORD_INVALID')
        object.__setattr__(self, 'members', tuple(freeze_json_mapping(member, 'member') for member in members))

    def to_dict(self):
        return {name: _serialize(getattr(self, name)) for name in self.__dataclass_fields__}

    @property
    def record_sha256(self):
        return digest(self.to_dict())

    def public(self):
        return dict(resource_id=self.resource_id, input_type=self.input_type,
                    label=self.label, status='registered', fastq_collection=True)


@dataclass(frozen=True)
class RegisteredInputCollection:
    """Inline immutable composition of existing records; no second resource store."""
    members: object
    collection_sha256: str
    tool_name: str
    execution_inputs: object
    composition: str | None = None
    resource_selection_error: str | None = None
    resource_choice: object = None

    def __post_init__(self):
        if type(self.tool_name) is not str or self.tool_name not in _COLLECTION_OPERATIONS:
            raise _fail('LOCAL_RESOURCE_OPERATION_UNSUPPORTED')
        if (self.composition not in (None, _NATIVE_COMPOSITION)
                or self.composition == _NATIVE_COMPOSITION and self.tool_name != 'run_chromap'
                or self.resource_selection_error is not None):
            raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
        members = _members(self.members)
        if self.collection_sha256 != _collection_sha256(members):
            raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
        object.__setattr__(self, 'members', tuple(freeze_json_mapping(member, 'member') for member in members))
        values = _input_mapping(self.execution_inputs)
        object.__setattr__(self, 'execution_inputs', freeze_json_mapping(values, 'execution_inputs'))
        object.__setattr__(self, 'resource_choice', _resource_choice(self.resource_choice))

    def attribution(self):
        result = dict(members=[_serialize(member) for member in self.members],
                      collection_sha256=self.collection_sha256, tool_name=self.tool_name)
        if self.composition is not None:
            result['composition'] = self.composition
        if self.resource_selection_error is not None:
            result['resource_selection_error'] = self.resource_selection_error
        if self.resource_choice is not None:
            result['resource_choice'] = _serialize(self.resource_choice)
        return result


class LocalResourceAdmission:
    """Small application source store and resolver, with no scientific admission."""
    def __init__(self, workspace, *, approved_source_roots=(), registry=None, scientific_resource_root=None):
        self._workspace = workspace if isinstance(workspace, ManagedWorkspace) else ManagedWorkspace(workspace)
        self._registry = registry
        from .shared_resources import ScientificResourceLibrary
        self.library = ScientificResourceLibrary(scientific_resource_root) if scientific_resource_root is not None else None
        try:
            roots = []
            for value in approved_source_roots:
                path = Path(value).expanduser().absolute()
                if path != path.resolve(strict=True) or not path.is_dir():
                    raise ValueError('Invalid source root.')
                roots.append(path)
            self._approved = tuple(sorted(set(roots)))
        except (ValueError, TypeError, OSError, RuntimeError) as exc:
            raise _fail('LOCAL_RESOURCE_ACCESS_INVALID') from exc

    def _directory(self, *, create=False, path=None):
        path = path or self._workspace.root / 'local_resources'
        try:
            if create:
                try:
                    return self._workspace._ensure_directory(path)
                except ApplicationWorkspaceError as exc:
                    if not isinstance(exc.__cause__, FileExistsError):
                        raise
                    # Concurrent first registrations can create the directory
                    # together. Recheck all workspace protections before reuse.
                    return self._workspace._ensure_directory(path)
            self._workspace._assert_contained(path)
            if path.is_symlink() or (path.exists() and (not path.is_dir() or path != path.resolve())):
                raise _fail('LOCAL_RESOURCE_RECORD_INVALID')
            if not path.exists():
                raise _fail('LOCAL_RESOURCE_UNAVAILABLE')
            return path
        except ResourceAdmissionError:
            raise
        except (ValueError, OSError, RuntimeError) as exc:
            raise _fail('LOCAL_RESOURCE_RECORD_INVALID') from exc

    def _path(self, resource_id, *, create=False):
        _identifier(resource_id)
        path = self._directory(create=create) / (resource_id + '.json')
        if not path.exists() and not path.is_symlink():
            # Identity-only lookups also work for the original flat layout.
            private = path.parent / 'sessions'
            if private.is_symlink():
                raise _fail('LOCAL_RESOURCE_RECORD_INVALID')
            path = next(private.glob('*/' + path.name), path)
        return path

    @staticmethod
    def fastq_member_declaration(values):
        return _serialize(_fastq_member(values))

    @staticmethod
    def _snapshot(value):
        return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns,
                value.st_ctime_ns, value.st_mode)

    def _source(self, source_path, *, approval=False, integrity=False, include_snapshot=False):
        code = 'LOCAL_RESOURCE_INTEGRITY_INVALID' if integrity else 'LOCAL_RESOURCE_ACCESS_INVALID'
        try:
            upload = source_path if type(source_path) is _PublishedUpload else None
            if upload is not None:
                if not (approval and include_snapshot):
                    raise ValueError('Upload handoff is valid only at registration.')
                source_path = upload.path
            if not isinstance(source_path, (str, Path)) or '://' in str(source_path):
                raise ValueError('Invalid local source.')
            path = Path(source_path).expanduser().absolute()
            if path != path.resolve(strict=True):
                raise ValueError('Noncanonical source.')
            if approval and not any(path.is_relative_to(root) for root in self._approved):
                raise ValueError('Unapproved source.')
            before = path.stat(follow_symlinks=False)
            if not stat.S_ISREG(before.st_mode):
                raise ValueError('Nonregular source.')
            if upload is not None:
                # Only the Web writer owns this capability. Caller expectations
                # never authorize skipping independent verification.
                if before.st_nlink != 1 or self._snapshot(before) != upload.snapshot:
                    raise _fail('LOCAL_RESOURCE_INTEGRITY_INVALID')
                return str(path), upload.sha256, before.st_size, upload.snapshot
            descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            sha = hashlib.sha256()
            with os.fdopen(descriptor, 'rb') as stream:
                if self._snapshot(os.fstat(stream.fileno())) != self._snapshot(before):
                    raise _fail('LOCAL_RESOURCE_INTEGRITY_INVALID')
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    sha.update(chunk)
                if self._snapshot(os.fstat(stream.fileno())) != self._snapshot(before):
                    raise _fail('LOCAL_RESOURCE_INTEGRITY_INVALID')
            if (path != path.resolve(strict=True)
                    or self._snapshot(path.stat(follow_symlinks=False)) != self._snapshot(before)):
                raise _fail('LOCAL_RESOURCE_INTEGRITY_INVALID')
            identity = (str(path), sha.hexdigest(), before.st_size)
            return (*identity, self._snapshot(before)) if include_snapshot else identity
        except ResourceAdmissionError:
            raise
        except (ValueError, TypeError, OSError, RuntimeError) as exc:
            raise _fail(code) from exc

    @contextmanager
    def _lock(self, resource_id):
        root = self._directory(create=True)
        descriptor = None
        try:
            descriptor = os.open(root / (resource_id + '.lock'), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise ValueError('Invalid resource lock.')
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            yield
        except ResourceAdmissionError:
            raise
        except (ValueError, OSError) as exc:
            raise _fail('LOCAL_RESOURCE_RECORD_INVALID') from exc
        finally:
            if descriptor is not None:
                os.close(descriptor)

    @staticmethod
    def registration_id(registration_key):
        """The existing deterministic identity, also usable before source publication."""
        _text(registration_key, None, 'LOCAL_RESOURCE_RECORD_INVALID')
        return 'local-' + hashlib.sha256(b'agent.local-resource-id.v1\0' + registration_key.encode('utf-8')).hexdigest()

    def register(self, registration_key, source_path, *, input_type='h5ad', label, attribution,
                 expected_source_sha256=None, expected_size_bytes=None, source_index_path=None,
                 expected_source_index_sha256=None, expected_source_index_size_bytes=None,
                 fastq_member=None, reference_qualification=None, session_id=None):
        if input_type not in _INPUT_TYPES:
            raise _fail('LOCAL_RESOURCE_TYPE_UNSUPPORTED')
        if input_type in ('scientific_reference', 'regulatory_reference', 'genome_reference'):
            q = reference_qualification or {}
            if not isinstance(q, Mapping):
                raise ResourceConfigurationError('Reference qualification must be a mapping.')
            if (q.get('scope') == 'deployment'
                    or input_type == 'genome_reference' and session_id is None):
                raise ResourceConfigurationError('Common references must be installed in ScientificResourceLibrary; legacy records are read-only.')
        resource_id = self.registration_id(registration_key)
        _text(label, None, 'LOCAL_RESOURCE_RECORD_INVALID', display=True)
        _text(attribution, None, 'LOCAL_RESOURCE_RECORD_INVALID')
        expected = expected_source_sha256 is not None or expected_size_bytes is not None
        if expected and (type(expected_source_sha256) is not str or _SHA.fullmatch(expected_source_sha256) is None
                         or type(expected_size_bytes) is not int or expected_size_bytes < 0):
            raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
        source, sha, size, snapshot = self._source(source_path, approval=True, include_snapshot=True)
        if expected and (sha, size) != (expected_source_sha256, expected_size_bytes):
            raise _fail('LOCAL_RESOURCE_INTEGRITY_INVALID')
        index, index_snapshot = None, None
        expected_index = (expected_source_index_sha256 is not None
                          or expected_source_index_size_bytes is not None)
        if source_index_path is not None:
            if input_type not in ('external_fragments', 'fasta', 'genome_reference'):
                raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
            if expected_index and (type(expected_source_index_sha256) is not str
                    or _SHA.fullmatch(expected_source_index_sha256) is None
                    or type(expected_source_index_size_bytes) is not int
                    or expected_source_index_size_bytes < 0):
                raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
            index_path, index_sha, index_size, index_snapshot = self._source(
                source_index_path, approval=True, include_snapshot=True)
            if expected_index and (index_sha, index_size) != (
                    expected_source_index_sha256, expected_source_index_size_bytes):
                raise _fail('LOCAL_RESOURCE_INTEGRITY_INVALID')
            index = dict(path=index_path, sha256=index_sha, size_bytes=index_size)
        elif expected_index:
            raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
        record = LocalResourceRecord(resource_id, input_type, label, source, sha, size, attribution,
                                     index, fastq_member, reference_qualification, session_id)
        with self._lock(resource_id):
            path = self._path(resource_id)
            try:
                snapshots = [(source, snapshot)]
                if index is not None:
                    snapshots.append((index['path'], index_snapshot))
                if any(Path(path) != Path(path).resolve(strict=True)
                        or self._snapshot(Path(path).stat(follow_symlinks=False)) != captured
                        for path, captured in snapshots):
                    raise ValueError('Source or index changed before registration publication.')
            except (OSError, ValueError, RuntimeError) as exc:
                raise _fail('LOCAL_RESOURCE_INTEGRITY_INVALID') from exc
            if path.exists() or path.is_symlink():
                if self._read(path) != record:
                    raise _fail('LOCAL_RESOURCE_CONFLICT')
                return record
            owner = self._record_session(record)
            if owner is not None:
                private = self._directory(path=path.parent / 'sessions', create=True)
                path = self._directory(path=private / digest(owner), create=True) / path.name
            self._publish(path, record)
        return record

    def _publish(self, path, record):
        payload = canonical(dict(format=_FORMAT, schema_version=1, record=record.to_dict(), sha256=record.record_sha256))
        temporary = None
        try:
            descriptor, name = tempfile.mkstemp(dir=path.parent, prefix='.' + path.stem, suffix='.tmp')
            temporary = Path(name)
            with os.fdopen(descriptor, 'wb') as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.link(temporary, path)
            temporary.unlink()
            temporary = None
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        except (OSError, ValueError) as exc:
            raise _fail('LOCAL_RESOURCE_RECORD_INVALID') from exc
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def load(self, resource_id):
        return self._read(self._path(resource_id))

    @staticmethod
    def _read(path):
        resource_id = _identifier(path.stem)
        if path.parent.is_symlink() or path.is_symlink() or (path.exists() and not path.is_file()):
            raise _fail('LOCAL_RESOURCE_RECORD_INVALID')
        def pairs(items):
            value = {}
            for key, item in items:
                if key in value:
                    raise ValueError('Duplicate JSON key.')
                value[key] = item
            return value
        def constant(value):
            raise ValueError('Nonfinite JSON constant.')
        try:
            with path.open('rb') as stream:
                raw = stream.read()
            value = json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)
            if (type(value) is not dict or set(value) != {'format', 'schema_version', 'record', 'sha256'}
                    or value['format'] != _FORMAT or type(value['schema_version']) is not int
                    or value['schema_version'] != 1 or type(value['record']) is not dict
                    or value['sha256'] != digest(value['record'])):
                raise ValueError('Invalid resource envelope.')
            fields = set(value['record'])
            scalar_fields = set(LocalResourceRecord.__dataclass_fields__)
            if fields == set(LocalResourceCollectionRecord.__dataclass_fields__):
                record = LocalResourceCollectionRecord(**value['record'])
            elif (scalar_fields - {'source_index', 'fastq_member', 'reference_qualification', 'session_id'} <= fields <= scalar_fields):
                record = LocalResourceRecord(**value['record'])
            else:
                raise ValueError('Invalid resource record fields.')
            if record.resource_id != resource_id or record.to_dict() != value['record']:
                raise ValueError('Resource identity changed.')
            return record
        except FileNotFoundError as exc:
            raise _fail('LOCAL_RESOURCE_UNAVAILABLE') from exc
        except (ValueError, TypeError, OSError, KeyError, RecursionError) as exc:
            raise _fail('LOCAL_RESOURCE_RECORD_INVALID') from exc

    @staticmethod
    def _record_session(record):
        # Private regulatory manifests carry the owner in their qualification.
        if record.input_type == 'regulatory_reference':
            q = record.reference_qualification
            return q['session_id'] if q['scope'] == 'session' else None
        return record.session_id

    def session_records(self, session_id):
        """Read registration metadata scoped to one Session, without payload I/O."""
        try:
            directory = self._directory()
        except ResourceAdmissionError as exc:
            if exc.code == 'LOCAL_RESOURCE_UNAVAILABLE':
                return ()
            raise
        # Only older private registrations share the flat directory with
        # global resources. New private records are stored once, by Session.
        private = directory / 'sessions' / digest(session_id)
        if private.parent.is_symlink() or private.is_symlink():
            raise _fail('LOCAL_RESOURCE_RECORD_INVALID')
        records = []
        for path in (*private.glob('*.json'), *directory.glob('*.json')):
            try:
                record = self._read(path)
            except ResourceAdmissionError:
                continue
            if isinstance(record, LocalResourceRecord) and self._record_session(record) == session_id:
                records.append(record)
        return tuple(sorted(records, key=lambda r: r.resource_id))

    def list_records(self, *, source_root, listing='all'):
        """List durable registrations beneath an explicitly selected source root.

        Records establish registration only. Listing neither reads source bytes
        nor confers readability/readiness, and does not discover arbitrary files.
        The caller must project ``record.public()`` before crossing a client boundary.
        """
        if listing not in ('all', 'choices', 'fastq_members'):
            raise _fail('LOCAL_RESOURCE_RECORD_INVALID')
        try:
            selected = Path(source_root).absolute()
            if (selected != selected.resolve(strict=True) or not selected.is_dir()
                    or not any(selected.is_relative_to(root) for root in self._approved)):
                raise ValueError('Unapproved discovery root.')
            try:
                directory = self._directory()
            except ResourceAdmissionError as exc:
                if exc.code == 'LOCAL_RESOURCE_UNAVAILABLE':
                    return ()
                raise
            records = []
            paths = directory.glob('*.json')
            if listing == 'all':
                from itertools import chain
                if (directory / 'sessions').is_symlink():
                    raise _fail('LOCAL_RESOURCE_RECORD_INVALID')
                paths = chain(paths, directory.glob('sessions/*/*.json'))
            for path in paths:
                record = self._read(path)
                is_member = type(record) is LocalResourceRecord and record.input_type == 'fastq'
                if listing == 'fastq_members' and not is_member:
                    continue
                sources = (self._collection_records(record.members)
                           if type(record) is LocalResourceCollectionRecord else (record,))
                if all(Path(source.source_path).is_relative_to(selected) for source in sources):
                    records.append(record)
            return tuple(sorted(records, key=lambda record: record.resource_id))
        except ResourceAdmissionError:
            raise
        except (ValueError, TypeError, OSError, RuntimeError) as exc:
            raise _fail('LOCAL_RESOURCE_RECORD_INVALID') from exc

    def _binding_inputs(self, record, tool_name, scientific_inputs):
        if type(tool_name) is not str or tool_name not in _OPERATION_TYPES:
            raise _fail('LOCAL_RESOURCE_OPERATION_UNSUPPORTED')
        if type(record) is not LocalResourceRecord or record.input_type != _OPERATION_TYPES[tool_name]:
            raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
        if tool_name == 'inspect_scATAC':
            source = dict(input_path=record.source_path)
        else:
            source = dict(source_path=record.source_path, source_sha256=record.source_sha256)
            if tool_name == 'import_scATAC_fragments' and record.source_index is not None:
                source.update(source_index_path=record.source_index['path'],
                              source_index_sha256=record.source_index['sha256'])
        return self._declared_inputs(tool_name, source, scientific_inputs)

    def _declared_inputs(self, tool_name, source, scientific_inputs):
        values = _input_mapping(scientific_inputs)
        if self._registry is None:
            from agent.orchestration.registry import build_default_tool_registry
            self._registry = build_default_tool_registry()
        try:
            specification = self._registry.get(tool_name)
            owned = {'path'} if tool_name == 'inspect_scATAC' else set(source)
            required = set(specification.required_arguments) - owned - {'output_dir'}
            allowed = (set(specification.required_arguments) | set(specification.optional_arguments)) - owned - {'output_dir'}
            if set(values) - allowed:
                raise ValueError('Unknown scientific input declaration.')
        except (ValueError, TypeError, LookupError) as exc:
            raise _fail('LOCAL_RESOURCE_BINDING_INVALID') from exc
        if required - set(values):
            raise _fail('LOCAL_RESOURCE_DECLARATION_REQUIRED')
        return values | source

    def _collection_records(self, members):
        records = []
        for member in members:
            record = self.load(member['resource_id'])
            if (type(record) is not LocalResourceRecord or record.input_type != 'fastq'
                    or record.record_sha256 != member['record_sha256']):
                raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
            records.append(record)
        if len({record.source_path for record in records}) != len(records):
            raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
        return records

    @staticmethod
    def _fastq_groups(records):
        """Check explicit role completeness against the existing scientific owner."""
        from agent.tools.data import _raw_fastq as owner
        if (not records or any(record.fastq_member is None for record in records)
                or len({(record.fastq_member['library_id'], record.fastq_member['fastq_layout'])
                        for record in records}) != 1):
            raise _fail('FASTQ_COLLECTION_INVALID')
        groups = {}
        layout = owner.FastqLayout(records[0].fastq_member['fastq_layout'])
        for record in records:
            declared = record.fastq_member
            key = (declared['lane'], declared['chunk'])
            names = groups.setdefault(key, [])
            role = owner.ReadRole(declared['role'])
            if any(name.role is role for name in names):
                raise _fail('FASTQ_COLLECTION_INVALID')
            names.append(owner.FastqName('declared-library', '1', key[0], role, key[1]))
        for (lane, chunk), names in sorted(groups.items()):
            actual, duplicate = owner._layout(names, owner.FastqAssay.TENX_ATAC, layout)
            if actual is layout and not duplicate:
                continue
            missing = owner._missing_roles(names, owner.FastqAssay.TENX_ATAC, layout)
            if missing:
                roles = ', '.join(f'{role.value} ({owner.LAYOUT_ROLES[layout][role].value})'
                                  for role in missing[0][1])
                error = _fail('FASTQ_COLLECTION_INCOMPLETE')
                error.message = f'Lane {lane}, chunk {chunk} is missing required FASTQ roles: {roles}.'
                error.error = ClientError(error.code, error.message)
                error.args = (error.message,)
                raise error
            raise _fail('FASTQ_COLLECTION_INVALID')
        return groups

    def register_fastq_collection(self, registration_key, member_ids, *, label, attribution):
        """Publish a complete typed library choice in the existing local catalog."""
        if (type(member_ids) not in (list, tuple)
                or not 1 <= len(member_ids)
                or any(type(value) is not str for value in member_ids)
                or len(set(member_ids)) != len(member_ids)):
            raise _fail('FASTQ_COLLECTION_INVALID')
        records = [self.load(value) for value in member_ids]
        if any(type(record) is not LocalResourceRecord or record.input_type != 'fastq'
               for record in records):
            raise _fail('FASTQ_COLLECTION_INVALID')
        self._fastq_groups(records)
        members = _members([dict(resource_id=record.resource_id, record_sha256=record.record_sha256)
                            for record in records])
        record = LocalResourceCollectionRecord(self.registration_id(registration_key), label, members,
            _collection_sha256(members), attribution)
        with self._lock(record.resource_id):
            path = self._path(record.resource_id)
            self._verify_records(records)
            if path.exists():
                if self.load(record.resource_id) != record:
                    raise _fail('LOCAL_RESOURCE_CONFLICT')
                return record
            self._publish(path, record)
        return record

    def _collection_inputs(self, records, tool_name, scientific_inputs):
        if type(tool_name) is not str or tool_name not in _COLLECTION_OPERATIONS:
            raise _fail('LOCAL_RESOURCE_OPERATION_UNSUPPORTED')
        return self._declared_inputs(tool_name, {}, scientific_inputs)


    def resolve(self, resource_id, *, tool_name, scientific_inputs=None,
                resource_choice=None, verify_source=True):
        record = self.load(resource_id)
        inputs = self._binding_inputs(record, tool_name, scientific_inputs)
        binding = RegisteredInput(record.resource_id, record.record_sha256, tool_name, inputs,
                                  resource_choice=resource_choice)
        self.validate_binding(binding, verify_source=verify_source)
        return binding

    def _h5ad_inputs(self, record, scientific_inputs):
        """Compose request declarations; do not add arguments to inspection."""
        if record.input_type != 'h5ad':
            raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
        values = _input_mapping(scientific_inputs)
        if self._registry is None:
            from agent.orchestration.registry import build_default_tool_registry
            self._registry = build_default_tool_registry()
        declarations = {}
        from agent.orchestration.registry import ArtifactSemanticKind
        for name in self._registry.names():
            spec = self._registry.get(name)
            arguments = dict(spec.required_arguments) | dict(spec.optional_arguments)
            if name not in h5ad_companion_tools(self._group_registry()):
                # New ordinary H5AD consumers declare their dataset semantics in
                # the Registry; do not grow a second companion/source-name list.
                ports = spec.semantic_planning.consumer_ports if spec.semantic_planning else ()
                if not any(port.request_sources and any(
                        arguments[m.field_name].planning is not None
                        and ArtifactSemanticKind.RAW_SCATAC in arguments[m.field_name].planning.accepted_artifact_kinds
                        for m in port.members) for port in ports):
                    continue
                arguments = {key:arg for key,arg in arguments.items()
                    if arg.planning is not None and arg.planning.scientific_parameter}
            for key, argument in arguments.items():
                if key not in _H5AD_SOURCE_ARGUMENTS:
                    declarations.setdefault(key, []).append((key, argument))
            if spec.semantic_planning is not None:
                for port in spec.semantic_planning.consumer_ports:
                    fields = {member.name: member.field_name for member in port.members}
                    for source in port.request_sources:
                        for member in source.members:
                            key = fields[member.name]
                            if key in arguments and key not in _H5AD_SOURCE_ARGUMENTS:
                                declarations.setdefault(member.input_name, []).append((key, arguments[key]))
        adoption = self._registry.get('adopt_scATAC_cell_by_features')
        declarations['input_sha256'] = [('source_sha256', adoption.required_arguments['source_sha256'])]
        if set(values) - set(declarations):
            raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
        try:
            for key, value in values.items():
                if key == 'overwrite' and value is True:
                    raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
                for field, argument in declarations[key]:
                    try:
                        argument.validate(key, value)
                    except (ValueError, TypeError):
                        continue
                    break
                else:
                    raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
                # The compiled selected consumer owns its scientific constraints.
        except ResourceAdmissionError:
            raise
        except (ValueError, TypeError) as exc:
            code = getattr(exc, 'code', 'LOCAL_RESOURCE_BINDING_INVALID')
            raise _fail(code if code in RESOURCE_ERROR_IDS else 'LOCAL_RESOURCE_BINDING_INVALID') from exc
        if 'input_sha256' in values and values['input_sha256'] != record.source_sha256:
            raise _fail('H5AD_SOURCE_MISMATCH')
        return values | dict(input_path=record.source_path)

    def compose_h5ad(self, resource_id, scientific_inputs=None, *,
                     resource_choice=None, verify_source=True):
        """One registered H5AD plus explicitly typed focused analysis companions.

        No operation is selected here. Required declarations/resources are checked
        against the actual compiled plan; an inspection needs neither.
        """
        record = self.load(resource_id)
        inputs = self._h5ad_inputs(record, scientific_inputs)
        binding = RegisteredInput(record.resource_id, record.record_sha256, 'inspect_scATAC', inputs,
                                  _H5AD_COMPOSITION, resource_choice=resource_choice)
        self.validate_binding(binding, verify_source=verify_source)
        return binding


    def resolve_collection(self, members, *, tool_name, scientific_inputs=None, resource_choice=None):
        members = _members(members)
        records = self._collection_records(members)
        inputs = self._collection_inputs(records, tool_name, scientific_inputs)
        binding = RegisteredInputCollection(members, _collection_sha256(members), tool_name, inputs,
                                           resource_choice=resource_choice)
        self.validate_binding(binding)
        return binding


    def _native_inputs(self, records, tool_name, declarations):
        """Exact native source roles; no inspection, scientific eligibility or workflow."""
        registry = self._group_registry()
        if tool_name == 'run_snapatac2':
            if len(records) != 1:
                raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
            source = dict(input_path=records[0].source_path, input_sha256=records[0].source_sha256)
        elif tool_name == 'run_chromap':
            self._fastq_groups(records)
            groups = {}
            for record in records:
                groups.setdefault((record.fastq_member['lane'], record.fastq_member['chunk']), []).append(record)
            from agent.tools.data._raw_fastq import FastqLayout
            source = dict(read1_path=[], read2_path=[], barcode_path=[])
            for _, group in sorted(groups.items()):
                # _fastq_groups establishes exact user-declared lane/chunk roles.
                fields = {r.fastq_member['role']: r.source_path for r in group}
                layout = group[0].fastq_member['layout'] if 'layout' in group[0].fastq_member else group[0].fastq_member['fastq_layout']
                for key, role in (('read1_path', 'R1'), ('read2_path', 'R3' if layout == FastqLayout.A.value else 'R2'),
                                  ('barcode_path', 'R2' if layout == FastqLayout.A.value else 'I2')):
                    source[key].append(fields[role])
        else:
            raise _fail('LOCAL_RESOURCE_OPERATION_UNSUPPORTED')
        values = _input_mapping(declarations)
        if set(values).intersection(source):
            raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
        allowed = {}
        # Retain registered downstream scientific values without granting any
        # derived dataset/source role. The selected compiled plan owns execution.
        for name in registry.names():
            spec = registry.get(name)
            arguments = {key:argument for key,argument in
                (dict(spec.required_arguments) | dict(spec.optional_arguments)).items()
                if key not in source and key != 'output_dir' and (name == tool_name or
                    argument.planning is not None and argument.planning.scientific_parameter)}
            for key, argument in arguments.items():
                allowed.setdefault(key, []).append(argument)
            for port in (() if spec.semantic_planning is None else spec.semantic_planning.consumer_ports):
                for request in port.request_sources:
                    for member in request.members:
                        if member.input_name in allowed:
                            continue
                        field = next(m.field_name for m in port.members if m.name == member.name)
                        if field in arguments:
                            argument = arguments[field]
                            allowed.setdefault(member.input_name, []).append(argument)
        if set(values) - set(allowed):
            raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
        for key, value in values.items():
            for argument in allowed[key]:
                try:
                    argument.validate(key, value)
                    break
                except (ValueError, TypeError):
                    continue
            else:
                raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
        return values | source

    def compose_native(self, resource_id, scientific_inputs, *, resource_choice=None, verify_source=True):
        record = self.load(resource_id)
        if type(record) is LocalResourceCollectionRecord:
            records = self._collection_records(record.members)
            binding = RegisteredInputCollection(record.members, record.collection_sha256, 'run_chromap',
                self._native_inputs(records, 'run_chromap', scientific_inputs), _NATIVE_COMPOSITION, resource_choice=resource_choice)
        else:
            binding = RegisteredInput(record.resource_id, record.record_sha256, 'run_snapatac2',
                self._native_inputs([record], 'run_snapatac2', scientific_inputs), _NATIVE_COMPOSITION, resource_choice=resource_choice)
        self.validate_binding(binding, verify_source=verify_source)
        return binding

    def _validate_native_consumption(self, binding, steps, *, resolved=False):
        values = _serialize(binding.execution_inputs)
        source_keys = ('input_path',) if type(binding) is RegisteredInput else ('read1_path', 'read2_path', 'barcode_path')
        consumed = False
        for step in steps:
            args = step.resolved_arguments if resolved else step.arguments
            if step.tool_name == binding.tool_name and all(_serialize(args.get(key)) == values[key] for key in source_keys):
                consumed = True
                if 'input_sha256' in args and args['input_sha256'] != values.get('input_sha256'):
                    raise _fail('LOCAL_RESOURCE_CONSUMPTION_MISMATCH')
            if step.tool_name in ('run_snapatac2', 'run_chromap'):
                from agent.schemas import StepOutputRef
                from agent.schemas.prior_output import PriorOutputRef
                from agent.orchestration.native_parameters import input_name
                for key, value in args.items():
                    selected = input_name(step.tool_name, args.get('function_name', ''), key)
                    expected = values.get(selected, values.get(key))
                    if key.endswith(('_path', '_sha256')) and expected is not None and not isinstance(value, (StepOutputRef, PriorOutputRef)):
                        # Downstream native objects can have their own exact
                        # input_path. Request reference ports cannot substitute.
                        if key not in ('input_path', 'input_sha256') and _serialize(value) != expected:
                            raise _fail('LOCAL_RESOURCE_CONSUMPTION_MISMATCH')
        if not consumed:
            raise _fail('LOCAL_RESOURCE_CONSUMPTION_MISMATCH')

    def _validate_collection(self, binding, *, verify_source):
        records = self._collection_records(binding.members)
        values = _serialize(binding.execution_inputs)
        if binding.composition == _NATIVE_COMPOSITION:
            declarations = {key: value for key, value in values.items() if key not in ('read1_path', 'read2_path', 'barcode_path')}
            if values != self._native_inputs(records, binding.tool_name, declarations):
                raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
            if verify_source: self._verify_records(records)
            return values
        declarations = values
        if binding.tool_name == 'prepare_scATAC_fragments':
            if verify_source: raise _fail('LOCAL_RESOURCE_OPERATION_UNSUPPORTED')
            from .native_raw_handoff import historical_binding
            return historical_binding(self, records, binding)
        expected = self._collection_inputs(records, binding.tool_name, declarations)
        if values != expected: raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
        if verify_source: self._verify_records(records)
        return values

    def _verify_records(self, records):
        # Recheck the whole collection's snapshots after hashing, so a change to
        # an earlier member while a later member is read cannot yield a binding.
        from agent.tools.data.authority_context import current
        context = current()
        snapshots = []
        for record in records:
            identities = [(record.source_path, record.source_sha256, record.size_bytes)]
            if record.source_index is not None:
                identities.append((record.source_index['path'], record.source_index['sha256'],
                                   record.source_index['size_bytes']))
            for expected in identities:
                if context is None:
                    source, sha, size, snapshot = self._source(expected[0], integrity=True, include_snapshot=True)
                else:
                    try:
                        source = expected[0]
                        snapshot = self._snapshot(Path(source).stat(follow_symlinks=False))
                        entry, = context.files([source])
                        sha, size = entry['sha256'], entry['size_bytes']
                    except (ValueError, OSError) as exc:
                        raise _fail('LOCAL_RESOURCE_INTEGRITY_INVALID') from exc
                if (source, sha, size) != expected:
                    raise _fail('LOCAL_RESOURCE_INTEGRITY_INVALID')
                snapshots.append((Path(source), snapshot))
        try:
            if any(path != path.resolve(strict=True)
                    or self._snapshot(path.stat(follow_symlinks=False)) != snapshot
                    for path, snapshot in snapshots):
                raise ValueError('Collection changed during validation.')
        except (ValueError, OSError, RuntimeError) as exc:
            raise _fail('LOCAL_RESOURCE_INTEGRITY_INVALID') from exc

    def _group_registry(self):
        if self._registry is None:
            from agent.orchestration.registry import build_default_tool_registry
            self._registry = build_default_tool_registry()
        return self._registry

    def compose_group(self, resource_ids, scientific_inputs=None, *, resource_choice=None,
                      attachment_candidates=False, session_id=None):
        """Capture ordered existing records; selection alone proposes no roles."""
        if (type(attachment_candidates) is not bool or type(resource_ids) not in (tuple, list)
                or not resource_ids):
            raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
        records = {}
        for identity in resource_ids:
            record = self.load(identity)
            # A collection is an ordered offer of its actual registered files.
            for item in (self._collection_records(record.members)
                         if isinstance(record, LocalResourceCollectionRecord) else (record,)):
                if session_id is not None and item.session_id not in (None, session_id):
                    raise _fail('LOCAL_RESOURCE_UNAVAILABLE')
                records[item.resource_id] = item
        members = [group_member(r) for r in records.values()]
        binding = RegisteredInputGroup(members, _input_mapping(scientific_inputs),
                                       resource_choice=resource_choice, attachment_candidates=attachment_candidates)
        if group_parameters(binding, self._group_registry()) != _serialize(binding.execution_inputs):
            raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
        return binding

    def validate_binding(self, binding, *, verify_source=True):
        if type(binding) not in (RegisteredInput, RegisteredInputCollection, RegisteredInputGroup) or type(verify_source) is not bool:
            raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
        if type(binding) is RegisteredInputGroup:
            self.validate_members(binding.members, verify_source=False)
            return group_parameters(binding, self._group_registry())
        if type(binding) is RegisteredInputCollection:
            return self._validate_collection(binding, verify_source=verify_source)
        record = self.load(binding.resource_id)
        if binding.record_sha256 != record.record_sha256:
            raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
        values = _serialize(binding.execution_inputs)
        if binding.composition == _NATIVE_COMPOSITION:
            declarations = {key: value for key, value in values.items() if key not in ('input_path', 'input_sha256')}
            if values != self._native_inputs([record], binding.tool_name, declarations):
                raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
            if verify_source: self._verify_records([record])
            return values
        if binding.composition == _FRAGMENTS_COMPOSITION or binding.tool_name in ('import_scATAC_fragments','prepare_scATAC_bam_fragments'):
            if verify_source: raise _fail('LOCAL_RESOURCE_OPERATION_UNSUPPORTED')
            from .native_raw_handoff import historical_binding
            return historical_binding(self, [record], binding)
        fields = (('input_path',) if binding.tool_name == 'inspect_scATAC' else
                  ('source_path', 'source_sha256'))
        if record.source_index is not None:
            fields += ('source_index_path', 'source_index_sha256')
        declarations = {key: value for key, value in values.items() if key not in fields}
        try:
            expected = (self._h5ad_inputs(record, declarations) if binding.composition == _H5AD_COMPOSITION
                        else self._binding_inputs(record, binding.tool_name, declarations))
        except ResourceAdmissionError as exc:
            raise _fail('LOCAL_RESOURCE_BINDING_INVALID') from exc
        if values != expected:
            raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
        if verify_source:
            self._verify_records([record])
        return values

    def validate_members(self, members, *, verify_source=True):
        """Verify exact selected file records, shared by dataset and reference roles.

        Candidate membership is immutable conversation capture. Only consumed
        members require current registration and byte checks for this operation.
        """
        records = [self.load(member['resource_id']) for member in members]
        expected = []
        for record, member in zip(records, members, strict=True):
            facts = group_member(record)
            expected.append({key: facts[key] for key in member if key in facts})
        if expected != _serialize(members):
            raise _fail('LOCAL_RESOURCE_BINDING_INVALID')
        if verify_source:
            self._verify_records(records)

    @staticmethod
    def _submission_binding(submission):
        try:
            metadata = submission['registered_input']
            fields = set(metadata) - {'resource_choice'}
            scalar = {'resource_id', 'record_sha256', 'tool_name'}
            if fields - {'attachment_candidates'} == {'composition', 'members'}:
                binding_type = RegisteredInputGroup
            elif (fields == scalar or
                    (scalar | {'composition'} <= fields
                     and fields <= scalar | {'composition', 'resource_selection_error'})):
                binding_type = RegisteredInput
            elif (fields == {'members', 'collection_sha256', 'tool_name'} or
                    ({'members', 'collection_sha256', 'tool_name', 'composition'} <= fields
                     and fields <= {'members', 'collection_sha256', 'tool_name',
                                            'composition', 'resource_selection_error'})):
                binding_type = RegisteredInputCollection
            else:
                raise ValueError('Invalid registered input attribution.')
            binding = binding_type(**metadata, execution_inputs=submission['execution_inputs'])
            if binding.attribution() != _serialize(metadata):
                raise ValueError('Noncanonical registered input attribution.')
            return binding
        except (TypeError, ValueError, KeyError) as exc:
            raise _fail('LOCAL_RESOURCE_BINDING_INVALID') from exc

    def validate_submission(self, submission, *, verify_source=True):
        binding = self._submission_binding(submission)
        self.validate_binding(binding, verify_source=verify_source)





    def _validate_resource_choice_consumption(self, binding, steps, *, resolved=False):
        """Check selected request-resource identities through existing Registry ports.

        This association check opens no resource and issues no scientific proof.
        Ports allowing upstream resources retain the compiler's exact dependency
        contract; request-only resource ports must consume their captured members.
        """
        if binding.resource_choice is None:
            return
        from agent.orchestration.registry import ArtifactSemanticKind
        kinds = {ArtifactSemanticKind.SCATAC_REFERENCE_BUNDLE,
                 ArtifactSemanticKind.SCATAC_QC_REFERENCE,
                 ArtifactSemanticKind.SCATAC_LIBRARY_CONTEXT}
        values = _serialize(binding.execution_inputs)
        if 'trained_model_path' in values:
            supplied = ('trained_model_path', 'trained_model_sha256')
            from agent.tools.analysis.cell_representation import MODEL_SOURCE
            consumers = [s for s in steps if s.tool_name in MODEL_SOURCE]
            if not any(all((s.resolved_arguments if resolved else s.arguments).get(k) == values[k]
                           for k in supplied) for s in consumers):
                raise _fail('LOCAL_RESOURCE_CONSUMPTION_MISMATCH')
        registry = self._group_registry()
        for step in steps:
            specification = registry.get(step.tool_name)
            if specification.semantic_planning is None:
                continue
            declared = dict(specification.required_arguments) | dict(specification.optional_arguments)
            arguments = step.resolved_arguments if resolved else step.arguments
            for port in specification.semantic_planning.consumer_ports:
                if port.accepted_upstream_types or not any(
                    declared[member.field_name].planning is not None
                    and kinds.intersection(declared[member.field_name].planning.accepted_artifact_kinds)
                    for member in port.members
                ):
                    continue
                sources = [source for source in port.request_sources
                           if all(member.input_name in values for member in source.members)]
                if not sources:
                    continue
                if len(sources) != 1:
                    raise _fail('LOCAL_RESOURCE_CONSUMPTION_MISMATCH')
                fields = {member.name: member.field_name for member in port.members}
                if not port.required and all(arguments.get(field) is None for field in fields.values()):
                    continue
                if any(arguments.get(fields[member.name]) != values[member.input_name]
                       for member in sources[0].members):
                    raise _fail('LOCAL_RESOURCE_CONSUMPTION_MISMATCH')

    def _validate_neutral_h5ad(self, binding, steps, *, resolved=False):
        if type(binding) is not RegisteredInput or binding.composition != _H5AD_COMPOSITION:
            return
        values = _serialize(binding.execution_inputs)
        for step in steps:
            if step.tool_name != 'adopt_scATAC_cell_by_features':
                continue
            arguments = step.resolved_arguments if resolved else step.arguments
            pairs = {'source_path': 'input_path', 'source_sha256': 'input_sha256',
                     'reference_manifest_path': 'reference_manifest_path',
                     'reference_manifest_sha256': 'reference_manifest_sha256',
                     'matrix_semantics': 'matrix_semantics'}
            if any(k not in values or arguments.get(a) != values[k] for a, k in pairs.items()):
                raise _fail('LOCAL_RESOURCE_CONSUMPTION_MISMATCH')

    def validate_plan(self, submission, plan, *, verify_source=True):
        """Check exact registered-source/resource consumption before execution.

        The existing compiler owns semantic handoffs. This guard only checks
        association with the selected source, never completes a workflow.
        """
        from agent.schemas.orchestration import StepOutputRef
        binding = self._submission_binding(submission)
        values = self.validate_binding(binding, verify_source=verify_source)
        if binding.composition == _NATIVE_COMPOSITION:
            self._validate_native_consumption(binding, plan.steps)
            return
        self._validate_resource_choice_consumption(binding, plan.steps)
        self._validate_neutral_h5ad(binding, plan.steps)
        if type(binding) is RegisteredInputGroup:
            return binding
        if type(binding) is not RegisteredInput or binding.tool_name != 'inspect_scATAC':
            return
        # A derived dataset has its own verified publication. Check the direct
        # file identity here and leave dependency resolution to the Executor.
        for step in plan.steps:
            if step.tool_name == 'inspect_scATAC':
                source = step.arguments.get('path')
                if not isinstance(source, StepOutputRef) and source != values['input_path']:
                    raise _fail('H5AD_SOURCE_MISMATCH')

    def validate_result(self, submission, steps, *, plan=None):
        """First acceptance only: bind inspections and FASTQ provenance to sources.

        Scientific owners have already verified the result. This checks application
        identity, including selected producer subsets, without reconstructing science.
        Completed historical turns do not call this guard.
        """
        binding = self._submission_binding(submission)
        if binding.composition == _NATIVE_COMPOSITION:
            self.validate_binding(binding)
            self._validate_native_consumption(binding, steps, resolved=True)
            return
        self._validate_resource_choice_consumption(binding, steps, resolved=True)
        self._validate_neutral_h5ad(binding, steps, resolved=True)
        if type(binding) is RegisteredInputGroup:
            return
        values = self.validate_binding(binding)
        h5ad_steps = [step for step in steps if step.tool_name == 'inspect_scATAC'] if binding.tool_name == 'inspect_scATAC' else []
        if h5ad_steps:
            values = _serialize(binding.execution_inputs)
            for step in h5ad_steps:
                argument = 'path'
                if (step.resolved_arguments.get(argument) != values['input_path']
                        or step.result.get('input_path') != values['input_path']):
                    raise _fail('H5AD_SOURCE_MISMATCH')


def _candidate_view(interaction):
    """Exact selected H5AD plus optional companions for discovery."""
    from dataclasses import replace
    interaction = available_input_view(interaction)
    submission = _serialize(interaction.submission or {})
    if 'candidate_input' not in submission:
        return interaction
    metadata = submission['candidate_input']
    bound = RegisteredInputGroup(metadata['members'], {}, attachment_candidates=True)
    original = submission['registered_input']
    if (bound.attribution() != metadata
            or original.get('tool_name') != 'inspect_scATAC' or original.get('resource_choice') is not None
            or submission['execution_inputs'] != {'input_path': bound.members[0]['source_path']}
            or any(original[k] != bound.members[0][k] for k in ('resource_id', 'record_sha256'))):
        raise ValueError('Candidate view changed the selected source.')
    return replace(interaction, submission=dict(submission, execution_inputs={}, registered_input=metadata))
