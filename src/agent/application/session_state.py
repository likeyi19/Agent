"""Versioned navigation metadata. These records never establish scientific authority."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from agent.schemas.orchestration import freeze_json_mapping, _serialize


class SessionError(ValueError):
    """Invalid, unavailable, or corrupt session metadata."""


class SessionConflictError(SessionError):
    """An identity or captured generation conflicts with durable state."""


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                      allow_nan=False).encode('utf-8')


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def text(value):
    if type(value) is not str or not value.strip():
        raise SessionError('Expected nonempty session identifier.')


def sha(value):
    if type(value) is not str or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise SessionError('Invalid session digest.')


def natural(value):
    if type(value) is not int or value < 0:
        raise SessionError('Invalid session generation.')


PRESENTATION_USES = ('visualization_labels', 'visualization_coordinates', 'comparison_result')


@dataclass(frozen=True)
class OutputSelection:
    """Requested result title and presentation roles; never an executable plan input."""
    name: str
    step_id: str
    output_key: str
    use: str | tuple[str, ...] | None = None

    def __post_init__(self):
        for value in (self.name, self.step_id, self.output_key):
            text(value)
        if type(self.use) is list:
            object.__setattr__(self, 'use', tuple(self.use))
        uses = selection_uses(self)
        if (len(uses) > 3 or len(set(uses)) != len(uses)
                or any(value not in PRESENTATION_USES for value in uses)):
            raise SessionError('Invalid presentation use of a selected output.')


def selection_uses(selection):
    """Read legacy single-purpose selections and current explicit purposes."""
    if selection.use is None:
        return ()
    if type(selection.use) is str:
        return (selection.use,)
    if type(selection.use) is not tuple or any(type(value) is not str for value in selection.use):
        raise SessionError('Invalid presentation use of a selected output.')
    return selection.use


@dataclass(frozen=True)
class OutputLocator:
    name: str
    run_id: str
    step_id: str
    output_key: str
    accepted_step_sha256: str
    object_id: str | None = None
    source_port: str | None = None

    @property
    def identity(self):
        if self.object_id:
            return self.object_id
        # Older results were identified per step, except individual collection members.
        key = [self.run_id, self.step_id]
        if self.output_key.startswith('dataset_') and self.output_key.endswith('_path'):
            key.append(self.output_key)
        return 'g' + digest(key)

    def __post_init__(self):
        for value in (self.name, self.run_id, self.step_id, self.output_key):
            text(value)
        sha(self.accepted_step_sha256)
        if self.object_id is not None:
            text(self.object_id)
            if len(self.object_id) != 33 or self.object_id[0] != 'g' or any(
                    c not in '0123456789abcdef' for c in self.object_id[1:]):
                raise SessionError('Invalid published object identity.')
        if self.source_port is not None:
            text(self.source_port)


@dataclass(frozen=True)
class CompletionFile:
    path: str
    sha256: str

    def __post_init__(self):
        text(self.path)
        sha(self.sha256)


@dataclass(frozen=True)
class SessionTurn:
    turn_id: str
    base_revision_id: str | None
    base_generation: int
    request_id: str | None
    request_sha256: str | None
    run_id: str | None
    status: str
    selections: tuple[OutputSelection, ...] = ()
    revision_id: str | None = None
    run_result_sha256: str | None = None
    completion_files: tuple[CompletionFile, ...] = ()
    outputs: tuple[OutputLocator, ...] = ()

    @property
    def parent_revision_id(self):
        return self.base_revision_id

    def __post_init__(self):
        text(self.turn_id)
        natural(self.base_generation)
        for value in (self.base_revision_id, self.request_id, self.run_id, self.revision_id):
            if value is not None:
                text(value)
        for value in (self.request_sha256, self.run_result_sha256):
            if value is not None:
                sha(value)
        _unique(self.selections, OutputSelection, 'name')
        _unique(self.completion_files, CompletionFile, 'path')
        _unique(self.outputs, OutputLocator, 'name')
        if self.outputs and (not self.revision_id or not self.run_result_sha256):
            raise SessionError('Missing result identity.')
        if self.status not in {'started', 'linked', 'run_succeeded', 'ready', 'activated',
                               'stale', 'failed', 'cancelled', 'planned', 'clarification'}:
            raise SessionError('Unknown turn status.')
        if self.request_id is None:
            if (self.request_sha256 is not None or self.run_id is not None or self.selections
                    or self.completion_files or self.outputs
                    or self.run_result_sha256 is not None
                    or self.status not in {'activated', 'clarification', 'failed', 'cancelled'}
                    or (self.status != 'activated' and self.revision_id is not None)):
                raise SessionError('Invalid navigation-only turn.')
        else:
            if self.request_sha256 is None or (self.status == 'started' and not self.selections):
                raise SessionError('Scientific turn requires a request anchor and initial selections.')
            if self.status == 'clarification':
                raise SessionError('Clarification cannot be associated with scientific execution.')
            if self.status == 'started':
                if self.run_id is not None:
                    raise SessionError('Started turn cannot already have a run.')
            elif self.run_id != self.request_id + ':run':
                raise SessionError('Turn/run identity mismatch.')
            if self.status in {'ready', 'activated', 'stale'}:
                if self.run_result_sha256 is None or not self.completion_files:
                    raise SessionError('Activation requires recorded application completion.')
            elif self.completion_files or (self.status not in {'run_succeeded', 'failed', 'cancelled'}
                    and (self.run_result_sha256 or self.revision_id)):
                raise SessionError('Premature completion data.')
            if bool(self.outputs) != bool(self.revision_id):
                raise SessionError('Invalid result link.')


def _unique(values, cls, key):
    if type(values) is not tuple or any(not isinstance(v, cls) for v in values):
        raise SessionError('Invalid session record collection.')
    if len({getattr(v, key) for v in values}) != len(values):
        raise SessionError('Duplicate session record identity.')


@dataclass(frozen=True)
class Interaction:
    turn_id: str
    utterance: str
    base_revision_id: str | None
    base_generation: int
    snapshot: object
    status: str = 'interpreting'
    admitted: object = None
    guidance_candidates: object = None
    submission: object = None
    presentation: object = None
    prerequisite: object = None
    preparation: object = None
    language: str | None = None
    cluster_review: object = None
    language_source: str | None = None
    failed_attempts: tuple = ()

    def restart_provider_attempt(self):
        changes = dict(status='interpreting', admitted=None, prerequisite=None, presentation=None)
        return self.archive_failure(**changes)

    def archive_failure(self, **changes):
        # The capture and submission are shared by every attempt. Keep all
        # superseded fields, including any partial admission, in this record.
        if not self.presentation or not self.presentation.get('error'):
            raise SessionConflictError('Only a displayed failure can be archived.')
        prior = {key: getattr(self, key) for key in changes}
        return replace(self, failed_attempts=(*self.failed_attempts, prior), **changes)

    def __post_init__(self):
        from .responses import LEGACY_LANGUAGES, language_tag
        if self.language_source is None:
            valid_language = self.language is None or self.language in LEGACY_LANGUAGES
        else:
            valid_language = (self.language_source in ('inherited', 'authored') and self.language is not None
                              and self.language == language_tag(self.language))
        if not valid_language:
            raise SessionError('Invalid interaction language.')
        text(self.turn_id)
        if self.utterance != '' or not self.submission or not (self.submission.get('resume_task_id') or self.submission.get('rerun_revision_id') or self.submission.get('parameter_overrides') or self.submission.get('clarification_choice')):
            text(self.utterance)
        if self.base_revision_id is not None: text(self.base_revision_id)
        natural(self.base_generation)
        if self.status not in {'interpreting', 'admitted', 'submitted', 'clarification', 'navigated', 'answered', 'failed'}:
            raise SessionError('Invalid interaction state.')
        object.__setattr__(self, 'snapshot', freeze_json_mapping(self.snapshot, 'interaction.snapshot'))
        if self.admitted is not None:
            object.__setattr__(self, 'admitted', freeze_json_mapping(self.admitted, 'interaction.admitted'))
        if self.preparation is not None:
            object.__setattr__(self, 'preparation', freeze_json_mapping(self.preparation, 'interaction.preparation'))
        if self.cluster_review is not None:
            object.__setattr__(self, 'cluster_review', freeze_json_mapping(self.cluster_review, 'cluster review'))
        if self.guidance_candidates is not None:
            refs = freeze_json_mapping({'refs': self.guidance_candidates}, 'guidance references')['refs']
            object.__setattr__(self, 'guidance_candidates', refs)
            if self.admitted is None or self.admitted.get('intent') != 'guidance' or self.status != 'answered':
                raise SessionError('Candidate references require an answered guidance interaction.')
        if self.submission is not None:
            frozen = freeze_json_mapping(self.submission, 'interaction.submission')
            object.__setattr__(self, 'submission', frozen)
            files = (self.admitted or {}).get('file_inputs', {})
            if files:
                members = {m['resource_id']: m for m in (frozen.get('registered_input') or {}).get('members', ())}
                for ports in files.values():
                    for pins in ports.values():
                        for pin in pins:
                            member = members.get(pin['resource_id'])
                            if member and (pin['record_sha256'] != member['record_sha256'] or
                                    pin['source_path'] == member['source_path']
                                    and pin['source_sha256'] != member['source_sha256']):
                                raise SessionError('Submitted file differs from its execution record.')
        if self.prerequisite is not None:
            frozen = freeze_json_mapping(self.prerequisite, 'interaction.prerequisite')
            parameters = (set(frozen) - {'native_failure','preparation_question'} == {'origin_turn_id', 'field', 'resource_context_sha256',
                                         'binding_turn_id', 'tool', 'missing'} and frozen['field'] == 'parameters')
            roles = (set(frozen) == {'origin_turn_id', 'field', 'resource_context_sha256',
                                    'binding_turn_id', 'tool', 'required_roles'} and frozen['field'] == 'roles')
            resources = (set(frozen) == {'origin_turn_id', 'field', 'resource_context_sha256',
                                        'binding_turn_id', 'tool'} and frozen['field'] in {'resources', 'fastq', 'bam', 'fragments', 'annotation'})
            if not (parameters or roles or resources):
                raise SessionError('Invalid pending scientific declaration.')
            text(frozen['origin_turn_id'])
            sha(frozen['resource_context_sha256'])
            text(frozen['binding_turn_id'])
            text(frozen['tool'])
            if parameters:
                if 'preparation_question' in frozen and 'native_failure' not in frozen:
                    raise SessionError('A post-native canonical question requires its failed-Run anchor.')
                if 'native_failure' in frozen:
                    failure = frozen['native_failure']
                    if (set(failure) != {'run_id', 'step_id', 'function_name', 'plan_sha256', 'diagnostic_sha256'}
                            or failure['function_name'] not in {'tl.kmeans', 'tl.hc'}):
                        raise SessionError('Invalid native cluster-count prerequisite.')
                    text(failure['run_id'])
                    text(failure['step_id'])
                    sha(failure['plan_sha256'])
                    sha(failure['diagnostic_sha256'])
                missing = frozen['missing']
                if not missing or len(set(missing)) != len(missing):
                    raise SessionError('Invalid missing scientific parameters.')
                for name in missing:
                    text(name)
            carrier = (self.status == 'failed' and (self.admitted is None or
                       self.admitted.get('kind') == 'execute' and 'continuation' in self.admitted
                       and 'native_planning_trace' in self.admitted and 'native_plan' not in self.admitted) or
                       self.status in {'admitted', 'answered', 'failed'} and self.admitted is not None
                       and self.admitted.get('kind') == 'answer' and self.admitted.get('intent') == 'guidance')
            if carrier:
                captured = self.snapshot.get('prerequisite') or {}
                if _serialize(frozen) != {k: _serialize(v) for k, v in captured.items()
                                          if k != 'predecessor_turn_id'}:
                    raise SessionError('Pending context cannot change a captured scientific prerequisite.')
            if self.status != 'clarification' and not carrier:
                raise SessionError('Pending declaration requires a clarification.')
            object.__setattr__(self, 'prerequisite', frozen)
        if type(self.failed_attempts) is not tuple:
            raise SessionError('Invalid failure history.')
        if self.failed_attempts:
            from .interactive_schemas import PresentedResponse
            attempts = freeze_json_mapping({'items': self.failed_attempts}, 'failed attempts')['items']
            for prior in attempts:
                retry_fields = {'status', 'admitted', 'prerequisite', 'presentation'}
                if (not isinstance(prior, Mapping)
                        or set(prior) not in ({'presentation'}, retry_fields, retry_fields | {'preparation'})
                        or prior.get('status', 'failed') != 'failed'
                        or not PresentedResponse.from_dict(_serialize(prior['presentation'])).error):
                    raise SessionError('Invalid archived failure.')
            object.__setattr__(self, 'failed_attempts', attempts)
        if self.presentation is not None:
            frozen = freeze_json_mapping(self.presentation, 'interaction.presentation')
            from .interactive_schemas import PresentedResponse
            try:
                PresentedResponse.from_dict(_serialize(frozen))
            except (ValueError, TypeError) as exc:
                raise SessionError('Invalid interaction presentation.') from exc
            object.__setattr__(self, 'presentation', frozen)


@dataclass(frozen=True)
class AnalysisSession:
    session_id: str
    schema_version: int = 2
    active_revision_id: str | None = None
    generation: int = 0
    turns: tuple[SessionTurn, ...] = ()
    interactions: tuple[Interaction, ...] = ()

    objects: object = None
    tasks: object = None
    active_task_id: str | None = None

    @property
    def current_task(self):
        return self.tasks.get(self.active_task_id)

    @property
    def results(self):
        """Runs with independently verified products, in reservation order."""
        return tuple(turn for turn in self.turns if turn.outputs)

    @property
    def revisions(self):
        """Public v1 history spelling for the same records."""
        return self.results

    def __post_init__(self):
        text(self.session_id)
        if type(self.schema_version) is not int or self.schema_version != 2:
            raise SessionError('Unsupported session schema.')
        natural(self.generation)
        object.__setattr__(self, 'objects', freeze_json_mapping(self.objects or {}, 'scientific object facts'))
        object.__setattr__(self, 'tasks', freeze_json_mapping(self.tasks or {}, 'scientific tasks'))
        if self.active_task_id is not None and self.current_task is None:
            raise SessionError('Unknown current task.')
        for key, task in self.tasks.items():
            if key != task['task_id']:
                raise SessionError('Invalid task identity.')
            natural(task['version'])
            ids = [op['step_id'] for op in task['operations']]
            if len(ids) != len(set(ids)):
                raise SessionError('Duplicate operation identity.')
            from .scientific_task import dependencies
            for op in task['operations']:
                if not op.get('status') or (not dependencies(op).issubset(ids) and op.get('status') != 'failed'):
                    raise SessionError('Invalid task operation or dependency.')
        _unique(self.turns, SessionTurn, 'turn_id')
        _unique(self.interactions, Interaction, 'turn_id')
        requests = [t.request_id for t in self.turns if t.request_id is not None]
        if len(requests) != len(set(requests)):
            raise SessionError('Request belongs to multiple session turns.')
        results = {t.revision_id: t for t in self.results}
        producers = {turn.run_id: turn.outputs for turn in results.values()}
        if self.active_revision_id is not None and self.active_revision_id not in results:
            raise SessionError('Unknown conversation reference.')
        origins, identities = {}, {}
        for turn in self.turns:
            for locator in turn.outputs:
                if locator.object_id is None:
                    continue
                origin = (locator.run_id, locator.step_id, locator.output_key)
                if (origins.setdefault(locator.object_id, origin) != origin or
                        identities.setdefault(origin, locator.object_id) != locator.object_id):
                    raise SessionError('Conflicting published object identities.')
            if turn.base_generation > self.generation or (
                    turn.base_revision_id is not None and turn.base_revision_id not in results):
                raise SessionError('Unknown submission context.')
            if turn.outputs and turn.revision_id != digest({'session_id': self.session_id, 'turn_id': turn.turn_id}):
                raise SessionError('Result identity does not match its originating request.')
            if any(o.run_id != turn.run_id and o not in producers.get(o.run_id, ()) for o in turn.outputs):
                raise SessionError('Unknown Session result origin.')
        if self.generation != sum(t.status == 'activated' for t in self.turns):
            raise SessionError('Invalid session generation.')
        for interaction_index, interaction in enumerate(self.interactions):
            if (interaction.base_generation > self.generation
                    or interaction.base_revision_id is not None and interaction.base_revision_id not in results):
                raise SessionError('Invalid captured interaction base.')
            captured = _serialize(interaction.snapshot)
            captured.pop('scientific_focus', None)
            if 'retry_context_sha256' in captured:
                sha(captured.pop('retry_context_sha256'))
            if 'preparation_resources' in captured:
                resources = captured.pop('preparation_resources')
                if (not (interaction.submission or {}).get('resume_task_id')
                        or 'catalog' not in resources or set(resources) - {'catalog','evidence'}):
                    raise SessionError('Resource recapture requires explicit preparation resume.')
                from .input_sets import ScientificInputSet
                from .resource_continuation import catalog
                if catalog(tuple(ScientificInputSet(**row) for row in resources['catalog'])) != resources['catalog']:
                    raise SessionError('Invalid recaptured scientific resource catalog.')
            if 'relations' not in captured or set(captured) - {'relations', 'bases', 'dialogue', 'prerequisite', 'preparation'}:
                raise SessionError('Invalid interaction snapshot.')
            if 'preparation' in captured and 'prerequisite' in captured and not captured['prerequisite'].get('native_failure'):
                raise SessionError('Dual question capture requires the existing failed-native authority.')
            if (captured['relations'].get('current') != interaction.base_revision_id
                    or not set(captured['relations'].values()) <= results.keys()):
                raise SessionError('Unknown conversation result.')
            if 'dialogue' in captured:
                from .scientific_dialogue import validate_capture
                validate_capture(self, interaction, self.interactions[:interaction_index])
            failure = (interaction.prerequisite or {}).get('native_failure')
            if failure is not None:
                origin_id = interaction.prerequisite['origin_turn_id']
                attempted = next((t for t in self.turns if t.turn_id == origin_id), None)
                if (attempted is None or attempted.status != 'failed' or attempted.run_id != failure['run_id']):
                    raise SessionError('Native prerequisite requires its truthful failed scientific turn.')
            edit = (interaction.admitted or {}).get('result_edit')
            if edit is not None:
                source = results.get(edit['revision_id'])
                if (source is None or edit['run_id'] != source.run_id
                        or edit['run_result_sha256'] != source.run_result_sha256):
                    raise SessionError('Parameter edit accepted-run anchor changed.')

    def to_dict(self):
        # MappingProxyType in frozen interaction payloads is not deepcopyable.
        from dataclasses import fields
        value = {f.name: tuple(asdict(v) for v in getattr(self, f.name))
                 if f.name == 'turns' else getattr(self, f.name)
                 for f in fields(self) if f.name != 'interactions'}
        value['objects'] = _serialize(self.objects)
        value['tasks'] = _serialize(self.tasks)
        if self.interactions:
            value['interactions'] = tuple({f.name: _serialize(getattr(i, f.name)) for f in fields(i)
                if (f.name != 'failed_attempts' or i.failed_attempts)
                and (f.name not in {'guidance_candidates', 'submission', 'presentation', 'prerequisite', 'preparation', 'language', 'language_source', 'cluster_review'}
                     or getattr(i, f.name) is not None)} for i in self.interactions)
        for turn in value['turns']:
            for locator in turn['outputs']:
                if locator['object_id'] is None:
                    del locator['object_id'], locator['source_port']
            for selection in turn['selections']:
                if selection['use'] is None:
                    del selection['use']
        return value

    def turn(self, turn_id):
        for turn in self.turns:
            if turn.turn_id == turn_id:
                return turn
        raise SessionError('Unknown session turn.')

    @classmethod
    def from_dict(cls, value):
        def decode(model, data, children=None):
            if model is OutputLocator and type(data) is dict:
                data = dict(data)
                data.setdefault('object_id', None)
                data.setdefault('source_port', None)
            if model is OutputSelection and type(data) is dict:
                data = dict(data)
                data.setdefault('use', None)
            if model is cls and type(data) is dict:
                data = dict(data)
                data.setdefault('interactions', [])
                data.setdefault('objects', {})
                data.setdefault('tasks', {})
                data.setdefault('active_task_id', None)
            if model is Interaction and type(data) is dict:
                data = dict(data)
                data.setdefault('failed_attempts', [])
                if type(data['failed_attempts']) is not list:
                    raise SessionError('Invalid failure history.')
                data['failed_attempts'] = tuple(data['failed_attempts'])
                for key in ('guidance_candidates', 'submission', 'presentation', 'prerequisite', 'preparation', 'language', 'language_source', 'cluster_review'):
                    data.setdefault(key, None)
            if type(data) is not dict or set(data) != set(model.__dataclass_fields__):
                raise SessionError('Invalid session record shape.')
            data = dict(data)
            for key, (child, nested) in (children or {}).items():
                if type(data[key]) is not list:
                    raise SessionError('Invalid session record array.')
                data[key] = tuple(decode(child, v, nested) for v in data[key])
            return model(**data)
        if type(value.get('schema_version')) is int and value['schema_version'] == 1:
            value = _read_v1(value)
        return decode(cls, value, {
            'turns': (SessionTurn, {'selections': (OutputSelection, None),
                                    'completion_files': (CompletionFile, None),
                                    'outputs': (OutputLocator, None)}),
            'interactions': (Interaction, None),
        })


def _read_v1(record):
    """Read old grouping links once. Preserve aliases used by saved answers and URLs."""
    value = dict(record, schema_version=2, turns=[dict(t, outputs=[]) for t in record['turns']])
    value.pop('scientific_focus', None)
    turns = {t['turn_id']: t for t in value['turns']}
    history = {}
    for group in value.pop('revisions'):
        turn = turns[group['turn_id']]
        rid = group['revision_id']
        parent = group['parent_revision_id']
        requested = turn.get('published_selections') or turn['selections']
        outputs = group['outputs']
        inherited = outputs[len(requested):]
        if (turn['status'] not in ('activated','stale') or not outputs or rid in history
                or parent != turn['base_revision_id'] or parent is not None and parent not in history
                or any(turn[k] != group[k] for k in ('request_id','run_id','revision_id','run_result_sha256'))
                or [(o['name'], o['step_id'], o['output_key'], o['run_id']) for o in outputs[:len(requested)]]
                != [(s['name'], s['step_id'], s['output_key'], turn['run_id']) for s in requested]
                or inherited != turn.get('retained_outputs', [])
                or any(o not in history.get(parent, ()) for o in inherited)):
            raise SessionError('Invalid historical result links.')
        history[rid] = turn['outputs'] = outputs
    previous = None
    for index, event in enumerate(value.pop('navigation'), 1):
        turn = turns[event['turn_id']]
        if (event['generation'] != index or event['from_revision_id'] != previous
                or turn['revision_id'] != event['to_revision_id'] or turn['base_generation'] != index - 1
                or turn['status'] != 'activated' or turn['base_revision_id'] != previous):
            raise SessionError('Invalid historical navigation.')
        previous = event['to_revision_id']
    if previous != value['active_revision_id']:
        raise SessionError('Invalid historical focus.')
    for turn in turns.values():
        turn.pop('retained_outputs', None)
        turn.pop('published_selections', None)
    return value
