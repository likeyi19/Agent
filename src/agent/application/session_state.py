"""Versioned navigation metadata. These records never establish scientific authority."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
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


def submission_payload_size(submission):
    # Server-captured registration identities count toward the Session storage budget.
    return len(canonical(_serialize({key: value for key, value in submission.items()
                                     if key != 'scientific_source_inventory'})))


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
    """Explicit result member to retain; never an executable plan input."""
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

    def __post_init__(self):
        for value in (self.name, self.run_id, self.step_id, self.output_key):
            text(value)
        sha(self.accepted_step_sha256)


@dataclass(frozen=True)
class AnalysisRevision:
    revision_id: str
    parent_revision_id: str | None
    turn_id: str
    request_id: str
    run_id: str
    run_result_sha256: str
    outputs: tuple[OutputLocator, ...]

    def __post_init__(self):
        for value in (self.revision_id, self.turn_id, self.request_id, self.run_id):
            text(value)
        if self.parent_revision_id is not None:
            text(self.parent_revision_id)
        sha(self.run_result_sha256)
        _unique(self.outputs, OutputLocator, 'name')
        if not self.outputs:
            raise SessionError('Revision requires explicit outputs.')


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
    retained_outputs: tuple[OutputLocator, ...] = ()
    published_selections: tuple[OutputSelection, ...] = ()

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
        _unique(self.published_selections, OutputSelection, 'name')
        if self.published_selections and self.status not in {'ready', 'activated', 'stale'}:
            raise SessionError('Published selections require recorded application completion.')
        _unique(self.completion_files, CompletionFile, 'path')
        _unique(self.retained_outputs, OutputLocator, 'name')
        if {o.name for o in self.retained_outputs} & {o.name for o in self.selections}:
            raise SessionError('Overlapping new and retained active outputs.')
        if self.status not in {'started', 'linked', 'run_succeeded', 'ready', 'activated',
                               'stale', 'failed', 'cancelled', 'planned', 'clarification'}:
            raise SessionError('Unknown turn status.')
        if self.request_id is None:
            if (self.request_sha256 is not None or self.run_id is not None or self.selections
                    or self.completion_files or self.retained_outputs or self.published_selections
                    or self.run_result_sha256 is not None
                    or self.status not in {'activated', 'clarification', 'failed', 'cancelled'}
                    or (self.status != 'activated' and self.revision_id is not None)):
                raise SessionError('Invalid navigation-only turn.')
        else:
            if self.request_sha256 is None or not self.selections:
                raise SessionError('Scientific turn requires a request anchor and explicit selections.')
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
            elif (self.completion_files or self.revision_id is not None
                  or self.run_result_sha256 is not None and self.status != 'run_succeeded'):
                raise SessionError('Premature completion data.')
        if self.status in {'activated', 'stale'} and self.revision_id is None:
            raise SessionError('Completed activation decision requires a revision.')
        if self.status == 'ready' and self.revision_id is not None:
            raise SessionError('Ready turn cannot already have a revision.')


@dataclass(frozen=True)
class Navigation:
    turn_id: str
    from_revision_id: str | None
    to_revision_id: str
    generation: int

    def __post_init__(self):
        text(self.turn_id)
        text(self.to_revision_id)
        if self.from_revision_id is not None:
            text(self.from_revision_id)
        natural(self.generation)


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
        # Acquisition may have failed before a first candidate was bound.
        # Archive that partial answer ledger and use it to complete acquisition.
        changes = dict(status='interpreting', admitted=None, prerequisite=None, presentation=None)
        if self.preparation and (self.preparation['candidate_id'] is None or
                self.preparation.get('amendment', {}).get('replan') and 'candidate' not in self.preparation):
            changes['preparation'] = None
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
            if submission_payload_size(frozen) > 65536:
                raise SessionError('Interaction submission storage limit exceeded.')
            object.__setattr__(self, 'submission', frozen)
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
            if roles:
                from .turn_decisions import _role_requirements
                try:
                    _role_requirements(_serialize(frozen['required_roles']))
                except (ValueError, TypeError) as exc:
                    raise SessionError('Invalid missing scientific roles.') from exc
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
                if not 1 <= len(missing) <= 8 or len(set(missing)) != len(missing):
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
    schema_version: int = 1
    active_revision_id: str | None = None
    generation: int = 0
    revisions: tuple[AnalysisRevision, ...] = ()
    turns: tuple[SessionTurn, ...] = ()
    navigation: tuple[Navigation, ...] = ()
    interactions: tuple[Interaction, ...] = ()
    scientific_focus: Mapping = field(default_factory=dict)

    def __post_init__(self):
        text(self.session_id)
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise SessionError('Unsupported session schema.')
        natural(self.generation)
        from agent.schemas.prior_output import PriorOutputBinding
        focus = freeze_json_mapping(self.scientific_focus, 'scientific_focus')
        for references in focus.values():
            if not isinstance(references, tuple) or not references:
                raise SessionError('Invalid scientific focus role.')
            for reference in references:
                fields = set(reference)
                if fields & {'field', 'axis'}:
                    text(reference.get('field'))
                    if reference.get('axis') not in ('obs', 'var'):
                        raise SessionError('Invalid scientific field axis.')
                    fields -= {'field','axis'}
                if fields == {'resource_id', 'record_sha256'}:
                    text(reference['resource_id'])
                    sha(reference['record_sha256'])
                elif fields == {'accepted'}:
                    PriorOutputBinding(**reference['accepted'])
                else:
                    raise SessionError('Invalid scientific focus reference.')
        object.__setattr__(self, 'scientific_focus', focus)
        _unique(self.revisions, AnalysisRevision, 'revision_id')
        _unique(self.turns, SessionTurn, 'turn_id')
        _unique(self.navigation, Navigation, 'turn_id')
        _unique(self.interactions, Interaction, 'turn_id')
        revisions = {}
        turns = {t.turn_id: t for t in self.turns}
        requests = [t.request_id for t in self.turns if t.request_id is not None]
        if len(requests) != len(set(requests)):
            raise SessionError('Request belongs to multiple session turns.')
        for r in self.revisions:
            if r.revision_id != digest({'session_id': self.session_id, 'turn_id': r.turn_id}):
                raise SessionError('Revision identity does not match its originating turn.')
            if r.parent_revision_id is not None and r.parent_revision_id not in revisions:
                raise SessionError('Unknown or nonhistorical revision parent.')
            t = turns.get(r.turn_id)
            selections = () if t is None else t.published_selections or t.selections
            if (t is None or t.status not in {'activated', 'stale'} or t.revision_id != r.revision_id
                    or t.request_id != r.request_id or t.run_id != r.run_id
                    or t.base_revision_id != r.parent_revision_id
                    or t.run_result_sha256 != r.run_result_sha256
                    or tuple((o.name, o.step_id, o.output_key) for o in r.outputs[:len(selections)])
                    != tuple((s.name, s.step_id, s.output_key) for s in selections)
                    or any(o.run_id != r.run_id for o in r.outputs[:len(selections)])
                    or r.outputs[len(selections):] != t.retained_outputs):
                raise SessionError('Revision/turn binding mismatch.')
            revisions[r.revision_id] = r
        for t in self.turns:
            if t.retained_outputs:
                parent = revisions.get(t.base_revision_id)
                if parent is None or any(o not in parent.outputs for o in t.retained_outputs):
                    raise SessionError('Retained output was not in the captured base revision.')
        active = None
        history = [None]
        for i, event in enumerate(self.navigation, 1):
            t = turns.get(event.turn_id)
            if (event.generation != i or event.from_revision_id != active
                    or event.to_revision_id not in revisions or t is None
                    or t.status != 'activated' or t.revision_id != event.to_revision_id
                    or t.base_generation != i - 1 or t.base_revision_id != active):
                raise SessionError('Invalid navigation history.')
            active = event.to_revision_id
            history.append(active)
        if self.generation != len(self.navigation) or self.active_revision_id != active:
            raise SessionError('Active pointer/generation does not match history.')
        activated = {e.turn_id for e in self.navigation}
        for t in self.turns:
            if (t.base_generation > self.generation or history[t.base_generation] != t.base_revision_id
                    or (t.status == 'activated') != (t.turn_id in activated)
                    or (t.revision_id is not None and t.revision_id not in revisions)):
                raise SessionError('Invalid turn base or outcome.')
        for interaction_index, interaction in enumerate(self.interactions):
            if (interaction.base_generation > self.generation
                    or history[interaction.base_generation] != interaction.base_revision_id):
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
            if set(captured) not in ({'relations', 'bases'}, {'relations', 'bases', 'dialogue'},
                                     {'relations', 'bases', 'dialogue', 'prerequisite'},
                                     {'relations', 'bases', 'dialogue', 'preparation'},
                                     {'relations','bases','dialogue','prerequisite','preparation'}):
                raise SessionError('Invalid interaction snapshot.')
            if 'preparation' in captured and 'prerequisite' in captured and not captured['prerequisite'].get('native_failure'):
                raise SessionError('Dual question capture requires the existing failed-native authority.')
            expected = {} if interaction.base_revision_id is None else {'current': interaction.base_revision_id}
            parent = None if interaction.base_revision_id is None else revisions[interaction.base_revision_id].parent_revision_id
            if parent is not None: expected['parent'] = parent
            previous = next((e.from_revision_id for e in reversed(self.navigation[:interaction.base_generation])
                             if e.to_revision_id != e.from_revision_id), None)
            if previous is not None: expected['previous_active'] = previous
            if captured['relations'] != expected or set(captured['bases']) != set(expected.values()):
                raise SessionError('Interaction revision relations changed.')
            for rid, base in captured['bases'].items():
                if base.get('revision_id') != rid or base.get('outputs') != [asdict(o) for o in revisions[rid].outputs]:
                    raise SessionError('Interaction outputs differ from captured revisions.')
            if 'dialogue' in captured:
                from .scientific_dialogue import validate_capture
                validate_capture(self, interaction, self.interactions[:interaction_index])
            from .preparation_state import validate_record
            validate_record(self.session_id, interaction, self.interactions[:interaction_index])
            from .dialogue_execution import validate_prerequisite
            validate_prerequisite(interaction, self.interactions[:interaction_index])
            failure = (interaction.prerequisite or {}).get('native_failure')
            if failure is not None:
                origin_id = interaction.prerequisite['origin_turn_id']
                attempted = next((t for t in self.turns if t.turn_id == origin_id), None)
                if (attempted is None or attempted.status != 'failed' or attempted.run_id != failure['run_id']
                        or attempted.revision_id is not None):
                    raise SessionError('Native prerequisite requires its truthful failed scientific turn.')
            edit = (interaction.admitted or {}).get('result_edit')
            if edit is not None:
                source = revisions.get(edit['revision_id'])
                if (source is None or edit['run_id'] != source.run_id
                        or edit['run_result_sha256'] != source.run_result_sha256):
                    raise SessionError('Parameter edit accepted-run anchor changed.')

    def to_dict(self):
        # MappingProxyType in frozen interaction payloads is not deepcopyable.
        from dataclasses import fields
        value = {f.name: tuple(asdict(v) for v in getattr(self, f.name))
                 if f.name in {'revisions', 'turns', 'navigation'} else getattr(self, f.name)
                 for f in fields(self) if f.name not in {'interactions','scientific_focus'}}
        if self.scientific_focus:
            value['scientific_focus'] = _serialize(self.scientific_focus)
        if self.interactions:
            value['interactions'] = tuple({f.name: _serialize(getattr(i, f.name)) for f in fields(i)
                if (f.name != 'failed_attempts' or i.failed_attempts)
                and (f.name not in {'guidance_candidates', 'submission', 'presentation', 'prerequisite', 'preparation', 'language', 'language_source', 'cluster_review'}
                     or getattr(i, f.name) is not None)} for i in self.interactions)
        for turn in value['turns']:
            for selection in (*turn['selections'], *turn['published_selections']):
                if selection['use'] is None:
                    del selection['use']
            if not turn['published_selections']:
                del turn['published_selections']
            if not turn['retained_outputs']:
                del turn['retained_outputs']
        return value

    def turn(self, turn_id):
        for turn in self.turns:
            if turn.turn_id == turn_id:
                return turn
        raise SessionError('Unknown session turn.')

    @classmethod
    def from_dict(cls, value):
        def decode(model, data, children=None):
            if model is OutputSelection and type(data) is dict:
                data = dict(data)
                data.setdefault('use', None)
            if model is cls and type(data) is dict:
                data = dict(data)
                data.setdefault('interactions', [])
                data.setdefault('scientific_focus', {})
            if model is SessionTurn and type(data) is dict:
                data = dict(data)
                data.setdefault('retained_outputs', [])
                data.setdefault('published_selections', [])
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
        return decode(cls, value, {
            'revisions': (AnalysisRevision, {'outputs': (OutputLocator, None)}),
            'turns': (SessionTurn, {'selections': (OutputSelection, None),
                                    'completion_files': (CompletionFile, None),
                                    'published_selections': (OutputSelection, None),
                                    'retained_outputs': (OutputLocator, None)}),
            'navigation': (Navigation, None),
            'interactions': (Interaction, None),
        })
