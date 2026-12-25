"""Frozen planning visibility; private identities never enter provider prompts."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from agent.schemas.prior_output import PriorOutputBinding
from agent.schemas.orchestration import freeze_json_mapping, _serialize

_CONTEXT = ContextVar('active_planning_context', default=None)


@dataclass(frozen=True)
class ActiveContextItem:
    handle: str
    binding: PriorOutputBinding
    label: str | None = None
    selected: bool = False


@dataclass(frozen=True)
class ActivePlanningContext:
    session_id: str
    base_revision_id: str | None
    base_generation: int
    items: tuple[ActiveContextItem, ...]
    results: tuple = ()
    task: object = None
    parameter_utterance: str | None = None
    files: object = field(default_factory=dict)
    resources: object = field(default_factory=dict)

    def __post_init__(self):
        if (type(self.session_id) is not str or not self.session_id
                or self.base_revision_id is not None and (type(self.base_revision_id) is not str or not self.base_revision_id)
                or type(self.base_generation) is not int or self.base_generation < 0):
            raise ValueError('Invalid captured context identity.')
        if (type(self.items) is not tuple
                or len({i.handle for i in self.items}) != len(self.items)
                or any(not isinstance(i, ActiveContextItem) or not isinstance(i.binding, PriorOutputBinding)
                       or not i.handle for i in self.items)):
            raise ValueError('Invalid active planning context.')
        object.__setattr__(self, 'results', tuple(freeze_json_mapping(row, 'accepted result') for row in self.results))
        object.__setattr__(self, 'task', freeze_json_mapping({} if self.task is None else self.task, 'captured task'))

    def binding(self, handle):
        for item in self.items:
            if item.handle == handle:
                return item.binding
        raise ValueError('Unknown or unoffered active context handle.')

    def public_items(self, results=None):
        if results is None:
            results = self.public_research_context()['results']
        referenced = {h for row in results for h in row['reusable_inputs']}
        return tuple({'handle': i.handle, 'semantic_type': i.binding.semantic_type,
                      'producer_tool': i.binding.tool_name, 'source_port': i.binding.source_port,
                      'verification_mode': i.binding.verification_mode,
                      **({'label': i.label} if i.label else {}),
                      **({'explicitly_selected': True} if i.selected else {})}
                     for i in self.items
                     if not self.results or i.selected or i.handle in referenced)

    def public_research_context(self):
        selected = set(self.task.get('references', ()))
        selected.update(self.task.get('input_results', ()))
        results = [_serialize(row) for row in self.results if row['handle'] in selected]
        available = {item.handle for item in self.items}
        for row in results:
            row['reusable_inputs'] = [h for h in row.get('reusable_inputs', ()) if h in available]
        task = _serialize(self.task)
        task.pop('parameter_sources', None)
        if task.get('delivery'):
            task['delivery_status'] = 'deferred'
        return dict(base=None if self.base_revision_id is None else 'captured_current', results=results, task=task)


def current_context():
    return _CONTEXT.get()


@contextmanager
def planning_context(context):
    if not isinstance(context, ActivePlanningContext):
        raise TypeError('Expected a frozen active context.')
    token = _CONTEXT.set(context)
    try:
        yield
    finally:
        _CONTEXT.reset(token)
