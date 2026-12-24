"""Frozen planning visibility; private identities never enter provider prompts."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from agent.schemas.prior_output import PriorOutputBinding
from agent.schemas.orchestration import freeze_json_mapping, _serialize

_CONTEXT = ContextVar('active_planning_context', default=None)
_INPUT_PREPARER = ContextVar('selected_method_input_preparer', default=None)


@dataclass(frozen=True)
class ActiveContextItem:
    handle: str
    binding: PriorOutputBinding
    label: str | None = None
    selected: bool = False
    focused: bool = False


@dataclass(frozen=True)
class ActivePlanningContext:
    session_id: str
    base_revision_id: str | None
    base_generation: int
    items: tuple[ActiveContextItem, ...]
    results: tuple = ()
    task: object = None
    parameter_utterance: str | None = None

    def __post_init__(self):
        if (type(self.session_id) is not str or not self.session_id
                or self.base_revision_id is not None and (type(self.base_revision_id) is not str or not self.base_revision_id)
                or type(self.base_generation) is not int or self.base_generation < 0):
            raise ValueError('Invalid captured context identity.')
        if (type(self.items) is not tuple
                or any(not isinstance(i, ActiveContextItem) or not isinstance(i.binding, PriorOutputBinding)
                       or i.handle != f'ctx.{n}' for n, i in enumerate(self.items))):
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
                      **({'explicitly_selected': True} if i.selected else {}),
                      **({'focused': True} if i.focused else {})}
                     for i in self.items
                     if not self.results or i.focused or i.selected or i.handle in referenced)

    def public_research_context(self):
        selected = set(self.task.get('references', ()))
        selected.update(self.task.get('input_results', ()))
        for row in self.task.get('retained_parameters', ()):
            selected.update(row.get('candidates', (row['result'],)))
        selected.update(row['handle'] for row in self.results if 'current' in row['relations'])
        while True:
            dependencies = {h for row in self.results if row['handle'] in selected for h in row['derived_from']}
            if dependencies <= selected:
                break
            selected.update(dependencies)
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
def input_preparation(prepare):
    """Application-owned materialization after semantic source selection."""
    token = _INPUT_PREPARER.set(prepare)
    try:
        yield
    finally:
        _INPUT_PREPARER.reset(token)


def prepare_selected_inputs(tool, arguments, selected, *, step_id=None):
    prepare = _INPUT_PREPARER.get()
    if prepare is None or not tool.application_inputs:
        return arguments
    result = prepare(tool, dict(arguments), selected)
    changed = {key for key in set(arguments) | set(result) if arguments.get(key) != result.get(key)}
    if not changed <= tool.application_inputs:
        raise ValueError('Application preparation changed a non-owned execution argument.')
    return result


@contextmanager
def planning_context(context):
    if not isinstance(context, ActivePlanningContext):
        raise TypeError('Expected a frozen active context.')
    token = _CONTEXT.set(context)
    try:
        yield
    finally:
        _CONTEXT.reset(token)
