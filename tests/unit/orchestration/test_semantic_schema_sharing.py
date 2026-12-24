"""Deterministic transport and selected-operation binding."""
from copy import deepcopy
from contextlib import nullcontext
import json

import pytest

from agent.orchestration import AgentRequest, ToolRegistry, build_default_tool_registry
from agent.orchestration import semantic_wire_v4 as wire
from agent.orchestration.active_context import ActiveContextItem, ActivePlanningContext, planning_context
from agent.schemas.prior_output import PriorOutputBinding
from schema_expansion import expand_schema
from test_semantic_wire_v4 import _request


@pytest.fixture(scope='module')
def registry():
    return build_default_tool_registry()


def test_registration_order_does_not_affect_sharing(registry):
    reverse = ToolRegistry(tuple(registry.get(name) for name in reversed(registry.names())))
    request = _request('differential_accessibility_paired_covariates')
    assert wire.build_semantic_wire_v4_schema(registry, request) == wire.build_semantic_wire_v4_schema(reverse, request)


@pytest.mark.parametrize('case', (
    'inspect_canonical', 'downstream_canonical', 'label_transfer_canonical',
    'label_transfer_optional', 'differential_accessibility_paired_covariates',
))
def test_equivalent_wire_requests_compile_to_identical_plans(monkeypatch, registry, case):
    from agent.orchestration import LLMPlanner
    from agent.schemas.run_state import fingerprint_plan
    from test_semantic_wire_v4 import (
        _nested_payload, _wire_step, _downstream_steps, _transfer_steps, _paired_da_steps,
    )
    steps = {
        'inspect_canonical': lambda: (_wire_step('inspect', 'inspect_scATAC'),),
        'downstream_canonical': _downstream_steps,
        'label_transfer_canonical': _transfer_steps,
        'label_transfer_optional': lambda: _transfer_steps(optional=True),
        'differential_accessibility_paired_covariates': _paired_da_steps,
    }[case]()
    response = json.dumps(_nested_payload(steps))

    class Model:
        model_id = 'schema-equivalence'
        schemas = []

        def complete(self, *, prompt, response_schema):
            self.schemas.append(response_schema)
            return response

    model = Model()
    request = _request(case)
    compact_plan = LLMPlanner(model).plan(request, registry)
    original_plan = LLMPlanner(model).plan(request, registry)
    assert expand_schema(model.schemas[0]) == expand_schema(model.schemas[1])
    assert compact_plan == original_plan
    assert fingerprint_plan(compact_plan) == fingerprint_plan(original_plan)


@pytest.mark.parametrize('case', ('duplicate', 'unused', 'ambiguous', 'fabricated', 'incompatible'))
def test_compiler_rejections_are_unchanged(monkeypatch, registry, case):
    from agent.orchestration import LLMPlanner, PlannerError
    inputs = {'input_path': '/input.h5ad', 'output_dir': '/out'}
    source = {'target': 'dataset', 'source': {'kind': 'input', 'input': 'input_path'}}
    steps = [{'step_id': 'inspect', 'tool': 'inspect_scATAC',
              'sources': [source], 'control_dependencies': []}]
    context = nullcontext()
    if case == 'duplicate':
        steps[0]['sources'].append(deepcopy(source))
    elif case == 'unused':
        inputs['function_name'] = 'computeVariability'
        steps[0]['tool'] = 'run_chromvar'
        source['source'] = {'kind': 'context', 'handle': 'ctx.0'}
        binding = PriorOutputBinding(
            'prior:run', 'motifs', 'compute_motif_accessibility', 'scores',
            'chromvar_scores_h5ad.v1', '1'*64, '2'*64, '3'*64)
        context = planning_context(ActivePlanningContext(
            'session', 'revision', 1, (ActiveContextItem('ctx.0', binding),)))
    elif case == 'ambiguous':
        inputs = {'reference_input_path': '/ref.h5ad', 'query_input_path': '/query.h5ad'}
        steps[0]['sources'] = []
    elif case == 'fabricated':
        source['source']['input'] = 'fabricated'
    else:
        steps.append({'step_id': 'neighbors', 'tool': 'build_cell_neighbors',
                      'sources': [{'target': 'embedding', 'source': {'kind': 'step', 'step': 'inspect'}}],
                      'control_dependencies': []})

    class Model:
        model_id = 'schema-rejection-equivalence'

        def complete(self, **kwargs):
            return json.dumps({'schema_version': 4, 'decision': {'kind': 'plan', 'steps': steps}})

    request = AgentRequest(case, 'Inspect.', inputs)
    with context:
        with pytest.raises(PlannerError) as compact:
            LLMPlanner(Model()).plan(request, registry)
    if case == 'duplicate':
        assert compact.value.code == 'DUPLICATE_TARGET_SOURCE'
    elif case == 'unused':
        assert compact.value.code == 'UNUSED_REQUEST_INPUT'
