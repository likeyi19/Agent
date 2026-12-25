"""The selected annotation inputs and native omission semantics survive invocation."""
from types import SimpleNamespace

import pytest

from agent.application.annotation_preparation import _prepare_activity
from agent.orchestration.scientific_inputs import ScientificDiagnostic
from agent.schemas import StepOutputRef


@pytest.mark.parametrize('kwargs,expected', [
    ({}, {}),
    ({'upstream': 0}, {'upstream': 0}),
    ({'use_x': True}, {'use_x': True}),
    ({'upstream': 0, 'use_x': True}, {'upstream': 0, 'use_x': True}),
    ({'use_x': False}, {'use_x': False}),
])
def test_activity_settings_follow_only_the_selected_operation(kwargs, expected):
    arguments = dict(input_path='peaks', activity_kwargs=kwargs)
    bound = _prepare_activity(arguments, SimpleNamespace())
    assert bound == dict(input_path='peaks', activity_kwargs=expected)
    assert 'activity_source_path' not in bound


def test_selected_source_is_preserved_and_no_ancestor_is_inserted():
    context = SimpleNamespace()
    source = StepOutputRef('fragments', 'matrix_path')
    activity = StepOutputRef('activity', 'matrix_path')
    for inputs in ({}, dict(activity_source_path=source), dict(activity_path=activity)):
        arguments = dict(input_path='peaks', **inputs)
        assert _prepare_activity(arguments, context) == dict(input_path='peaks', **inputs)
    with pytest.raises(ScientificDiagnostic, match='either'):
        _prepare_activity(dict(input_path='peaks', activity_source_path=source, activity_path=activity), context)


def test_conflicting_explicit_activity_methods_are_rejected():
    from agent.schemas.prior_output import PriorOutputBinding, PriorOutputRef
    ref = PriorOutputRef(PriorOutputBinding('run','ga','run_snapatac2','dataset','native_matrix_h5ad.v1',
        'a'*64,'b'*64,'c'*64), 'matrix_path')
    context = SimpleNamespace(existing=lambda _: SimpleNamespace(publication_parameters=dict(
        gene_activity=dict(construction=dict(effective_parameters=dict(use_x=False))))))
    with pytest.raises(ScientificDiagnostic, match='does not record'):
        _prepare_activity(dict(input_path='peaks', activity_path=ref, activity_kwargs={'use_x':True}), context)
