"""Bounded external-fragment declarations share raw task admission and replay."""
from dataclasses import asdict, replace
from types import SimpleNamespace
import pytest
from agent.application.turn_decisions import parse_decision, decision_schema


@pytest.mark.parametrize('reason', ['invalid_parameter_value', 'ungrounded_operand',
                                    'conflicting_scientific_parameter'])
def test_named_parameter_clarification_matches_offered_wire(reason):
    import json
    result = parse_decision(json.dumps(dict(turn_schema_version=1,
        decision=dict(kind='clarify', reason=reason,
                      choices=['run_snapatac2.function_name']))))
    assert result.reason == reason
    assert result.choices == ('run_snapatac2.function_name',)
