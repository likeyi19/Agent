"""Scientific completion follows the receiving task, including exact parameter continuations."""

from tests.argument_examples import literal_values
import json
from dataclasses import dataclass, replace
from types import SimpleNamespace

from agent.application import dialogue_execution, scientific_dialogue
from agent.orchestration import build_default_tool_registry


@dataclass(frozen=True)
class Interaction:
    turn_id: str
    utterance: str
    admitted: dict
    language: str = 'en'
    presentation: object = None
    preparation: object = None


def test_completion_excludes_unrelated_settings_but_followup_keeps_conversation(monkeypatch):
    old = Interaction('trained', 'Use global with max_length=2048.', {})
    current = Interaction('pretrained', 'Use the pretrained model with its defaults.', {})
    continuation = Interaction('answer', '', {'focus': 'method'})
    rows = [old, current, continuation]
    sessions = SimpleNamespace(load=lambda sid: SimpleNamespace(interactions=rows, tasks={}))
    claim = scientific_dialogue.ScientificClaim(
        'c1', 'current', None, 'configuration', {'tfidf_mode': 'local', 'max_length': 8192}, {}
    )
    evidence = dict(
        targets=[dict(is_active=True)],
        scope='accepted_persisted_summary',
        limitations=[],
        claims=[claim.to_dict()],
    )
    monkeypatch.setattr(scientific_dialogue, 'context', lambda *args, **kw: (evidence, (claim,)))
    prompts = []

    def complete(*, prompt, response_schema):
        payload = json.loads(prompt)
        prompts.append(payload)
        params = payload['evidence']['claims'][0]['value']
        return json.dumps(
            dict(
                support='supported',
                paragraphs=[
                    dict(
                        kind='finding',
                        text=f'{params["tfidf_mode"]} / {params["max_length"]}',
                        citations=['c1'],
                        comparisons=[],
                    )
                ],
            )
        )

    model = SimpleNamespace(complete=complete)
    result = scientific_dialogue.answer(
        sessions, 's', continuation, model, evidence_targets=('current',), question=current.utterance
    )
    assert result.text == 'local / 8192' and prompts[0]['question'] == current.utterance
    assert prompts[0]['conversation'] == [] and old.utterance not in json.dumps(prompts[0])
    followup = replace(continuation, turn_id='read', admitted=dict(focus='method', predecessor=old.turn_id), utterance='What changed from my earlier request?')
    rows.append(followup)
    scientific_dialogue.answer(sessions, 's', followup, model)
    assert prompts[1]['conversation'] == [
        dict(researcher=old.utterance, selected_predecessor=True),
        dict(researcher=continuation.utterance),
    ]
    assert prompts[1]['question'] == followup.utterance


def test_partial_correction_keeps_registry_grounded_sibling_operands(monkeypatch):
    tool = 'simulate_ccre_knockout'
    text = 'Use Query type "synthetic", batch_size=4, max_length=512 and a few random controls.'
    # The wrong proposed literal can be repaired from one exact offered choice in the quote.
    # The qualitative repeat count still needs a deterministic answer.
    declarations = [
        dict(
            tool=tool,
            argument='query_kind',
            value='synthetic',
            literal='synthesized',
            evidence='Query type "synthetic"',
        ),
        dict(tool=tool, argument='batch_size', literal='four', evidence='batch_size=4'),
        dict(tool=tool, argument='max_length', literal='512', evidence='max_length=512'),
        dict(tool=tool, argument='random_repeats', literal='3', evidence='a few random controls'),
    ]
    from agent.application.turn_decisions import parse_decision, DeclarationGroundingError
    import pytest
    registry = build_default_tool_registry()
    def parse(rows):
        raw = json.dumps(dict(turn_schema_version=1,
            decision=dict(kind='set_arguments', task_id='task', step_id='simulation', arguments=rows)))
        return parse_decision(raw, utterance=text, registry=registry)
    with pytest.raises(DeclarationGroundingError) as failure:
        parse(declarations)
    assert any('random_repeats' in str(item) for item in failure.value.parameters)
    accepted = parse(declarations[:-1])
    values = literal_values(registry, text, {}, accepted.arguments)
    assert values == dict(query_kind='synthetic', batch_size=4, max_length=512)
