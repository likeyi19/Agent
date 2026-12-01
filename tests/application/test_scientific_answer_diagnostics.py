"""Private R5 observations identify bounded material without retaining its text."""
import hashlib
import json
import logging
from types import SimpleNamespace

import pytest

from agent.application import scientific_dialogue as dialogue


PREFIX = 'Scientific answer diagnostic: '
PRIVATE = '/private/patient-input.h5ad API_SECRET sensitive scientific conclusion'


def record(caplog):
    rows = [entry for entry in caplog.records
            if entry.getMessage().startswith(PREFIX)]
    assert len(rows) == 1
    return rows[0], json.loads(rows[0].getMessage()[len(PREFIX):].partition(' ')[2])


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False).encode()


def test_answer_diagnostic_has_private_correlation_and_exact_fingerprints(caplog):
    context = ('c408ef11-a77b-4a7a-b91c-7fa1d1f255b7', PRIVATE)
    candidate = dict(support='supported', paragraphs=[dict(text=PRIVATE)])
    evidence = dict(claims=[dict(value=PRIVATE)], scope='accepted_summary')
    dialogue._diagnose('evidence_binding', 'invalid_reference',
        context=context, candidate=candidate, evidence=evidence)
    entry, row = record(caplog)
    assert entry.scientific_answer_stage == 'evidence_binding'
    assert entry.scientific_answer_reason == 'invalid_reference'
    assert row['stage'] == 'evidence_binding' and row['reason'] == 'invalid_reference'
    for key, value in zip(('session_id', 'turn_id'), context):
        assert row[key + '_sha256'] == hashlib.sha256(value.encode()).hexdigest()
        assert value not in caplog.text
    for key, value in (('candidate', candidate), ('evidence', evidence)):
        assert row[key + '_sha256'] == hashlib.sha256(encoded(value)).hexdigest()
        assert row[key + '_bytes'] == len(encoded(value))
    assert type(row['process']) is int and type(row['thread']) is int
    assert PRIVATE not in caplog.text and 'private_reason' not in caplog.text
    assert not entry.exc_info


def test_answer_fingerprints_use_canonical_json(caplog):
    dialogue._diagnose('evidence_binding', 'invalid_reference',
                      candidate=dict(z=1, a='λ'), evidence=dict(z=2, a='μ'))
    _, first = record(caplog)
    caplog.clear()
    dialogue._diagnose('evidence_binding', 'invalid_reference',
                      candidate=dict(a='λ', z=1), evidence=dict(a='μ', z=2))
    _, second = record(caplog)
    assert first == second


def test_unknown_diagnostic_codes_are_never_logged_as_text(caplog):
    dialogue._diagnose(PRIVATE, PRIVATE, context=[PRIVATE, 't' * 4097])
    entry, row = record(caplog)
    assert row['stage'] == entry.scientific_answer_stage == 'diagnostic'
    assert row['reason'] == entry.scientific_answer_reason == 'unclassified_failure'
    assert row['session_id_sha256'] == hashlib.sha256(PRIVATE.encode()).hexdigest()
    assert 'turn_id_sha256' not in row and PRIVATE not in caplog.text


def test_oversized_or_non_json_details_are_omitted_without_truncated_fingerprints(caplog):
    dialogue._diagnose('response_schema', 'malformed_provider_output',
        candidate=dict(text='x' * 16385), evidence=dict(text='y' * (dialogue.MAX_TARGET_CONTEXT_BYTES + 1)))
    _, row = record(caplog)
    assert not any(key.startswith(('candidate_', 'evidence_')) for key in row)
    caplog.clear()
    dialogue._diagnose('parsing', 'malformed_provider_output',
        candidate=PRIVATE, evidence=dict(invalid=float('nan')))
    _, row = record(caplog)
    assert not any(key.startswith(('candidate_', 'evidence_')) for key in row)
    assert PRIVATE not in caplog.text


@pytest.mark.parametrize('failure', ['threshold', 'emit'])
def test_diagnostic_logger_failure_cannot_change_answer_behavior(monkeypatch, failure):
    class BrokenLogger:
        def isEnabledFor(self, level):
            assert level == logging.WARNING
            if failure == 'threshold':
                raise RuntimeError(PRIVATE)
            return True

        def warning(self, *args, **kwargs):
            raise RuntimeError(PRIVATE)

    monkeypatch.setattr(dialogue, 'logging', SimpleNamespace(
        getLogger=lambda name: BrokenLogger(), WARNING=logging.WARNING))
    assert dialogue._diagnose('provider', 'provider_failure', candidate=dict(text=PRIVATE)) is None
