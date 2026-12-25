"""Candidate designation changes task coverage, never source or owner authority."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from agent.application.local_resources import LocalResourceAdmission, ResourceAdmissionError
from agent.application.turn_decisions import parse_decision
from test_multi_input_group_contract import selection, submission
@pytest.mark.parametrize('flag', [None, 1, 'true'])
def test_candidate_designation_is_closed_and_cannot_be_truthy_coerced(selection, flag):
    owner, records, original = selection
    with pytest.raises(ResourceAdmissionError):
        replace(original, attachment_candidates=flag)
