from decimal import Decimal
from itertools import permutations

import pytest

from agent.tools.analysis.identity_decision import Candidate, Mapping, Ontology, decide


TERMS = dict.fromkeys(('root', 'family', 'a', 'b', 'c', 'other'))
GRAPH = Ontology(TERMS, [('a', 'family'), ('b', 'family'), ('c', 'family'),
                         ('family', 'root'), ('other', 'root')])
MAPPINGS = {name: Mapping(name, name, 'equivalent') for name in TERMS}
MAPPINGS['broad'] = Mapping('broad', 'family', 'broader')
MAPPINGS['none'] = Mapping('none', '', 'unmapped')


def candidate(name, value, rank):
    return Candidate(name, Decimal(value), rank)


@pytest.mark.parametrize('score,reason', [
    ('0', 'non_positive_maximum'), ('-1', 'non_positive_maximum')])
def test_non_positive_scores_remain_unknown(score, reason):
    result = decide([candidate('a', score, 1)], MAPPINGS, GRAPH)
    assert result.reason == reason and result.final is None


def test_empty_and_leading_tie_remain_unknown():
    assert decide([], MAPPINGS, GRAPH).reason == 'no_scoreable_candidate'
    tied = [candidate('b', '.9999999999999', 1), candidate('a', '1', 1)]
    result = decide(tied, MAPPINGS, GRAPH)
    assert result.reason == 'unresolved_leading_tie' and result.leaders == ('a', 'b')
    assert result.original is None and result.final is None


def test_inclusive_gap_and_most_specific_supported_ancestor():
    items = [candidate('a', '2', 1), candidate('b', '1.9', 2), candidate('broad', '1.8', 3),
             candidate('family', '1.2', 4), candidate('root', '1', 5)]
    for ordered in permutations(items):
        result = decide(ordered, MAPPINGS, GRAPH)
        assert result.reason == 'broadened' and result.original == items[0]
        assert result.final == items[3] and result.selected.competitor == items[1]
        assert result.selected.common == ('family',)
        assert GRAPH.path('a', 'root') == ('a', 'family', 'root')
    items[1] = candidate('b', '1.8999999999999', 2)
    assert decide(items, MAPPINGS, GRAPH).final == items[0]


def test_equivalent_parent_and_top_five_are_required():
    leader, other = candidate('a', '2', 1), candidate('b', '1.95', 2)
    items = [leader, other, candidate('broad', '1.8', 3), candidate('family', '1', 6)]
    assert decide(items, MAPPINGS, GRAPH).final == leader
    items[2] = candidate('root', '1.8', 3)
    assert decide(items, MAPPINGS, GRAPH).final == items[2]
    items[1] = candidate('none', '1.95', 2)
    assert decide(items, MAPPINGS, GRAPH).pairs[0].reason == 'missing_mapping'


def test_broader_anchor_can_be_a_competitor_but_not_equivalent_parent():
    mappings = dict(MAPPINGS, b=Mapping('b', 'b', 'broader'))
    items = [candidate('a', '2', 1), candidate('b', '1.95', 2), candidate('family', '1.5', 3)]
    assert decide(items, mappings, GRAPH).final == items[2]
