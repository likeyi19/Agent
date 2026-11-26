"""B-Q3-70 uses all sibling pairs and all cells in each denominator."""
from types import SimpleNamespace

import numpy as np
from scipy import sparse

from agent.tools.analysis.local_subdivision import sibling_comparisons, subdivision_outcome
from agent.tools.analysis.unified_annotation import Activity, DatasetScores


def test_boundary_same_identity_unresolved_and_partial_residual():
    scorer = DatasetScores.__new__(DatasetScores)
    # A and A2 prefer A over B by 7/10. B prefers B over A by 7/10.
    # Ties stay in the denominator and support neither candidate.
    cell_scores = ([[1, 0]]*7 + [[0, 0]]*3 + [[0, 1]]*7 + [[0, 0]]*3
                   + [[1, 0]]*9 + [[0, 1]] + [[0, 0]]*10)
    matrix = sparse.csr_matrix(cell_scores, dtype=float)
    scorer.activity = Activity(matrix, np.zeros(2), np.ones(40), (0, 1))
    scorer.candidate_indexes = {'A': 0, 'B': 1}
    scorer.coefficients = sparse.eye(2, format='csr')
    groups = []
    for i, (label, leader) in enumerate((('a', 'A'), ('b', 'B'), ('a2', 'A'), ('missing', None))):
        groups.append(dict(cluster=label, positions=list(range(i*10, (i+1)*10)),
            annotation=dict(decision=dict(original=dict(id=leader) if leader else None,
                                          final=dict(id='common') if leader else None))))
    pairs, retained = sibling_comparisons(groups, scorer, lambda: None)
    assert retained == {'a', 'a2', 'b'} and len(pairs) == 6
    first = pairs[0]
    assert first['q3'] == .70 and first['qualifies']
    assert first['x_direction'] == dict(support=.7, support_n=7, ties=3, opposite_n=0)
    assert first['y_direction'] == first['x_direction']
    assert pairs[1]['q3'] is None and pairs[2]['q3'] is None
    assert subdivision_outcome(groups, range(30,40), retained) == 'partial_supported_subdivision'


def test_no_qualifying_pair_keeps_entire_parent():
    counts = dict(support=.69, support_n=69, ties=31, opposite_n=0)
    scorer = SimpleNamespace(preferences=lambda *args: counts)
    children = [dict(cluster=k, positions=list(range(100)), annotation=dict(decision=dict(original=dict(id=k))))
                for k in ('a', 'b')]
    pairs, retained = sibling_comparisons(children, scorer, lambda: None)
    assert pairs[0]['q3'] == .69 and not retained
    assert subdivision_outcome(children, range(200), retained) == 'no_supported_subdivision'
