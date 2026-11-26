"""Read local native membership and interpret exact B-Q3-70 comparisons."""
from itertools import combinations

import h5py
from anndata.io import read_elem

from agent.orchestration.prior_outputs import validate_binding
from agent.schemas.orchestration import _serialize
from agent.schemas.verification_authority import AuthorityError
from agent.tools._file_identity import snapshots, unchanged
from .cell_result import grouping_key

LOCAL_METHODS = ('snapatac2.pp.select_features', 'snapatac2.tl.spectral',
                 'snapatac2.pp.knn', 'snapatac2.tl.leiden')
Q3_THRESHOLD = 0.70


def _read(binding, store, registry):
    step = validate_binding(binding, store=store, registry=registry, integrity=True)
    return step, _serialize(step.result)


def _metadata(native, *slots):
    before = snapshots([native['matrix_path']])
    with h5py.File(native['matrix_path'], 'r') as handle:
        values = [read_elem(handle[slot]) for slot in slots]
    unchanged(before)
    return values


def projected_membership(local, parent_positions, parent_cells):
    """Read the compact accepted parent-local result."""
    operations = local['scientific_operations']
    if [op['function_name'] for op in operations] != list(LOCAL_METHODS):
        raise AuthorityError('Local subdivision differs from the four native operations')
    for op, slot in zip(operations[:3], ('var.selected', 'obsm.X_spectral', 'obsp.distances'), strict=True):
        if slot not in op['result_slots']:
            raise AuthorityError('Local native operation did not write its required result slot')
    selection = operations[0]['parameters']['cell_subset']
    if (not selection or selection['cell_ids'] != parent_cells or selection['position_axis'] != 'obs'
            or selection['positions'] != parent_positions):
        raise AuthorityError('Local selection must identify the exact ordered parent cells')
    final = operations[-1]
    column = grouping_key('snapatac2', 'tl.leiden', final['parameters']['kwargs'])
    if 'obs.' + column not in final['result_slots']:
        raise AuthorityError('Local Leiden returned no newly written grouping')
    obs, = _metadata({'matrix_path': local['local_evidence_path']}, 'obs')
    if obs.index.tolist() != parent_cells or obs[column].isna().any():
        raise AuthorityError('Local Leiden differs from the ordered parent cell axis')
    children, unassigned = {}, []
    for i, label in enumerate(obs[column]):
        if label == '-1':
            unassigned.append(i)
        else:
            children.setdefault(label, []).append(i)
    if len(children) == 1 and not unassigned:
        children.clear()
    return selection, column, children, unassigned


def sibling_comparisons(children, scores, check_cancelled):
    """A qualifying comparison supports both siblings using original D0 leaders."""
    comparisons, retained = [], set()
    for x, y in combinations(children, 2):
        check_cancelled()
        a, b = (child['annotation']['decision']['original'] for child in (x, y))
        left = right = q3 = None
        if a and b and a['id'] != b['id']:
            left = scores.preferences(x['positions'], a['id'], b['id'])
            right = scores.preferences(y['positions'], b['id'], a['id'])
            q3 = min(left['support'], right['support'])
        qualifies = q3 is not None and q3 >= Q3_THRESHOLD
        if qualifies:
            retained.update((x['cluster'], y['cluster']))
        comparisons.append(dict(x=x['cluster'], y=y['cluster'], x_original=a, y_original=b,
                                x_direction=left, y_direction=right, q3=q3, qualifies=qualifies))
    return comparisons, retained


def subdivision_outcome(children, residual, retained):
    if not children:
        return 'no_candidate_subdivision'
    if not retained:
        return 'no_supported_subdivision'
    return 'partial_supported_subdivision' if residual else 'supported_subdivision'
