"""Final hierarchical H5AD owner using the existing NativePublication lifecycle.

Copies the original encoded scientific slots. Only new observation columns and
one descriptive uns field are written; neither is independent execution authority.
"""
import os
from copy import deepcopy
from pathlib import Path
import shutil
import tempfile

import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem, write_elem

from agent.schemas.orchestration import _serialize
from agent.schemas.verification_authority import AuthorityError, digest
from agent.tools._cancellation import cancellation_checkpoint
from agent.tools._file_identity import pins as file_pins, read_json
from agent.tools.data.authority_context import current
from agent.tools.data.scatac_matrix_contract import canonical
from .native_publication import NativePublication
from . import unified_annotation as identity
from .sequence_prediction import arguments as path_arguments, library, read, write

TOOL = 'annotate_scATAC_cell_types'
KIND = 'hierarchical_annotation'
FILES = ('annotated.h5ad', 'hierarchy.json', 'annotations.json', 'subdivisions.json')
UNS = 'agent_hierarchical_annotation'
RESULT_FIELDS = dict(status=(str,), contract_version=(str,), n_cells=(int,), n_branches=(int,),
    maximum_levels=(int,), levels_reached=(int,), terminal_populations=(int,),
    population_summary=(list,), inherited_label_cells=(int,), branch_summary=(list,), branches_omitted=(int,), limitations=(str,),
    **{name + suffix: (str,) for name in ('manifest','annotated_h5ad','hierarchy','annotations','subdivisions')
       for suffix in ('_path','_sha256')})


# Marker tables retain every tested gene in every accepted round. These
# scientific sidecars can exceed the generic small-metadata reader's 64 MiB.
EVIDENCE_MAX_BYTES = 512 * 1024**2
MARKER_COLUMNS = ('feature', 'identity', 'exclusion_reason', 'score', 'pvalue',
                  'pvalue_adj', 'positive', 'detection_fractions')
def _statistical_records(table, columns=None):
    if columns is None and isinstance(table, dict):
        columns = table.get('columns')
    if (not isinstance(table, dict) or set(table) != {'columns', 'rows'}
            or not isinstance(columns, (tuple, list)) or len(set(columns)) != len(columns)
            or table['columns'] != list(columns) or not isinstance(table['rows'], list)
            or any(not isinstance(row, list) or len(row) != len(columns) for row in table['rows'])):
        raise AuthorityError('Invalid annotation statistical table')
    return [dict(zip(columns, row)) for row in table['rows']]


def annotation_records(annotations):
    """Read current column tables and the preserved accepted v1 row evidence."""
    if annotations.get('schema') == 'annotation-evidence.v1':
        backgrounds = annotations['shared_backgrounds']
        restored = {}
        for key, row in annotations['rounds'].items():
            index = row['background']
            if type(index) is not int or not 0 <= index < len(backgrounds):
                raise AuthorityError('Invalid annotation background index')
            restored[key] = dict(deepcopy(backgrounds[index]), **{k: v for k, v in row.items() if k != 'background'})
        annotations = restored
    rounds = {}
    for key, value in annotations.items():
        if not isinstance(value, dict) or value.get('schema') != 'marker-candidates.v2':
            rounds[key] = value  # Historical accepted row representation.
            continue
        clusters = []
        for cluster in value['clusters']:
            table = cluster['markers']
            clusters.append(dict(cluster, markers=_statistical_records(table, MARKER_COLUMNS)))
        rounds[key] = dict(value, schema='marker-candidates.v1', clusters=clusters)
    return rounds


def _native_parameters(native, *, encode):
    """Keep repeated explicit arrays once in this native record's kwargs.

    Effective parameters name the inherited arrays and retain their other
    values directly. Both requested and effective values remain in this record.
    """
    parameters = native.get('parameters', {})
    effective = parameters.get('effective_native_parameters', {})
    kwargs = parameters.get('kwargs', {})
    if encode:
        shared = [key for key, value in effective.items()
                  if isinstance(value, list) and key in kwargs and canonical(value) == canonical(kwargs[key])]
        if not shared:
            return native
        effective = dict(schema='effective-parameters.from-kwargs.v1', from_kwargs=shared,
                         values={k: v for k, v in effective.items() if k not in shared})
    elif effective.get('schema') == 'effective-parameters.from-kwargs.v1':
        effective = dict(effective['values'], **{k: deepcopy(kwargs[k]) for k in effective['from_kwargs']})
    else:
        return native
    return dict(native, parameters=dict(parameters, effective_native_parameters=effective))


def scientific_evidence(value, name, *, encode=False):
    """The annotation owner's three self-contained sidecar representations."""
    if name == 'annotations.json':
        if encode:
            if 'initial' not in value or any(v.get('schema') != identity.EVIDENCE for v in value.values()):
                raise AuthorityError('New annotations require S0-M4 and D3 evidence in every round')
            return value
        return annotation_records(value)
    def native(row):
        if 'native_result' not in row:
            return row
        result = _native_parameters(row['native_result'], encode=encode)
        if 'scientific_operations' in result:
            result = dict(result, scientific_operations=[
                _native_parameters(op, encode=encode) for op in result['scientific_operations']])
        return dict(row, native_result=result)
    if name == 'hierarchy.json':
        updates = {}
        if 'input_results' in value:
            updates['input_results'] = [_native_parameters(r, encode=encode) for r in value['input_results']]
        if 'operations' in value:
            updates['operations'] = [native(r) for r in value['operations']]
        return dict(value, **updates)
    if encode or all(v.get('schema') in ('b-q3-70.v1', 'b-q3-70.v2') for v in value.values()):
        return value
    decisions = {}
    for key, decision in value.items():
        if not isinstance(decision, dict) or 'children' not in decision:
            decisions[key] = decision
            continue
        children = []
        for child in decision['children']:
            if 'differential' in child:
                differential = native(child['differential'])
                rows = differential['rows']
                rows = _statistical_records(rows) if isinstance(rows, dict) else rows
                child = dict(child, differential=dict(differential, rows=rows))
            children.append(child)
        decisions[key] = dict(decision, parent=native(decision['parent']),
            local_steps=[native(r) for r in decision['local_steps']], children=children)
    return decisions


def read_evidence(path, sha):
    """Read one pinned hierarchical sidecar under its explicit storage bound."""
    if Path(path).name not in FILES[1:]:
        raise ValueError('Select a hierarchical annotation evidence sidecar')
    value = read_json(path, sha, limit=EVIDENCE_MAX_BYTES)
    return scientific_evidence(value, Path(path).name)


def annotation_column(name):
    return name in {'cell_type_final','annotation_status','annotation_branch_id','annotation_depth','annotation_resolution','annotation_relation','cell_type_observed','cell_ontology_id','agcell_id','cell_ontology_mapping'} or name.startswith(('cell_type_level_', 'annotation_branch_level_'))



def arguments(values):
    return path_arguments(_serialize(values))


def observation_columns(obs, hierarchy):
    """Validate conservation and project labels separately from branch identity."""
    if hierarchy['completion'] != 'complete':
        raise AuthorityError('Partial annotation cannot be published as complete')
    maximum = hierarchy['maximum_levels']
    if type(maximum) is not int or maximum < 1:
        raise AuthorityError('Invalid maximum-level budget')
    columns = {}
    for level in range(1, maximum + 1):
        columns['cell_type_level_' + str(level)] = [None] * len(obs)
        columns['annotation_branch_level_' + str(level)] = [None] * len(obs)
    columns.update(cell_type_final=[None] * len(obs), annotation_status=[None] * len(obs),
        annotation_branch_id=[None] * len(obs), annotation_depth=[0] * len(obs))
    if 'identity_reference' in hierarchy or 'marker_reference' in hierarchy:
        for key in ('annotation_resolution', 'annotation_relation', 'cell_type_observed', 'cell_ontology_id'):
            columns[key] = [None] * len(obs)
    if 'marker_reference' in hierarchy:
        columns.update(agcell_id=[None] * len(obs), cell_ontology_mapping=[None] * len(obs))
    rows = hierarchy['branches']
    by_id = {r['branch_id']: r for r in rows}
    if len(by_id) != len(rows):
        raise AuthorityError('Duplicate global branch identity')
    roots, leaves = [], []
    seen = set()
    for row in rows:
        branch, level, positions = row['branch_id'], row['level'], row['positions']
        from .iterative_annotation import branch_id
        if branch != branch_id(row['parent'], row['cluster']):
            raise AuthorityError('Branch identity differs from its exact parent and native group')
        if (type(level) is not int or not 1 <= level <= maximum or not positions
                or len(set(positions)) != len(positions) or row['n_cells'] != len(positions)
                or any(type(i) is not int or not 0 <= i < len(obs) for i in positions)):
            raise AuthorityError('Invalid branch membership or depth')
        if row['parent'] is None:
            if level != 1:
                raise AuthorityError('Initial annotation must be level 1')
            roots.extend(positions)
        else:
            parent = by_id.get(row['parent'])
            if parent is None or row['parent'] not in seen or level != parent['level'] + 1 or not set(positions) <= set(parent['positions']):
                raise AuthorityError('Branch has invalid accepted parent membership')
        children = [r for r in rows if r['parent'] == branch]
        partition = [i for child in children for i in child['positions']] + row['residual_positions']
        if sorted(partition) != sorted(positions):
            raise AuthorityError('Children and residual lose or duplicate parent cells')
        stop = row['stopping_reason']
        if stop not in {'native_unassigned', 'maximum_levels',
                        'peak_space_unavailable', 'no_candidate_subdivision', 'no_supported_subdivision',
                        'partial_supported_subdivision', 'supported_subdivision'}:
            raise AuthorityError('Incomplete or failed branch cannot become a biological stop')
        if stop == 'maximum_levels' and level != maximum:
            raise AuthorityError('Budget stop differs from configured maximum')
        if bool(children) != (stop in {'partial_supported_subdivision', 'supported_subdivision'}):
            raise AuthorityError('Subdivision stop differs from retained branches')
        if children and (bool(row['residual_positions']) != (stop == 'partial_supported_subdivision')):
            raise AuthorityError('Partial subdivision differs from residual membership')
        annotation = row['annotation']
        label, status = None, 'unassigned' if row['cluster'] == '-1' else 'insufficient_evidence'
        if annotation is not None:
            status = annotation['status']
            if status not in {'assigned', 'ambiguous', 'unresolved', 'insufficient_evidence'}:
                raise AuthorityError('Unknown annotation evidence status')
            if status == 'assigned':
                if len(annotation['preferred']) != 1:
                    raise AuthorityError('Assigned annotation requires a unique preferred candidate')
                label = annotation['preferred'][0]['cell_name']
        for i in positions:
            columns['cell_type_level_' + str(level)][i] = label
            columns['annotation_branch_level_' + str(level)][i] = branch
            if 'reportable' in row:
                final = row['reportable']
                columns['cell_type_final'][i] = final['label']
                columns['cell_ontology_id'][i] = final['concept'] or None
                columns['cell_type_observed'][i] = label
                columns['annotation_resolution'][i] = annotation['resolution'] if annotation else 'unassigned'
                columns['annotation_relation'][i] = final['relation']
                if 'marker_reference' in hierarchy:
                    columns['agcell_id'][i] = final['identity']
                    columns['cell_ontology_mapping'][i] = final['mapping']
            elif label is not None:
                columns['cell_type_final'][i] = label
            columns['annotation_status'][i] = status
            columns['annotation_branch_id'][i] = branch
            columns['annotation_depth'][i] = level
        leaves.extend(row['residual_positions'])
        seen.add(branch)
    if sorted(roots) != list(range(len(obs))) or sorted(leaves) != list(range(len(obs))):
        raise AuthorityError('Hierarchy does not preserve every original observation exactly once')
    overlap = set(columns) & set(obs.columns)
    if overlap:
        raise AuthorityError('Original observation columns collide with annotation outputs: ' + ', '.join(sorted(overlap)))
    return pd.DataFrame({key: value if key == 'annotation_depth' else pd.Categorical(value)
                         for key, value in columns.items()}, index=obs.index)


def _equal_node(left, right):
    """Bounded encoded-slot comparison; never densify the peak matrix."""
    if set(left.attrs) != set(right.attrs):
        return False
    if any(not np.array_equal(left.attrs[k], right.attrs[k]) for k in left.attrs):
        return False
    if isinstance(left, h5py.Group):
        return (isinstance(right, h5py.Group) and set(left) == set(right)
                and all(_equal_node(left[k], right[k]) for k in left))
    if not isinstance(right, h5py.Dataset) or left.shape != right.shape or left.dtype != right.dtype:
        return False
    if not left.shape:
        return np.array_equal(left[()], right[()], equal_nan=left.dtype.kind in 'fc')
    width = max(1, 1024 * 1024 // max(1, left.dtype.itemsize * int(np.prod(left.shape[1:]))))
    for start in range(0, left.shape[0], width):
        cancellation_checkpoint()
        if not np.array_equal(left[start:start+width], right[start:start+width], equal_nan=left.dtype.kind in 'fc'):
            return False
    return True


def portable_hierarchy(hierarchy):
    """Ordinary AnnData metadata; full scientific evidence stays in pinned sidecars."""
    rows = hierarchy['branches']
    branches = pd.DataFrame(dict(
        parent_branch_id=[row['parent'] or '' for row in rows],
        level=np.asarray([row['level'] for row in rows], dtype=np.int64),
        n_cells=np.asarray([row['n_cells'] for row in rows], dtype=np.int64),
        n_residual_cells=np.asarray([len(row['residual_positions']) for row in rows], dtype=np.int64),
        stopping_reason=[row['stopping_reason'] for row in rows]),
        index=pd.Index([row['branch_id'] for row in rows], name='branch_id'))
    return dict(maximum_levels=hierarchy['maximum_levels'], branches=branches,
                evidence_files=dict(hierarchy='hierarchy.json', annotations='annotations.json',
                                    subdivisions='subdivisions.json'))


def verify_h5ad(path, hierarchy):
    with h5py.File(hierarchy['source']['path'], 'r') as source, h5py.File(path, 'r') as output:
        original, obs = read_elem(source['obs']), read_elem(output['obs'])
        expected = observation_columns(original, hierarchy)
        if (not obs.index.equals(original.index) or list(obs.columns) != [*original.columns, *expected.columns]
                or not obs[list(original.columns)].equals(original) or not obs[list(expected.columns)].equals(expected)):
            raise AuthorityError('Hierarchical observation annotations or original cell axis changed')
        if set(source) != set(output) or any(not _equal_node(source[k], output[k]) for k in source if k not in {'obs', 'uns'}):
            raise AuthorityError('Hierarchical publication changed original scientific slots')
        if set(output['uns']) != set(source['uns']) | {UNS}:
            raise AuthorityError('Hierarchical publication changed original uns membership')
        if any(not _equal_node(source['uns'][k], output['uns'][k]) for k in source['uns']):
            raise AuthorityError('Hierarchical publication changed original scientific metadata')
        portable = read_elem(output['uns'][UNS])
        expected_portable = portable_hierarchy(hierarchy)
        if (not isinstance(portable, dict) or set(portable) != set(expected_portable)
                or not isinstance(portable['branches'], pd.DataFrame)
                or not portable['branches'].equals(expected_portable['branches'])
                or any(portable[key] != expected_portable[key] for key in expected_portable if key != 'branches')):
            raise AuthorityError('Portable hierarchy differs from its verified metadata')


class HierarchicalPublication(NativePublication):
    def verify_publication(self, path, *, expected_sha256):
        result = super().verify_publication(path, expected_sha256=expected_sha256)
        hierarchy = read_evidence(result['hierarchy_path'], result['hierarchy_sha256'])
        annotations = read_evidence(result['annotations_path'], result['annotations_sha256'])
        subdivisions = read_evidence(result['subdivisions_path'], result['subdivisions_sha256'])
        with h5py.File(hierarchy['source']['path'], 'r') as source:
            obs = read_elem(source['obs'])
        if (result['n_cells'] != len(obs) or result['n_branches'] != len(hierarchy['branches'])
                or result['maximum_levels'] != hierarchy['maximum_levels']
                or any(_serialize(result[k]) != v for k,v in summary(hierarchy).items())):
            raise AuthorityError('Publication summary differs from the complete hierarchy')
        grouping = hierarchy['grouping']
        manifest, _ = self.load(path, expected_sha256)
        if grouping.get('origin') == 'user_supplied':
            if grouping['source'] != hierarchy['source'] or manifest['arguments'].get('group_column') != grouping['groupby']:
                raise AuthorityError('Supplied grouping differs from the original source selection')
            for row in hierarchy['branches']:
                if row['parent'] is None and (row['grouping_binding'] is not None or
                        row['positions'] != [i for i, label in enumerate(obs[grouping['groupby']]) if label == row['cluster']]):
                    raise AuthorityError('Initial branch differs from the supplied observation grouping')
        if manifest['profile'] == self.profile:
            verify_identity_evidence(manifest, obs, hierarchy, annotations, subdivisions)
        verify_h5ad(result['annotated_h5ad_path'], hierarchy)
        return result


def verify_marker_reference(manifest, reference):
    """Match the scientific evidence to the immutable ID prepared for this Run."""
    from agent.application.shared_resources import ScientificResourceLibrary
    from agent.tools._native_process import NativeExecutionError

    args = manifest['arguments']
    try:
        resource_id = args['marker_reference_id']
        if 'descriptor' in reference:
            entry = reference['descriptor']
        else:
            # Phase 8B sidecars predate embedded descriptors. Resolve their
            # immutable ID directly, independently of the deployment default.
            entry = identity.installed(library(), resource_id, use_default=False)
        ScientificResourceLibrary.validate_descriptor(entry)
        pins = identity.pinned_files(entry)
        resource = entry['resource']
        sources = {row['path']: row for row in manifest['sources']}
        matches = (entry['kind'] == identity.KIND
            and entry['id'] == resource_id == reference['id']
            and entry['version'] == reference['version']
            and reference['species'] == args['species']
            and reference['tissue'] == (args.get('tissue') or identity.ALL)
            and reference.get('tissue_context') == args.get('tissue_context')
            and all(reference[key] == value for key, value in resource.items())
            and all(sources.get(pin['path']) == pin for pin in pins))
    except (OSError, ValueError, KeyError, TypeError, NativeExecutionError) as exc:
        raise AuthorityError('Invalid bound marker resource descriptor') from exc
    if not matches:
        raise AuthorityError('Marker resource differs from the exact prepared scope')


def verify_identity_evidence(manifest, obs, hierarchy, annotations, subdivisions):
    """Check the produced evidence joins and every recorded retention decision."""
    from itertools import combinations
    from .local_subdivision import LOCAL_METHODS, Q3_THRESHOLD, subdivision_outcome
    verify_marker_reference(manifest, hierarchy['marker_reference'])
    branches = {row['branch_id']: row for row in hierarchy['branches']}
    rows_by_parent = {}
    for branch in branches.values():
        rows_by_parent.setdefault(branch['parent'], {})[branch['cluster']] = branch
    operations = {}
    for row in hierarchy['operations']:
        operations.setdefault(row['branch_id'], []).append(row)
    if set(annotations) != {'initial', *subdivisions} or set(subdivisions) != set(operations) - {'initial'}:
        raise AuthorityError('Native operations and annotation rounds differ')
    projection = annotations['initial']['projection']
    scores = {key for key, norm in zip(projection['candidate_ids'], projection['candidate_norms'], strict=True) if norm > 0}
    for round_id, evidence in annotations.items():
        if evidence['schema'] != identity.EVIDENCE:
            raise AuthorityError('Invalid annotation round schema')
        rows = {row['cluster']: row for row in evidence['clusters']}
        parent = None if round_id == 'initial' else branches[round_id]
        actual = rows_by_parent.get(None if parent is None else round_id, {})
        positions = ({key: r['positions'] for key, r in actual.items() if key != '-1'} if parent is None
                     else verify_subdivision(subdivisions[round_id], rows, parent, actual, operations[round_id], obs,
                                             hierarchy['source']['sha256'], LOCAL_METHODS, Q3_THRESHOLD,
                                             subdivision_outcome, combinations))
        if set(rows) != set(positions) or len(rows) != len(evidence['clusters']):
            raise AuthorityError('Ranking evidence differs from candidate memberships')
        for label, row in rows.items():
            members = positions[label]
            ranking = row['ranking']
            ranked_ids = [r[0] for r in ranking]
            ranks, order = identity.rank_scores([r[2] for r in ranking], ranked_ids)
            decision = row['decision']
            leaders = [ranked_ids[i] for i in order if ranks[i] == 1]
            original = decision['original']
            if (row['member_sha256'] != digest(obs.index[members].tolist()) or row['n'] != len(members)
                    or set(ranked_ids) != scores or len(ranking) != len(scores)
                    or order != list(range(len(ranking))) or ranks.tolist() != [r[1] for r in ranking]
                    or decision['leaders'] != leaders
                    or bool(original) != (len(leaders) == 1 and ranking[0][2] > 0)
                    or original and [original['id'], original['rank'], original['score']] != ranking[0]):
                raise AuthorityError('Identity ranking differs from its exact membership or original leader')
            final = decision['final']
            selected = decision.get('selected')
            if (selected is None and final != original or selected is not None and
                    (final != selected['ancestor'] or [final['id'], final['rank'], final['score']] not in ranking
                     or selected not in decision['pairs'] or not 1 < selected['competitor']['rank'] <= 5
                     or not 0 <= float(selected['relative_gap']) <= .05)):
                raise AuthorityError('Invalid D3 reporting evidence')
        for label, branch in actual.items():
            row = rows.get(label)
            annotation = identity.branch_annotation(row) if row else None
            if (branch['annotation'] != annotation or branch['annotation_round'] != round_id
                    or branch['reportable'] != identity.reportable_identity(annotation)):
                raise AuthorityError('Branch annotation differs from its D3 evidence')


def verify_subdivision(record, rows, parent, branches, operations, obs, original_sha256,
                       methods, threshold, outcome_for, combinations):
    selection = record['parent_membership']
    source = parent['positions']
    if selection.get('groupby') is None:
        exact_group = (parent['parent'] is None and selection['positions'] == source
                       and selection['source_sha256'] == original_sha256)
    else:
        exact_group = selection['groups'] == [parent['cluster']] and selection['complete_group_membership']
    if record['schema'] == 'b-q3-70.v2':
        from .local_subdivision import projected_membership
        if len(operations) != 1:
            raise AuthorityError('Subdivision must identify one exact parent execution unit')
        native = operations[0]['native_result']
        actual, _, candidates, unassigned = projected_membership(native, source, obs.index[source].tolist())
        exact_group = (actual == selection and actual['source_sha256'] == native['source_identity']['sha256']
            and candidates == {child['cluster']: child['local_positions'] for child in record['children']}
            and unassigned == record['unassigned_local_positions'])
    elif record['schema'] == 'b-q3-70.v1':
        exact_group = (exact_group and [r['native_result']['function_name'] for r in operations] == list(methods)
                       and operations[0]['native_result']['parameters']['cell_subset'] == selection)
    else:
        exact_group = False
    if (selection['cell_ids'] != obs.index[source].tolist() or not exact_group
            or [r['binding'] for r in operations] != record['local_steps']):
        raise AuthorityError('Subdivision differs from the accepted native parent operations')
    children = {r['cluster']: r for r in record['children']}
    local = [i for row in children.values() for i in row['local_positions']] + record['unassigned_local_positions']
    # A single unchanged population is represented as no candidate split.
    if (children or local) and len(local) != len(source):
        raise AuthorityError('Subdivision does not partition the exact parent cells')
    if local and sorted(local) != list(range(len(source))):
        raise AuthorityError('Subdivision repeats or substitutes local cells')
    positions = {key: [source[i] for i in row['local_positions']] for key, row in children.items()}
    retained = set()
    if len(record['comparisons']) != len(children) * (len(children) - 1) // 2:
        raise AuthorityError('Missing sibling comparisons')
    for (x, y), pair in zip(combinations(children, 2), record['comparisons'], strict=True):
        left, right = rows[x]['decision']['original'], rows[y]['decision']['original']
        if (pair['x'], pair['y'], pair['x_original'], pair['y_original']) != (x, y, left, right):
            raise AuthorityError('Sibling comparison differs from the original identities')
        first, second = pair['x_direction'], pair['y_direction']
        eligible = left and right and left['id'] != right['id']
        q3 = None
        if eligible:
            for key, direction in ((x, first), (y, second)):
                total = len(positions[key])
                counts = [direction[k] for k in ('support_n', 'ties', 'opposite_n')]
                if (any(type(n) is not int or n < 0 for n in counts)
                        or sum(counts) != total or direction['support'] != counts[0] / total):
                    raise AuthorityError('Invalid Q3 denominator or per-cell counts')
            q3 = min(first['support'], second['support'])
        elif first is not None or second is not None:
            raise AuthorityError('Ineligible sibling comparison cannot supply Q3')
        qualifies = q3 is not None and q3 >= threshold
        if q3 != pair['q3'] or qualifies != pair['qualifies']:
            raise AuthorityError('Invalid B-Q3-70 comparison conclusion')
        if qualifies:
            retained.update((x, y))
    if retained != set(branches) or retained != {key for key, row in children.items() if row['retained']}:
        raise AuthorityError('Retained branches differ from qualifying sibling comparisons')
    for key, row in branches.items():
        if row['positions'] != positions[key] or row['grouping_binding'] != record['local_steps'][-1]:
            raise AuthorityError('Retained branch differs from its accepted local membership')
    kept = {i for key in retained for i in positions[key]}
    residual = [i for i in source if i not in kept]
    outcome = outcome_for(children, residual, retained)
    if residual != parent['residual_positions'] or record['outcome'] != outcome or parent['stopping_reason'] != outcome:
        raise AuthorityError('Parent residual differs from its retained children')
    return positions


publication = HierarchicalPublication(tool=TOOL, kind=KIND, contract='hierarchical-annotation.v1',
    profile=digest(dict(contract='hierarchical-annotation.v1', science=identity.METHOD)),
    historical_profiles=(digest(dict(contract='hierarchical-annotation.v1', science='ICTA-2/3B/3C', levels=5)),
                         digest(dict(contract='hierarchical-annotation.v1', science='D-3B-3 V2 / ICTA-3C'))),
    verifier=dict(id='agent.hierarchical-annotation-completion', compatibility_version='1'), files=FILES,
    arguments=arguments, outputs=dict(annotated_h5ad='annotated.h5ad', hierarchy='hierarchy.json',
                                     annotations='annotations.json', subdivisions='subdivisions.json'))


def publish(args, execution_identity, hierarchy, annotations, subdivisions, *, resource_files):
    if 'marker_reference' not in hierarchy:
        raise AuthorityError('New publications require the unified marker reference')
    root = Path(args['output_dir'])
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError('Final annotation destination is not empty; no implicit retry')
    hierarchy = _serialize(hierarchy)
    sources = [hierarchy['source']['path'], *(r['path'] for r in resource_files), __file__,
               str(Path(__file__).with_name('iterative_annotation.py')),
               str(Path(__file__).with_name('unified_annotation.py')),
               str(Path(__file__).with_name('identity_decision.py')),
               str(Path(__file__).with_name('local_subdivision.py'))]
    expected = {r['path']: r for r in resource_files}
    for native in [*hierarchy['input_results'], *(op['native_result'] for op in hierarchy['operations'])]:
        manifest = read(native['manifest_path'], native['manifest_sha256'])
        receipt_pin = next(r for r in manifest['files'] if Path(r['path']).name == 'native-receipt.json')
        receipt = read(receipt_pin['path'], receipt_pin['sha256'])
        # The accepted child owns its producing software. Its exact receipt and
        # manifest retain those historical pins across native software updates.
        implementation = {r['path']: r for r in receipt['implementation']}
        scientific_files = manifest['files'] + [r for r in manifest['sources'] if r != implementation.get(r['path'])]
        sources.extend([native['manifest_path'], *(r['path'] for r in scientific_files)])
        expected.update({r['path']: r for r in scientific_files})
    pin_files = current().files if current() is not None else file_pins
    pins = pin_files(sources)
    if any(r['path'] in expected and r != expected[r['path']] for r in pins):
        raise AuthorityError('Accepted native evidence or resource bytes changed before final publication')
    if next(r for r in pins if r['path'] == hierarchy['source']['path']) != hierarchy['source']:
        raise AuthorityError('Original scientific source changed during annotation')
    with tempfile.TemporaryDirectory(prefix='.hierarchy-', dir=root) as temporary:
        stage = Path(temporary)
        target = stage / 'annotated.h5ad'
        shutil.copyfile(hierarchy['source']['path'], target)
        with h5py.File(target, 'r+') as handle:
            obs = read_elem(handle['obs'])
            columns = observation_columns(obs, hierarchy)
            if UNS in handle.get('uns', {}):
                raise AuthorityError('Original data already contains hierarchy metadata; select its original source')
            write_elem(handle, 'obs', pd.concat([obs, columns], axis=1))
            write_elem(handle.require_group('uns'), UNS, portable_hierarchy(hierarchy))
        verify_h5ad(target, hierarchy)
        for name, value in [('hierarchy.json', hierarchy), ('annotations.json', annotations), ('subdivisions.json', subdivisions)]:
            write(stage / name, scientific_evidence(value, name, encode=True))
        if pin_files(sources) != pins:
            raise AuthorityError('Annotation scientific sources changed during publication')
        for name in FILES:
            with (stage / name).open('rb') as stream:
                os.fsync(stream.fileno())
            os.replace(stage / name, root / name)
    value = dict(contract=publication.contract, profile=publication.profile, arguments=args,
        execution_identity=execution_identity, native_completion='succeeded',
        result=dict(status='success', contract_version=publication.contract, n_cells=sum(r['n_cells'] for r in hierarchy['branches'] if r['parent'] is None),
                    n_branches=len(hierarchy['branches']), maximum_levels=hierarchy['maximum_levels'], limitations=hierarchy['limitations'],
                    **summary(hierarchy)),
        files=file_pins(root / name for name in FILES), sources=pins)
    sha = write(root / 'manifest.json', value)
    if current() is not None:
        current().register_execution(KIND, root, execution_identity)
    return publication.verify_publication(root / 'manifest.json', expected_sha256=sha)


def recover(arguments, execution_identity):
    return publication.recover(arguments, execution_identity)


# Existing generic native delivery consumes the same authoritative publication.
CONTRACT = publication.contract
VERIFIER = publication.verifier
DELIVERY_FILES = {
    'annotated.h5ad': ('Hierarchical annotated cells (H5AD)', 'application/x-hdf5'),
    'hierarchy.json': ('Complete annotation hierarchy', 'application/json'),
    'annotations.json': ('Current-round cell identity and marker evidence', 'application/json'),
    'subdivisions.json': ('Native local subdivision and supporting comparisons', 'application/json'),
}
load = publication.load
result = publication.result


def summary(hierarchy):
    """Bounded actual hierarchy populations; final labels may be inherited."""
    from collections import Counter
    branches = hierarchy['branches']
    parents = {row['branch_id']:row for row in branches}
    cells, populations = Counter(), Counter()
    inherited = 0
    terminal = 0
    rows = []
    for row in branches:
        annotation = row['annotation']
        status = annotation['status'] if annotation else ('unassigned' if row['cluster']=='-1' else 'insufficient_evidence')
        label = annotation['preferred'][0]['cell_name'] if annotation and status=='assigned' else None
        n = len(row['residual_positions'])
        if n:
            terminal += 1
            evidence_status = ((annotation['resolution'] if annotation else 'unassigned')
                if 'identity_reference' in hierarchy else status)
            cells[evidence_status] += n
            populations[evidence_status] += 1
            if 'reportable' in row:
                if row['reportable']['relation'] in ('inherited','parent_child_conflict'):
                    inherited += n
            elif label is None:
                parent = row['parent']
                while parent is not None:
                    ancestor = parents[parent]
                    if ancestor['annotation'] and ancestor['annotation']['status']=='assigned':
                        inherited += n
                        break
                    parent = ancestor['parent']
        if len(rows) < 50:
            rows.append(dict(branch_id=row['branch_id'], parent=row['parent'], level=row['level'],
                n_cells=row['n_cells'], residual_cells=n, label=label, status=status, stopping_reason=row['stopping_reason'],
                **(dict(observed_resolution=annotation['resolution'] if annotation else 'Unknown',
                        reportable=row['reportable']) if 'reportable' in row else {})))
    return dict(levels_reached=max((r['level'] for r in branches),default=0), terminal_populations=terminal,
        population_summary=[dict(status=k,populations=populations[k],cells=cells[k]) for k in
            (('Fine','Broad','Unknown','unassigned') if 'identity_reference' in hierarchy else ('assigned','ambiguous','unresolved','insufficient_evidence','unassigned'))],
        inherited_label_cells=inherited, branch_summary=rows, branches_omitted=max(0,len(branches)-len(rows)))


def presentation_data(path, sha, *, level=None, marker_only=False, before=None):
    """Bounded activity columns from accepted evidence; no tests, rankings or fitting."""
    from collections import Counter
    from anndata.io import sparse_dataset
    from .categorical import selected_observations
    from .peak_h5ad import _axis_names
    from agent.tools._file_identity import checked_file, snapshot, snapshots
    if before is not None:
        before[str(path)] = snapshot(path)
    manifest, actual = publication.load(path, sha)
    pins = {Path(p['path']).name:p for p in manifest['files']}
    if before is not None:
        before.update(snapshots(p['path'] for p in pins.values() if p['path'] not in before))
    checked_file(pins['annotated.h5ad']['path'], pins['annotated.h5ad']['sha256'])
    hierarchy = read_evidence(pins['hierarchy.json']['path'],pins['hierarchy.json']['sha256'])
    annotations = read_evidence(pins['annotations.json']['path'],pins['annotations.json']['sha256'])
    reached = max((r['level'] for r in hierarchy['branches']),default=0)
    if level is not None and (type(level) is not int or not 1 <= level <= reached):
        raise ValueError('Select a hierarchy level actually reached')
    label_column = 'cell_type_final' if level is None else 'cell_type_level_' + str(level)
    branch_column = 'annotation_branch_id' if level is None else 'annotation_branch_level_' + str(level)
    status_column = 'annotation_resolution' if 'identity_reference' in hierarchy else 'annotation_status'
    label_fields = ['cell_type_final', *(f'cell_type_level_{i}' for i in range(1, reached + 1))]
    with h5py.File(pins['annotated.h5ad']['path'], 'r') as f:
        fields = [branch_column]
        if not marker_only:
            fields.extend(label_fields)
            fields.extend(k for k in ('annotation_branch_id', status_column, 'annotation_status', 'annotation_relation')
                          if k in f['obs'])
        obs = selected_observations(f, fields)
    groups = [None if pd.isna(x) else str(x) for x in obs[branch_column]]
    group_order = list(dict.fromkeys(g for g in groups if g is not None))[:30]
    selected, genes = [], []
    marker_features = {}
    if 'marker_reference' in hierarchy:
        projection = annotations['initial']['projection']
        for col, record in zip(projection['candidate_columns'], projection['records'], strict=True):
            feature, _, _, publications, _ = record
            key = projection['candidate_ids'][col]
            marker_features.setdefault(key, []).append((-publications, feature))
        marker_features = {key: [projection['features'][position] for _, position in sorted(values)[:2]]
                           for key, values in marker_features.items()}
    for row in hierarchy['branches']:
        if row['branch_id'] not in group_order:
            continue
        round_evidence = annotations.get(row['annotation_round'], {})
        cluster = next((r for r in round_evidence.get('clusters',[]) if r['cluster']==row['cluster']),None)
        if cluster is None:
            continue
        if 'marker_reference' in hierarchy:
            names = marker_features.get(row['reportable']['identity'], ())
        else:
            names = [m['feature'] for m in cluster['markers'] if m['positive'] and m['identity'] is not None][:2]
        for gene in names:
            if gene not in genes and len(genes) < 12:
                genes.append(gene)
            if gene in genes:
                selected.append(dict(group=row['branch_id'],gene=gene,round=row['annotation_round'],
                    native_cluster=row['cluster']))
    activity = hierarchy['input_results'][-1]
    if before is not None:
        before.setdefault(activity['matrix_path'], snapshot(activity['matrix_path']))
    checked_file(activity['matrix_path'],activity['matrix_sha256'])
    with h5py.File(activity['matrix_path'], 'r') as handle:
        # Coordinator/marker handoff proved source correspondence; keep its exact order.
        if not obs.index.equals(pd.Index(_axis_names(handle, 'obs'))):
            raise AuthorityError('Accepted activity axis differs from the original ordered cell axis')
        feature_names = _axis_names(handle, 'var').tolist()
        feature_counts = Counter(feature_names)
        ambiguous = [g for g in genes if feature_counts[g] > 1]
        genes = [g for g in genes if feature_counts[g]==1]
        selected = [r for r in selected if r['gene'] in genes]
        # AnnData label indexing requires the entire axis to be unique. The
        # selected names already have exactly one source column; use its position.
        positions = [feature_names.index(g) for g in genes]
        values = np.empty((len(obs), len(positions)), dtype=float)
        if positions:
            node = handle['X']
            if isinstance(node, h5py.Group):
                matrix = sparse_dataset(node)
                if matrix.format == 'csc':
                    values[:] = matrix[:, positions].toarray()
                else:
                    for start in range(0, len(obs), 4096):
                        rows = slice(start, start+4096)
                        values[rows] = matrix[rows, :][:, positions].toarray()
            else:
                for j, i in enumerate(positions):
                    values[:, j] = node[:, i]
    activity_data = dict(cells=obs.index.tolist(), genes=genes, per_cell_activity=values,
        selected_marker_sources=selected, ambiguous_marker_names=ambiguous,
        measurement='Accepted Gene Activity X; accessibility-derived, not measured RNA expression',
        source_sha256=hierarchy['source']['sha256'],
        sources=[dict(path=str(path), sha256=actual), *pins.values(),
                 dict(path=activity['matrix_path'], sha256=activity['matrix_sha256'])])
    if marker_only:
        return activity_data
    labels = [None if pd.isna(x) else str(x) for x in obs[label_column]]
    mean, fraction = [], []
    for group in group_order:
        rows = values[np.asarray([g==group for g in groups])]
        mean.append(rows.mean(axis=0).tolist());fraction.append((rows>0).mean(axis=0).tolist())
    counts=Counter(labels)
    statuses = obs[status_column] if status_column in obs else ()
    status_cells = Counter(statuses)
    status_populations = Counter(status for _,status in dict.fromkeys(zip(obs['annotation_branch_id'],statuses)))
    branch_views = []
    for row in hierarchy['branches']:
        annotation = row.get('annotation')
        status = annotation['status'] if annotation else ('unassigned' if row.get('cluster') == '-1' else 'insufficient_evidence')
        label = annotation['preferred'][0]['cell_name'] if status == 'assigned' else None
        branch_views.append(dict({k: row[k] for k in ('branch_id','parent','level','n_cells','stopping_reason')},
                                 label=label, status=status))
    return dict(activity_data, labels=labels, groups=groups, group_order=group_order,
        group_counts=[groups.count(g) for g in group_order],groups_omitted=max(0,len(set(groups)-{None})-len(group_order)),
        mean_activity=mean, fraction_positive=fraction, level_labels={k:obs[k] for k in label_fields},
        marker_selection=(
            'Up to two measured signature markers per displayed AGCELL identity, ordered by distinct publication count and feature position.'
            if 'marker_reference' in hierarchy else 'First two directional V2 markers per displayed branch ordered by AUROC; at most 12 genes and 30 branches.' if 'identity_reference' in hierarchy else 'First two positive accepted native markers per displayed branch in recorded rank order; at most 12 distinct genes and 30 branches.'),
        composition=[dict(label=k,n_cells=v) for k,v in counts.items()],
        palette_labels=sorted({str(value) for column in label_fields
            for value in obs[column] if pd.notna(value)}),
        population_summary=[dict(status=status, cells=status_cells[status], populations=status_populations[status])
            for status in (('Fine','Broad','Unknown','unassigned') if status_column=='annotation_resolution' else ('assigned','ambiguous','unresolved','insufficient_evidence','unassigned'))] if status_cells else [],
        inherited_label_cells=int(obs['annotation_relation'].isin(['inherited','parent_child_conflict']).sum()) if 'annotation_relation' in obs else int(sum(pd.notna(label) and status != 'assigned'
            for label, status in zip(obs['cell_type_final'], obs['annotation_status']))) if 'annotation_status' in obs else 0,
        level=level,levels_reached=reached,
        coordinate_source_sha256s=[hierarchy['source']['sha256'],*(r['matrix_sha256'] for r in hierarchy['input_results'][:-1])],
        group_labels={row['branch_id']: row['label'] or row['status'].replace('_', ' ').capitalize()
                      for row in branch_views if row['branch_id'] in group_order},
        branches=branch_views[:60],
        branches_omitted=max(0,len(hierarchy['branches'])-60))
def scientific_contract(arguments):
    from agent.orchestration.scientific_inputs import ScientificContract
    return ScientificContract()


def annotation_operations(parent, store, registry):
    """Actual accepted children of this selected result, keyed by branch and operation."""
    from agent.tools.analysis.hierarchical_annotation import read_evidence as read
    from agent.schemas.prior_output import PriorOutputBinding
    from agent.orchestration.prior_outputs import validate_binding
    from agent.application.session_state import digest
    from dataclasses import replace
    from agent.schemas.orchestration import _serialize
    result = {}
    hierarchy = read(parent.result['hierarchy_path'], parent.result['hierarchy_sha256'])
    if 'marker_reference' not in hierarchy:
        return result, hierarchy
    populations = {row['branch_id']: dict(level=row['level'], cluster=row['cluster'],
        label=(row.get('reportable') or {}).get('label')) for row in hierarchy.get('branches', ())}
    for operation in hierarchy['operations']:
        binding = PriorOutputBinding(**operation['binding'])
        child = validate_binding(binding, store=store, registry=registry)
        if _serialize(child.result) != operation['native_result']:
            raise ValueError('Selected annotation child differs from accepted evidence')
        native = operation['native_result']
        branch = operation['branch_id']
        members = [(operation['operation_id'], child)]
        if 'scientific_operations' in native:
            arguments = _serialize(child.resolved_arguments)
            successors = arguments.pop('continuous_operations')
            arguments.pop('local_peaks')
            members = [
                (args['function_name'], replace(child, resolved_arguments=args, result=record))
                for args, record in zip([arguments, *successors], native['scientific_operations'], strict=True)]
        for operation_id, member in members:
            handle = parent.step_id + '.child.' + digest(dict(branch=branch, operation=operation_id))[:32]
            result[handle] = dict(parent_step_id=parent.step_id, branch_id=branch,
                operation_id=operation_id, run_id=binding.run_id, step=member,
                editable_fields=() if operation_id == 'activity' else ('count_slot', 'parameter_selection'),
                **({'population': populations[branch]} if branch in populations else {}))
    return result, hierarchy


def child_arguments(args, child, row):
    from agent.schemas.orchestration import _serialize
    overrides = _serialize(args.get('operation_overrides', {}))
    args['operation_overrides'] = overrides
    return overrides.setdefault(row['step_id'], dict(branch_id=child['branch_id'],
        operation_id=child['operation_id'], tool_name=row['tool'],
        function_name=row['native_function'], arguments={}))['arguments']


def parameter_fields(item, arguments, hierarchy):
    marker = hierarchy.get('marker_reference', {})
    item['parameters'] = [p for p in item['parameters'] if p['argument'] in ('species', 'tissue', 'maximum_levels')]
    for field in item['parameters']:
        name = field['argument']
        field.update(value=hierarchy['maximum_levels'] if name == 'maximum_levels' else marker.get(name),
                     recorded=name == 'maximum_levels' or name in marker,
                     editable='marker_reference_id' in arguments)
    interpretation = hierarchy.get('interpretation', {})
    activity = interpretation.get('measurement', {})
    item['context'] = {key: value for key, value in dict(
        method=interpretation.get('method'), marker_reference=marker.get('version'),
        tissue_context=marker.get('tissue_context'), levels_reached=hierarchy.get('levels_reached'),
        activity_function=interpretation.get('activity_function'),
        activity_use_x=activity.get('effective_parameters', {}).get('use_x')).items() if value is not None}


def edit_arguments(args, edits, recorded, previous, upstream_changed):
    from agent.schemas import PriorOutputRef
    args['previous_annotation_path'] = PriorOutputRef(previous('annotation'), 'manifest_path')
    if edits.keys() & {'species','tissue'}:
        from . import unified_annotation as marker
        from .sequence_prediction import library
        lib = library()
        entry = marker.installed(lib, args['marker_reference_id'], use_default=False)
        species, tissues = marker.options(lib.check(entry))
        scoped = dict(species=marker.species_scope(args.get('species'), species),
                      tissue=marker.canonical(args.get('tissue'), {**tissues, marker.ALL: "I'm not sure"}))
        if not all(scoped.values()):
            raise ValueError('Select canonical species and tissue values from the managed marker reference.')
        args.update(scoped)
