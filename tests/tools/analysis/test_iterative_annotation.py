"""Controlled coordinator scheduling and hierarchy semantics, not native science."""
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from agent.schemas.prior_output import PriorOutputBinding
from agent.schemas.verification_authority import AuthorityError
from agent.tools._file_identity import file_sha256
from agent.tools.analysis import iterative_annotation as c, hierarchical_annotation as p


def annotation(cluster, status, name='broad'):
    return dict(cluster=cluster, groupby='leiden', status=status,
        preferred=[{'cell_name':name,'species':'Mouse'}] if status=='assigned' else
                  [{'cell_name':n,'species':'Mouse'} for n in ('A','B')] if status=='ambiguous' else [],
        significant=[], reasons=[])


@pytest.fixture
def controlled(tmp_path,monkeypatch):
    obs=pd.DataFrame(index=[f'c{i}' for i in range(9)])
    source=tmp_path/'source.h5ad'
    ad.AnnData(np.ones((9,10)),obs=obs).write_h5ad(source)
    values={}; outputs={}; calls=[]
    def binding(labels, positions, function='snapatac2.tl.leiden', **extra):
        n=len(values)
        b=PriorOutputBinding('r'+str(n),'s','run_'+function.split('.')[0],'dataset','native_matrix_h5ad.v1',
            'a'*64,'b'*64,'c'*64)
        values[b]=dict(labels=labels,positions=positions,function_name=function,matrix_path=str(source),
            manifest_path=str(source),manifest_sha256='a'*64,
            matrix_sha256=file_sha256(source),parameters={'gene_activity':{'construction':{'method':function}}},**extra)
        return b
    group=binding(['A']*6+['B']*2+['-1'],list(range(9)))
    activity=binding(['A']*6+['B']*2+['-1'],list(range(9)),function='scanpy.pp.log1p')
    splits={(0,1,2,3,4,5):['0','0','1','1','2','2'],(0,1):['0','1'],(2,3):['0','1']}
    def invoke(**kw):
        calls.append(kw)
        key = kw['branch_id'], kw['operation_id']
        if key in outputs:
            return SimpleNamespace(steps=[SimpleNamespace(result=values[outputs[key]])])
        args=kw['arguments']
        src=values[args['input_path'].binding] if 'input_path' in args else values[group]
        labels, positions = src['labels'], src['positions']
        function=args['function_name']
        if function=='pp.select_features':
            subset=args['cell_subset']
            selected=subset.get('positions')
            if selected is None:
                chosen=subset['groups'][0]
                selected=[i for i,g in enumerate(labels) if g==chosen]
            positions=[positions[i] for i in selected]
            labels=[labels[i] for i in selected]
        if args.get('local_peaks'):
            labels=splits.get(tuple(positions),['0']*len(positions))
            function=args['continuous_operations'][-1]['function_name']
        b=binding(labels,positions,function=kw['tool_name'].removeprefix('run_')+'.'+function)
        outputs[key]=b
        return SimpleNamespace(steps=[SimpleNamespace(result=values[b])])
    inv=SimpleNamespace(evidence_context=lambda:dict(store=None,registry=None),
        input_binding=lambda name:group if name=='grouping_path' else activity,
        invoke=invoke,output=lambda branch,operation,port:outputs[branch,operation],check_cancelled=lambda:None)
    monkeypatch.setattr(c,'annotation_invocation',lambda:inv)
    monkeypatch.setattr(c,'_read',lambda b,**kw:(None,values[b]))
    def groups(native,b):
        o=obs.iloc[native['positions']].copy();o['leiden']=native['labels']
        return 'leiden',o,list(dict.fromkeys(native['labels']))
    monkeypatch.setattr(c,'groups',groups)
    monkeypatch.setattr(c,'accepted_authorities',lambda *a: nullcontext(None))
    monkeypatch.setattr(c,'corresponding_positions',lambda *a:list(range(9)))
    entry = dict(id='captured', version='fixture-release', files=[])
    reference = {'database':{'path':str(source)}, 'approved_hgnc':{'path':str(source)}, 'schema_version':c.identity.SCHEMA}
    monkeypatch.setattr(c,'library',lambda:SimpleNamespace(check=lambda _:reference))
    monkeypatch.setattr(c.identity,'installed',lambda *a,**kw:entry)
    monkeypatch.setattr(c.identity,'load_reference',lambda *a,**kw:None)
    from agent.tools.analysis import peak_h5ad
    monkeypatch.setattr(peak_h5ad,'has_region_matrix',lambda _:True)
    monkeypatch.setattr(peak_h5ad,'scientific_properties',lambda *a:dict(fragment_storage=True))
    monkeypatch.setattr(c,'describe',lambda *a:dict(grouping='leiden'))
    from agent.tools.analysis import sequence_prediction
    monkeypatch.setattr(sequence_prediction, 'read', lambda *a:dict(arguments={}))
    for v in values.values():
        v.update(manifest_path=str(source), manifest_sha256='a'*64)
    def annotate(label,column,members):
        key = 'parent' if label == 'A' else f'identity-{label}'
        final = dict(id=key, cell_name=key, concept='', mapping='unmapped', score=1., rank=1)
        return dict(cluster=label, groupby=column, decision=dict(original=final, final=final, reason='no_qualifying_competitor'))
    def preferences(positions, own, other):
        fraction = 0. if 4 in positions or 5 in positions or 2 in positions and len(positions)==1 else 1.
        wins = int(len(positions)*fraction)
        return dict(support=fraction,support_n=wins,ties=0,opposite_n=len(positions)-wins)
    monkeypatch.setattr(c.identity,'DatasetScores',lambda *a,**kw:SimpleNamespace(
        group=annotate, preferences=preferences, projection={}))
    def membership(local, positions, cells):
        labels=local['labels']
        groups={label:[i for i,g in enumerate(labels) if g==label] for label in dict.fromkeys(labels)}
        return dict(cell_ids=cells,groups=[]),'leiden',groups if len(groups)>1 else {},[]
    monkeypatch.setattr(c,'projected_membership',membership)
    monkeypatch.setattr(p,'publish',lambda args,identity,hierarchy,annotations,subdivisions,**kw:hierarchy)
    return SimpleNamespace(args=dict(input_path=str(source),input_sha256=file_sha256(source),grouping_path=str(source),
        activity_path=str(source),marker_reference_id='captured',species='species',tissue='ALL',output_dir=str(tmp_path/'output')),
        obs=obs,calls=calls,inv=inv,grouping=values[group])


def test_compact_grouping_refines_in_exact_original_peak_space(controlled, monkeypatch):
    from agent.tools.analysis import peak_h5ad

    f = controlled
    f.grouping['matrix_path'] = '/accepted/compact.h5ad'
    monkeypatch.setattr(peak_h5ad, 'has_region_matrix', lambda path: path == f.args['input_path'])
    hierarchy = c.coordinate(dict(f.args, maximum_levels=3), 'execution')
    root = hierarchy['branches'][0]
    local = next(call for call in f.calls if call['branch_id'] == root['branch_id'])
    assert local['arguments']['cell_subset'] == dict(positions=list(range(6)), cell_ids=f.obs.index[:6].tolist())
    assert local['parent_inputs']['input_path'] == 'input_path'
    assert root['stopping_reason'] == 'partial_supported_subdivision'


def test_deterministic_independent_branches_partial_residual_and_default_budget(controlled):
    f=controlled; h=c.coordinate(f.args,'execution')
    assert h['maximum_levels']==3
    rows=h['branches']; roots=[r for r in rows if r['parent'] is None]
    a=roots[0]
    assert a['stopping_reason']=='partial_supported_subdivision' and a['residual_positions']==[4,5]
    assert roots[1]['stopping_reason']=='no_candidate_subdivision'
    assert roots[2]['stopping_reason']=='native_unassigned'
    children=[r for r in rows if r['parent']==a['branch_id']]
    assert children[0]['annotation']['status']=='assigned'
    assert children[0]['stopping_reason']=='supported_subdivision'  # unnamed still eligible
    assert children[1]['annotation']['status']=='assigned'
    assert children[1]['stopping_reason']=='no_supported_subdivision'  # ambiguity never forces recursion
    columns=p.observation_columns(f.obs,h)
    assert columns.annotation_depth.tolist()==[3,3,2,2,1,1,1,1,1]
    assert columns.cell_type_final.iloc[4:6].tolist()==['parent']*2
    assert columns.annotation_status.iloc[2]=='assigned'
    assert columns.cell_type_level_2.iloc[0]=='identity-0'
    assert pd.isna(columns.cell_type_level_3.iloc[2])
    assert columns.annotation_status.iloc[8]=='unassigned'
    assert len({r['branch_id'] for r in rows})==len(rows)
    assert [r['cluster'] for r in rows].count('0')>1
    before=[(r['branch_id'],r['operation_id']) for r in f.calls]
    assert len(before)==len(set(before))
    f.calls.clear(); assert c.coordinate(f.args,'execution')==h
    assert [(r['branch_id'],r['operation_id']) for r in f.calls]==before


@pytest.mark.parametrize('maximum',[1,2,3,5,8])
def test_controller_enforces_actual_depth_budget(controlled,maximum):
    f=controlled; h=c.coordinate(dict(f.args,maximum_levels=maximum),'execution')
    assert h['maximum_levels']==maximum
    assert max(r['level'] for r in h['branches'])==min(maximum,3)
    assert all(r['level']<=maximum for r in h['branches'])
    if maximum<=3:
        assert any(r['stopping_reason']=='maximum_levels' for r in h['branches'])
    assert p.portable_hierarchy(h)['maximum_levels']==maximum
    p.observation_columns(f.obs,h)


@pytest.mark.parametrize('maximum', [0, -1, True, 3.5, None])
def test_depth_budget_retains_its_positive_integer_requirement(controlled, maximum):
    with pytest.raises(ValueError, match='positive analysis budget'):
        c.coordinate(dict(controlled.args, maximum_levels=maximum), 'execution')


def test_native_failure_never_publishes_biological_stop(controlled):
    original=controlled.inv.invoke
    def fail(**kw):
        if kw['operation_id']=='local_refinement':
            assert kw['arguments']['continuous_operations'][0]['function_name'] == 'tl.spectral'
            raise RuntimeError('native failed')
        original(**kw)
    controlled.inv.invoke=fail
    with pytest.raises(RuntimeError,match='native failed'):
        c.coordinate(controlled.args,'execution')
    assert all(r['operation_id']!='tl.leiden' for r in controlled.calls)


def test_failed_fragment_activity_is_attempted_once(controlled):
    args = {key: value for key, value in controlled.args.items() if key != 'activity_path'}
    args.update(activity_kwargs={'use_x': False}, activity_source_path=args['input_path'])

    def fail(**call):
        controlled.calls.append(call)
        raise RuntimeError('Native fragments failed')

    controlled.inv.invoke = fail
    with pytest.raises(RuntimeError, match='Native fragments failed'):
        c.coordinate(args, 'execution')
    attempted, = controlled.calls
    assert attempted['operation_id'] == 'activity'
    assert attempted['arguments']['kwargs']['use_x'] is False
    assert attempted['arguments']['input_path'].binding == controlled.inv.input_binding('activity_source_path')


@pytest.mark.parametrize('status',['assigned','ambiguous','unresolved','insufficient_evidence'])
def test_current_leaf_status_never_fabricates_label(controlled,status):
    h=c.coordinate(dict(controlled.args,maximum_levels=1),'execution')
    h['branches'][0]['annotation']=annotation('A',status)
    del h['marker_reference']  # Historical status projection.
    for row in h['branches']: row.pop('reportable')
    obs=p.observation_columns(controlled.obs,h)
    assert obs.annotation_status.iloc[0]==status
    assert (obs.cell_type_final.iloc[0]=='broad') if status=='assigned' else pd.isna(obs.cell_type_final.iloc[0])


@pytest.mark.parametrize('mutation',['duplicate','loss','depth','parent','failed','identity'])
def test_publication_rejects_corrupt_hierarchy(controlled,mutation):
    h=c.coordinate(controlled.args,'execution'); h=deepcopy(h)
    r=h['branches'][0]
    if mutation=='duplicate':r['residual_positions'].append(0)
    elif mutation=='loss':r['residual_positions'].pop()
    elif mutation=='depth':r['level']=6
    elif mutation=='parent':r['parent']='unknown'
    elif mutation=='failed':r['stopping_reason']='native_execution_failure'
    else:r['branch_id']='arbitrary'
    with pytest.raises(AuthorityError):p.observation_columns(controlled.obs,h)


def test_sibling_failure_keeps_prior_branch_native_outcomes(controlled):
    original=controlled.inv.invoke
    failed_branch=c.branch_id(None,'B')
    def fail(**kw):
        if kw['branch_id']==failed_branch and kw['operation_id']=='local_refinement':
            raise RuntimeError('sibling execution failed')
        return original(**kw)
    controlled.inv.invoke=fail
    with pytest.raises(RuntimeError,match='sibling execution failed'):
        c.coordinate(controlled.args,'execution')
    first=c.branch_id(None,'A')
    completed=controlled.inv.output(first,'local_refinement','matrix')
    assert completed.tool_name=='run_snapatac2'
    assert any(row['branch_id']==first and row['operation_id']=='local_refinement' for row in controlled.calls)


@pytest.mark.parametrize('selected,kwargs',[(False,{'upstream':0}), (True,{'use_x':True,'counting_strategy':'fragment'})])
def test_constructor_forwards_selected_binding_and_native_parameters(controlled,selected,kwargs):
    f=controlled
    args={k:v for k,v in f.args.items() if k!='activity_path'}
    args.update(activity_kwargs=kwargs,maximum_levels=1)
    if selected:
        args['activity_source_path']=args['input_path']
    c.coordinate(args,'execution')
    first=f.calls[0]
    assert first['operation_id']=='activity'
    assert first['tool_name']=='run_snapatac2'
    assert first['arguments']['function_name']=='pp.make_gene_matrix'
    assert first['arguments']['kwargs']['use_x']==selected
    assert all(first['arguments']['kwargs'][key]==value for key,value in kwargs.items())
    assert ('input_path' in first['arguments'])==selected


@pytest.mark.parametrize('damage', [None, 'parent', 'level', 'count', 'residual', 'stop', 'identity', 'missing', 'extra', 'budget', 'path'])
def test_structured_portable_hierarchy_roundtrip_and_integrity(controlled, tmp_path, damage):
    import json
    import h5py
    from anndata.io import write_elem
    from agent.tools.analysis import peak_h5ad
    f=controlled; h=c.coordinate(f.args,'execution')
    # Complete evidence can be arbitrarily larger than the portable branch table.
    h['execution_evidence']={'private_source':'/private/science/source.h5ad','receipt':'x'*70000}
    assert len(json.dumps(h).encode())>65536
    original=ad.read_h5ad(h['source']['path']); value=original.copy()
    value.obs=pd.concat([original.obs,p.observation_columns(original.obs,h)],axis=1)
    metadata=p.portable_hierarchy(h)
    assert metadata['maximum_levels']==3
    assert 'execution_evidence' not in metadata
    assert metadata['branches'].index.tolist()==[r['branch_id'] for r in h['branches']]
    for row,(_,branch) in zip(h['branches'],metadata['branches'].iterrows()):
        assert branch.to_dict()==dict(parent_branch_id=row['parent'] or '',level=row['level'],
            n_cells=row['n_cells'],n_residual_cells=len(row['residual_positions']),stopping_reason=row['stopping_reason'])
    path=tmp_path/'portable.h5ad'
    value.uns[p.UNS]=metadata;value.write_h5ad(path)
    peak_h5ad.inspect(path)
    p.verify_h5ad(path,h)
    if damage is None:
        assert len(h['execution_evidence']['receipt'])==70000
        return
    table=metadata['branches']
    if damage in {'parent','level','count','residual','stop'}:
        col={'parent':'parent_branch_id','level':'level','count':'n_cells','residual':'n_residual_cells','stop':'stopping_reason'}[damage]
        table.iloc[0,table.columns.get_loc(col)]='wrong' if damage in {'parent','stop'} else 999
    elif damage=='identity':table.index=['wrong',*table.index[1:]]
    elif damage=='missing':metadata['branches']=table.iloc[1:]
    elif damage=='extra':metadata['private_path']='/private/source.h5ad'
    elif damage=='budget':metadata['maximum_levels']+=1
    else:metadata['evidence_files']['hierarchy']='/private/hierarchy.json'
    with h5py.File(path,'r+') as handle:write_elem(handle['uns'],p.UNS,metadata)
    with pytest.raises(AuthorityError,match='Portable hierarchy'):
        p.verify_h5ad(path,h)


def test_branch_operation_override_is_local_and_rejects_retired_operation(controlled):
    f=controlled
    chosen=c.branch_id(None,'B')
    override=dict(branch_id=chosen,operation_id='tl.leiden',tool_name='run_snapatac2',
        function_name='tl.leiden',arguments={'kwargs':{'resolution':.7}})
    c.coordinate(dict(f.args,operation_overrides={'captured':override}),'execution')
    leiden=[r for r in f.calls if r['operation_id']=='local_refinement']
    assert len(leiden)>1
    assert [r['branch_id'] for r in leiden if r['arguments']['continuous_operations'][-1]['kwargs'].get('resolution')==.7]==[chosen]
    f.calls.clear()
    override=dict(branch_id='initial',operation_id='markers',tool_name='run_scanpy',
        function_name='tl.rank_genes_groups',arguments={'kwargs':{'method':'t-test'}})
    with pytest.raises(ValueError,match='not reached'):
        c.coordinate(dict(f.args,operation_overrides={'captured':override}),'execution')


def test_progress_records_actual_branches_and_stopping_outcomes(controlled):
    rows=[];controlled.inv.progress=lambda **kw:rows.append(kw)
    h=c.coordinate(controlled.args,'execution')
    assert rows[-1]['outcome']=='complete' and rows[-1]['pending_branches']==0
    assert all(r.get('pending_branches',0)>=0 for r in rows)
    stops={r['outcome'] for r in rows if r.get('outcome')}
    assert {b['stopping_reason'] for b in h['branches']}<=stops
    assert any('snapatac2.tl.leiden' in r.get('scientific_functions', ()) for r in rows)
    assert all('total_steps' not in r for r in rows)


def test_hierarchical_evidence_exceeds_generic_metadata_bound_without_losing_checks(tmp_path, monkeypatch):
    import hashlib
    import json
    from agent.tools.analysis import hierarchical_annotation as owner
    from agent.tools.analysis.sequence_prediction import read as generic_read
    path=tmp_path/'annotations.json'
    # This is the demonstrated production boundary, not native scientific work.
    path.write_bytes(b'{"records":"'+b'x'*(64*1024**2)+b'"}')
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match='declared bound'): generic_read(path,sha)
    result=owner.read_evidence(path,sha)
    assert len(result['records'])==64*1024**2
    with pytest.raises(ValueError,match='identity mismatch'): owner.read_evidence(path,'0'*64)
    monkeypatch.setattr(owner,'EVIDENCE_MAX_BYTES',128)
    with pytest.raises(ValueError,match='declared bound'): owner.read_evidence(path,sha)
    for raw in [b'{"repeated":1,"repeated":2}',b'{"invalid":NaN}']:
        path.write_bytes(raw)
        with pytest.raises(ValueError):owner.read_evidence(path,hashlib.sha256(raw).hexdigest())
    other=tmp_path/'unrelated.json';other.write_text('{}')
    with pytest.raises(ValueError,match='evidence sidecar'):owner.read_evidence(other,hashlib.sha256(other.read_bytes()).hexdigest())


def test_marker_column_tables_keep_every_value_and_reject_corrupt_rows(tmp_path):
    from copy import deepcopy
    from agent.tools.analysis.sequence_prediction import write
    markers = [dict(feature='repeat', identity='repeat', exclusion_reason=None,
        score=1.125, pvalue=1e-20, pvalue_adj=2e-20, positive=True,
        detection_fractions=dict(pts=[.1,.9],pts_rest=[.2,.4])),
        dict(feature='repeat',identity='repeat',exclusion_reason=None,
        score=-1.125,pvalue=.95,pvalue_adj=1.,positive=False,detection_fractions={})]
    original = {'initial': dict(schema='marker-candidates.v1',provenance={'source_sha256':'a'*64},
        reference={'resource':{'id':'exact'}}, candidates=[{'genes':['repeat']}],
        clusters=[dict(cluster='g',status='assigned',tests=[{'pvalue':1e-9}],markers=markers)])}
    before = deepcopy(original)
    table = dict(schema='annotation-evidence.v1', shared_backgrounds=[
        {k: original['initial'][k] for k in ('reference','candidates')}],
        rounds={'initial':dict(schema='marker-candidates.v2', background=0,
            provenance=original['initial']['provenance'],clusters=[dict(original['initial']['clusters'][0],
            markers=dict(columns=list(p.MARKER_COLUMNS),rows=[[m[k] for k in p.MARKER_COLUMNS] for m in markers]))])})
    target = tmp_path/'annotations.json'; sha = write(target, table)
    assert p.read_evidence(target, sha) == before
    assert p.annotation_records(before) == before  # Accepted historical bytes.
    for corrupt in ('columns', 'length', 'extra'):
        broken = deepcopy(table); value = broken['rounds']['initial']['clusters'][0]['markers']
        if corrupt == 'columns': value['columns'][0] = 'wrong'
        elif corrupt == 'length': value['rows'][0].pop()
        else: value['unowned'] = True
        with pytest.raises(AuthorityError,match='statistical table'): p.annotation_records(broken)
    with pytest.raises(AuthorityError,match='require S0-M4'):
        p.scientific_evidence(original, 'annotations.json', encode=True)
    table['rounds']['initial']['background'] = True
    with pytest.raises(AuthorityError,match='background index'):
        p.annotation_records(table)


def test_historical_differential_table_read_preserves_exact_values():
    native=dict(parameters=dict(kwargs={'features':[0,2]},
        effective_native_parameters={'features':[0,2],'min_pct':.05}))
    peak={'feature name':'peak','log2(fold_change)':1.25,'p-value':1e-15,'adjusted p-value':None}
    packed_native=p._native_parameters(native, encode=True)
    packed={'branch':dict(parent={'native_result':packed_native},local_steps=[],
        children=[dict(differential=dict(native_result=packed_native,
            rows=dict(columns=list(peak),rows=[list(peak.values())])))])}
    restored=p.scientific_evidence(packed,'subdivisions.json')
    assert restored['branch']['children'][0]['differential']==dict(native_result=native,rows=[peak])
    params=restored['branch']['parent']['native_result']['parameters']
    params['kwargs']['features'].append(1)
    assert params['effective_native_parameters']['features']==[0,2]
