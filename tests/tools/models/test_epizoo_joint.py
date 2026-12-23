from collections import Counter
from dataclasses import asdict
import shutil

import numpy as np
import pandas as pd
import pytest
import torch


@pytest.mark.parametrize('branch', ['human','mouse',None])
def test_branch_correspondence_and_many_to_one(branch):
    from epizoo.models.transfer import transfer_epizoox_joint_state_dict
    from epizoo.data.ccre import build_joint_ccre_maps
    from epizoo.data.datasets import CellDatasetJoint, InferenceCellDatasetJoint
    widths = {'human':3, 'mouse':4}
    n = widths.get(branch,5)
    rows = sum(widths.values()) if branch else n
    source = {'ccre_emb.weight':torch.randn(rows+4,8).half(),'seq_emb.weight':torch.randn(rows+4,8).half(),
              'rank_emb.weight':torch.randn(7,8)}
    for role, size in (widths.items() if branch else [(None,n)]):
        key = 'signal_decoder'+('.decoders.'+role if role else '')
        source[key+'.weight'] = torch.randn(size,8).half()
        source[key+'.bias'] = torch.randn(size).half()
    anchors, partners = build_joint_ccre_maps(n, 3, {0:1,1:1})
    sequence = torch.randn(3,8)
    torch.manual_seed(7)
    state = transfer_epizoox_joint_state_dict(source,sequence,anchors,partners,source_species=branch)
    offset = 4+(widths['human'] if branch=='mouse' else 0)
    key = 'signal_decoder'+('.decoders.'+branch if branch else '')
    for i,token in anchors.items():
        for name in ('seq_emb.weight','ccre_emb.weight'):
            assert torch.equal(state[name][token],source[name][i+offset].float())
        for suffix in ('bias','weight'):
            assert torch.equal(state['signal_decoder.'+suffix][token-4],source[key+'.'+suffix][i].float())
    assert torch.equal(state['seq_emb.weight'][partners[2]],sequence[2])
    assert partners[0]==partners[1]==anchors[1]==4
    options=dict(cell_sentences=[[4,5,6]],species='new',ref_to_joint=anchors,new_to_joint=partners,max_length=32)
    torch.manual_seed(10)
    np.random.seed(10)
    example = CellDatasetJoint(**options)[0]
    assert example['input_ids'].tolist()==InferenceCellDatasetJoint(**options)[0].tolist()==[1,4,4,partners[2],2]
    assert example['signal'].sum()==2
    assert example['cca_labels'].tolist()[:3]==[1,1,1]


@pytest.mark.parametrize('empty',[False,True])
def test_native_mapping_and_joint_membership(tmp_path, empty):
    from agent.tools.models.epizoox import map_regions, initialize_joint, write_regions
    from epizoo.data.ccre import build_ccre_map,build_joint_ccre_maps
    from epizoo.models.epizoo_x import EpiZooX, EpiZooXConfig
    if not shutil.which('liftOver') or not shutil.which('bedtools'):
        pytest.skip('Requires native liftOver and bedtools')
    cfg=EpiZooXConfig(vocab_size=6,emb_dim=16,max_rank=16,num_layers=1,num_heads=2,
                      use_flash_attn=False,cca_hidden_dim=8)
    state = EpiZooX(cfg).state_dict()
    torch.save(state,tmp_path/'source.pth')
    anchors = ['chrR:10-30','chrR:40-60']
    partners = ['chrT:40-60','chrT:42-58','chrT:100-120']
    if empty: partners=['chrT:100-120']
    write_regions(tmp_path/'anchor.bed',anchors)
    write_regions(tmp_path/'vocabulary.bed',partners)
    chain = tmp_path/'example.chain'
    chain.write_text('chain 100 chrT 200 + 0 80 chrR 200 + 0 80 1\n80\n\n')
    mapping = map_regions(tmp_path,partners,anchors,tmp_path/'anchor.bed',chain)
    assert mapping == build_ccre_map(str(tmp_path/'vocabulary.bed'),str(tmp_path/'anchor.bed'),str(chain))
    assert mapping == ({} if empty else {0:1,1:1})
    sequence=torch.randn(len(partners),16)
    torch.manual_seed(4)
    model=initialize_joint(tmp_path,anchors,partners,mapping,tmp_path/'source.pth',sequence,None,asdict(cfg))
    a,b=build_joint_ccre_maps(len(anchors),len(partners),mapping)
    from epizoo.models.transfer import transfer_epizoox_joint_state_dict
    torch.manual_seed(4)
    direct=transfer_epizoox_joint_state_dict(state,sequence,a,b,None)
    for key,value in model.state_dict().items():
        torch.testing.assert_close(value,direct[key],atol=0,rtol=0)
    members=pd.read_csv(tmp_path/'joint-members.tsv.gz',sep='\t')
    assert members.joint_token.is_monotonic_increasing
    assert members[members.role=='partner'].sort_values('original_index').region.tolist()==partners
    assert (members.category=='shared').sum()==(0 if empty else 3)


def test_directional_votes_against_independent_reference():
    from agent.tools.analysis.cross_species_cells import centered_unit, vote_neighbors
    rng = np.random.default_rng(31)
    ref,qry = rng.normal(size=(12,5)),rng.normal(size=(7,5))
    labels=np.array(['a','b','b','c']*3)
    for k in (4,20):
        pred,agree,indices,scores,usable = vote_neighbors(centered_unit(ref),centered_unit(qry),labels,k)
        assert usable == len(labels)
        for i,row in enumerate(qry-qry.mean(axis=0)):
            centered = ref-ref.mean(axis=0)
            cosine = [float(np.dot(row,v)/(np.linalg.norm(row)*np.linalg.norm(v))) for v in centered]
            top = sorted(range(len(ref)),key=lambda j:(-cosine[j],j))[:k]
            counts = Counter(labels[top])
            assert pred[i]==max(counts,key=counts.get)
            assert agree[i]==max(counts.values())/len(top)
            assert top==indices[i].tolist()
            np.testing.assert_allclose(scores[i],np.array(cosine)[top],atol=1e-6)


def test_query_truth_independent_of_prediction(tmp_path):
    import anndata as ad
    from agent.tools.analysis.cross_species_cells import transfer
    rng=np.random.default_rng(24)
    groups={r:ad.AnnData(obs=pd.DataFrame({'cell_type':['a','b']*4},index=[r+str(i) for i in range(8)]),
                         obsm={'X_epizoo':rng.normal(size=(8,5))}) for r in ('anchor','partner')}
    outcomes=[]
    for i in range(2):
        work=tmp_path/str(i)
        work.mkdir()
        data=ad.concat(groups.values())
        info=transfer(data,groups,work,dict(direction='anchor_to_partner',anchor_label='cell_type',partner_label='cell_type',k=3))
        outcomes.append(data.obs.loc[groups['partner'].obs_names,'epizoo_prediction'].tolist())
        groups['partner'].obs['cell_type']='different'
        assert info['directions']['anchor_to_partner']['effective_k']==3
    assert outcomes[0]==outcomes[1]


@pytest.mark.parametrize('inference', [False, True])
def test_native_joint_dataset_export(tmp_path, inference):
    from agent.tools.analysis.native_callable_worker import preserve
    from epizoo.data.datasets import CellDatasetJoint, InferenceCellDatasetJoint

    constructor = InferenceCellDatasetJoint if inference else CellDatasetJoint
    dataset = constructor([[4, 5]], 'new', {i: i + 4 for i in range(1100)}, {0: 4, 1: 4})
    import json
    saved = preserve(dataset, tmp_path, 'dataset')
    maps = saved['maps']
    ref = dict(np.load(tmp_path/maps['ref_to_joint']['file']).tolist())
    new = {item['key']['value']:item['value']['value'] for item in maps['new_to_joint']['items']}
    restored = constructor(**json.loads((tmp_path/saved['file']).read_text()), ref_to_joint=ref, new_to_joint=new)
    assert type(restored) is constructor
    assert restored.ref_to_joint == dataset.ref_to_joint
    assert restored.new_to_joint == dataset.new_to_joint
    np.random.seed(0)
    expected = dataset[0]
    np.random.seed(0)
    actual = restored[0]
    if inference:
        assert torch.equal(expected, actual)
    else:
        for key in actual:
            assert torch.equal(expected[key], actual[key])


def test_selected_checkpoint_resolves_its_own_model_publication():
    from agent.orchestration.prior_outputs import _publication_ports
    from agent.orchestration.registry import build_default_tool_registry

    registry = build_default_tool_registry()
    for operation in ('initialize_epizoo_joint_model', 'posttrain_epizoo_model'):
        spec = registry.get(operation)
        selected, = _publication_ports(spec, {}, 'model_path')
        manifest, = _publication_ports(spec, {}, 'manifest_path')
        assert selected == manifest
        assert selected.name == 'model'
        assert _publication_ports(spec, {}, 'analysis_path') == []


def test_prepare_joint_population_keeps_measurements_and_roles_local(tmp_path):
    import anndata as ad
    from agent.orchestration.registry import build_default_tool_registry
    from agent.orchestration.scientific_inputs import OperationPreparationContext, ScientificDiagnostic, ScientificInputRequired
    from agent.schemas import StepOutputRef
    from agent.tools.analysis.species_model import JOINT, POSTTRAIN, prepare

    registry = build_default_tool_registry()
    parent = StepOutputRef('init', 'manifest_path')
    selected = {'init': (JOINT, dict(reference_species='human', species='Mus musculus', assembly='mm10'))}
    context = OperationPreparationContext(registry.get(POSTTRAIN), 'train', registry, selected, {}, {}, [], None, None, {})

    def dataset(name, species, assembly, measurement=None, value=1.0):
        data = ad.AnnData(np.full((1, 1), value), uns=dict(species=species, assembly=assembly))
        if measurement:
            data.uns['matrix_semantics'] = measurement
        path = tmp_path / (name + '.h5ad')
        data.write_h5ad(path)
        return str(path)

    primary = dataset('primary', 'human', 'hg38', 'peak_counts')
    binary = dataset('binary', 'human', 'hg38', 'binary_accessibility')
    counts = dataset('counts', 'human', 'hg38', 'fragment_counts')
    partner = dataset('partner', {'taxonomy_id': 10090, 'scientific_name': 'Mus musculus'}, 'mm10', 'binary_accessibility')
    unknown = dataset('unspecified', 'mouse', 'mm10')
    args = dict(trained_model_path=parent, input_path=primary, additional_input_path=[binary, counts],
                partner_input_path=[partner, unknown], partner_matrix_semantics='peak_counts')
    ready = prepare(POSTTRAIN, args, context)
    assert ready['matrix_semantics'] == 'peak_counts'
    assert ready['partner_matrix_semantics'] == 'peak_counts'
    assert 'additional_matrix_semantics' not in ready
    uploaded = dict(input_path=primary, partner_input_path=partner, weights_path='weights',
                    anchor_vocabulary_path='anchor', model_vocabulary_path='partner', joint_members_path='members')
    ready = prepare(POSTTRAIN, uploaded, context, external={'architecture':{}})
    assert ready['assembly'] == 'hg38' and ready['partner_assembly'] == 'mm10'
    assert ready['partner_species'] == 'Mus musculus'
    unspecified = {k: v for k, v in args.items() if k != 'partner_matrix_semantics'}
    assert 'partner_matrix_semantics' not in prepare(POSTTRAIN, unspecified, context)
    fractional = dataset('fractional', 'mouse', 'mm10', value=0.75)
    with pytest.raises(ScientificInputRequired) as exc:
        prepare(POSTTRAIN, dict(unspecified, partner_input_path=[partner, fractional]), context)
    assert exc.value.requirements[0].argument == 'partner_matrix_semantics'
    for key, value in [('input_path', partner), ('additional_input_path', [partner]), ('partner_input_path', [counts]),
                       ('partner_input_path', [dataset('wrong-assembly', 'mouse', 'hg38')])]:
        with pytest.raises(ScientificDiagnostic, match='species or genome assembly'):
            prepare(POSTTRAIN, dict(args, **{key: value}), context)


def test_transfer_reports_usable_reference_without_evaluating_query(tmp_path):
    import anndata as ad
    from agent.tools.analysis.cross_species_cells import transfer

    rng = np.random.default_rng(9)
    groups = {}
    for role, values in [('anchor', ['A', None, ' ', 'B']), ('partner', ['A', None, 'B'])]:
        groups[role] = ad.AnnData(obs=pd.DataFrame({'annotation': values}, index=[role+str(i) for i in range(len(values))]),
                                  obsm={'X_epizoo': rng.normal(size=(len(values), 3))})
    data = ad.concat(groups.values())
    result = transfer(data, groups, tmp_path,
                      dict(direction='bidirectional', k=20, anchor_label='annotation', partner_label='annotation'))
    for ref, query in [('anchor', 'partner'), ('partner', 'anchor')]:
        row = result['directions'][ref+'_to_'+query]
        assert row['reference_cells'] == groups[ref].n_obs
        assert row['query_cells'] == groups[query].n_obs
        assert row['usable_labeled_reference_cells'] == row['effective_k'] == 2
        assert 'evaluation' not in row and 'per_class' not in row
    assert not list(tmp_path.glob('*.png'))


def test_joint_h5ad_transfer_and_separate_directional_evaluation(tmp_path, monkeypatch):
    import json
    import anndata as ad
    from pathlib import Path
    from agent.tools.analysis import cross_species_cells as cross, prediction_evaluation as ev
    from agent.tools._file_identity import file_sha256

    args = {}
    for role, species, assembly, values in [('anchor','human','hg38',['A',None,' ','B']),
                                             ('partner','mouse','mm10',['a',None,'b'])]:
        info = dict(dataset_role=role, species=species, assembly=assembly, vocabulary_kind='joint',
                    joint_members_sha256='a'*64, checkpoint_sha256='b'*64)
        if role == 'anchor':
            info['parent_manifest_sha256'] = 'c'*64
        data = ad.AnnData(obs=pd.DataFrame(dict(annotation=values), index=list('abcd')[:len(values)]),
                          obsm={'X_epizoo':np.arange(3*len(values)).reshape(-1,3)}, uns={'representation':info})
        path = tmp_path/(role+'.h5ad')
        data.write_h5ad(path)
        args[role+'_path'] = str(path)
    raw = cross.execute(cross.COMPARE, dict(args,output_dir=str(tmp_path/'raw')), None)
    cells = ad.read_h5ad(raw['analysis_path'])
    assert list(cells.obsm) == ['X_epizoo'] and cells.obs_names.is_unique
    calls = []
    center = cross.centered_unit
    def counted(values):
        calls.append(len(values))
        return center(values)
    monkeypatch.setattr(cross, 'centered_unit', counted)
    result = cross.execute(cross.TRANSFER, dict(args, direction='bidirectional', k=1,
        anchor_label='annotation', partner_label='annotation', output_dir=str(tmp_path/'votes')), None)
    assert calls == [4,3]
    out = Path(result['analysis_path'])
    assert not list(out.parent.glob('*.png'))
    assert ad.read_h5ad(out).obs.epizoo_prediction.tolist() == ['a','a','b','b','A','A','B']
    monkeypatch.setattr(cross, 'vote_neighbors', lambda *_: pytest.fail('repeated transfer'))
    for query, mapping in [('partner', {'A':'a','B':'b'}), ('anchor', {'a':'A','b':'B'})]:
        assessed = ev._execute(dict(input_path=str(out),output_dir=str(tmp_path/query),evaluation='classification',
            query_role=query, prediction_label='epizoo_prediction', reference_label='annotation',
            label_correspondence=mapping), None)
        scores = json.loads(Path(assessed['metrics_path']).read_text())
        assert scores['n_cells'] == scores['n_correct'] == 2
        assert scores['reference_cells'] == (3 if query == 'partner' else 4)
        assert (tmp_path/query/'confusion.png').read_bytes().startswith(b'\x89PNG')
    with pytest.raises(ValueError, match='query role'):
        ev._execute(dict(input_path=str(out),output_dir=str(tmp_path/'invalid'),evaluation='classification',
            prediction_label='epizoo_prediction',reference_label='annotation',label_correspondence={'A':'a'}), None)
    assert file_sha256(out) == result['analysis_sha256']
    # ARA-5B accepted embeddings recorded the token file in their source pins.
    from agent.tools.data.authority_context import VerificationContext, authority_operation
    from agent.tools._file_identity import file_closure
    from agent.schemas.verification_authority import AuthorityError
    del data.uns['representation']['joint_members_sha256']
    data.write_h5ad(path)
    with pytest.raises(ValueError, match='membership'):
        cross.execute(cross.COMPARE, dict(args,output_dir=str(tmp_path/'unknown')), None)
    context = VerificationContext()
    context.accepted[('published', 'f'*64)] = dict(record=dict(artifact_contract='cell_representation.v1',
        files=file_closure([path]), historical_sources=[dict(path='/old/joint-members.tsv.gz', sha256='a'*64)]))
    with authority_operation(context):
        cross.execute(cross.COMPARE, dict(args,output_dir=str(tmp_path/'mixed')), None)
        data.obs['annotation'] = ['changed']*3
        data.write_h5ad(path)
        with pytest.raises(AuthorityError, match='changed'):
            cross.execute(cross.COMPARE, dict(args,output_dir=str(tmp_path/'changed')), None)
    data.uns['representation']['joint_members_sha256'] = 'd'*64
    data.write_h5ad(path)
    with pytest.raises(ValueError, match='membership'):
        cross.execute(cross.COMPARE, dict(args,output_dir=str(tmp_path/'mismatch')), None)


def test_explicit_harmony_and_paired_layouts(tmp_path):
    import anndata as ad
    from agent.tools.analysis.cross_species_cells import compare

    labels = ['human'] * 32 + ['mouse'] * 32
    data = ad.AnnData(obs=pd.DataFrame(dict(epizoo_species=labels), index=list(map(str,range(64)))),
                      obsm={'X_epizoo': np.random.default_rng(7).normal(size=(64, 5))})
    options = dict(representation='both', seed=4, project=True)
    result = compare(data, tmp_path, options, {'species': labels})
    assert result['paired_umap']
    for key in ('raw', 'harmony'):
        xy = data.obsm['X_umap_'+key]
        assert xy.shape == (64,2) and np.isfinite(xy).all()
    assert (tmp_path/'raw-harmony-species.png').read_bytes().startswith(b'\x89PNG')
