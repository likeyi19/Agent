import anndata as ad
import faiss
import numpy as np
import pandas as pd
import pytest

from epiagent.utils import label_transfer_for_QDM


def combined():
    values = np.random.default_rng(7).normal(size=(27, 5)).astype('float32')
    obs = pd.DataFrame({'type': ['reference data'] * 22 + ['query data'] * 5,
                        'cell_type': pd.Categorical(['B', 'A'] * 11 + [None] * 5, categories=['B', 'A'])},
                       index=[f'cell-{i}' for i in range(27)])
    return ad.AnnData(obs=obs, obsm={'cell_embeddings_fine_tuned_BC': values})


@pytest.mark.parametrize('k', [None, 1, 4, 22])
def test_native_neighbors_and_votes(k):
    data = combined()
    values = data.obsm['cell_embeddings_fine_tuned_BC'].copy()
    kwargs = {} if k is None else {'k': k}
    mapped = label_transfer_for_QDM(data, return_neighbor_details=True, **kwargs)
    k = 20 if k is None else k
    details = mapped.uns['epiagent_qdm_neighbors']
    ref, query = values[:22].copy(), values[22:].copy()
    for metric, field, index, indices in [('L2', 'squared_l2_distance',faiss.IndexFlatL2(5), 'indices_l2'),
                                         ('cosine','cosine_similarity',faiss.IndexFlatIP(5),'indices_cosine')]:
        if metric == 'cosine':
            faiss.normalize_L2(ref)
            faiss.normalize_L2(query)
        index.add(ref)
        scores, ids = index.search(query, k)
        np.testing.assert_array_equal(details[indices], ids)
        np.testing.assert_array_equal(details[field], scores)
        votes = [pd.Series(data.obs.cell_type.values[row]).mode()[0] for row in ids]
        assert mapped.obs[f'predicted_label_{metric}_k{k}'].tolist() == votes
        if k == 22:
            assert votes == ['B'] * 5  # native pandas category order resolves all five ties
    np.testing.assert_array_equal(details['reference_cell_ids'], data.obs_names[:22])
    np.testing.assert_array_equal(details['reference_labels'], data.obs.cell_type.iloc[:22])
    np.testing.assert_array_equal(data.obsm['cell_embeddings_fine_tuned_BC'],values)
    assert mapped.obs_names.equals(data.obs_names[22:])
    assert list(data.obs) == ['type','cell_type'] and not data.uns
    assert not label_transfer_for_QDM(data).uns


@pytest.mark.parametrize('k', [0,-1,23,True,2.5])
def test_invalid_k(k):
    with pytest.raises(ValueError,match='integer between 1 and 22'):
        label_transfer_for_QDM(combined(),k=k)


def test_mapping_without_reference_labels():
    data = combined()
    del data.obs['cell_type']
    mapped = label_transfer_for_QDM(data, cell_type_key=None, return_neighbor_details=True)
    assert list(mapped.obs) == ['type']
    details = mapped.uns['epiagent_qdm_neighbors']
    assert details['indices_l2'].shape == details['indices_cosine'].shape == (5,20)
    assert 'reference_labels' not in details
    with pytest.raises(ValueError,match='label column'):
        label_transfer_for_QDM(data)


@pytest.mark.parametrize('fault', ['zero','infinite','empty','duplicate','label','source'])
def test_invalid_inputs(fault):
    data = combined()
    if fault in ('zero','infinite'):
        data.obsm['cell_embeddings_fine_tuned_BC'][22] = 0 if fault=='zero' else np.inf
    elif fault == 'empty':
        data = data[:22]
    elif fault == 'duplicate':
        data.obs_names = ['repeated']*len(data)
    elif fault == 'label':
        data.obs.iloc[0,1] = None
    with pytest.raises(ValueError):
        label_transfer_for_QDM(data, **({'source_values':['same','same']} if fault=='source' else {}))


def test_rdi_pair_is_a_required_semantic_channel():
    from agent.orchestration.registry import build_default_tool_registry
    from agent.orchestration import build_semantic_compiler_contract
    registry = build_default_tool_registry()
    spec = registry.get('map_query_data')
    port = next(p for p in spec.semantic_planning.consumer_ports if p.name=='model')
    assert port.required and port.accepted_upstream_types == ('epiagent_rdi_reference.v1',)
    channels = build_semantic_compiler_contract(registry).step_output_channels
    paired, = (c for c in channels if c.consumer_tool_name==spec.name and c.target_port=='model')
    assert paired.producer_tool_name=='integrate_reference_data'
    assert [(m.output_key,m.argument_name) for m in paired.members] == [
        ('manifest_path','trained_model_path'),('manifest_sha256','trained_model_sha256')]


@pytest.mark.parametrize('fault', ['none','model_hash','reference_model','training_hash','training_content'])
def test_rdi_publication_cross_links(tmp_path, fault):
    from agent.tools.analysis.sequence_prediction import write
    from agent.tools.models.epiagent_qdm import _reference
    model_sha = 'a'*64
    training = {'files':{'model.pth': model_sha}}
    path = tmp_path/'training.json'
    sha = write(path,training)
    ref = ad.AnnData(obs=pd.DataFrame(index=['R']), obsm={'X_epiagent_rdi': np.ones((1,512))},
                     uns={'epiagent_rdi':dict(model_sha256='b'*64 if fault=='reference_model' else model_sha,
                                              model_manifest_sha256='c'*64 if fault=='training_hash' else sha)})
    ref.write_h5ad(tmp_path/'reference.h5ad')
    manifest = dict(files=[dict(path=str(path),sha256=sha)], training=dict(training))
    result = dict(analysis_path=str(tmp_path/'reference.h5ad'),model_sha256='d'*64 if fault=='model_hash' else model_sha)
    if fault=='training_content':
        manifest['training']['seed']=1
    if fault=='none':
        view,pin = _reference(manifest,result)
        assert pin==sha and view.obs_names.equals(ref.obs_names)
        np.testing.assert_array_equal(view.obsm['X_epiagent_rdi'],ref.obsm['X_epiagent_rdi'])
    else:
        with pytest.raises(ValueError):
            _reference(manifest,result)


@pytest.mark.parametrize('labels,truth_key,truth_values,unavailable', [
    (None, 'truth', ['a','b'], 'Reference cell-type labels are unavailable; mapping completed without label transfer.'),
    (['known', None], 'truth', ['a','b'], 'Reference cell-type labels are unavailable; mapping completed without label transfer.'),
    (['known', 'other'], None, None, 'No independent query ground-truth label was supplied.'),
    (['known', 'other'], 'truth', ['known',None], 'The selected query ground-truth column is incomplete or invalid.'),
    (['known', 'other'], 'truth', ['known','other'], None),
    (['known', 'other'], 'truth', ['other','other'], None),
])
def test_reference_votes_and_query_evaluation(tmp_path, monkeypatch, labels, truth_key, truth_values, unavailable):
    import gzip
    from scipy import sparse
    from agent.tools.models import epiagent_qdm as qdm

    source = tmp_path/'input.h5ad'
    obs = pd.DataFrame({'cell_sentences':['[4]', '[5]'], 'truth':truth_values}, index=['one','two'])
    if truth_values is None:
        del obs['truth']
    query = ad.AnnData(sparse.eye(2,format='csr',dtype=float), obs=obs)
    query.write_h5ad(source)
    ref = ad.AnnData(obs=pd.DataFrame(index=['one','three']), obsm={qdm.REFERENCE_KEY:np.ones((2,512))})
    if labels:
        ref.obs['cell_type'] = labels
    training = dict(label_column='cell_type' if labels else None, architecture={'max_rank_embeddings':8192},
                    executed_iterations=6, preparation='ordered_native_tfidf', batch_size=4, inference_batch_size=4,
                    seed=0, max_length=8, is_random=True, resources={'vocabulary':{'sha256':'v'},'frequency':{'sha256':'f'}})
    options = dict(k=2, reference_label=None, query_truth_label=truth_key, input_path=source, device='cpu', seed=0,
                   max_length=8, is_random=True, batch_size=4, explicit_inference={})
    monkeypatch.setattr(qdm,'_reference',lambda *a:(ref,'training-hash'))
    monkeypatch.setattr(qdm.epiagent_rdi,'load_model',lambda *a,**kw:None)
    monkeypatch.setattr(qdm.epiagent,'embed',lambda *a,**kw:np.ones((2,512)))
    result = dict(model_path='model.pth', model_sha256='model', manifest_sha256='rdi', analysis_sha256='ref')
    provenance = {'preparation':'ordered_native_tfidf'}
    from matplotlib.figure import Figure
    captions = []
    original_caption = Figure.supxlabel
    def capture_caption(figure, text, **kwargs):
        captions.append(text)
        return original_caption(figure, text, **kwargs)
    monkeypatch.setattr(Figure, 'supxlabel', capture_caption)
    qdm.map_query(query,None,tmp_path,options,provenance,{'training':training},result)
    if unavailable is None:
        assert len(captions) == 1 and captions[0].startswith('Query labels (evaluation only)')
    else:
        assert not captions
    mapped = ad.read_h5ad(tmp_path/'query.h5ad')
    assert set(mapped.obsm)=={qdm.QUERY_KEY}
    assert set(mapped.uns)=={'epiagent_qdm'} and not query.uns and not query.obsm
    transferred = labels is not None and None not in labels
    pd.testing.assert_frame_equal(mapped.obs[query.obs.columns], query.obs)
    predicted = ['predicted_label_L2_k2', 'predicted_label_cosine_k2']
    assert set(mapped.obs) - set(query.obs) == (set(predicted) if transferred else set())
    scores = mapped.uns['epiagent_qdm']['evaluation']
    if transferred:
        for column in predicted:
            assert mapped.obs[column].tolist() == ['known', 'known']
        assert mapped.uns['epiagent_qdm']['transfer_status'] == 'performed'
    if unavailable is None:
        assert scores['L2']['acc'] == scores['cosine']['acc'] == truth_values.count('known') / 2
    else:
        assert scores == {'unavailable': unavailable}
    assert (mapped.X!=query.X).nnz == 0
    assert provenance['reference_frequency_usage'] == provenance['tfidf_frequency_usage'] == 'precomputed_input_frequency_unverified'
    with gzip.open(tmp_path/'neighbors.tsv.gz','rt') as stream:
        table = pd.read_csv(stream,sep='\t')
    assert len(table)==8 and set(table.reference_cell_id)==set(ref.obs_names)
    if labels:
        assert table.loc[table.reference_cell_id=='one','reference_label'].eq('known').all()
        other = table.loc[table.reference_cell_id=='three','reference_label']
        assert (other.eq('other') if transferred else other.isna()).all()
    else:
        assert 'reference_label' not in table
    assert (tmp_path/'qdm.png').stat().st_size > 0
    if transferred and truth_key is None:
        with pytest.raises(ValueError, match='Selected independent query truth column is missing'):
            qdm.map_query(query,None,tmp_path,dict(options,query_truth_label=predicted[0]),provenance,{'training':training},result)
    with pytest.raises(ValueError, match='reference label column'):
        qdm.map_query(query,None,tmp_path,dict(options,reference_label='absent'),provenance,{'training':training},result)


@pytest.mark.parametrize('damage', ['none','edited_neighbor','missing_figure','manifest'])
def test_query_publication_requires_the_complete_closure(tmp_path, damage):
    from agent.schemas.verification_authority import AuthorityError
    from agent.tools._file_identity import file_closure
    from agent.tools.analysis import cell_representation as owner
    from agent.tools.analysis.sequence_prediction import write
    pub = owner.OWNERS[owner.QDM].publication
    args = {'output_dir':str(tmp_path)}
    files = ('query.h5ad','neighbors.tsv.gz','metrics.json','qdm.png')
    for name in files:
        (tmp_path/name).write_bytes(name.encode())
    path = tmp_path/'manifest.json'
    sha = write(path,dict(arguments=args, result={'status':'success'}, contract=pub.contract, profile=pub.profile,
        files=file_closure(tmp_path/name for name in files), sources=[], native_completion='succeeded',
        execution_identity='execution', output_files=files))
    if damage=='edited_neighbor':
        (tmp_path/'neighbors.tsv.gz').write_bytes(b'changed')
    elif damage=='missing_figure':
        (tmp_path/'qdm.png').unlink()
    elif damage=='manifest':
        path.write_bytes(path.read_bytes()+b' ')
    if damage=='none':
        assert pub.recover(args,'execution')==pub.verify_publication(path,expected_sha256=sha)
        with pytest.raises(AuthorityError):
            pub.recover(args,'other execution')
    else:
        with pytest.raises((AuthorityError,ValueError,FileNotFoundError)):
            pub.verify_publication(path,expected_sha256=sha)


def test_preparation_rejects_k_above_selected_rdi_population(monkeypatch):
    from types import SimpleNamespace
    from agent.orchestration.scientific_inputs import ScientificDiagnostic
    from agent.tools.analysis import cell_representation as owner
    monkeypatch.setattr(owner,'library',lambda: SimpleNamespace(entries=lambda: ()))
    monkeypatch.setattr(owner.OWNERS[owner.RDI],'load',lambda *a:({'result':{'n_cells':8}},'pin'))
    args=dict(method='epiagent',species='human',assembly='hg38',trained_model_path='manifest.json',trained_model_sha256='pin')
    with pytest.raises(ScientificDiagnostic,match='between 1 and 8'):
        owner.prepare_operation(args,SimpleNamespace(),tool=owner.QDM)


def test_captured_reference_bundles_follow_active_revision_ancestry(monkeypatch):
    from types import SimpleNamespace as Record
    from agent.application.input_sets import captured_models
    from agent.orchestration import verification_authority

    admitted = []
    def revision(name, parent=None):
        return Record(revision_id=name, parent_revision_id=parent, outputs=[Record(run_id=name, step_id='rdi')])
    def load(run_id):
        step = Record(step_id='rdi',tool_name='integrate_reference_data', result=dict(
            manifest_path=f'/{run_id}/manifest.json', manifest_sha256=run_id*64, n_cells=32))
        return Record(steps=[step], plan=Record(steps=[Record(step_id='rdi',depends_on=[])]))
    monkeypatch.setattr(verification_authority,'_accepted_step',lambda store,run,step:admitted.append((run,step)))
    sessions = Record(_validate_revision=lambda r:None, _application=Record(run_store=Record(load=load)))
    state = Record(active_revision_id='b', revisions=[revision('a'),revision('c'),revision('b','a')])
    choices = captured_models(sessions,state)
    assert admitted==[('b','rdi'),('a','rdi')] and len({choice.input_set_id for choice in choices})==2
    assert [choice.inputs() for choice in choices]==[
        {'trained_model_path':f'/{key}/manifest.json','trained_model_sha256':key*64} for key in ('b','a')]
    assert all(choice.h5ad_companion for choice in choices)
