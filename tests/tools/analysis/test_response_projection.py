import anndata as ad
import numpy as np
import pandas as pd
import pytest
from agent.tools.analysis import response_projection as projection


def prediction():
    control = np.array([[0.,1.,0.],[0.,2.,1.]])
    return ad.AnnData(obs=pd.DataFrame(dict(query_cell_id=['a','b']*2, target_gene=['X']*2+['Y']*2),
        index=list('wxyz')), obsm={'X_epiagent_pt':np.vstack([control+.3,control+1]),
        'X_epiagent_control':np.tile(control,(2,1))},
        uns=dict(matrix_semantics='pt_predicted_tfidf',pt_prediction=dict(source_sha256='a'*64)))


def test_state_axis_and_color_identity(monkeypatch, tmp_path):
    from agent.tools.models import scientific_figures
    pred = prediction()
    frame, vectors = projection.populations(pred)
    assert len(frame)==6 and list(map(len,vectors))==[2,4]
    frame, vectors = projection.populations(pred, (['a'],['X'],np.ones((1,3)), 'b'*64))
    assert len(frame)==7 and frame.dataset.nunique()==2 and frame.index.is_unique
    coords = np.arange(14).reshape(7,2)
    coords[-1] = coords[0]
    plots = {}
    monkeypatch.setattr(scientific_figures,'save',lambda fig, root, name:plots.update({name:fig.axes[0]}))
    projection.draw(frame,coords,tmp_path,0)
    assert len(plots)==2
    for ax in plots.values():
        layer, = ax.collections
        assert layer.get_alpha() == .8
        assert layer.get_sizes().tolist() == [scientific_figures.umap_point_size(len(frame))]
        np.testing.assert_array_equal(layer.get_offsets(), coords[np.random.default_rng(0).permutation(7)])
        assert len(np.unique(layer.get_facecolors(), axis=0))==len(ax.legend_.texts)==3
    with pytest.raises(ValueError):
        projection.draw(frame, coords[:-1], tmp_path, 0)
    pred.obsm['X_epiagent_control'][2,0]+=1
    with pytest.raises(ValueError,match='shared controls'):
        projection.populations(pred)


def test_osp_two_states_require_both_slots():
    data=ad.AnnData(obs=pd.DataFrame(index=['a','b']),obsm=dict(X_epiagent_resting=np.eye(2),X_epiagent_osp=np.ones((2,2))),
                    uns=dict(matrix_semantics='osp_predicted_tfidf',osp_prediction=dict(
                        source_sha256='a'*64,query_resting_label='R',query_stimulated_label='S')))
    frame,_=projection.populations(data)
    assert frame.condition.tolist()==['R','R','S','S']
    data.uns['matrix_semantics']='native_tfidf'
    with pytest.raises(ValueError):
        projection.populations(data)


def test_real_joint_fit_and_publication(tmp_path,monkeypatch):
    from agent.tools.analysis import cell_representation as owner
    from agent.tools.analysis.cell_result import describe
    folder=tmp_path/'input'
    folder.mkdir()
    pred=prediction()
    path=folder/'predicted.h5ad'
    pred.uns['pt_prediction'].update(seed=1, checkpoint_sha256='c'*64)
    pred.write_h5ad(path)
    args=dict(input_path=str(path),output_dir=str(tmp_path/'layout'))
    with pytest.raises(ValueError, match='must agree'):
        projection.execute(dict(args, include_measured=True, output_dir=str(tmp_path/'missing')), 'test')
    with pytest.raises(ValueError, match='must agree'):
        projection.execute(dict(args, include_measured=False, reference_path=str(path),
                                output_dir=str(tmp_path/'conflict')), 'test')
    result=projection.execute(args,'test')
    assert describe(owner.PROJECT,result)['coordinates']=='X_umap'
    data=ad.read_h5ad(result['analysis_path'])
    assert data.obsm['X_umap'].shape==(6,2) and np.isfinite(data.obsm['X_umap']).all()
    assert data.uns['projection']['checkpoint_sha256']=='c'*64
    # Substitute only the captured turn / RunStore lookup. Use the actual
    # published file, identity, overlay reader and generic panel renderer.
    from types import SimpleNamespace as NS
    from agent.application import result_reading as read
    from agent.report.visualization import build_cell_overlay_visualizations, _coordinate_plot_projections
    from agent.orchestration.prior_outputs import accepted_step_digest
    import umap
    monkeypatch.setattr(umap.UMAP, 'fit', lambda *a,**kw:pytest.fail('refit on recolor'))
    step=NS(tool_name=owner.PROJECT,step_id='project',result=result,
            to_dict=lambda:dict(tool=owner.PROJECT,result=result))
    accepted=dict(run_id='run',step_id='project',output_key='analysis_path',
                  accepted_step_sha256=accepted_step_digest(step))
    monkeypatch.setattr(read,'_accepted_step',lambda *a:(step,None,NS(run_id='run')))
    monkeypatch.setattr(read,'_captured_output',lambda *a:accepted)
    sessions=NS(_application=NS(run_store=object()))
    drawing=dict(coordinates='g1',colorings=[dict(labels='coordinates',fields=['result:'+key])
                                             for key in ('condition','state')])
    _,plots,status=read.coordinate_plot_inputs(sessions,'s',(None,None,None,drawing,{}))
    assert [row['status'] for row in status]==['ready','ready']
    for plot in plots:
        np.testing.assert_array_equal(plot['coordinates'],data.obsm['X_umap'])
        assert plot['sources'][0]['integrity']['sha256']==result['analysis_sha256']
    panels = _coordinate_plot_projections('panels', plots)
    before = {path: stamp for plot in plots for path, stamp in plot['before'].items()}
    bundle=build_cell_overlay_visualizations(panels,tmp_path/'recolored',before,
        publisher=dict(session_id='s',turn_id='recolor'))
    assert bundle['n_figures']==1
    assert not path.with_name('manifest.json').exists()
    np.testing.assert_array_equal(data.obsm['X_epiagent'],np.vstack(projection.populations(pred)[1]))
    from agent.schemas.verification_authority import AuthorityError
    def mutate(*args):
        with path.open('ab') as handle:
            handle.write(b'changed')
    monkeypatch.setattr(projection, 'state_projection', lambda x, seed: (data.obsm['X_umap'], 5))
    monkeypatch.setattr(projection, 'draw', mutate)
    with pytest.raises(AuthorityError, match='changed'):
        projection.execute(dict(args,output_dir=str(tmp_path/'changed')),'test')
    assert not (tmp_path/'changed/manifest.json').exists()


def test_tiny_pt_predictions_then_optional_measured_state(tmp_path,monkeypatch):
    from epiagent import dataset
    from types import SimpleNamespace as NS
    import torch
    from scipy import sparse
    from epiagent.model import EpiAgent
    from agent.tools.models import epiagent_pt as pt
    from agent.tools.analysis import perturbation_panel as panel, cell_representation as rep
    from agent.tools.analysis.unified_annotation import Vocabulary,Gene
    from agent.tools.analysis.sequence_prediction import write
    from agent.tools._file_identity import file_sha256,file_closure
    native = dataset.CellDataset
    def construct(sentences, **kwargs):
        assert kwargs['is_random'] is True
        return native(sentences, **kwargs)
    monkeypatch.setattr(dataset, 'CellDataset', construct)
    torch.manual_seed(4)
    arch=dict(vocab_size=16,num_layers=1,embedding_dim=16,num_attention_heads=2,
              max_rank_embeddings=12,use_flash_attn=False)
    graph=dict(genes=['A','B'], hgnc={'A':'HGNC:1','B':'HGNC:2'},edge_index=[[0,1],[0,1]],edge_weight=[1.,1.])
    vocab=Vocabulary([Gene(v,k) for k,v in graph['hgnc'].items()])
    for module in (panel,pt):
        monkeypatch.setattr(module,'vocabulary',lambda path:vocab)
    bed=tmp_path/'axis.bed'
    bed.write_text(''.join(f'chr1\t{i}\t{i+1}\n' for i in range(12)))
    vsha=file_sha256(bed)
    resource=dict(path=str(bed),sha256=vsha)
    monkeypatch.setattr(panel,'hgnc_resource',lambda *a,**kw:resource)
    files=dict(vocabulary=resource,frequency=dict(sha256='f'*64))
    monkeypatch.setattr(projection,'library',lambda:NS(get=lambda id:dict(resource=dict(files=files))))
    keys=dict(frequency_sha256='f'*64,vocabulary_sha256=vsha)
    data=ad.AnnData(sparse.eye(6,12,dtype='f4',format='csr'),
        obs=pd.DataFrame(dict(condition=['R','R','R','A','B','X']), index=list('abcdef')),
        var=pd.DataFrame(index=[f'chr1:{i}-{i+1}' for i in range(12)]),
        uns=dict(matrix_semantics='native_tfidf',assembly='hg38',**keys))
    data.X = sparse.vstack([data.X[:3], sparse.csr_matrix(np.ones((2,12), dtype='f4')), data.X[5:]], format='csr')
    data.obs['cell_sentences']=[str(list(range(4,16)) if i in (3,4) else [4+i]) for i in range(6)]
    ref=tmp_path/'source.h5ad'
    data.write_h5ad(ref)
    folder=tmp_path/'model'
    folder.mkdir()
    torch.save(EpiAgent(**arch).state_dict(),tmp_path/'base.pth')
    model=pt.load_model(tmp_path/'base.pth',graph,3,'cpu',from_backbone=True,config=arch)
    torch.save(model.state_dict(),folder/'model.pth')
    indices=[2,1,5]
    pd.DataFrame(dict(canonical_index=indices,ccre=data.var_names[indices])).to_csv(
        folder/'decoder.tsv.gz',sep='\t',index=False)
    saved=dict(architecture=arch,graph=graph,decoder_features=3,condition_column='condition',control_label='R',training_contexts=[],
               held_out=['B'],supervised=['A'],context_column=None,modality=None,**keys)
    def publish(tool,dest,args,**values):
        pub=rep.OWNERS[tool].publication
        manifest=dict(arguments=dict(output_dir=str(dest),**args),profile=pub.profile,contract=pub.contract,
                      native_completion='succeeded',result={},sources=[],output_files=[],**values)
        for name in pub.files(manifest):
            if not (dest/name).exists():
                assert tool==rep.PT_TRAIN
                (dest/name).touch()
        manifest.update(files=file_closure(dest.iterdir()))
        return write(dest/'manifest.json',manifest)
    pin=publish(rep.PT_TRAIN,folder,{},training=saved)
    root=tmp_path/'prediction'
    root.mkdir()
    args=dict(target_genes=['B','A'],condition_column='condition',control_label='R',context_column=None,
              trained_model_path=str(folder/'manifest.json'),trained_model_sha256=pin,
              batch_size=2,max_length=8,device='cpu')
    info=dict(preparation='ordered_native_tfidf',seed=4,device='cpu',max_length=8,batch_size=2,model_resource='base',
              assembly='hg38',source_sha256=file_sha256(ref),checkpoint_sha256=file_sha256(folder/'model.pth'),
              hgnc_sha256=vsha)
    import h5py
    read = h5py.Dataset.__getitem__
    def guard(dataset, key):
        assert dataset.name != '/X', 'PT summaries must not reread the prediction matrix'
        return read(dataset, key)
    with monkeypatch.context() as patch:
        patch.setattr(h5py.Dataset, '__getitem__', guard)
        assert pt.predict(data,folder/'model.pth',None,root,args,info,files,saved,bed)==6
    publish(rep.PT_PREDICT,root,args,provenance=info)
    pred=ad.read_h5ad(root/'predicted.h5ad')
    assert list(pred.var_names)==list(data.var_names[indices]) and pred.shape==(6,3)
    assert 'X_umap' not in pred.obsm and not (root/'pt-states.png').exists()
    assert set(p.name for p in root.iterdir()) == {'manifest.json','predicted.h5ad'}
    from agent.tools.analysis import prediction_evaluation as ev
    summary = tmp_path/'summary'
    ev._execute(dict(input_path=str(root/'predicted.h5ad'),reference_path=str(ref),
                     evaluation='response_summary',output_dir=str(summary)), None)
    changes = pd.read_csv(summary/'changes.tsv.gz', sep='\t')
    assert changes.target_gene.tolist() == ['B'] * 3 + ['A'] * 3
    np.testing.assert_allclose(changes.predicted_mean, pred.X.reshape(2, 3, 3).mean(axis=1, dtype='f8').ravel())
    assert (summary/'response-overview.png').exists()
    assert len(pd.read_csv(summary/'change-summary.tsv', sep='\t')) == 2
    pred[[0,1,2,5,3,4]].write_h5ad(tmp_path/'reordered.h5ad')
    quiet = tmp_path/'quiet'
    ev._execute(dict(input_path=str(tmp_path/'reordered.h5ad'),reference_path=str(ref),
                     evaluation='response_summary',output_dir=str(quiet),plot=False), None)
    pd.testing.assert_frame_equal(changes, pd.read_csv(quiet/'changes.tsv.gz',sep='\t'))
    assert not list(quiet.glob('*.png'))
    import umap
    fits=[]
    original_fit=umap.UMAP.fit_transform
    def fit(model, x, *a, **kw):
        assert (model.n_neighbors, model.init, model.random_state, model.n_jobs) == (len(x)-1, 'random', 0, 1)
        fits.append(x.copy())
        return original_fit(model,x,*a,**kw)
    monkeypatch.setattr(umap.UMAP,'fit_transform',fit)
    projection.execute(dict(input_path=str(root/'predicted.h5ad'),include_measured=False, output_dir=str(tmp_path/'two')), 'test')
    sampled = []
    getitem = native.__getitem__
    def record(ds, i):
        row = getitem(ds, i)
        sampled.append(row[1:-1].tolist())
        return row
    monkeypatch.setattr(native, '__getitem__', record)
    np.random.seed(93)
    result=projection.execute(dict(input_path=str(root/'predicted.h5ad'),reference_path=str(ref),
                              include_measured=True, seed=0, output_dir=str(tmp_path/'joint')), 'test')
    rng = np.random.RandomState(4)
    assert sampled == [sorted(rng.choice(range(4,16), 6, replace=False)) for _ in range(2)]
    assert [len(x) for x in fits]==[9,11]
    np.testing.assert_array_equal(fits[0],fits[1][:9])
    layout=ad.read_h5ad(result['analysis_path'])
    assert layout.uns['projection']['state_counts']=={'Input':3,'Prediction':6,'Measured':2}
    assert layout.obs.source_cell.tolist()[-2:]==['d','e']
    assert not (tmp_path/'joint'/'metrics.json').exists()
    unverified=data.copy()
    del unverified.uns['frequency_sha256']
    limited=tmp_path/'signal'
    limited.mkdir()
    status=dict(info)
    assert pt.predict(unverified,folder/'model.pth',None,limited,args,status,files,saved,bed)==6
    assert status['baseline_unavailable']=='missing_external_tfidf_frequency'
    assert set(p.name for p in limited.iterdir()) == {'predicted.h5ad'}
    signal = tmp_path/'signal-only'
    ev._execute(dict(input_path=str(limited/'predicted.h5ad'), evaluation='response_summary',
                     output_dir=str(signal)), None)
    assert (signal/'pt-signal.png').exists() and not (signal/'changes.tsv.gz').exists()
    publish(rep.PT_PREDICT,limited,args,provenance=status)
    np.testing.assert_allclose(ad.read_h5ad(limited/'predicted.h5ad').X,pred.X)
    data.uns['frequency_sha256']='b'*64
    other=tmp_path/'other.h5ad'
    data.write_h5ad(other)
    with pytest.raises(ValueError,match='preprocessing'):
        projection.execute(dict(input_path=str(root/'predicted.h5ad'),reference_path=str(other),
                           reference_label='condition',output_dir=str(tmp_path/'rejected')),'test')
