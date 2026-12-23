"""CPU fixtures for attached native files and independently reusable trained models."""
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pytest
import torch

from agent.tools.analysis import cell_representation as rep
from agent.tools.models import epiagent, epiagent_rdi, epizoo, epizoox
from agent.tools._file_identity import file_sha256
from agent.orchestration.scientific_inputs import ScientificInputRequired
from test_epiagent_rdi import controlled_reference, forbid_weights


def attached(path, role='weights'):
    return {role+'_path':str(path),role+'_sha256':file_sha256(path)}


def prepare_registered(tool, arguments, **admitted):
    from agent.orchestration import build_default_tool_registry
    from agent.orchestration.scientific_inputs import OperationPreparationContext

    registry = build_default_tool_registry()
    owner = registry.get(tool)
    context = OperationPreparationContext(owner, 'step', registry, {}, admitted, {}, [], None, None, {})
    return owner.preparation_owner(arguments, context)


def test_attached_rdi_native_inference_and_query(tmp_path, monkeypatch):
    from epiagent.model import EpiAgent_BC
    from epiagent.dataset import TestCellDatasetForRDI, collate_fn_for_RDI_test
    from epiagent.inference import infer_cell_embeddings_for_RDI
    from epiagent import utils
    from torch.utils.data import DataLoader
    with monkeypatch.context() as patch:
        data, args = controlled_reference(tmp_path, patch, True)
        catalog = rep.library()
    monkeypatch.setattr(rep,'library',lambda:catalog)
    monkeypatch.setattr(utils,'generate_adata_for_RDI',lambda *a,**kw:pytest.fail('unexpected OT'))
    model = EpiAgent_BC(batch_num=2, vocab_size=11, num_layers=1, embedding_dim=16,
                        num_attention_heads=2,max_rank_embeddings=16,use_flash_attn=False)
    weights = tmp_path/'upload'
    torch.save(model.state_dict(), weights)
    batches = list(reversed(data.obs.study.unique().tolist()))
    config = tmp_path/'settings.json'
    config.write_text(json.dumps(dict(batches=batches,architecture=dict(num_attention_heads=2,use_flash_attn=False))))
    for key in ('steps','warmup_steps','log_steps'):
        args.pop(key)
    args.update(attached(weights),max_length=12,batch_size=3)
    with pytest.raises(ScientificInputRequired) as needed:
        rep._external(rep.RDI_INFER,args)
    assert needed.value.requirements[0].argument == 'model_labels'
    args.update(attached(config,'model_config'))
    from agent.tools import training_progress as progress
    from agent.tools._cancellation import cancellation_scope, ToolWorkCancelled
    observations = []
    write = progress._write
    def record(identity, observation):
        observations.append(observation)
        write(identity, observation)
    monkeypatch.setattr(progress, '_write', record)
    with progress.scope(progress.identity('run', 'infer', 1, args['output_dir'])):
        result = rep._execute(rep.RDI_INFER,args,None)
    assert [o.get('completed') for o in observations if o['phase']=='integrated_embeddings'] == [0,3,7]
    assert [o['phase'] for o in observations if 'completed' not in o] == [
        'preparing_data','loading_model','saving_result','verifying_publication']
    with progress.scope(progress.identity('run','infer',2,args['output_dir'])):
        with cancellation_scope(lambda:True), pytest.raises(ToolWorkCancelled):
            epiagent_rdi._infer(model,data.obs.cell_sentences.tolist(),[0]*7,dict(args,seed=1))
        assert observations[-1]['completed']==0
    ref = ad.read_h5ad(result['analysis_path'])
    test = TestCellDatasetForRDI(data.obs.cell_sentences.tolist(),max_length=12,is_random=True,
                                batch_ids=[batches.index(v) for v in data.obs.study])
    expected = infer_cell_embeddings_for_RDI(model,'cpu',DataLoader(test,batch_size=3,collate_fn=collate_fn_for_RDI_test))
    np.testing.assert_allclose(ref.obsm['X_epiagent_rdi'],expected)
    assert 'X_epiagent_zero_shot' not in ref.obsm
    manifest,_ = rep.OWNERS[rep.RDI_INFER].load(result['manifest_path'],result['manifest_sha256'])
    assert 'training' not in manifest and manifest['reference']['model_path'] == str(weights)
    assert not any(row['path']==str(tmp_path/'checkpoint') for row in manifest['sources'])
    data.obs_names = ['query'+str(i) for i in range(len(data))]
    data.write_h5ad(tmp_path/'query.h5ad')
    mapped = rep._execute(rep.QDM,dict(input_path=str(tmp_path/'query.h5ad'),output_dir=str(tmp_path/'mapped'),
        species='human',method='epiagent',assembly='hg38',matrix_semantics='native_tfidf',
        trained_model_path=result['manifest_path'],trained_model_sha256=result['manifest_sha256'],k=2),None)
    query = ad.read_h5ad(mapped['analysis_path'])
    assert query.uns['epiagent_qdm']['model_sha256'] == file_sha256(weights)
    assert query.obsm['X_epiagent_qdm'].shape == (len(data),16)


@pytest.mark.parametrize('finish', [False, True])
def test_trained_model_and_planned_inference(tmp_path, monkeypatch, finish):
    from types import SimpleNamespace
    from agent.orchestration import (AgentPlan,AgentRequest,AgentRuntime,FileRunStore,PlanStep,
                                     RunStatus,StepOutputRef,build_default_tool_registry)
    from agent.orchestration.prior_outputs import bind_output
    data,args = controlled_reference(tmp_path,monkeypatch,True)
    registry = build_default_tool_registry()
    store = FileRunStore(tmp_path/'store')
    infer = {k:v for k,v in args.items() if k not in ('steps','warmup_steps','log_steps')}
    infer.update(trained_model_path=StepOutputRef('train','manifest_path'),
                 trained_model_sha256=StepOutputRef('train','manifest_sha256'),
                 output_dir=str(tmp_path/'reference'))
    if finish:
        from agent.tools import training_progress as progress
        args.update(steps=6, save_steps=4, log_steps=3)
        write = progress._write
        def request(value, observation):
            write(value, observation)
            if observation['phase'] == 'training' and observation.get('completed') == 0:
                run = store.load(value['run'])
                token = progress.view(run, run.steps[0])['finish_token']
                assert progress.request_finish(run, token)
        monkeypatch.setattr(progress, '_write', request)
    else:
        infer['batch_label'] = 'absent'
    plan = AgentPlan('integration','request','fixture',(
        PlanStep('train',rep.RDI_TRAIN,args),PlanStep('infer',rep.RDI_INFER,infer,('train',))))
    runtime = AgentRuntime(planner=SimpleNamespace(plan=lambda request,registry:plan),registry=registry,run_store=store)
    run = runtime.run(AgentRequest('request','Integrate reference',{}))
    assert run.status is (RunStatus.SUCCEEDED if finish else RunStatus.FAILED), run.errors
    if finish:
        training = json.loads((Path(args['output_dir'])/'training.json').read_text())
        assert training['completion_reason'] == 'user_requested' and training['requested_iterations'] == 6
        assert training['executed_iterations'] == training['optimizer_updates'] == training['classifier_optimizer_updates'] == 1
        reference = ad.read_h5ad(run.steps[1].result['analysis_path'])
        assert reference.obs_names.equals(data.obs_names)
        assert 'X_epiagent_rdi' in reference.obsm and 'X_epiagent_zero_shot' not in reference.obsm
    assert run.steps[0].verification.passed and len(run.steps)==2, run.errors
    model = bind_output(store,registry,run.run_id,'train','model')
    assert model.manifest_sha256 == run.steps[0].result['manifest_sha256']
    assert 'X_epiagent_initial' in ad.read_h5ad(Path(args['output_dir'])/'matching.h5ad').obsm
    assert not (Path(args['output_dir'])/'reference.h5ad').exists()


@pytest.mark.parametrize('family',['base','annotation','x','cancer','di'])
def test_native_zoo_round_trip(tmp_path,family):
    from epizoo.models.epizoo import EpiZoo,EpiZooConfig
    from epizoo.models.epizoo_di import EpiZooDI
    from epizoo.models.epizoo_anno import EpiZooAnno,EpiZooAnnoConfig
    from epizoo.models.epizoo_x import EpiZooX,EpiZooXConfig
    from epizoo.models.epizoo_cancer import EpiZooCancer,EpiZooCancerConfig
    cfg = dict(emb_dim=16,vocab_size=24,num_layers=1,max_rank=16,use_flash_attn=False)
    if family == 'annotation':
        source = EpiZooAnno(EpiZooAnnoConfig(**cfg,num_classes=2,classifier_hidden_dim=9,classifier_mid_dim=7))
    elif family == 'x':
        source = EpiZooX(EpiZooXConfig(**cfg))
    else:
        cfg.update(human_vocab_size=8,mouse_vocab_size=12)
        if family=='cancer':
            source = EpiZooCancer(EpiZooCancerConfig(**cfg,num_cancer_types=2))
        else:
            source = (EpiZooDI if family=='di' else EpiZoo)(EpiZooConfig(**cfg))
    path = tmp_path/'model.pt'
    torch.save(dict(state_dict=source.state_dict()),path)
    options = dict(use_flash_attn=False)
    if family == 'x':
        restored = epizoox.reload(path,options)
    else:
        restored = epizoo.load_model(path, config=options, num_classes=2,
            architecture=None if family=='base' else type(source).__name__)
    assert source.cfg == restored.cfg
    torch.testing.assert_close(source.state_dict(),restored.state_dict())


def test_ufe_portable_configuration_and_classes(tmp_path):
    from epiagent.model import EpiAgent, EpiAgent_supervised
    cfg = dict(vocab_size=15,num_layers=1,embedding_dim=16,max_rank_embeddings=32,
               num_attention_heads=2,use_flash_attn=False)
    for factory in (EpiAgent,EpiAgent_supervised):
        model = factory(**cfg)
        path = tmp_path/'upload.pth'
        torch.save(model.state_dict(),path,_use_new_zipfile_serialization=False)
        config = tmp_path/'training.json'
        classes = list('ABCDEFGHIJ')
        config.write_text(json.dumps(dict(architecture=model.config.to_dict(),classes=classes)))
        saved = rep._external(rep.PREDICT,dict(**attached(path),**attached(config,'model_config')))
        restored = (epiagent.load_model(path,'cpu',config=saved['architecture']) if factory == EpiAgent else
                    epiagent.load_classifier(path,saved['classes'],'cpu',config=saved['architecture']))
        torch.testing.assert_close(model.state_dict(),restored.state_dict())


def test_matching_cache_and_fresh_conversation_round_trip(tmp_path,monkeypatch):
    data, args = controlled_reference(tmp_path,monkeypatch,True)
    trained = rep._execute(rep.RDI_TRAIN,args,None)
    folder = Path(args['output_dir'])
    assert not (folder/'reference.h5ad').exists()
    infer = {k:v for k,v in args.items() if k not in ('steps','warmup_steps','log_steps')}
    original = epiagent_rdi.prepare_sentences
    monkeypatch.setattr(epiagent_rdi,'prepare_sentences',lambda *_:pytest.fail('recomputed matching inputs'))
    from agent.tools import training_progress
    from agent.report.evidence import reference_models
    from agent.application.result_summary import reference_title
    log = []
    with training_progress.scope({'root':str(tmp_path)}), monkeypatch.context() as patch:
        patch.setattr(training_progress, '_write', lambda _, row: log.append(row))
        first = rep._execute(rep.RDI_INFER,dict(infer,output_dir=str(tmp_path/'same'),zero_shot=True,
            batch_size=3, trained_model_path=trained['manifest_path'],trained_model_sha256=trained['manifest_sha256']),None)
    completed = [row['completed'] for row in log if row['phase'] == 'integrated_embeddings']
    assert completed[0:2] == [0, 3] and completed[-1] == len(data)
    assert not any(row['phase'] == 'pretrained_embeddings' for row in log)
    manifest = json.loads(Path(first['manifest_path']).read_text())
    roles = reference_models(manifest)
    assert [item['source'] for item in roles] == ['trained model publication','reused matching embedding']
    facts = dict(representations=[item['representation'] for item in roles], representation_models=roles)
    assert reference_title(rep.RDI_INFER, facts) == 'results.referenceBoth'
    del manifest['reference']['zero_shot_sha256']
    facts['representation_models'] = reference_models(manifest)
    assert reference_title(rep.RDI_INFER, facts) != 'results.referenceBoth'
    accepted = ad.read_h5ad(first['analysis_path'])
    assert accepted.uns['epiagent_rdi']['zero_shot_source']=='matching'
    monkeypatch.setattr(epiagent_rdi,'prepare_sentences',original)
    import shutil
    # No training publication is available to the attachment consumer.
    model = shutil.copyfile(folder/'model.pth',tmp_path/'parameters')
    config = shutil.copyfile(folder/'training.json',tmp_path/'configuration')
    assert 'cell_type' in data.obs
    del data.obs['cell_type']
    data.write_h5ad(tmp_path/'unannotated.h5ad')
    infer['input_path'] = str(tmp_path/'unannotated.h5ad')
    with pytest.raises(ValueError, match='label column'):
        rep._execute(rep.RDI_INFER,dict(infer,output_dir=str(tmp_path/'explicit'),label_column='cell_type',
            **attached(model),**attached(config,'model_config')),None)
    second = rep._execute(rep.RDI_INFER,dict(infer,output_dir=str(tmp_path/'fresh'),
        **attached(model),**attached(config,'model_config')),None)
    reloaded = ad.read_h5ad(second['analysis_path'])
    np.testing.assert_array_equal(reloaded.obsm['X_epiagent_rdi'],accepted.obsm['X_epiagent_rdi'])
    assert reloaded.uns['epiagent_rdi']['model_source']=='external'
    manifest = json.loads(Path(second['manifest_path']).read_text())
    assert 'training' not in manifest and manifest['reference']['label_column'] is None


def test_pt_native_graph_from_weights(tmp_path):
    from epiagent.model import EpiAgent_PT
    from agent.tools.models import epiagent_pt
    model = EpiAgent_PT(gene_count=2,decoder_features=4,edge_index=torch.tensor([[0,1],[0,1]]),
                        edge_weight=torch.ones(2),vocab_size=11,embedding_dim=16,num_layers=1,
                        num_layers_GNN=2,max_rank_embeddings=16,num_attention_heads=2,use_flash_attn=False)
    checkpoint = tmp_path/'pt.pth'
    torch.save(model.state_dict(),checkpoint)
    restored = epiagent_pt.load_model(checkpoint,dict(genes=['A','B']),4,'cpu',from_backbone=False,
                                       config=dict(num_attention_heads=2,use_flash_attn=False))
    torch.testing.assert_close(model.state_dict(),restored.state_dict())


@pytest.mark.parametrize('sidecar', [True, False])
def test_osp_without_training_history(tmp_path,monkeypatch,sidecar):
    from epiagent.model import EpiAgent_OSP
    data, args = controlled_reference(tmp_path,monkeypatch,True)
    for key in ('batch_label','steps','warmup_steps','log_steps'):
        args.pop(key)
    model = EpiAgent_OSP(vocab_size=11,embedding_dim=16,num_layers=1,max_rank_embeddings=16,
                         num_attention_heads=2,use_flash_attn=False)
    path = tmp_path/'weights.pth'
    torch.save(model.state_dict(),path)
    settings = dict(num_attention_heads=2, use_flash_attn=False)
    if sidecar:
        config = tmp_path/'config.json'
        config.write_text(json.dumps(settings))
        settings = attached(config, 'model_config')
    result = rep._execute(rep.OSP_PREDICT,dict(args,query_population='resting_only',batch_size=2,max_length=12,
                          **attached(path),**settings),None)
    manifest = json.loads(Path(result['manifest_path']).read_text())
    assert manifest['provenance']['baseline_unavailable']=='missing_external_tfidf_frequency'
    assert manifest['provenance']['reference_type_relationship']['status']=='unavailable'
    assert not manifest['provenance'].get('parent_optimizer_updates')
    fixed = ad.read_h5ad(result['analysis_path'])
    assert fixed.shape == data.shape
    assert {'X_epiagent_osp','X_epiagent_resting'} <= set(fixed.obsm)
    assert [Path(pin['path']).name for pin in manifest['files']] == ['predicted.h5ad']
    from agent.tools.analysis import prediction_evaluation
    path.unlink()
    prediction_evaluation._execute(dict(input_path=result['analysis_path'], evaluation='response_summary',
                                         output_dir=str(tmp_path/'summary')), None)
    assert (tmp_path/'summary/osp-signal.png').read_bytes().startswith(b'\x89PNG')


def test_sequence_bundle_and_raw_weights_share_model_inputs(tmp_path, monkeypatch):
    from agent.tools.analysis import epizoo_sequence as seq
    weights = tmp_path/'weights'
    groups = ['B','A']
    embeddings = np.arange(6).reshape(2,3)
    matrix = tmp_path/'groups.npy'
    np.save(matrix, embeddings)
    torch.save({'parameter':torch.ones(1)},weights)
    archive = tmp_path/'bundle'
    seq.native.write_bundle(archive, weights, embeddings, groups=groups, measurement='counts', species='human')

    def receive(matrix, architecture, *, checkpoint):
        np.testing.assert_array_equal(matrix, embeddings)
        assert not architecture
        return torch.load(checkpoint,weights_only=True)['parameter']

    monkeypatch.setattr(seq.native,'build_model',receive)
    raw = dict(**attached(weights),**attached(matrix,'group_embeddings'),model_labels=groups,model_measurement='counts')
    for args in (raw,attached(archive)):
        _, sources, metadata, value = seq.inference_model(args)
        assert metadata['groups'] == groups and metadata['measurement'] == 'counts'
        assert value.item() == 1 and len(sources) == (2 if args is raw else 1)
    sources = dict(**attached(weights), **attached(matrix, 'group_embeddings'), groups=groups, measurement='counts')
    path, _, metadata = seq.model_source(sources, training=True)
    assert seq.restore_model(sources, path, metadata).item() == 1
    assert not (tmp_path/'reload.pth').exists()


@pytest.mark.parametrize('legacy',[True, False])
def test_opaque_keras_attachment_uses_weight_loader_suffix(tmp_path,legacy):
    import h5py
    from agent.tools.analysis import sequence_prediction as prediction
    template = tmp_path/'template'
    template.write_bytes(b'managed')
    weights = tmp_path/'upload'
    with h5py.File(weights,'w') as handle:
        if legacy:
            handle.attrs['layer_names'] = ['input']
    resource = dict(family='DHS64',conditions=['installed'],
                    checkpoints=[dict(path=str(template),sha256=file_sha256(template))])
    external, _ = prediction.external_sequence(dict(**attached(weights),model_labels=['selected']),resource)
    alias, = prediction.keras_checkpoints(external,tmp_path)
    assert Path(alias).samefile(weights)
    assert alias.endswith('.weights.h5') == (not legacy)
    assert external['conditions'] == ['selected'] and external['template'] == str(template)


def test_joint_token_axis_follows_original_indices():
    import pandas as pd
    from agent.tools.analysis.joint_cells import check_member_axis
    members = pd.DataFrame(dict(role=['partner']*2,original_index=[1,0],region=['b','a']))
    check_member_axis(members,'partner',['a','b'])
    with pytest.raises(ValueError,match='vocabulary'):
        check_member_axis(members,'partner',['b','a'])


def test_native_config_forms_and_ordered_axis(tmp_path):
    from epiagent.model import EpiAgent_BC
    native = dict(vocab_size=11,num_layers=1,embedding_dim=16,max_rank_embeddings=16,
                  num_attention_heads=2,use_flash_attn=False,batch_num=2)
    weights = tmp_path/'checkpoint'
    model = EpiAgent_BC(**native)
    torch.save(model.state_dict(),weights)
    config = tmp_path/'settings'
    for form in (native,dict(architecture=native),dict(architecture='EpiAgent_BC',config=native)):
        config.write_text(json.dumps(dict(form,batch_mapping={'one':1,'two':0})))
        args = dict(**attached(weights),**attached(config,'model_config'),model_labels='two,one')
        saved = rep._external(rep.RDI_INFER,args)
        restored = epiagent_rdi.load_model(weights,saved['architecture'],'cpu',from_backbone=False)
        torch.testing.assert_close(restored.state_dict(),model.state_dict())
        assert saved['batches'] == ['two','one']
        with pytest.raises(ValueError,match='Conflicting'):
            rep._external(rep.RDI_INFER,dict(args,model_labels=['one','two']))


def test_identity_uses_existing_pin_without_opening_checkpoint(tmp_path):
    from agent.tools.analysis.model_inputs import configuration
    config = tmp_path/'config.json'
    for identity in (dict(files={'model.pth':'a'*64}),dict(checkpoint=dict(sha256='a'*64)),
                     dict(model_sha256='a'*64)):
        config.write_text(json.dumps(dict(identity,checkpoint_sha256='c'*64)))
        args = dict(weights_path='not-opened',weights_sha256='a'*64,**attached(config,'model_config'))
        configuration(args)
        with pytest.raises(ValueError,match='different weights'):
            configuration(dict(args,weights_sha256='b'*64))


@pytest.mark.parametrize('state',['initialized','posttrained'])
def test_uploaded_species_model_preserves_token_selection(tmp_path, state, monkeypatch):
    from epizoo.models.epizoo_x import EpiZooX,EpiZooXConfig
    from agent.tools.analysis import species_model
    from agent.orchestration import build_default_tool_registry
    from types import SimpleNamespace
    from scipy.sparse import csr_matrix
    cfg = dict(emb_dim=16,vocab_size=7,num_layers=1,max_rank=16,use_flash_attn=False)
    model = EpiZooX(EpiZooXConfig(**cfg))
    weights, config, bed, mapping = [tmp_path/name for name in ('weights','config','regions','map')]
    torch.save(model.state_dict(), weights)
    initial = file_sha256(weights)
    identity = dict(taxonomy_id=7955, scientific_name='Danio rerio')
    config.write_text(json.dumps(dict(architecture=cfg,method='epizoo',species='Danio rerio',assembly='danRer11',
                                      identity=identity, genome_resource='original-lab',
                                      model_sha256=initial, weights_sha256=initial, checkpoint=dict(sha256=initial),
                                      files={'model.pth': initial}, notes='private parent notes',
                                      strategy='mapped',mapped_features=1,model_state=state)))
    bed.write_text('chr1\t0\t1\nchr1\t1\t2\nchr1\t2\t3\n')
    mapping.write_text('target_index\ttarget_region\treference_index\treference_region\n1\tchr1:1-2\t0\tchr1:2-3\n')
    data = ad.AnnData(csr_matrix([[1,1,0],[0,0,1]],dtype='float32'))
    data.var_names = ['chr1:0-1','chr1:1-2','chr1:2-3']
    data.obs['group'] = ['B','A']
    data.uns.update(species='Danio rerio', assembly='danRer11')
    data.write_h5ad(tmp_path/'input.h5ad')
    args = dict(input_path=str(tmp_path/'input.h5ad'),output_dir=str(tmp_path/'out'),device='cpu',
                max_length=12,batch_size=2,matrix_semantics='peak_counts',**attached(weights),
                **attached(config,'model_config'),**attached(bed,'model_vocabulary'))
    context = SimpleNamespace(tool=build_default_tool_registry().get(rep.EMBED))
    if state=='initialized':
        with pytest.raises(ScientificInputRequired) as error:
            species_model.require_axes(args,rep._external(rep.EMBED,args),context)
        assert error.value.requirements[0].argument=='model_mapping_path'
        args.update(attached(mapping,'model_mapping'))
    species_model.require_axes(args,rep._external(rep.EMBED,args),context)
    result = rep._execute(rep.EMBED,args,None)
    output = ad.read_h5ad(result['analysis_path'])
    metadata = output.uns['representation']
    assert metadata['model_source']=='external' and metadata['model_state']==state
    ranks,_,_ = epizoox.sentences(data)
    expected,sizes = epizoox.embed(model,ranks,mapped_indices=[1] if state=='initialized' else None,
                                   device='cpu',batch_size=2,max_length=12)
    np.testing.assert_allclose(output.obsm['X_epizoo'],expected)
    if state=='initialized':
        np.testing.assert_array_equal(output.obs.epizoo_mapped_accessible_features,sizes)
    else:
        assert metadata['token_selection']=='full_vocabulary'
        result = rep._execute(species_model.POSTTRAIN, dict(args, output_dir=str(tmp_path/'trained'),
                                                           steps=2, warmup_steps=1), None)
        trained = json.loads(Path(result['manifest_path']).read_text())['training']
        assert trained['optimizer_updates'] == 2 and trained['model_state'] == 'posttrained'
        root = tmp_path/'trained'
        assert (root/'vocabulary.bed').read_bytes() == bed.read_bytes()
        assert str(tmp_path) not in (root/'training.json').read_text()
        assert trained['checkpoint_sha256'] == initial != trained['files']['model.pth']
        from agent.tools.analysis.epizoo_sequence_inputs import training_data
        _, _, groups, private, *_ = training_data(dict(input_path=args['input_path'], group_key='group',
            species='Danio rerio', assembly='danRer11', representation_device='cpu', representation_max_length=12,
            representation_trained_model_path=result['manifest_path'],
            representation_trained_model_sha256=result['manifest_sha256']), tmp_path)
        assert groups == ['B','A']
        # Detach the portable members from both the parent and the training workspace.
        uploaded = dict(args)
        for role, name in [('weights','model.pth'), ('model_config','training.json'),
                           ('document_frequency','df.npy'), ('model_vocabulary','vocabulary.bed')]:
            uploaded.update(attached((root/name).rename(tmp_path/('export-'+role)), role))
        weights.unlink()
        config.unlink()
        root.rename(tmp_path/'detached')
        monkeypatch.setattr(species_model, 'library', lambda: pytest.fail('historical genome lookup'))
        assert trained['identity'] == identity
        data.uns['species'] = 'zebrafish'
        data.write_h5ad(uploaded['input_path'])
        prepared = prepare_registered(rep.EMBED, uploaded)
        assert prepared['species'] == 'Danio rerio'
        restored = rep._execute(rep.EMBED, dict(prepared, output_dir=str(tmp_path/'restored')), None)
        assert 'notes' not in trained
        np.testing.assert_array_equal(private, ad.read_h5ad(restored['analysis_path']).obsm['X_epizoo'])
        next_root = tmp_path/'next'
        child = rep._execute(species_model.POSTTRAIN, dict(uploaded, output_dir=str(next_root),
                                                          steps=2, warmup_steps=1), None)
        child_config = rep.model_inputs.configuration(dict(**attached(next_root/'model.pth'),
            **attached(next_root/'training.json', 'model_config')))
        assert child_config['checkpoint_sha256'] == trained['files']['model.pth']
        assert child_config['files']['model.pth'] == child['model_sha256'] != child_config['checkpoint_sha256']
        assert child_config['files']['df.npy'] == trained['files']['df.npy']
        bed.write_text('chr1\t1\t2\nchr1\t0\t1\nchr1\t2\t3\n')
        uploaded.update(attached(bed, 'model_vocabulary'))
        with pytest.raises(ValueError, match='axes differ'):
            rep._execute(rep.EMBED, dict(uploaded, output_dir=str(tmp_path/'wrong')), None)


def test_selected_rdi_preparation_avoids_count_reconstruction(tmp_path, monkeypatch):
    from agent.tools.data import model_ccre_matrix
    data, args = controlled_reference(tmp_path, monkeypatch, False)
    trained = rep._execute(rep.RDI_TRAIN, args, None)
    infer = {k:v for k,v in args.items() if k not in ('steps','warmup_steps','log_steps')}
    infer.update(trained_model_path=trained['manifest_path'], trained_model_sha256=trained['manifest_sha256'])
    duplicate = tmp_path/'copy.h5ad'
    duplicate.write_bytes(Path(args['input_path']).read_bytes())
    with monkeypatch.context() as patch:
        patch.setattr(model_ccre_matrix, 'measured_input', lambda *a, **k: pytest.fail('reconstructed training counts'))
        first = rep._execute(rep.RDI_INFER, dict(infer, input_path=str(duplicate),
                             output_dir=str(tmp_path/'same'), zero_shot=True), None)
    result = ad.read_h5ad(first['analysis_path'])
    assert result.obs_names.equals(data.obs_names)
    assert result.uns['epiagent_rdi']['zero_shot_source'] == 'matching'
    changed = rep._execute(rep.RDI_INFER, dict(infer, matrix_semantics='fragment_counts',
                           output_dir=str(tmp_path/'changed-measurement')), None)
    assert 'matching.h5ad' not in {Path(row['path']).name for row in json.loads(Path(changed['manifest_path']).read_text())['sources']}
    data.obs_names = ['new' + name for name in data.obs_names]
    data.write_h5ad(tmp_path/'different.h5ad')
    second = rep._execute(rep.RDI_INFER, dict(infer, input_path=str(tmp_path/'different.h5ad'),
                          output_dir=str(tmp_path/'different')), None)
    assert ad.read_h5ad(second['analysis_path']).obs_names.equals(data.obs_names)
    sources = json.loads(Path(second['manifest_path']).read_text())['sources']
    assert 'matching.h5ad' not in {Path(row['path']).name for row in sources}


def test_rdi_saved_fragment_preparation_requires_current_ancestry(monkeypatch):
    from agent.tools.analysis import native_gene_activity
    options = dict(input_path='query', matrix_semantics='fragment_counts', assembly='hg38')
    manifest = dict(arguments=options, training=dict(source_sha256='same', measured_source_sha256='fragment'))
    lineage = {('query', 'same'): [0], ('ancestor', 'different'): [0]}
    monkeypatch.setattr(native_gene_activity, 'population_ancestry', lambda *a, **kw: lineage)
    data = ad.AnnData(np.ones((1, 1)))
    assert epiagent_rdi.matching_source(data, 'same', options, manifest, object()) is None
    lineage['parent', 'fragment'] = [0]
    assert epiagent_rdi.matching_source(data, 'same', options, manifest, object()) == 'parent'


@pytest.fixture
def zoo_backbone(tmp_path, monkeypatch):
    from dataclasses import replace
    from agent.application.shared_resources import ScientificResourceLibrary
    import pandas as pd
    from scipy.sparse import csr_matrix
    from epizoo.models.epizoo import EpiZoo, EpiZooConfig
    from agent.tools._file_identity import file_closure

    branch = replace(epizoo.HUMAN_CONFIG, raw_dimension=5, retained_ccres=4)
    monkeypatch.setitem(epizoo._SPECIES_BY_NAME, 'human', branch)
    cfg = dict(num_heads=2, top_k=1, use_flash_attn=False)
    original = EpiZoo(EpiZooConfig(**cfg, num_layers=1, vocab_size=12, human_vocab_size=4,
                                  mouse_vocab_size=4, emb_dim=16, max_rank=12))
    path = tmp_path/'checkpoint'
    torch.save(original.state_dict(), path)
    data = ad.AnnData(csr_matrix([[1.,0,2,0,0],[0,1.,0,0,3]],dtype='f4'))
    data.obs['label'] = ['B', 'A']
    data.var_names = [f'chr1:{i}-{i+1}' for i in range(5)]
    data.write_h5ad(tmp_path/'cells.h5ad')
    (tmp_path/'vocabulary').write_text(''.join(f'chr1\t{i}\t{i+1}\n' for i in range(5)))
    np.save(tmp_path/'frequency.npy', np.ones(5))
    idx = [0,1,2,4]
    pd.DataFrame(dict(idx=idx, cCRE=data.var_names[idx])).to_csv(tmp_path/'filter.csv')
    files = file_closure(tmp_path/name for name in ('vocabulary','frequency.npy','filter.csv','checkpoint'))
    bindings = {Path(row['path']).stem:row for row in files}
    resource = dict(method='epizoo', species='human', assembly='hg38', files=bindings, architecture=cfg)
    catalog = ScientificResourceLibrary(tmp_path/'library')
    entry = catalog.install('representation_model', resource, label='Backbone', version='1',
                            provenance='Synthetic', usage='Test')
    monkeypatch.setattr(rep, 'library', lambda: catalog)
    monkeypatch.setattr(epizoo, '_checkpoint_bytes_snapshot', lambda *_: pytest.fail('duplicate snapshot'))
    args = dict(input_path=str(tmp_path/'cells.h5ad'), method='epizoo', species='human', assembly='hg38',
                matrix_semantics='peak_counts', model_resource_id=entry['id'], device='cpu', max_length=10)
    return args, original, path, cfg, bindings


def test_zoo_selected_and_attached_weights_use_same_native_model(tmp_path, zoo_backbone):
    args, original, path, cfg, bindings = zoo_backbone
    def embed(folder, **kwargs):
        result = rep._execute(rep.EMBED, dict(args, output_dir=str(tmp_path/folder), **kwargs), None)
        return ad.read_h5ad(result['analysis_path']).obsm['X_epizoo']
    installed = embed('installed')
    weights = tmp_path/'uploaded'
    torch.save(dict(state_dict=original.state_dict()), weights)
    config = tmp_path/'configuration'
    config.write_text(json.dumps(dict(architecture=cfg, resources=bindings)))
    path.unlink()  # Only the selected weights and preprocessing resources are needed.
    uploaded = embed('attached', **attached(weights), **attached(config, 'model_config'))
    np.testing.assert_array_equal(installed, uploaded)
    config.write_text(json.dumps(dict(architecture=cfg, filter_sha256='a'*64)))
    with pytest.raises(ValueError, match='preprocessing resources'):
        embed('wrong', **attached(weights), **attached(config, 'model_config'))


@pytest.mark.parametrize('tool,architecture', [(rep.CLASSIFIER, 'EpiZooAnno'), (rep.DI, 'EpiZooDI')])
def test_zoo_transfer_agrees_across_modes(tmp_path, monkeypatch, zoo_backbone, tool, architecture):
    from agent.tools.analysis.native_model_objects import build_model
    from agent.tools.models import cell_prediction

    args, _, path, cfg, bindings = zoo_backbone
    torch.manual_seed(7)
    native = build_model('epizoo', path, architecture=architecture, config=cfg,
                         classes=['A','B'] if tool == rep.CLASSIFIER else None,
                         verified_sha256=bindings['checkpoint']['sha256'])

    class ReachedTrainer(Exception):
        pass

    def inspect_model(model, *args, **kwargs):
        assert type(model) is type(native)
        assert model.cfg == native.cfg
        torch.testing.assert_close(model.state_dict(), native.state_dict(), rtol=0, atol=0)
        assert [p.requires_grad for p in model.parameters()] == [p.requires_grad for p in native.parameters()]
        raise ReachedTrainer

    if tool == rep.CLASSIFIER:
        args['label_column'] = 'label'
        monkeypatch.setattr(cell_prediction, 'train_classifier', lambda method, *a, **kw: inspect_model(*a, **kw))
    else:
        monkeypatch.setattr(epizoo, 'fine_tune', inspect_model)
    with pytest.raises(ReachedTrainer):
        rep._execute(tool, dict(args, seed=7, steps=1, output_dir=str(tmp_path/'transfer')), None)


def test_installed_annotation_uses_native_defaults_and_declared_order(tmp_path, monkeypatch, zoo_backbone):
    from epizoo.models.epizoo_anno import EpiZooAnno, EpiZooAnnoConfig
    from agent.tools.models import cell_prediction

    args, _, _, _, bindings = zoo_backbone
    original = EpiZooAnno(EpiZooAnnoConfig(vocab_size=12, num_layers=1, emb_dim=16, max_rank=12, num_classes=2))
    torch.save(original.state_dict(), tmp_path/'classifier')
    (tmp_path/'classes').write_text('["B","A"]')
    files = dict(bindings)
    for key, name in [('checkpoint', 'classifier'), ('classes', 'classes')]:
        files[key] = dict(path=str(tmp_path/name), sha256=file_sha256(tmp_path/name))
    resource = dict(method='epizoo', species='human', assembly='hg38', task='cell_type_classification', files=files)
    entry = rep.library().install('representation_model', resource, label='Classifier', version='1',
                                  provenance='Synthetic', usage='Test')

    native = cell_prediction.annotation_result

    class ReachedPrediction(Exception):
        pass

    def inspect_model(data, model, sentences, classes, *args, **kwargs):
        assert classes == ['B', 'A']
        from dataclasses import replace
        assert model.cfg == replace(original.cfg, use_flash_attn=model.cfg.use_flash_attn)
        torch.testing.assert_close(model.state_dict(), original.state_dict(), rtol=0, atol=0)
        if model.cfg.use_flash_attn:
            raise ReachedPrediction
        return native(data, model, sentences, classes, *args, **kwargs)

    monkeypatch.setattr(cell_prediction, 'annotation_result', inspect_model)
    with pytest.raises(ReachedPrediction):
        rep._execute(rep.PREDICT, dict(args, model_resource_id=entry['id'], output_dir=str(tmp_path/'default')), None)
    result = rep._execute(rep.PREDICT, dict(args, model_resource_id=entry['id'], use_flash_attn=False,
                                            output_dir=str(tmp_path/'predict')), None)
    assert not list((tmp_path/'predict').glob('*.png'))
    from agent.tools.analysis import prediction_evaluation
    from agent.tools.models import scientific_figures
    request = dict(input_path=result['analysis_path'], evaluation='class_probability')
    def broken_renderer(*args):
        raise OSError('renderer')

    with monkeypatch.context() as patch:
        patch.setattr(scientific_figures, 'save', broken_renderer)
        saved = prediction_evaluation._execute(dict(request, output_dir=str(tmp_path/'failed')), None)
        assert (tmp_path/'failed/probability.tsv').exists() and not (tmp_path/'failed/probability.png').exists()
        assert file_sha256(saved['metrics_path']) == saved['metrics_sha256']
    assert file_sha256(result['analysis_path']) == result['analysis_sha256']
    prediction_evaluation._execute(dict(request, output_dir=str(tmp_path/'plot')), None)
    assert (tmp_path/'plot/probability.png').read_bytes().startswith(b'\x89PNG')


def test_independent_query_inference_fixed_mapping_and_joint(tmp_path, monkeypatch):
    from epiagent.model import EpiAgent_BC
    from agent.tools.models import epiagent_qdm as qdm
    with monkeypatch.context() as setup:
        data, args = controlled_reference(tmp_path, setup, True)
        catalog = rep.library()
    monkeypatch.setattr(rep, 'library', lambda: catalog)
    arch = dict(num_attention_heads=2, use_flash_attn=False)
    model = EpiAgent_BC(batch_num=2, vocab_size=11, num_layers=1, embedding_dim=16,
                        max_rank_embeddings=16, **arch)
    weights = tmp_path/'encoder.pth'
    torch.save(model.state_dict(), weights)
    raw = {k:v for k,v in args.items() if k not in ('batch_label','steps','warmup_steps','log_steps','output_dir')}
    raw.update(attached(weights), **arch, batch_size=3, max_length=12)
    reference = rep._execute(rep.RDI_INFER, dict(raw, batch_label='study', model_labels=['B','A'],
                             output_dir=str(tmp_path/'reference')), None)
    direct = dict(reference_path=reference['analysis_path'], k=2, reference_label='cell_type')
    # The explicit reference supplies the encoder settings and default annotation.
    bare = {k:v for k,v in raw.items() if k not in (*arch, 'max_length', 'batch_size')}
    paired = rep._execute(rep.QDM, dict(bare, reference_path=direct['reference_path'], k=2,
                          output_dir=str(tmp_path/'direct')), None)
    inferred = rep._execute(rep.QDM, dict(raw, query_task='infer', output_dir=str(tmp_path/'inferred')), None)
    assert not (tmp_path/'inferred'/'neighbors.tsv.gz').exists()
    query = ad.read_h5ad(inferred['analysis_path'])
    assert not query.uns['epiagent_qdm']['inference']['batch_ids_supplied']
    assert not np.array_equal(query.obsm[qdm.QUERY_KEY], ad.read_h5ad(reference['analysis_path']).obsm[qdm.REFERENCE_KEY])

    def unexpected(*args, **kwargs):
        pytest.fail('Reopened a model, recomputed preprocessing or inferred a stored embedding')
    for target, name in [(rep, 'library'), (epiagent_rdi,'prepare_sentences'), (epiagent_rdi,'load_model'),
                         (epiagent,'embed')]:
        monkeypatch.setattr(target, name, unexpected)
    weights.unlink()
    fixed = dict(input_path=inferred['analysis_path'], reference_path=reference['analysis_path'], k=2)
    mapped = rep._execute(rep.QDM, dict(fixed, reference_label='cell_type', output_dir=str(tmp_path/'mapped')), None)
    import gzip
    assert gzip.open(tmp_path/'direct/neighbors.tsv.gz').read() == gzip.open(tmp_path/'mapped/neighbors.tsv.gz').read()
    expected = ad.read_h5ad(paired['analysis_path'])
    saved = ad.read_h5ad(mapped['analysis_path'])
    np.testing.assert_array_equal(saved.obsm[qdm.QUERY_KEY], expected.obsm[qdm.QUERY_KEY])
    assert saved.obs.equals(expected.obs)
    no_labels = rep._execute(rep.QDM, dict(fixed, transfer_labels=False, output_dir=str(tmp_path/'only')), None)
    assert ad.read_h5ad(no_labels['analysis_path']).obs.equals(query.obs)
    assert not list(tmp_path.rglob('*.png'))
    from epiagent import utils
    with monkeypatch.context() as joint_only:
        joint_only.setattr(utils, 'label_transfer_for_QDM', unexpected)
        combined = rep._execute(rep.QDM, dict(fixed, input_path=mapped['analysis_path'], query_task='joint',
                                output_dir=str(tmp_path/'joint')), None)
    joint = ad.read_h5ad(combined['analysis_path'])
    assert joint.obs_names.is_unique and joint.X is None
    assert list(joint.obs.cell_id) == list(data.obs_names)*2
    assert list(joint.obs.source) == ['reference']*len(data) + ['query']*len(data)
    for column in qdm.qdm_columns(2).values():
        assert list(joint.obs[column]) == [*data.obs.cell_type, *saved.obs[column]]
    # Standalone embedding files need only the scientific links, without a Run or training record.
    ref = ad.read_h5ad(reference['analysis_path'])
    for obj, role, name in ((query, 'epiagent_qdm', 'query'), (ref, 'epiagent_rdi', 'ref')):
        obj.X = None
        obj.uns[role] = {k:v for k,v in obj.uns[role].items()
                         if k in ('model_sha256', 'vocabulary_sha256', 'architecture', 'inference')}
        obj.write_h5ad(tmp_path/(name+'.h5ad'))
    rep._execute(rep.QDM, dict(input_path=str(tmp_path/'query.h5ad'), reference_path=str(tmp_path/'ref.h5ad'),
                 k=2, reference_label='cell_type', output_dir=str(tmp_path/'plain')), None)
    assert gzip.open(tmp_path/'plain/neighbors.tsv.gz').read() == gzip.open(tmp_path/'mapped/neighbors.tsv.gz').read()
    query.uns['epiagent_qdm']['model_sha256'] = 'c'*64
    query.write_h5ad(tmp_path/'swapped.h5ad')
    with pytest.raises(ValueError, match='does not belong'):
        rep._execute(rep.QDM, dict(fixed, input_path=str(tmp_path/'swapped.h5ad'), output_dir=str(tmp_path/'bad')), None)


def test_finetuned_matching_is_not_a_pretrained_baseline(tmp_path, monkeypatch):
    data, args = controlled_reference(tmp_path, monkeypatch, True)
    first = rep._execute(rep.RDI_TRAIN, args, None)
    second = rep._execute(rep.RDI_TRAIN, dict(args, trained_model_path=first['manifest_path'],
        trained_model_sha256=first['manifest_sha256'], output_dir=str(tmp_path/'restart')), None)
    initial = ad.read_h5ad(tmp_path/'restart/matching.h5ad')
    assert initial.uns['epiagent_matching']['checkpoint_sha256'] == first['model_sha256']
    assert set(initial.obsm) == {'X_epiagent_initial'}
    infer = {k:v for k,v in args.items() if k not in ('steps','warmup_steps','log_steps','output_dir')}
    infer.update(trained_model_path=second['manifest_path'], trained_model_sha256=second['manifest_sha256'])
    monkeypatch.setattr(epiagent_rdi, 'prepare_sentences', lambda *_: pytest.fail('retokenized'))
    stored = rep._execute(rep.RDI_INFER, dict(infer, output_dir=str(tmp_path/'reference')), None)
    passes = []
    monkeypatch.setattr(epiagent, 'load_model', lambda path, *a, **kw: passes.append(Path(path).name))
    monkeypatch.setattr(epiagent, 'embed', lambda *a, **kw: np.ones((data.n_obs, 5)))
    monkeypatch.setattr(epiagent_rdi, 'load_model', lambda *a,**kw: pytest.fail('reloaded BC'))
    del infer['trained_model_path'], infer['trained_model_sha256']
    extended = rep._execute(rep.RDI_INFER, dict(infer, input_path=stored['analysis_path'], zero_shot=True,
                            output_dir=str(tmp_path/'both')), None)
    both = ad.read_h5ad(extended['analysis_path'])
    assert passes == ['checkpoint']
    assert both.uns['epiagent_rdi']['zero_shot_sha256'] == file_sha256(tmp_path/'checkpoint')
    np.testing.assert_array_equal(both.obsm['X_epiagent_rdi'], ad.read_h5ad(stored['analysis_path']).obsm['X_epiagent_rdi'])
    assert both.obsm['X_epiagent_zero_shot'].shape == (data.n_obs, 5)
    rep._execute(rep.RDI_INFER, dict(infer, input_path=extended['analysis_path'], zero_shot=True,
                 output_dir=str(tmp_path/'retained')), None)
    assert passes == ['checkpoint']


@pytest.mark.parametrize('native', [True, False])
def test_matching_is_an_independent_embedding_input(tmp_path, monkeypatch, native):
    _, args = controlled_reference(tmp_path, monkeypatch, native)
    trained = rep._execute(rep.RDI_TRAIN, args, None)
    matching = Path(args['output_dir'])/'matching.h5ad'
    options = {k:args[k] for k in ('method','species','assembly','model_resource_id','device')}
    options.update(input_path=str(matching))
    options = prepare_registered(rep.EMBED, options)
    assert options['matrix_semantics'] == 'native_tfidf'

    with monkeypatch.context() as patch:
        forbid_weights(patch, resolve=True)
        result = rep._execute(rep.EMBED, dict(options, output_dir=str(tmp_path/'emb')), None)
        assert [row['path'] for row in json.loads(Path(result['manifest_path']).read_text())['sources']] == [str(matching)]
        stored = ad.read_h5ad(result['analysis_path'])
        np.testing.assert_array_equal(stored.obsm['X_epiagent'], ad.read_h5ad(matching).obsm['X_epiagent_initial'])
    with monkeypatch.context() as patch:
        calls = []
        def embed(model, sentences, **kwargs):
            assert sentences == stored.obs['cell_sentences'].tolist()
            calls.append(model)
            return np.ones((len(sentences), 3))
        patch.setattr(epiagent, 'prepare', lambda *a, **kw: pytest.fail('retokenized'))
        patch.setattr(epiagent, 'load_model', lambda path, *a, **kw: str(path))
        patch.setattr(epiagent, 'embed', embed)
        other = rep._execute(rep.EMBED, dict(options, **attached(Path(trained['model_path'])),
                                             output_dir=str(tmp_path/'other')), None)
        assert calls == [trained['model_path']]
        assert ad.read_h5ad(other['analysis_path']).uns['representation']['checkpoint_sha256'] == trained['model_sha256']
    matching.unlink()
    (matching.parent/'matching.tsv').unlink()
    infer = {k:v for k,v in args.items() if k not in ('steps','warmup_steps','log_steps','output_dir')}
    result = rep._execute(rep.RDI_INFER, dict(infer, trained_model_path=trained['manifest_path'],
        trained_model_sha256=trained['manifest_sha256'], output_dir=str(tmp_path/'inference')), None)
    assert 'X_epiagent_rdi' in ad.read_h5ad(result['analysis_path']).obsm


@pytest.mark.parametrize('select_trainer', [False, True])
def test_add_linked_matching_baseline_without_either_model(tmp_path, monkeypatch, select_trainer):
    from agent.tools.data.authority_context import VerificationContext, authority_operation
    _, args = controlled_reference(tmp_path, monkeypatch, False)
    trained = rep._execute(rep.RDI_TRAIN, args, None)
    infer = {k:v for k,v in args.items() if k not in ('steps','warmup_steps','log_steps','output_dir')}
    saved = rep._execute(rep.RDI_INFER, dict(infer, trained_model_path=trained['manifest_path'],
        trained_model_sha256=trained['manifest_sha256'], output_dir=str(tmp_path/'first')), None)
    manifest = json.loads(Path(saved['manifest_path']).read_text())
    context = VerificationContext()
    context.accepted[saved['manifest_path'], saved['manifest_sha256']] = {
        'record':dict(resources=dict(manifest_identity=manifest))}
    if select_trainer:
        infer.update(trained_model_path=trained['manifest_path'], trained_model_sha256=trained['manifest_sha256'])
    forbid_weights(monkeypatch, resolve=True)
    with authority_operation(context):
        both = rep._execute(rep.RDI_INFER, dict(infer, input_path=saved['analysis_path'], zero_shot=True,
                            output_dir=str(tmp_path/'extend')), 'test')
    result = ad.read_h5ad(both['analysis_path'])
    initial = ad.read_h5ad(Path(args['output_dir'])/'matching.h5ad')
    np.testing.assert_array_equal(result.obsm['X_epiagent_zero_shot'], initial.obsm['X_epiagent_initial'])
    assert result.uns['epiagent_rdi']['zero_shot_source'] == 'matching'


def _qdm_inputs(tmp_path, monkeypatch):
    data, args = controlled_reference(tmp_path, monkeypatch, True)
    data.obs['type2'] = ['other'] * len(data)
    data.obs['site'] = data.obs['study']
    data.write_h5ad(args['input_path'])
    trained = rep._execute(rep.RDI_TRAIN, dict(args, label_column='cell_type'), None)
    model = dict(trained_model_path=trained['manifest_path'], trained_model_sha256=trained['manifest_sha256'])
    settings = {k:v for k,v in args.items() if k not in ('steps','warmup_steps','log_steps','output_dir')}
    settings['batch_label'] = 'site'
    reference = rep._execute(rep.RDI_INFER, dict(settings, **model, label_column='type2',
        seed=17, max_length=11, is_random=False, batch_size=3, output_dir=str(tmp_path/'reference')), None)
    query = dict(input_path=args['input_path'], matrix_semantics='native_tfidf', k=2)
    return query, reference, model


@pytest.mark.parametrize('select_trainer', [False, True])
def test_extend_effective_reference(tmp_path, monkeypatch, select_trainer):
    _, ref, trainer = _qdm_inputs(tmp_path, monkeypatch)
    original = ad.read_h5ad(ref['analysis_path'])
    before = json.loads(Path(ref['manifest_path']).read_text())['reference']
    args = dict(input_path=ref['analysis_path'], method='epiagent', species='human', assembly='hg38',
                model_resource_id='fixture', zero_shot=True, **(trainer if select_trainer else {}))
    calls = []

    def baseline(model, sentences, **kwargs):
        assert sentences == original.obs[before['sentence_field']].tolist()
        calls.append(kwargs)
        return np.ones((len(sentences), 512))

    def unexpected(*a, **kw):
        pytest.fail('Recomputed conditioned vectors or reference preparation')

    monkeypatch.setattr(epiagent_rdi, 'load_model', unexpected)
    monkeypatch.setattr(epiagent_rdi, '_infer', unexpected)
    monkeypatch.setattr(epiagent_rdi, 'prepare_sentences', unexpected)
    monkeypatch.setattr(epiagent, 'load_model', lambda path, *a, **kw: calls.append(Path(path).name))
    monkeypatch.setattr(epiagent, 'embed', baseline)
    extended = rep._execute(rep.RDI_INFER, dict(args, output_dir=str(tmp_path/'extended')), None)
    assert calls == ['checkpoint', dict(device='cpu', phase='pretrained_embeddings', batch_size=3,
                                        max_length=11, is_random=False)]
    cells = ad.read_h5ad(extended['analysis_path'])
    result = json.loads(Path(extended['manifest_path']).read_text())['reference']
    np.testing.assert_array_equal(cells.obsm[epiagent_rdi.INTEGRATED], original.obsm[epiagent_rdi.INTEGRATED])
    assert result['reused_reference_sha256'] == ref['analysis_sha256']
    assert result['zero_shot_sha256'] == file_sha256(tmp_path/'checkpoint')
    for key in ('model_sha256','architecture','batch_label','batch_values','label_column','seed','is_random',
                'max_length','inference_batch_size','device','matching_sha256','sentence_field'):
        assert result[key] == before[key]
        np.testing.assert_equal(cells.uns['epiagent_rdi'][key], original.uns['epiagent_rdi'][key])
    override = rep._execute(rep.RDI_INFER, dict(args, label_column='cell_type', batch_size=2,
                            output_dir=str(tmp_path/'override')), None)
    changed = json.loads(Path(override['manifest_path']).read_text())['reference']
    assert calls[-1]['batch_size'] == changed['zero_shot_sampling']['batch_size'] == 2
    assert changed['inference_batch_size'] == 3
    assert changed['label_column'] == 'cell_type'
    with pytest.raises(ValueError, match='inference settings'):
        rep._execute(rep.RDI_INFER, dict(args, seed=0, output_dir=str(tmp_path/'conflict')), None)


def test_qdm_manifest_only_annotation(tmp_path, monkeypatch):
    import h5py
    write = ad.AnnData.write_h5ad

    def historical(data, path, *a, **kw):
        write(data, path, *a, **kw)
        if 'epiagent_rdi' in data.uns:
            with h5py.File(path, 'r+') as handle:
                del handle['uns/epiagent_rdi/label_column']

    monkeypatch.setattr(ad.AnnData, 'write_h5ad', historical)
    query, ref, _ = _qdm_inputs(tmp_path, monkeypatch)
    assert json.loads(Path(ref['manifest_path']).read_text())['reference']['label_column'] == 'type2'
    out = rep._execute(rep.QDM, dict(query, trained_model_path=ref['manifest_path'],
        trained_model_sha256=ref['manifest_sha256'], output_dir=str(tmp_path/'mapped')), None)
    cells = ad.read_h5ad(out['analysis_path'])
    assert cells.uns['epiagent_qdm']['reference_label'] == 'type2'
    for metric in ('L2', 'cosine'):
        assert set(cells.obs[f'predicted_label_{metric}_k2']) == {'other'}


def test_qdm_reference_settings_across_model_routes(tmp_path, monkeypatch):
    query, ref, model = _qdm_inputs(tmp_path, monkeypatch)
    folder = tmp_path/'integration'
    supplied = dict(**attached(folder/'model.pth'), **attached(folder/'training.json','model_config'))
    separate = dict(model_resource_id='fixture', reference_path=ref['analysis_path'])
    routes = [dict(trained_model_path=ref['manifest_path'], trained_model_sha256=ref['manifest_sha256']),
              dict(separate, **model), dict(separate, **supplied)]
    for i, route in enumerate(routes):
        for override in (False, True):
            explicit = dict(reference_label='cell_type', max_length=9, seed=0, batch_size=2, is_random=True) if override else {}
            out = rep._execute(rep.QDM, dict(query, **route, **explicit, output_dir=str(tmp_path/f'q{i}-{override}')), None)
            meta = ad.read_h5ad(out['analysis_path']).uns['epiagent_qdm']
            assert meta['reference_label'] == ('cell_type' if override else 'type2')
            assert meta['inference'] == dict(device='cpu', batch_ids_supplied=False, seed=0 if override else 17,
                max_length=9 if override else 11, is_random=override, batch_size=2 if override else 3)
            assert meta['reference_inference']['seed'] == 17


def test_qdm_remap_owned_fields(tmp_path, monkeypatch):
    query, ref, _ = _qdm_inputs(tmp_path, monkeypatch)
    first = rep._execute(rep.QDM, dict(query, trained_model_path=ref['manifest_path'],
        trained_model_sha256=ref['manifest_sha256'], output_dir=str(tmp_path/'first')), None)
    forbid_weights(monkeypatch)
    fixed = dict(input_path=first['analysis_path'], reference_path=ref['analysis_path'], k=2)
    def remap(name, **kwargs):
        result = rep._execute(rep.QDM, dict(fixed, output_dir=str(tmp_path/name), **kwargs), None)
        return ad.read_h5ad(result['analysis_path'])
    second = remap('second', reference_label='cell_type')
    original = ad.read_h5ad(first['analysis_path'])
    assert file_sha256(first['analysis_path']) == first['analysis_sha256']
    for metric in ('L2','cosine'):
        column = f'predicted_label_{metric}_k2'
        assert set(original.obs[column]) == {'other'} and 'other' not in set(second.obs[column])
    assert second.uns['epiagent_qdm']['reference_label'] == 'cell_type'
    new_ref = ad.read_h5ad(ref['analysis_path'])
    new_ref.obs['type2'] = 'updated'
    new_ref.write_h5ad(tmp_path/'updated.h5ad')
    fixed['reference_path'] = str(tmp_path/'updated.h5ad')
    updated = remap('another')
    assert set(updated.obs['predicted_label_L2_k2']) == {'updated'}
    assert updated.uns['epiagent_qdm']['reference_sha256'] == file_sha256(fixed['reference_path'])
    fixed['k'] = 3
    plain = remap('neighbors', transfer_labels=False)
    assert plain.obs.equals(ad.read_h5ad(query['input_path']).obs)
    assert plain.uns['epiagent_qdm']['transfer_status'] == 'not requested'
    plain.obs['predicted_label_L2_k3'] = 'original annotation'
    plain.write_h5ad(tmp_path/'user.h5ad')
    fixed['input_path'] = str(tmp_path/'user.h5ad')
    with pytest.raises(ValueError, match='output fields'):
        remap('collision', reference_label='cell_type')


def test_qdm_qualified_coordinates(tmp_path, monkeypatch):
    from agent.tools.analysis import sequence_reference
    query, ref, model = _qdm_inputs(tmp_path, monkeypatch)
    genome = dict(fasta=dict(sha256='a'*64), fai=dict(sha256='b'*64))
    entries = [dict(kind='genome', resource=dict(assembly=a, genome=genome, species=dict(taxonomy_id=9606)))
               for a in ('hg38', 'GRCh38')]
    monkeypatch.setattr(sequence_reference, 'qualified_genome_entries', lambda:entries)
    r = ad.read_h5ad(ref['analysis_path'])
    r.uns['epiagent_rdi'].update(species='NCBITaxon:9606', assembly='GRCh38')
    r.write_h5ad(tmp_path/'equivalent.h5ad')
    args = dict(query, **model, reference_path=str(tmp_path/'equivalent.h5ad'), species='Homo sapiens', assembly='GRCh38')
    source = ad.read_h5ad(query['input_path'])
    source.uns.update(assembly='hg38', species='9606')
    source.var['genome'] = 'GRCh38'
    source.write_h5ad(tmp_path/'qualified.h5ad')
    args['input_path'] = str(tmp_path/'qualified.h5ad')
    resolved = prepare_registered(rep.QDM, args)
    assert (resolved['species'], resolved['assembly']) == ('human', 'hg38')
    mapped = rep._execute(rep.QDM, dict(args, output_dir=str(tmp_path/'mapped')), None)
    stored = ad.read_h5ad(mapped['analysis_path'])
    stored.uns['epiagent_qdm'].update(species='9606', assembly='GRCh38')
    stored.write_h5ad(tmp_path/'stored.h5ad')
    fixed = dict(input_path=str(tmp_path/'stored.h5ad'), reference_path=args['reference_path'],
                 query_task='joint', species='NCBITaxon:9606', assembly='GRCh38')
    rep._execute(rep.QDM, dict(fixed, output_dir=str(tmp_path/'joint')), None)
    for key, value in [('species','mouse'), ('assembly','hg19')]:
        with pytest.raises(ValueError):
            rep._execute(rep.QDM, dict(fixed, **{key:value}, output_dir=str(tmp_path/key)), None)
    stored.uns['epiagent_qdm']['species'] = dict(scientific_name='Homo sapiens', taxonomy_id=9606)
    stored.write_h5ad(fixed['input_path'])
    rep._execute(rep.QDM, dict(fixed, output_dir=str(tmp_path/'qualified')), None)
    stored.uns['epiagent_qdm']['species']['taxonomy_id'] = 10090
    stored.write_h5ad(fixed['input_path'])
    with pytest.raises(ValueError, match='human'):
        rep._execute(rep.QDM, dict(fixed, output_dir=str(tmp_path/'wrong-taxon')), None)
    stored.uns['epiagent_qdm']['species']['taxonomy_id'] = 9606
    stored.write_h5ad(fixed['input_path'])
    entries.pop()
    with pytest.raises(ValueError):
        rep._execute(rep.QDM, dict(fixed, output_dir=str(tmp_path/'unconfirmed')), None)


@pytest.mark.parametrize('known', [True, False])
def test_conditioned_inference_ignores_unrequested_baseline(tmp_path, monkeypatch, known):
    data, args = controlled_reference(tmp_path, monkeypatch, True)
    trained = rep._execute(rep.RDI_TRAIN, args, None)
    values = np.arange(len(data)*4).reshape(len(data),4)
    data.obsm[epiagent_rdi.BASELINE] = values
    if known:
        data.uns['epiagent_rdi'] = dict(zero_shot_sha256='f'*64, seed=94)
    data.write_h5ad(tmp_path/'extra.h5ad')
    infer = {k:v for k,v in args.items() if k not in ('steps','warmup_steps','log_steps','output_dir')}
    infer.update(input_path=str(tmp_path/'extra.h5ad'), trained_model_path=trained['manifest_path'],
                 trained_model_sha256=trained['manifest_sha256'])
    out = rep._execute(rep.RDI_INFER, dict(infer, output_dir=str(tmp_path/'conditioned')), None)
    cells = ad.read_h5ad(out['analysis_path'])
    np.testing.assert_array_equal(cells.obsm[epiagent_rdi.BASELINE], values)
    assert epiagent_rdi.INTEGRATED in cells.obsm
    link = cells.uns['epiagent_rdi']
    assert link.get('zero_shot_sha256') == ('f'*64 if known else None)
    if known:
        assert link['zero_shot_sampling']['seed'] == 94
    assert 'zero_shot_source' not in json.loads(Path(out['manifest_path']).read_text())['reference']
    with pytest.raises(ValueError, match='baseline'):
        rep._execute(rep.RDI_INFER, dict(infer, zero_shot=True, output_dir=str(tmp_path/'both')), None)
