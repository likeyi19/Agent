"""CPU checks of independent consumption and the EpiZooSeq embedding boundary."""
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pytest
import torch

from agent.tools.analysis import cell_representation as rep, epizoo_sequence as seq
from agent.tools.data.authority_context import VerificationContext, authority_operation
from agent.tools._file_identity import file_sha256
from test_external_inference import attached, prepare_registered, zoo_backbone


def download(path, destination, owner):
    from agent.application.interactive import _ScientificMatrixArtifact
    from agent.application.matrix_delivery import MatrixDownloadPreparer
    from agent.application.delivery_policy import DeliveryPolicy

    manifest = dict(tool_name=owner.TOOL, contract=owner.CONTRACT)
    artifact = _ScientificMatrixArtifact(None, path, path.parent, file_sha256(path), path.stat().st_size,
                                         owner.CONTRACT, manifest, path.name)
    with MatrixDownloadPreparer(DeliveryPolicy()).prepare(artifact) as transfer:
        destination.write_bytes(b''.join(transfer.iter_chunks()))
        assert file_sha256(destination) == transfer.sha256
    return destination


@pytest.mark.parametrize('slot', ['X', 'counts'])
def test_one_embedding_and_selected_reuse(tmp_path, monkeypatch, zoo_backbone, slot):
    args, _, checkpoint, _, _ = zoo_backbone
    job = dict(input_path=args['input_path'], group_key='label', groups=['A', 'B'],
               count_slot=slot, species='human', assembly='hg38', representation_device='cpu',
               representation_model_resource_id=args['model_resource_id'], representation_max_length=10)
    data = ad.read_h5ad(job['input_path'])
    published = rep._execute(rep.EMBED, dict(args, output_dir=str(tmp_path/'standalone')), None)
    vectors = ad.read_h5ad(published['analysis_path'])
    if slot != 'X':
        data.layers[slot] = data.X
        data.uns.update(matrix_semantics='normalized', layer_semantics={slot:'peak_counts'})
        data.X = None
        data.write_h5ad(job['input_path'])
    stage = tmp_path/'stage'
    stage.mkdir()
    _, targets, groups, features, _, evidence, sources = seq.inputs.training_data(job, stage)
    assert groups == ['A','B'] and not list(stage.iterdir())
    assert evidence['denominator']['group_totals'] == {'A':4, 'B':3}
    assert checkpoint in {Path(pin['path']) for pin in sources}
    np.testing.assert_array_equal(features, vectors.obsm['X_epizoo'][::-1])
    monkeypatch.setattr(rep, '_execute', lambda *a,**kw: pytest.fail('recomputed supplied embeddings'))
    for supplied in [published['analysis_path'], str(tmp_path/'custom.h5ad')]:
        if supplied != published['analysis_path']:
            vectors.uns.clear()
            vectors[::-1].write_h5ad(supplied)
        _, counts, _, actual, _, meta, _ = seq.inputs.training_data(dict(job, embedding_path=supplied), stage)
        np.testing.assert_array_equal(features, actual)
        np.testing.assert_array_equal(targets, counts)
        assert meta['embedding_cell_membership'] == meta['cell_membership']
    vectors.obs['label'] = ['A','B']
    vectors.write_h5ad(supplied)
    with pytest.raises(ValueError, match='disagree'):
        seq.inputs.training_data(dict(job, embedding_path=supplied), stage)
    del vectors.obs['label']
    vectors.write_h5ad(supplied)
    with pytest.raises(ValueError, match='corresponding'):
        seq.inputs.training_data(dict(job, embedding_path=supplied), stage)
    fixed = dict(groups=groups, measurement='pseudobulk_peak_count_cpm')
    result = seq.inputs.training_data(dict(job, embedding_path='unused'), stage, fixed)
    assert result[3] is None and len(result[-1]) == 1


def test_embedding_survives_sequence_failure(tmp_path, monkeypatch, zoo_backbone):
    from types import SimpleNamespace
    from agent.orchestration import (AgentPlan, AgentRequest, AgentRuntime, FileRunStore,
                                     PlanStep, RunStatus, StepOutputRef, build_default_tool_registry)
    from agent.orchestration.prior_outputs import bind_output
    args, *_ = zoo_backbone
    monkeypatch.setattr(rep, 'call', lambda name, args, local: local())
    monkeypatch.setattr(seq, 'call', lambda name, args, local: local())
    observed = []
    def fail(*args):
        observed.append('regions')
        raise ValueError('unavailable sequence reference')
    monkeypatch.setattr(seq.inputs, 'regions', fail)
    job = dict(input_path=args['input_path'], group_key='label', device='cpu', assembly='hg38',
               embedding_path=StepOutputRef('embed', 'analysis_path'), output_dir=str(tmp_path/'model'))
    plan = AgentPlan('work', 'request', 'fixture', (
        PlanStep('embed', rep.EMBED, dict(args, output_dir=str(tmp_path/'vectors'))),
        PlanStep('train', seq.TRAIN, job, ('embed',))))
    store = FileRunStore(tmp_path/'store')
    registry = build_default_tool_registry()
    runtime = AgentRuntime(planner=SimpleNamespace(plan=lambda *a:plan),registry=registry,run_store=store)
    run = runtime.run(AgentRequest('request', 'Embed and train', {}))
    assert run.status is RunStatus.FAILED and observed == ['regions'], run.errors
    assert run.steps[0].verification.passed
    ref = bind_output(store,registry,run.run_id,'embed','dataset')
    assert ref.manifest_sha256 == run.steps[0].result['analysis_sha256']
    assert ad.read_h5ad(run.steps[0].result['analysis_path']).obsm['X_epizoo'].shape == (2,16)


def test_decoder_model_download_and_reuse(tmp_path, monkeypatch, zoo_backbone):
    args, _, checkpoint, _, _ = zoo_backbone
    root = tmp_path/'training'
    with authority_operation(VerificationContext()):
        trained = rep._execute(rep.DI, dict(args, steps=2, warmup_steps=1, output_dir=str(root)), None)
        checkpoint.unlink()
        model = dict(trained_model_path=trained['manifest_path'], trained_model_sha256=trained['manifest_sha256'])
        entry = rep.library().get(args['model_resource_id'])
        from types import SimpleNamespace
        alias = dict(entry, id='replacement')
        with monkeypatch.context() as patch:
            patch.setattr(rep, 'library', lambda: SimpleNamespace(get=lambda key:alias))
            selected = rep._execute(rep.EMBED, dict(args, **model, model_resource_id=alias['id'],
                                    output_dir=str(tmp_path/'selected')), None)
    manifest = json.loads(Path(selected['manifest_path']).read_text())
    used = {Path(f['path']).name for f in manifest['sources']}
    assert used & {p.name for p in root.iterdir()} == {'manifest.json', 'model.pth'}
    owner = rep.OWNERS[rep.DI]
    weights = download(root/'model.pth', tmp_path/'parameters', owner)
    config = download(root/'training.json', tmp_path/'settings', owner)
    record = json.loads(config.read_text())
    assert record['model_class'] == 'EpiZooDI' and str(tmp_path) not in config.read_text()
    root.rename(tmp_path/'detached')
    for name, options in [('configured', attached(config,'model_config')),
                          ('weights', dict(num_attention_heads=2, use_flash_attn=False, moe_top_k=1))]:
        fresh = rep._execute(rep.EMBED, dict(args, **attached(weights), **options, output_dir=str(tmp_path/name)), None)
        np.testing.assert_array_equal(ad.read_h5ad(fresh['analysis_path']).obsm['X_epizoo'],
                                      ad.read_h5ad(selected['analysis_path']).obsm['X_epizoo'])
    with pytest.raises(ValueError, match='routing'):
        rep._execute(rep.EMBED, dict(args, **attached(weights), **attached(config,'model_config'),
                     moe_top_k=2, output_dir=str(tmp_path/'wrong-routing')), None)
    with pytest.raises(ValueError, match='different weights'):
        rep._external(rep.EMBED, dict(weights_path=str(weights), weights_sha256='f'*64, **attached(config,'model_config')))


def test_bundle_prediction_without_mandatory_renderer(tmp_path, monkeypatch):
    from epizoo.models import epizoo_seq
    from agent.application.sequence_delivery import figure_roles

    class TinySeam(torch.nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.proj = torch.nn.Linear(1, cfg.emb_dim)
        def forward(self, input_ids, attention_mask):
            return self.proj(input_ids.float().mean(dim=1, keepdim=True))
    monkeypatch.setattr(epizoo_seq, 'SEAM', TinySeam)
    monkeypatch.setattr(seq, 'call', lambda name, args, local:local())
    groups = ['B','A']
    cfg = epizoo_seq.EpiZooSeqConfig(str(seq.native.config_directory()), seq_emb_dim=2, hidden_dim=3)
    model = epizoo_seq.EpiZooSeq(np.eye(2, dtype='f4'), cfg)
    path = tmp_path/'raw'
    torch.save(model.state_dict(), path)
    bundle = tmp_path/'opaque'
    seq.native.save_bundle(bundle, model, path, groups, 'counts', 'human', 24)
    def predict(name, **extras):
        result = seq.shared.predict_regulatory_sequences(str(tmp_path/name), sequence='ACGTACGTACGT',
                                                         device='cpu', **attached(bundle), **extras)
        manifest, _ = seq.shared.load(result['manifest_path'], result['manifest_sha256'])
        assert result['conditions'] == groups
        assert bool(figure_roles(manifest)) == (tmp_path/name/'accessibility.png').exists() == bool(extras)
        return np.load(tmp_path/name/'predictions.npz')['scores']
    with monkeypatch.context() as patch:
        patch.setattr(seq, '_plot_prediction', lambda *a: pytest.fail('unexpected drawing'))
        plain = predict('plain')
    np.testing.assert_array_equal(plain, predict('drawn', plot=True))
    parent = tmp_path/'plain/manifest.json'
    row, = json.loads((parent.parent/'sequence-records.json').read_text())
    observed = tmp_path/'observed.tsv'
    observed.write_text('sequence_id\tsequence_sha256\tcondition\tmeasurement\tvalue\tprovenance\n'
        + ''.join(f"{row['sequence_id']}\t{row['sequence_sha256']}\t{g}\tcounts\t1\tmatched\n" for g in groups))
    reports = []
    monkeypatch.setattr(seq, '_predict', lambda *a: pytest.fail('repeated prediction'))
    for name, settings in [('default', {}), ('numbers', dict(plot=False))]:
        root = tmp_path/name
        result = seq.shared.execute_evaluation(dict(prediction_manifest_path=str(parent),
            prediction_manifest_sha256=file_sha256(parent), observations_path=str(observed),
            observations_sha256=file_sha256(observed), output_dir=str(root), **settings))
        reports.append((result['metrics_sha256'], file_sha256(root/'matched-accessibility.tsv')))
        manifest, _ = seq.shared.load(result['manifest_path'], result['manifest_sha256'])
        assert bool(figure_roles(manifest)) == (root/'evaluation.png').exists() == (name == 'default')
    assert reports[0] == reports[1]
    with pytest.raises(ValueError, match='model settings'):
        settings = tmp_path/'mismatch'
        settings.write_text(json.dumps(dict(groups=groups[::-1])))
        seq.external_metadata(dict(**attached(bundle), **attached(settings, 'model_config')))
    assert seq.shared.sequence_figure_names(seq.TRACK_KIND, {}) == ('accessibility.png',)
    assert not seq.shared.sequence_figure_names(seq.TRACK_KIND, {'n_figures':0})


def test_legacy_integrated_model_without_auxiliary_files(tmp_path, monkeypatch):
    from test_epiagent_rdi import controlled_reference
    _, args = controlled_reference(tmp_path, monkeypatch, True)
    with authority_operation(VerificationContext()):
        trained = rep._execute(rep.RDI, args, None)
        options = {k:v for k,v in args.items() if k not in ('steps', 'warmup_steps', 'log_steps')}
        output = rep._execute(rep.RDI_INFER, dict(options, trained_model_path=trained['manifest_path'],
            trained_model_sha256=trained['manifest_sha256'], output_dir=str(tmp_path/'inference')), None)
    sources = json.loads(Path(output['manifest_path']).read_text())['sources']
    assert {Path(f['path']).name for f in sources if Path(f['path']).parent == Path(args['output_dir'])} == {
        'model.pth', 'manifest.json'}
    np.testing.assert_array_equal(ad.read_h5ad(output['analysis_path']).obsm['X_epiagent_rdi'],
                                  ad.read_h5ad(trained['analysis_path']).obsm['X_epiagent_rdi'])


def test_pt_explicit_feature_order_bound_to_weights():
    from agent.tools.models.epiagent_pt import decoder_axis, _axes
    data = ad.AnnData(np.zeros((1, 3)))
    data.var_names = ['a','b','c']
    graph = {'genes':['g']}
    saved = dict(graph=graph, decoder_axis_sha256=_axes(graph, [2, 0])[1])
    options = dict(weights_path='upload', features=['c', 'a'])
    np.testing.assert_array_equal(decoder_axis(data, None, options, saved), [2, 0])
    with pytest.raises(ValueError, match='order differs'):
        decoder_axis(data, None, dict(options, features=['a', 'c']), saved)


def test_pt_full_axis_preparation_matches_execution(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from agent.orchestration import build_default_tool_registry
    from agent.orchestration.scientific_inputs import ScientificInputRequired
    from agent.tools.analysis.unified_annotation import Gene, Vocabulary
    from agent.tools.models import epiagent_pt

    data = ad.AnnData(np.zeros((1,3)))
    data.var_names = ['a','b','c']
    graph = dict(genes=['G'])
    config = tmp_path/'settings'
    config.write_text(json.dumps(dict(graph=graph, feature_mode='top', decoder_features=3,
        decoder_axis_sha256=epiagent_pt._axes(graph, [0,1,2])[1])))
    args = dict(input_path='query', weights_path='unopened', weights_sha256='a'*64,
                target_genes=['G'], query_population='control_only', **attached(config,'model_config'))
    ctx = SimpleNamespace(tool=build_default_tool_registry().get(rep.PT_PREDICT), admitted={},
        coordinate_context=lambda *a,**kw:dict(species='human',assembly='hg38',conflicts=()),
        existing=lambda _:None, properties=lambda *a:{'measurement.X':'peak_counts'})
    entry = dict(id='fixture', kind='representation_model', resource=dict(
        species='human', method='epiagent', assembly='hg38', files={}))
    monkeypatch.setattr(rep,'library',lambda:SimpleNamespace(entries=lambda:[entry]))
    monkeypatch.setattr(rep.perturbation_panel, 'vocabulary', lambda **kw:Vocabulary([Gene('HGNC:1','G')]))
    with pytest.raises(ScientificInputRequired) as missing:
        rep.prepare_operation(args, ctx, tool=rep.PT_PREDICT)
    assert missing.value.requirements[0].argument == 'decoder_path'
    prepared = rep.prepare_operation(dict(args, feature_mode='all'), ctx, tool=rep.PT_PREDICT)
    saved = rep._external(rep.PT_PREDICT, prepared)
    np.testing.assert_array_equal(epiagent_pt.decoder_axis(data, None, prepared, saved), [0,1,2])
    with pytest.raises(ValueError, match='order differs'):
        epiagent_pt.decoder_axis(data, None, dict(prepared, features=['c','a','b']), saved)


def test_supplied_cell_species_and_independent_group_targets(tmp_path, monkeypatch):
    from scipy.sparse import csr_matrix

    data = ad.AnnData(shape=(2,2), layers={'raw':csr_matrix([[1,2],[3,0]])}, uns=dict(species='human'))
    data.obs['group'] = ['A','B']
    data.write_h5ad(tmp_path/'counts')
    vectors = ad.AnnData(obs=data.obs.iloc[::-1], obsm={'X_epizoo':np.eye(2, dtype='f4')})
    monkeypatch.setattr(rep, '_execute', lambda *a,**kw:pytest.fail('recomputed supplied embeddings'))
    args = dict(input_path=str(tmp_path/'counts'), count_slot='raw', group_key='group',
                embedding_path=str(tmp_path/'vectors'), sequence_species='mouse')
    vectors.uns['representation'] = dict(species='mouse')
    vectors.write_h5ad(args['embedding_path'])
    with pytest.raises(ValueError, match='species'):
        seq.inputs.training_data(args, tmp_path)
    fixed = dict(groups=['A','B'], measurement='pseudobulk_peak_count_cpm')
    assert seq.inputs.training_data(args, tmp_path, fixed)[3] is None
    for info in ({}, dict(species=9606), dict(species='Homo sapiens'),
                 dict(species=dict(scientific_name='Homo sapiens', taxonomy_id=9606))):
        vectors.uns = info
        vectors.write_h5ad(args['embedding_path'])
        result = seq.inputs.training_data(args, tmp_path)
        np.testing.assert_array_equal(result[3], np.eye(2)[::-1])
        if not info:
            assert result[5]['embedding_context']['species'] == 'human'
    with pytest.raises(ValueError, match='species'):
        seq.inputs.training_data(dict(args, species='mouse'), tmp_path)
    targets = ad.AnnData(np.eye(2), uns=dict(species='mouse', assembly='mm10', matrix_semantics='counts'))
    targets.obs_names = ['A','B']
    targets.write_h5ad(tmp_path/'targets')
    group_args = dict(accessibility_path=str(tmp_path/'targets'), group_key='group',
                      embedding_path=args['embedding_path'], measurement='counts', sequence_species='mouse',
                      split_mode='all')
    monkeypatch.setattr(seq, 'prepare_genome', lambda args, ctx, species:args)
    group_args = prepare_registered(seq.TRAIN, group_args)
    assert group_args['assembly'] == 'mm10' and 'species' not in group_args
    np.testing.assert_array_equal(seq.inputs.training_data(group_args, tmp_path)[3], np.eye(2)[::-1])


def test_joint_export(tmp_path):
    import pandas as pd
    from scipy.sparse import csr_matrix
    from agent.tools.analysis import species_model, ccre_evolution
    from epizoo.models.epizoo_x import EpiZooX, EpiZooXConfig
    torch.manual_seed(123)
    cfg = EpiZooXConfig(emb_dim=16, vocab_size=9, num_layers=1, max_rank=16, use_flash_attn=False)
    weights = tmp_path/'weights'
    torch.save(EpiZooX(cfg).state_dict(), weights)
    args = dict(device='cpu', max_length=12, batch_size=2, **attached(weights))
    config = dict(vocabulary_kind='joint', weights_sha256=args['weights_sha256'], architecture=vars(cfg))
    rows = []
    for role, species, assembly, taxon, tokens in [
            ('anchor', 'Homo sapiens', 'hg38', 9606, [4, 5, 6]), ('partner', 'Mus musculus', 'mm10', 10090, [4, 7, 8])]:
        config[role] = dict(species=species, assembly=assembly, n_features=3,
                            identity=dict(taxonomy_id=taxon, scientific_name=species))
        prefix = '' if role == 'anchor' else 'partner_'
        bed = tmp_path/(role+'.bed')
        bed.write_text(''.join(f'chr1\t{i}\t{i+1}\n' for i in range(3)))
        args.update(attached(bed, 'anchor_vocabulary' if role == 'anchor' else 'model_vocabulary'))
        cells = ad.AnnData(csr_matrix([[1, 0, 2], [0, 1, 0]], dtype='float32'),
                           uns=dict(species=species, assembly=assembly, matrix_semantics='peak_counts'))
        cells.var_names = [f'chr1:{i}-{i+1}' for i in range(3)]
        cells.write_h5ad(tmp_path/role)
        args[prefix+'input_path'] = str(tmp_path/role)
        for i, token in enumerate(tokens):
            rows.append((role, i, cells.var_names[i], token, role+'_specific' if i else 'shared'))
    members = tmp_path/'members'
    pd.DataFrame(rows, columns=['role', 'original_index', 'region', 'joint_token', 'category']).to_csv(members, sep='\t', compression='gzip', index=False)
    settings = tmp_path/'config'
    settings.write_text(json.dumps(config))
    out = tmp_path/'trained'
    args.update(attached(members, "joint_members"), **attached(settings, "model_config"))
    result = rep._execute(species_model.POSTTRAIN, dict(args, steps=2, warmup_steps=1, output_dir=str(out)), None)
    trained = json.loads((out/'training.json').read_text())
    assert trained['checkpoint_sha256'] == args['weights_sha256'] != trained['files']['model.pth']
    assert trained["files"]["joint-members.tsv.gz"] == args["joint_members_sha256"]
    assert trained['token_offset'] == 4 and trained['n_features'] == 5
    for role in ('anchor', 'partner'):
        assert trained[role]['identity'] == config[role]['identity'] and trained[role]['df_corpus_cells'] == 2
    ccre_evolution.execute(ccre_evolution.EXTRACT, dict(trained_model_path=result["manifest_path"],
        trained_model_sha256=result["manifest_sha256"], output_dir=str(tmp_path/"ccres")), None)
    assert ad.read_h5ad(tmp_path/"ccres"/"ccre-embeddings.h5ad").n_obs == 5
    use = dict(input_path=args['partner_input_path'], dataset_role='partner', output_dir=str(tmp_path/'vectors'),
               device='cpu', max_length=12, matrix_semantics='peak_counts')
    for role, name in [('weights', 'model.pth'), ('model_config', 'training.json'), ('joint_members', 'joint-members.tsv.gz'),
                       ('model_vocabulary', 'vocabulary.bed'), ('partner_frequency', 'partner-df.npy')]:
        use.update(attached(out/name, role))
    embedding = rep._execute(rep.EMBED, use, None)
    assert ad.read_h5ad(embedding['analysis_path']).obsm['X_epizoo'].shape == (2, 16)


@pytest.mark.parametrize('declared', ['inferred', 'explicit', 'scoped'])
def test_independent_peak_and_cell_assemblies(tmp_path, monkeypatch, zoo_backbone, declared):
    import pysam
    from types import SimpleNamespace
    from agent.tools._file_identity import file_closure
    from agent.orchestration.scientific_inputs import ScientificInputRequired

    args, *_ = zoo_backbone
    cells = ad.read_h5ad(args['input_path'])
    cells.uns.update(species='Homo sapiens', assembly='hg38', matrix_semantics='peak_counts')
    cells.write_h5ad(args['input_path'])
    target = ad.AnnData(np.array([[2., 3.], [1., 0.]]),
                        uns=dict(species='mouse', assembly='mm10', matrix_semantics='counts'))
    target.obs_names = ['A', 'B']
    target.var_names = ['chr1:0-3', 'chr1:4-8']
    target.write_h5ad(tmp_path/'targets')
    fasta = tmp_path/'mouse.fa'
    fasta.write_text('>chr1\nAACCGGTT\n')
    pysam.faidx(str(fasta))
    files = file_closure([fasta, str(fasta)+'.fai'])
    genome = dict(assembly='mm10', species=dict(scientific_name='Mus musculus', taxonomy_id=10090),
                  genome=dict(fasta=files[0], fai=files[1]))
    entry = dict(kind='genome', id='mouse', resource=genome, files=files)
    catalog = rep.library()
    library = SimpleNamespace(entries=lambda: [entry, *catalog.entries()], check=lambda row: row['resource'])
    monkeypatch.setattr(seq.shared, 'library', lambda: library)
    monkeypatch.setattr(seq.inputs.sequence_reference, 'library', lambda: library)
    job = dict(input_path=args['input_path'], group_key='label', accessibility_path=str(tmp_path/'targets'),
               sequence_species='mouse', split_mode='all', representation_device='cpu', representation_max_length=10)
    if declared == 'explicit':
        job.update(species='human', assembly='mm10')
    scope = dict(species='human', assembly='hg38') if declared == 'scoped' else {}
    prepared = prepare_registered(seq.TRAIN, job, source_coordinates=scope)
    assert prepared['species'] == 'human' and prepared['assembly'] == 'mm10'
    assert prepared['representation_model_resource_id'] == args['model_resource_id']
    stage = tmp_path/'stage'
    stage.mkdir()
    var, values, groups, vectors, _, evidence, _ = seq.inputs.training_data(prepared, stage)
    assert not list(stage.iterdir()) and groups == ['A', 'B']
    assert evidence['embedding_context']['assembly'] == 'hg38'
    np.testing.assert_array_equal(values, target.X.T)
    sequences, _, reference, _ = seq.inputs.regions(prepared, var, evidence['source_assembly'])
    assert reference['assembly'] == 'mm10' and sequences == ['AAC', 'GGTT']
    published = rep._execute(rep.EMBED, dict(args, output_dir=str(tmp_path/'standalone')), None)
    np.testing.assert_array_equal(vectors, ad.read_h5ad(published['analysis_path']).obsm['X_epizoo'][::-1])
    np.testing.assert_array_equal(seq.inputs.training_data(job, stage)[3], vectors)
    for field, value in [('species', 'mouse'), ('representation_assembly', 'hg19')]:
        with pytest.raises(ScientificInputRequired) as conflict:
            prepare_registered(seq.TRAIN, {**job, field: value})
        assert conflict.value.requirements[0].argument == field
    with pytest.raises(ValueError, match='assembly'):
        seq.inputs.regions(dict(prepared, assembly='hg38'), var, evidence['source_assembly'])


def test_portable_species_preparation_without_genome(tmp_path, monkeypatch):
    from agent.tools.analysis import species_model
    from agent.orchestration.scientific_inputs import ScientificDiagnostic

    monkeypatch.setattr(species_model, 'library', lambda: pytest.fail('historical genome lookup'))
    cells = ad.AnnData(np.eye(2), uns=dict(species='human', assembly='hg38', matrix_semantics='peak_counts'))
    cells.write_h5ad(tmp_path/'cells')
    config = tmp_path/'settings'
    record = dict(model_class='EpiZooX', species='Homo sapiens', assembly='hg38', genome_resource='old-lab')
    config.write_text(json.dumps(record))
    job = dict(input_path=str(tmp_path/'cells'), weights_path='unopened', weights_sha256='a'*64,
               model_vocabulary_path='vocabulary', **attached(config, 'model_config'))
    prepared = prepare_registered(rep.EMBED, job)
    assert (prepared['species'], prepared['assembly']) == ('Homo sapiens', 'hg38')
    job['species'] = prepared['species']
    for key, value in [('species', 'Mus musculus'), ('assembly', 'hg19'),
                       ('identity', dict(scientific_name='Homo sapiens', taxonomy_id=10090)),
                       ('identity', dict(scientific_name='Mus musculus', taxonomy_id=10090))]:
        config.write_text(json.dumps({**record, key: value}))
        with pytest.raises(ScientificDiagnostic, match='species|assembly'):
            prepare_registered(rep.EMBED, dict(job, **attached(config, 'model_config')))


def test_track_metrics_and_figure_use_the_same_matches(tmp_path):
    np.savez(tmp_path/'genomic-track.npz', chrom='chr1', positions=np.arange(4),
             scores=np.arange(4)[:,None], groups=['A'])
    truth = tmp_path/'observed.tsv'
    truth.write_text('chrom\tposition\tcondition\tmeasurement\tassembly\tvalue\n'
                     + ''.join(f'chr1\t{i}\tA\tcounts\thg38\t{i}\n' for i in (3,1,0)))
    parent = dict(provenance=dict(reference=dict(assembly='hg38')))
    results = []
    for name, options in [('view',{}), ('plain',dict(plot=False))]:
        root = tmp_path/name
        root.mkdir()
        metrics = seq._evaluate_track(options, root, tmp_path, parent, dict(measurement='counts'), truth, False)
        assert metrics['metrics'][0]['pcc'] == pytest.approx(1)
        assert (root/'evaluation.png').exists() == (name == 'view')
        results.append([file_sha256(root/f) for f in ('matched-accessibility.tsv','epizoo-metrics.json')])
    assert results[0] == results[1]
