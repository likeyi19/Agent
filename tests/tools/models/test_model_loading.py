"""Native CPU checkpoints with deliberately non-default dimensions and settings."""
import pytest
import torch

from agent.tools._file_identity import file_sha256
from agent.tools.analysis.native_model_objects import build_model, descriptor
from agent.tools.models import epiagent, epizoo


HUMAN = dict(vocab_size=15, embedding_dim=16, num_layers=1, max_rank_embeddings=20,
             num_attention_heads=2, use_flash_attn=False)
ZOO = dict(vocab_size=24, human_vocab_size=8, mouse_vocab_size=12, emb_dim=16,
           max_rank=16, num_layers=1, num_heads=2, use_flash_attn=False, top_k=1,
           num_experts=3, cca_hidden_dim=7, init_range=0.04)


@pytest.mark.parametrize('task', ['EpiZooAnno', 'EpiZooDI', 'EpiZooCancer'])
def test_direct_destination_and_consumed_parameters(tmp_path, monkeypatch, task):
    from epizoo.models.epizoo import EpiZoo, EpiZooConfig, init_weights
    from epizoo.models.epizoo_anno import EpiZooAnno, EpiZooAnnoConfig
    from epizoo.models.epizoo_di import EpiZooDI
    from epizoo.models.epizoo_cancer import EpiZooCancer, EpiZooCancerConfig

    cfg = EpiZooConfig(**ZOO)
    state = EpiZoo(cfg).state_dict()
    if task == 'EpiZooAnno':
        state = {k:v for k,v in state.items() if k.startswith(('ccre_emb.', 'seq_emb.', 'rank_emb.', 'encoder.'))}
        state['cca_head.net.0.weight'] = torch.empty(0)
        expected = EpiZooAnno(EpiZooAnnoConfig(**{k:v for k,v in ZOO.items() if k in EpiZooAnnoConfig.__dataclass_fields__},
                                                num_classes=2))
        torch.manual_seed(11)
        expected.classifier.apply(lambda m: init_weights(m, cfg.init_range))
    elif task == 'EpiZooDI':
        state.pop('signal_loss_fn.pos_weight')
        expected = EpiZooDI(cfg)
    else:
        expected = EpiZooCancer(EpiZooCancerConfig(**ZOO, num_cancer_types=2)).eval()
        torch.manual_seed(11)
        expected.cancer_emb.reset_parameters()
    expected.load_state_dict({k:state.get(k,v) for k,v in expected.state_dict().items()})
    state.pop('cca_loss_fn.pos_weight', None)
    path = tmp_path/'model'
    torch.save(dict(state_dict=state), path)
    monkeypatch.setattr(epizoo, '_checkpoint_bytes_snapshot', lambda *_: pytest.fail('second scan'))
    reads = []
    load = torch.load
    def observe(file, **kw):
        assert kw['weights_only'] and kw['mmap']
        reads.append(file)
        return load(file, **kw)
    monkeypatch.setattr(torch, 'load', observe)
    settings = dict(config=dict(num_heads=2, top_k=1, use_flash_attn=False, init_range=0.04),
                    architecture=task, classes=['B','A'], cancer_labels=['B','A'])
    torch.manual_seed(11)
    actual = build_model('epizoo', path, **settings, verified_sha256=file_sha256(path))
    assert reads == [path]
    assert actual.cfg == expected.cfg and actual.training == expected.training
    assert [k for k,p in actual.named_parameters() if p.requires_grad] == [
        k for k,p in expected.named_parameters() if p.requires_grad]
    torch.testing.assert_close(actual.state_dict(), expected.state_dict(), atol=0, rtol=0)
    if task == 'EpiZooDI':
        assert isinstance(actual.signal_loss_fn, torch.nn.MSELoss)
        assert actual._agent_synthesized_checkpoint_buffers == ('cca_loss_fn.pos_weight',)
    key = 'rank_emb.weight' if task == 'EpiZooAnno' else 'signal_decoder.decoders.human.bias'
    state.pop(key)
    path = tmp_path/'incomplete'
    torch.save(state, path)
    with pytest.raises(RuntimeError, match=key):
        build_model('epizoo', path, **settings, verified_sha256=file_sha256(path))


def test_lora_scale_trainability_and_buffer_identity(tmp_path):
    from epizoo.models.epizoo import EpiZoo, EpiZooConfig
    from epizoo.models.lora import apply_lora_to_decoder, apply_lora_to_embedding, apply_lora_to_transformer
    model = EpiZoo(EpiZooConfig(**ZOO, cca_pos_weight=2.5))
    options = dict(r=3, alpha=15, dropout=0.2)
    apply_lora_to_embedding(model, **options)
    apply_lora_to_transformer(model.encoder, **options)
    apply_lora_to_decoder(model.signal_decoder, **options)
    path = tmp_path/'weights'
    torch.save(model.state_dict(), path)
    restored = epizoo.load_model(path, config=ZOO, lora=dict(alpha=15, dropout=0.2))
    assert restored.cfg == model.cfg
    assert restored.ccre_emb.scaling == restored.signal_decoder.decoders['human'].scaling == 5
    assert restored.ccre_emb.dropout.p == 0.2
    assert restored.signal_decoder.decoders['mouse'].out_features == 12
    assert {k:p.requires_grad for k,p in restored.named_parameters()} == {
        k:p.requires_grad for k,p in model.named_parameters()}
    torch.testing.assert_close(restored.state_dict(), model.state_dict())
    # Re-enter the native training path without wrapping the restored layers twice.
    from agent.tools.analysis.native_model_objects import build_trainer
    before = dict(restored.named_parameters())
    trainer = build_trainer(restored, [], dict(device='cpu', max_steps=3, warmup_steps=1),
                            restored._agent_native_lora, tmp_path)
    assert dict(trainer.model.named_parameters()) == before
    assert {id(p) for group in trainer.optimizer.param_groups for p in group['params']} == {
        id(p) for p in before.values() if p.requires_grad}
    torch.testing.assert_close(trainer.model.state_dict(), model.state_dict())
    with pytest.raises(ValueError, match='cca_loss_fn'):
        epizoo.load_model(path, config=dict(ZOO, cca_pos_weight=3))
    with pytest.raises(ValueError, match='vocabulary'):
        epizoo.check_vocabulary(restored, 'mouse')


@pytest.mark.parametrize('task', ['EpiAgent_supervised', 'EpiAgent_BC', 'EpiAgent_OSP', 'EpiAgent_MSE'])
def test_human_backbone_and_exported_native_settings(tmp_path, task):
    from epiagent.model import EpiAgent, classifier
    source = EpiAgent(**HUMAN, MLP_hidden_for_CCA=13, MLP_hidden_for_RLM=7)
    path = tmp_path/'weights'
    torch.save(source.state_dict(), path)
    torch.manual_seed(3)
    actual = build_model('epiagent', path, architecture=task, classes=['z','a'],
                         config=dict(num_attention_heads=2, use_flash_attn=False, batch_num=2))
    assert actual.config.hidden_size == 16 and actual.config.num_attention_heads == 2
    for name, value in source.named_parameters():
        if task != 'EpiAgent_supervised' or name in actual.state_dict():
            torch.testing.assert_close(actual.get_parameter(name), value, rtol=0, atol=0)
    if task == 'EpiAgent_supervised':
        torch.manual_seed(3)
        torch.testing.assert_close(actual.classifier.state_dict(), classifier(16,2).state_dict())
        with pytest.raises(RuntimeError, match='size mismatch'):
            epiagent.load_classifier(path, ['a','b'], 'cpu', from_backbone=True, config=dict(HUMAN,embedding_dim=32))
    elif task == 'EpiAgent_BC':
        assert actual.batch_embedding.weight.requires_grad and actual.criterion_CCA.pos_weight.item() == 1
    else:
        assert isinstance(actual.criterion_SR, torch.nn.MSELoss)
    path = tmp_path/'exported.pth'
    saved = descriptor(actual, path)
    restored = build_model('epiagent', path, architecture=saved['architecture'], classes=saved['classes'],
                           config=saved['config'], from_backbone=False)
    torch.testing.assert_close(actual.state_dict(), restored.state_dict())
    assert restored.config.num_attention_heads == 2 and restored.config.use_flash_attn is False


def test_wrapped_legacy_seam_and_fixed_group_rows(tmp_path, monkeypatch):
    from epizoo.models import seam
    from agent.tools.models import epizoo_sequence
    from types import SimpleNamespace
    monkeypatch.setattr(seam.AutoConfig, 'from_pretrained', lambda *a, **k: SimpleNamespace(hidden_size=4))
    monkeypatch.setattr(seam.AutoModel, 'from_config', lambda *a, **k: torch.nn.Linear(4,4))
    original = seam.SEAM(seam.SEAMConfig('unused', emb_dim=3))
    path = tmp_path/'seam'
    torch.save(dict(state_dict=original.state_dict()), path, _use_new_zipfile_serialization=False)
    actual = build_model('epizoo', path, architecture='SEAM')
    torch.testing.assert_close(original.state_dict(), actual.state_dict())
    rows = [[1.,2.],[4.,3.]]
    predictor = epizoo_sequence.build_model(rows, dict(hidden_dim=5), seam=path)
    torch.testing.assert_close(original.state_dict(), predictor.seam.state_dict())
    assert predictor.head[0].in_features == 5
    path = tmp_path/'predictor'
    torch.save(predictor.state_dict(), path)
    restored = epizoo_sequence.build_model(rows, {}, checkpoint=path)
    torch.testing.assert_close(predictor.state_dict(), restored.state_dict())
    torch.testing.assert_close(restored.cell_type_emb, torch.tensor(rows))


@pytest.mark.parametrize('evidence', ['shape', 'config', 'both'])
def test_annotation_preserves_species_boundary(tmp_path, monkeypatch, evidence):
    from dataclasses import replace
    from epizoo.models.epizoo import EpiZoo, EpiZooConfig

    mouse = replace(epizoo.MOUSE_CONFIG, retained_ccres=12, species_offset=8)
    monkeypatch.setitem(epizoo._SPECIES_BY_NAME, 'mouse', mouse)
    shifted = dict(ZOO, human_vocab_size=9, mouse_vocab_size=11)
    state = EpiZoo(EpiZooConfig(**shifted)).state_dict()
    if evidence == 'config':
        state = {k:v for k,v in state.items() if not k.startswith('signal_decoder.')}
    path = tmp_path/'weights'
    torch.save(state, path)
    config = shifted if evidence == 'config' else ZOO if evidence == 'both' else dict(num_heads=2)
    model = build_model('epizoo', path, architecture='EpiZooAnno', classes=['a','b'],
                        config=config, verified_sha256=file_sha256(path))
    assert model.cfg.vocab_size == 24
    with pytest.raises(ValueError, match='vocabulary'):
        epizoo.check_vocabulary(model, 'mouse')
