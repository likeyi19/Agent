"""Restore native tensor dictionaries. No executable objects from model files."""
from zipfile import is_zipfile


def state_dict(checkpoint):
    import torch
    state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=not hasattr(checkpoint, 'read') and is_zipfile(checkpoint))
    return state.get('state_dict', state)


def layer_count(state, prefix):
    return len({key[len(prefix):].split('.')[0] for key in state if key.startswith(prefix)})


def human_config(state, options=None, *, supervised=False):
    """Native constructor names and their BertConfig equivalents in downloaded training.json."""
    config = dict(options or {})
    for old, new in (('hidden_size', 'embedding_dim'), ('num_hidden_layers', 'num_layers'),
                     ('max_position_embeddings', 'max_rank_embeddings')):
        if old in config:
            config.setdefault(new, config[old])
    inferred = {}
    for key, name, axis in [('cCRE_embedding', 'vocab_size', 0), ('cCRE_embedding', 'embedding_dim', 1),
                            ('rank_embedding', 'max_rank_embeddings', 0),
                            ('fc1_for_RLM', 'MLP_hidden_for_RLM', 0), ('fc1_for_CCA', 'MLP_hidden_for_CCA', 0)]:
        if key+'.weight' in state:
            inferred[name] = state[key+'.weight'].shape[axis]
    if count := layer_count(state, 'EpiAgent_transformer.layers.'):
        inferred['num_layers'] = count
    for key in (*inferred, 'num_attention_heads', 'use_flash_attn'):
        if key in config:
            inferred[key] = config[key]
    if not supervised:
        for label in ('RLM', 'CCA'):
            inferred['pos_weight_for_'+label] = state.get('criterion_'+label+'.pos_weight', False)
    return inferred


def zoo_config(state, config):
    """Infer structural dimensions without imposing the released checkpoint profile."""
    options = dict(config or {})
    for module, name, axis in (('ccre_emb', 'vocab_size', 0), ('ccre_emb', 'emb_dim', 1),
                               ('rank_emb', 'max_rank', 0), ('cancer_emb', 'num_cancer_types', 0),
                               ('signal_decoder.decoders.human', 'human_vocab_size', 0),
                               ('signal_decoder.decoders.mouse', 'mouse_vocab_size', 0),
                               ('cca_head.net.0', 'cca_hidden_dim', 0),
                               ('classifier.fc1', 'classifier_hidden_dim', 0),
                               ('classifier.fc2', 'classifier_mid_dim', 0)):
        for suffix in ('.weight', '.embedding.weight', '.linear.weight'):
            if module+suffix in state:
                options.setdefault(name, state[module+suffix].shape[axis])
                break
    if count := layer_count(state, 'encoder.layers.'):
        options.setdefault('num_layers', count)
        experts = layer_count(state, 'encoder.layers.0.mlp.experts.')
        options.setdefault('use_moe', bool(experts))
        if experts:
            options.setdefault('num_experts', experts)
    return options


def native_config(cls, options):
    # A flat native configuration can also carry labels and scientific metadata.
    from dataclasses import fields
    return cls(**{field.name:options[field.name] for field in fields(cls) if field.name in options})
