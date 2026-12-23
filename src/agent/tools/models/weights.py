"""Restore native tensor dictionaries. No executable objects from model files."""
from zipfile import is_zipfile


def model_parts(checkpoint, *, device='cpu'):
    import torch
    if isinstance(checkpoint, dict):
        return checkpoint, None
    state = torch.load(checkpoint, map_location=device, weights_only=True, mmap=not hasattr(checkpoint, 'read') and is_zipfile(checkpoint))
    if 'parts' in state:
        parts = state['parts']
        return parts['model'], parts.get('classifier')
    return state.get('state_dict', state), None


def state_dict(checkpoint, *, device='cpu'):
    return model_parts(checkpoint, device=device)[0]


def has_parameters(path, prefix):
    # Only ambiguous task weights without axis metadata need inspection before
    # review. Map storages lazily and keep no tensor or model in preparation.
    return any(k.startswith(prefix) for k in state_dict(path, device='meta'))


def classifier_transfer(state, requested):
    if requested is not None:
        return requested
    if any(k.startswith('classifier.') for k in state):
        raise ValueError('Supply the ordered labels of the starting classifier.')
    return True


def layer_count(state, prefix):
    return len({key[len(prefix):].split('.')[0] for key in state if key.startswith(prefix)})


def human_config(state, options=None, *, supervised=False):
    """Native constructor names and their BertConfig equivalents in downloaded training.json."""
    config = dict(options or {})
    for old, new in (('hidden_size', 'embedding_dim'), ('num_hidden_layers', 'num_layers'),
                     ('max_position_embeddings', 'max_rank_embeddings')):
        if old in config and config.setdefault(new, config[old]) != config[old]:
            raise ValueError(f'Conflicting model settings for {new} and {old}.')
    inferred = {}
    dimensions = [('cCRE_embedding', 'vocab_size', 0), ('cCRE_embedding', 'embedding_dim', 1),
                  ('rank_embedding', 'max_rank_embeddings', 0)]
    if not supervised:
        dimensions.extend(('fc1_for_'+name, 'MLP_hidden_for_'+name, 0) for name in ('RLM', 'CCA'))
    for key, name, axis in dimensions:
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


def decoder_sizes(state):
    for species in ('human', 'mouse'):
        for suffix in ('weight', 'linear.weight', 'bias', 'linear.bias'):
            weight = state.get(f'signal_decoder.decoders.{species}.{suffix}')
            if weight is not None and weight.ndim:
                yield species + '_vocab_size', weight.shape[0]
                break


def zoo_config(state, config):
    """Infer structural dimensions without imposing the released checkpoint profile."""
    options = dict(config or {})
    for module, name, axis in (('ccre_emb', 'vocab_size', 0), ('ccre_emb', 'emb_dim', 1),
                               ('rank_emb', 'max_rank', 0), ('cancer_emb', 'num_cancer_types', 0),
                               ('cca_head.net.0', 'cca_hidden_dim', 0),
                               ('classifier.fc1', 'classifier_hidden_dim', 0),
                               ('classifier.fc2', 'classifier_mid_dim', 0)):
        for suffix in ('.weight', '.embedding.weight', '.linear.weight'):
            if module+suffix in state:
                options.setdefault(name, state[module+suffix].shape[axis])
                break
    for key, size in decoder_sizes(state):
        options.setdefault(key, size)
    for loss in ('cca', 'signal'):
        key = loss + '_loss_fn.pos_weight'
        if key in state:
            options.setdefault(loss + '_pos_weight', state[key].item())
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
