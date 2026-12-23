"""Read scientific metadata supplied alongside a native checkpoint."""
import csv
from agent.tools.data.authority_context import current
from agent.orchestration.scientific_inputs import ScientificDiagnostic, ScientificInputRequirement, ScientificInputRequired


def need(args, key, message, choices=()):
    raise ScientificInputRequired(ScientificInputRequirement(key, key, 'scalar', choices=choices,
                                  messages=(message,)), bindings=args)


def configuration(args):
    if not args.get('weights_path'):
        return None
    if args.get('trained_model_path'):
        raise ValueError('Select one model source.')
    config = {}
    if path := args.get('model_config_path'):
        from .sequence_prediction import read
        sha = args['model_config_sha256']
        context = current()
        config = context.read_manifest(path, sha, read) if context else read(path, sha)
    return model_metadata(config, args['weights_sha256'])


def model_settings(config, args, method):
    settings = dict(config or {})
    for key in ('num_attention_heads', 'use_flash_attn'):
        name = 'num_heads' if method == 'epizoo' and key == 'num_attention_heads' else key
        value = args.get(key)
        if value is not None and settings.setdefault(name, value) != value:
            raise ValueError(f'Conflicting model setting for {name}.')
    if (top_k := args.get('moe_top_k')) is not None:
        if method != 'epizoo' or settings.setdefault('top_k', top_k) != top_k:
            raise ValueError('Conflicting EpiZoo expert routing setting.')
    return settings or None


def pt_decoder_mode(options, saved):
    """A frozen decoder needs an order or a declaration of the full vocabulary."""
    if 'all' in (options.get('feature_mode'), saved.get('feature_mode')):
        return 'all'
    if options.get('decoder_path') or options.get('features') or saved.get('decoder_ccres'):
        return 'explicit'


def write_training(root, record, *companions):
    """Link portable settings to the actual exported parameters and axes."""
    from pathlib import Path
    from agent.tools._file_identity import pins
    from .sequence_prediction import write

    record['files'] = {Path(row['path']).name: row['sha256']
                       for row in pins(root/name for name in ('model.pth', *companions))}
    return write(root/'training.json', record)


def model_metadata(config, weights_sha256):
    """Normalize native settings and exported descriptors without opening the checkpoint."""
    if isinstance(config, list):
        config = {'classes': config}
    if not isinstance(config, dict):
        raise ValueError('Supply a model configuration object or an ordered class list.')
    # A training record's top-level checkpoint_sha256 can identify its
    # starting backbone. Compare only identities of the supplied model itself.
    files = config.get('files')
    exported = files.get('model.pth') if isinstance(files, dict) else None
    checkpoint = config.get('checkpoint')
    digests = (exported.get('sha256') if isinstance(exported, dict) else exported,
               checkpoint.get('sha256') if isinstance(checkpoint, dict) else None,
               config.get('model_sha256'), config.get('weights_sha256'))
    for digest in digests:
        if digest and digest != weights_sha256:
            raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', 'Model configuration identifies different weights.')
    architecture = config.get('architecture')
    declared = config.get('model_class')
    if isinstance(architecture, str):
        if declared and declared.split('.')[-1] != architecture.split('.')[-1]:
            raise ValueError('Conflicting model architecture declarations.')
        declared = architecture
    elif not declared and config.get('encoding') in ('model_state', 'epizoo_seq_model'):
        declared = config.get('type')
    if not isinstance(architecture, dict):
        architecture = config.get('model_config', config.get('config', config))
    if not isinstance(architecture, dict):
        raise ValueError('Supply native model settings as a JSON object.')
    metadata = dict(config, architecture=architecture)
    if declared:
        metadata['model_class'] = declared.split('.')[-1]
    return metadata


def compatible_preprocessing(model, resource, *, joint=False):
    """Match declared axes and preprocessing, including a shared joint token space."""
    from agent.tools.data.scatac_reference import species_match
    files = resource['files']
    if model.get('species') and not species_match(model['species'], resource['species']):
        return (joint and resource['method'] == 'epizoo' and
                model.get('resources', {}).get('checkpoint', {}).get('sha256') == files['checkpoint']['sha256'])
    from .sequence_reference import assembly_labels_match
    if model.get('assembly') and not assembly_labels_match((model['assembly'], resource['assembly'])):
        return False
    return matching_preprocessing_files(model, files)


def preprocessing_identity(*records):
    """Read both recorded resource bindings and the flat H5AD declarations."""
    result = {}
    for record in records:
        for role in ('vocabulary', 'frequency', 'filter'):
            key = role + '_sha256'
            for pin in (record.get(key), record.get('resources', {}).get(role, {}).get('sha256')):
                if pin is not None and result.setdefault(key, pin) != pin:
                    raise ValueError(f'Conflicting preprocessing declarations for {key}')
    return result


def same_scale(prediction, reference):
    import re
    left, right = preprocessing_identity(prediction), preprocessing_identity(reference)
    keys = ['frequency_sha256', 'vocabulary_sha256']
    if prediction.get('method') == 'epizoo' or 'filter_sha256' in left:
        keys.append('filter_sha256')
    for key in keys:
        if key in left and (not isinstance(left[key], str) or not re.fullmatch('[0-9a-f]{64}', left[key])
                            or left[key] != right.get(key, left[key])):
            raise ValueError('Prediction and measured TF-IDF preprocessing differ for ' + key)
    return all(k in left and k in right for k in keys)


def pinned_preprocessing(model):
    pins = preprocessing_identity(model)
    return bool(pins.get('vocabulary_sha256') and pins.get('frequency_sha256')
                and (model.get('method') != 'epizoo' or pins.get('filter_sha256')))


def matching_preprocessing_files(model, files):
    bindings = preprocessing_identity(dict(resources=files))
    return all(pin == bindings.get(key) for key, pin in preprocessing_identity(model).items())


def installed_classes(resource):
    from .sequence_prediction import read
    pin = resource['files']['classes']
    context = current()
    classes = (context.read_manifest(pin['path'], pin['sha256'], read) if context
               else read(pin['path'], pin['sha256']))
    if not isinstance(classes, list) or not classes or any(not isinstance(v, str) or not v.strip() for v in classes):
        raise ValueError('Supply a nonempty classifier vocabulary.')
    # Official EpiAgent demos fit LabelEncoder. Other models own their exact order.
    classes = ordered(classes)
    return sorted(classes) if resource.get('official_classifier') else classes


def ordered(*declarations):
    axis = []
    for values in declarations:
        if not values:
            continue
        labels = _labels(values)
        if axis and labels != axis:
            raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', 'Conflicting declarations for the ordered model labels.')
        axis = labels
    return axis


def _labels(values):
    if isinstance(values, str):
        values = next(csv.reader([values], skipinitialspace=True))
    if isinstance(values, dict):
        if sorted(values.values()) != list(range(len(values))):
            raise ValueError('Model label indices must cover the ordered output axis.')
        values = sorted(values, key=values.get)
    if values and (len(set(values)) != len(values) or any(not str(v).strip() for v in values)):
        raise ValueError('Model labels must be distinct and nonempty.')
    return list(values or ())


def attachments(options, *roles):
    return {str(options[k+'_path']):options[k+'_sha256'] for k in ('weights','model_config',*roles)
            if options.get(k+'_path')}


def prediction_encoder(publication, pins, *, pt=False):
    """Use the encoder selected by the verified prediction for observed cells."""
    from . import cell_representation as rep
    from agent.tools._file_identity import checked_file
    args, info = publication['arguments'], publication['provenance']
    if args.get('weights_path'):
        model = rep._external(rep.PT_PREDICT if pt else rep.OSP_PREDICT,args)
        path, sha = args['weights_path'], args['weights_sha256']
        if pt:
            model['decoder_features'] = info['decoder_features']
        pins.update(attachments(args,'decoder'))
    else:
        parent, pin = args['trained_model_path'],args['trained_model_sha256']
        owner = rep.OWNERS[rep.PT_TRAIN if pt else rep.OSP_TRAIN]
        manifest, trained = owner.publication.selected(parent,pin)
        if info['trained_model_sha256' if pt else 'trained_manifest_sha256'] != pin:
            raise ValueError('Changed prediction encoder')
        model = manifest['training']
        path, sha = trained['model_path'], trained['model_sha256']
        pins[parent] = pin
    model = dict(model, architecture=model_settings(model['architecture'], args, 'epiagent') or {})
    if sha != info['checkpoint_sha256']:
        raise ValueError('Changed prediction encoder')
    checked_file(path,sha)
    pins[path] = sha
    return path, model


def compressed_table(path, **kwargs):
    import pandas as pd
    with open(path,'rb') as handle:
        compression = 'gzip' if handle.read(2) == bytes((31,139)) else None
        handle.seek(0)
        return pd.read_csv(handle, compression=compression, **kwargs)
