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
    if isinstance(config, list):
        config = {'classes': config}
    # A training record's top-level checkpoint_sha256 can identify its
    # starting backbone. Compare only identities of the supplied model itself.
    files = config.get('files')
    exported = files.get('model.pth') if isinstance(files, dict) else None
    checkpoint = config.get('checkpoint')
    digests = (exported.get('sha256') if isinstance(exported, dict) else exported,
               checkpoint.get('sha256') if isinstance(checkpoint, dict) else None,
               config.get('model_sha256'), config.get('weights_sha256'))
    for digest in digests:
        if digest and digest != args['weights_sha256']:
            raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', 'Model configuration identifies different weights.')
    architecture = config.get('architecture')
    if isinstance(architecture, str):
        config = {'model_class': architecture, **config}
    if not isinstance(architecture, dict):
        architecture = config.get('model_config', config.get('config', config))
    return dict(config, architecture=architecture)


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
