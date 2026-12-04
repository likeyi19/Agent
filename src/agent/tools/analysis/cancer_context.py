"""Bind observed cancer labels to a trained EpiZooCancer vocabulary."""
from collections import Counter
import json

from agent.orchestration.scientific_inputs import (
    ScientificDiagnostic, ScientificInputRequired, ScientificInputRequirement,
)
from . import categorical


MODEL_TYPE = 'epizoo_cancer'
CONTEXT_PARAMETERS = ('cancer_column', 'cancer_label')


def is_cancer(training):
    return bool(training and training.get('model_type') == MODEL_TYPE)


def official_resource(resource):
    from agent.tools.models.epizoox import OFFICIAL_CHECKPOINT

    return (resource['method'] == 'epizoo' and resource['species'] == 'human'
            and resource['assembly'] == 'hg38' and 'classes' not in resource['files']
            and resource['files']['checkpoint']['sha256'] == OFFICIAL_CHECKPOINT)


def _exact_values(values):
    observed = values.dropna().unique()
    if len(set(map(str, observed))) != len(observed):
        raise ValueError('Cancer labels must have distinct text values.')
    for label in observed:
        categorical.label_token(label, source='Cancer observation field')
    return values.map(str).where(values.notna())


def _selection(selected, choices):
    if selected == 'all' and 'all' not in choices:
        selected = choices
    if isinstance(selected, str):
        if selected in choices:
            selected = [selected]
        elif selected.lstrip().startswith('['):
            selected = json.loads(selected)
        else:
            selected = [part.strip() for part in selected.split(',')]
    if (not isinstance(selected, (list, tuple)) or not selected
            or any(not isinstance(label, str) for label in selected)
            or len(selected) != len(set(selected)) or set(selected) - set(choices)):
        raise ValueError('Select distinct observed cancer labels supported by the initial or continued model.')
    return list(selected)


def _training_values(values, parent):
    observed = set(values.dropna())
    return tuple(sorted(observed & parent['cancer_label_mapping'].keys() if parent else observed))


def prepare_training(args, context, parent):
    source = context.existing(args['input_path']) if args.get('input_path') else None
    if not source:
        return
    fields = source.fields('obs')
    column = args.get('cancer_column')
    if column is None and parent and parent['cancer_column'] in fields:
        column = parent['cancer_column']
    if column is None:
        _ask(args, 'cancer_column', fields, 'Select the observation field with measured cancer-type labels.')
    try:
        _, raw = categorical.observations(source.path, source.sha256, column)
        choices = _training_values(_exact_values(raw), parent)
        if not choices:
            raise ValueError('The selected observation field contains no compatible cancer labels.')
        selected = args.get('cancer_labels')
        if selected is None and len(choices) > 1:
            _ask(args, 'cancer_labels', (), 'Select one or more observed cancer labels for training.',
                 multiple_selection=tuple(dict(value=value, label=value) for value in choices),
                 select_all=False, offer_select_all=True)
        _selection(selected if selected is not None else choices, choices)
    except (OSError, ValueError, KeyError) as exc:
        _diagnose(exc)


def training_cells(data, args, parent):
    from epizoo.data.datasets import encode_cancer_labels

    column = args.get('cancer_column') or (parent and parent['cancer_column'])
    if column not in data.obs:
        raise ValueError('Select an observed cancer-type field for training.')
    values = _exact_values(data.obs[column])
    choices = _training_values(values, parent)
    selected = _selection(args.get('cancer_labels') or (choices if len(choices) == 1 else None), choices)
    keep = values.isin(selected)
    values = values[keep].tolist()
    indices, mapping = encode_cancer_labels(values, parent['cancer_label_mapping'] if parent else None)
    return data[keep.to_numpy(), :], indices, dict(model_type=MODEL_TYPE, cancer_column=column,
        cancer_label_mapping=mapping, cancer_label_counts=dict(Counter(values)))


def _context(args, fields, training):
    label, column = (args.get(key) for key in ('cancer_label', 'cancer_column'))
    if label is not None and column is not None:
        raise ValueError('Select one cancer-context source, either a fixed model label or an observation field.')
    inherited = training.get('cancer_column')
    if label is None and column is None and inherited in fields:
        column = inherited
    return label, column


def _compatible_fields(source, fields, mapping, positions):
    import h5py
    from agent.tools._file_identity import checked_file

    checked_file(source.path, source.sha256)
    selected = []
    with h5py.File(source.path) as handle:
        for field in fields:
            try:
                values = categorical.selected_observations(handle, (field,))[field]
                values = values if positions is None else values.iloc[positions]
                _validate_context(_exact_values(values).tolist(), mapping)
            except (ValueError, TypeError):
                continue
            selected.append(field)
    checked_file(source.path, source.sha256)
    return tuple(selected)


def prepare_inference(args, source, training, *, positions=None):
    if not is_cancer(training):
        if training and any(args.get(key) is not None for key in CONTEXT_PARAMETERS):
            _diagnose(ValueError('Cancer context requires a trained EpiZooCancer checkpoint.'))
        return
    if not source:
        return
    mapping = training['cancer_label_mapping']
    fields = source.fields('obs')
    try:
        label, column = _context(args, fields, training)
        if label is None and column is None:
            compatible = _compatible_fields(source, fields, mapping, positions)
            if compatible:
                _ask(args, 'cancer_column', compatible,
                     'Select the observed field with labels from the trained cancer model.', observed_selection=True)
            _ask(args, 'cancer_label', tuple(mapping), 'Select the trained cancer context shared by the selected cells.')
        values = [label]
        if column is not None:
            _, raw = categorical.observations(source.path, source.sha256, column)
            values = _exact_values(raw if positions is None else raw.iloc[positions]).tolist()
        _validate_context(values, mapping)
    except (OSError, ValueError, KeyError) as exc:
        _diagnose(exc)


def inference_cells(obs, args, training):
    from epizoo.data.datasets import encode_cancer_labels

    label, column = _context(args, obs.columns, training)
    if column is None and label is None:
        raise ValueError('Select an observed cancer field or explicitly declare a shared trained cancer label.')
    if column is not None and column not in obs:
        raise ValueError('The selected cancer observation field is unavailable.')
    values = [label] * len(obs) if column is None else _exact_values(obs[column]).tolist()
    mapping = training['cancer_label_mapping']
    _validate_context(values, mapping)
    ids, mapping = encode_cancer_labels(values, mapping)
    return ids, dict(cancer_label_mapping=mapping, cancer_label_counts=dict(Counter(values)),
                     **({'cancer_column': column} if column is not None else {'cancer_label': label}))


def _validate_context(values, mapping):
    if any(not isinstance(value, str) for value in values):
        raise ValueError('Some selected cells lack a cancer label. Select a populated field or explicitly declare a shared trained context.')
    unknown = sorted(set(values) - mapping.keys())
    if unknown:
        raise ValueError('The selected model has no learned cancer embedding for ' + ', '.join(unknown) +
                         '. Select a model trained for those labels or use ordinary pretrained EpiZoo.')


def _ask(args, field, choices, message, **applicability):
    raise ScientificInputRequired(ScientificInputRequirement(field, field, 'scalar', choices=tuple(choices),
        messages=(message,), applicability=applicability), bindings=args)


def _diagnose(error):
    if isinstance(error, (ScientificInputRequired, ScientificDiagnostic)):
        raise error
    raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', str(error)) from error
