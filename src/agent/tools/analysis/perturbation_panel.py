"""Measured-panel gene identities from the managed human annotation resource."""
from agent.tools._file_identity import checked_file
from .sequence_prediction import library
from .unified_annotation import Vocabulary, approved_genes


def hgnc_resource(catalog=None):
    refs = {entry['resource']['approved_hgnc']['sha256']: entry['resource']['approved_hgnc']
            for entry in (catalog or library()).entries() if entry['kind'] == 'unified_marker_reference'}
    if len(refs) != 1:
        raise ValueError('A unique managed approved human gene vocabulary is required')
    ref, = refs.values()
    checked_file(ref['path'], ref['sha256'])
    return ref


def vocabulary(path=None):
    return Vocabulary(approved_genes(path or hgnc_resource()['path']))


def identities(labels, vocab, *, allow_unmatched=False):
    resolved, unmatched = {}, {}
    for label in dict.fromkeys(labels):
        hits = vocab.match(label, (label,)) if isinstance(label, str) and label.strip() else {}
        if len(hits) == 1:
            resolved[label], = hits
        else:
            reason = 'ambiguous' if hits else 'unresolved'
            if not allow_unmatched:
                raise ValueError(f'{reason.capitalize()} human perturbation identity: {label!r}')
            unmatched[str(label)] = dict(status=reason, candidate_hgnc_ids=sorted(hits))
    return resolved, unmatched


def selected_symbols(labels, vocab):
    resolved, _ = identities(labels, vocab)
    return list(dict.fromkeys(vocab.names[key] for key in resolved.values()))


def context_labels(obs, column):
    if column not in obs or obs[column].isna().any():
        raise ValueError(f'Selected context column {column!r} must identify each cell')
    return obs[column].to_numpy()


def experimental_metadata(obs, context):
    """Describe available annotations independently of the selected analysis grouping."""
    fields = ('cell_type', 'cell_line', 'batch', 'tissue', 'perturbation_type', 'perturbation_modality', 'modality')
    return {field: sorted(set(obs[field].dropna().astype(str)))
            for field in dict.fromkeys((*fields, context)) if field in obs}
