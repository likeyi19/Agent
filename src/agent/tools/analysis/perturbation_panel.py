"""Measured-panel gene identities from the managed human annotation resource."""
from agent.locales import RESOURCE_ERROR_IDS, message
from agent.orchestration.scientific_inputs import ScientificDiagnostic
from agent.schemas.verification_authority import AuthorityError
from agent.tools.data.authority_context import VerificationContext, current
from . import unified_annotation
from .sequence_prediction import library


GO_PATH = 'references/ontologies/go/gears-dataverse-6153417/gene-to-go.json.gz'
GO_SHA256 = '372438e6b892fb6b4e26f04596a333eb8cc643ff17232beff2fe1f1c1b3bac73'


def resource_error(code):
    return ScientificDiagnostic(code, message('en', RESOURCE_ERROR_IDS[code]))


def training_resources(catalog):
    """PT uses the exact GEARS conversion, independent of GO enrichment releases."""
    path = str(catalog.root.parent / GO_PATH)
    try:
        go, = (current() or VerificationContext()).files([path])
    except FileNotFoundError as exc:
        raise resource_error('PT_GO_MISSING') from exc
    except (OSError, AuthorityError) as exc:
        raise resource_error('PT_GO_INVALID') from exc
    if go['sha256'] != GO_SHA256:
        raise resource_error('PT_GO_INVALID')
    return dict(go=go, hgnc=hgnc_resource(catalog))


def hgnc_resource(catalog=None, *, expected=None):
    """Resolve the approved component by content, without opening the marker database."""
    refs = {}
    for entry in (catalog or library()).entries():
        if entry['kind'] not in (unified_annotation.HGNC_KIND, unified_annotation.KIND):
            continue
        try:
            files = unified_annotation.pinned_files(entry)
            ref = entry['resource']['approved_hgnc']
            if expected is not None and ref['sha256'] != expected:
                continue
            pin = next(row for row in files if row['path'] == ref['path'])
        except (KeyError, TypeError, ValueError) as exc:
            raise resource_error('HGNC_RESOURCE_INVALID') from exc
        if pin != refs.setdefault(pin['path'], pin):
            raise resource_error('HGNC_RESOURCE_INVALID')
    if not refs:
        raise resource_error('HGNC_RESOURCE_MISSING')
    if len({pin['sha256'] for pin in refs.values()}) != 1:
        raise resource_error('HGNC_RESOURCE_AMBIGUOUS')
    try:
        if (current() or VerificationContext()).files(refs) != [refs[path] for path in sorted(refs)]:
            raise resource_error('HGNC_RESOURCE_INVALID')
    except (OSError, AuthorityError) as exc:
        raise resource_error('HGNC_RESOURCE_INVALID') from exc
    # Identical managed copies have exactly the same vocabulary identity.
    path = min(refs)
    return dict(path=path, sha256=refs[path]['sha256'])


def vocabulary(path=None, *, expected=None):
    path = path or hgnc_resource(expected=expected)['path']
    return unified_annotation.Vocabulary(unified_annotation.approved_genes(path))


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


def supervision(panel, vocab, *, positive=None, held_out=None, all_genes=False):
    """Resolve declarations independently against one measured, control-free panel."""
    from .cell_representation import selected_genes

    def selection(value):
        labels = selected_genes(value)
        genes = selected_symbols(labels, vocab)
        if len(genes) != len(labels):
            raise ValueError('Multiple selected labels identify the same perturbation.')
        missing = set(genes) - panel
        if missing:
            raise ValueError('Unavailable reference perturbations: ' + ', '.join(sorted(missing)))
        return set(genes)

    supervised = selection(positive) if positive is not None else None
    if held_out is not None:
        complement = panel - selection(held_out)
        if supervised is not None and supervised != complement:
            raise ValueError('Supervised and held-out genes must partition the measured panel exactly.')
        supervised = complement
    if all_genes and supervised is not None and supervised != panel:
        raise ValueError('All-gene supervision conflicts with the selected split.')
    if supervised is None:
        supervised = panel
    if not supervised:
        raise ValueError('Select at least one measured perturbation for supervision.')
    return sorted(supervised)


def panel_identity(labels, control, hgnc, supervised):
    """Pin ordered cell identities and labels as well as canonical graph and training membership."""
    from agent.schemas.verification_authority import digest
    return digest([list(labels.index), list(labels), control, hgnc, sorted(supervised)])
