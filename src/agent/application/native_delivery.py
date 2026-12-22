"""Registry-declared native files use the existing accepted/private snapshot path."""
import csv
import gzip
import io
from contextlib import nullcontext
from pathlib import Path
from agent.schemas.orchestration import _serialize

PRIVATE_LABEL = '[private label omitted; use ordered index]'
CELL_MATRIX_LABELS = ('UMAP coordinates and retained matrix (H5AD)',
    'Native clustering groups and retained matrix (H5AD)', 'Region fragment counts (H5AD)',
    'Peak counts (H5AD)', 'Binary accessibility (H5AD)')


def definitions(registry=None):
    if registry is None:
        from agent.orchestration import build_default_tool_registry
        registry = build_default_tool_registry()
    return tuple((name, registry.get(name).scientific_delivery) for name in registry.names()
                 if registry.get(name).scientific_delivery is not None)


def for_artifact(artifact, registry=None):
    return _native_file(artifact, registry)[0]


def _native_file(artifact, registry):
    from agent.tools.analysis import macs3
    name = artifact.manifest.get('tool_name')
    if not name:
        return None, None
    if registry is None:
        from agent.orchestration import build_default_tool_registry
        registry = build_default_tool_registry()
    if name not in registry.names():
        return None, None
    spec = registry.get(name).scientific_delivery
    # MACS3 v1 remains readable under its original publication contract.
    legacy = (name == macs3.TOOL and artifact.contract == macs3.LEGACY_CONTRACT
              and artifact.manifest.get('contract') == macs3.LEGACY_CONTRACT)
    if spec is not None and (spec.contract == artifact.contract or legacy):
        definition = spec.file_definitions(artifact.manifest).get(artifact.role)
        if definition:
            return spec, definition
    return None, None


def download_format(role, definition):
    return ('fragments.tsv.gz', 'Native BAM-derived fragments (gzip download)', 'application/gzip') if role == 'fragments.tsv' else (role, *definition)


def _publication(app, revision, origin, output, step_id=None, accepted=None):
    from agent.orchestration.verification_authority import _accepted
    from agent.orchestration.prior_outputs import accepted_step_digest
    store = app._application.run_store
    run_id = revision.run_id if output is None else output.run_id
    step_id = step_id if output is None else output.step_id
    step, authority, execution, anchor = accepted or _accepted(store, run_id, step_id, registry=app._application.registry)
    spec = app._application.registry.get(step.tool_name).scientific_delivery
    if spec is None:
        raise ValueError('No reviewed scientific delivery declaration')
    result = _serialize(step.result); record = authority.to_dict(); path = Path(result['manifest_path'])
    workspace = app._application._workspace
    root = workspace.runs / workspace.run_digest(run_id) / 'scientific'; path.relative_to(root)
    manifest, sha = spec.publication(step.resolved_arguments, result, record)
    if (accepted is None and output is not None and accepted_step_digest(step) != output.accepted_step_sha256
            or record['artifact_contract'] != manifest['contract'] or manifest['execution_identity'] != execution
            or record['resources']['result_metadata'] != result):
        raise ValueError('Scientific artifacts differ from accepted publication')
    return store, run_id, step_id, step, authority, anchor, root, manifest, sha, record, spec


def accepted_artifacts(app, session_id, revision, origin, output, *, step_id=None, publication=None, accepted=None, binding=None, handle=None):
    from agent.orchestration.verification_authority import _accepted
    from agent.orchestration.prior_outputs import accepted_step_digest
    from .interactive import _ScientificMatrixArtifact
    from .interactive_schemas import ScientificArtifactHandle
    from .session_state import digest
    store, run_id, step_id, step, authority, anchor, root, manifest, sha, record, spec = publication or _publication(
        app, revision, origin, output, step_id, accepted)
    step_digest = (binding or output).accepted_step_sha256 if binding or output else accepted_step_digest(step)
    authority_digest = binding.authority_sha256 if binding else authority.identity_sha256
    items = []
    definitions = spec.file_definitions(manifest)
    delivery = dict(manifest, tool_name=step.tool_name)
    figure_order = {name: index for index, (name, _) in enumerate(spec.figures)}
    bound = {pin["path"]: pin for pin in record["files"]}
    for pin in sorted(manifest['files'], key=lambda row: figure_order.get(Path(row['path']).name, -1)):
        path = Path(pin['path']); name = path.name; path.relative_to(root)
        if name not in definitions:
            continue
        if bound.get(str(path)) != pin:
            raise ValueError('Unbound scientific artifact')
        if pin['size_bytes'] == 0:
            continue
        identity = dict(session_id=session_id, revision_id=revision.revision_id, turn_id=origin.turn_id, run_id=run_id,
            step_id=step_id, accepted_step_sha256=step_digest, authority_sha256=authority_digest,
            manifest_sha256=sha, payload=pin)
        key = digest(identity)
        if handle is not None and key != handle:
            continue
        filename, description, _ = download_format(name, definitions[name])
        ref = ScientificArtifactHandle(key, spec.artifact_type, pin['sha256'], revision.revision_id,
            origin.turn_id, pin['size_bytes'], filename, _label(step, name, description),
            source_step=ScientificArtifactHandle.turn_source(revision, step))
        items.append(_ScientificMatrixArtifact(ref, path, root, pin['sha256'], pin['size_bytes'], manifest['contract'], delivery, name, definitions[name][1]))
        if handle is not None:
            break
    if accepted is None and _accepted(store, run_id, step_id, registry=app._application.registry)[3] != anchor:
        raise ValueError('Scientific accepted anchor changed')
    return items


def _label(step, name, default):
    from agent.tools.analysis.cell_result import describe
    if name != 'result.h5ad':
        return default
    view = describe(step.tool_name, step.result)
    if view is None:
        return default
    if view['coordinates']:
        return 'UMAP coordinates and retained matrix (H5AD)'
    if view['grouping']:
        return 'Native clustering groups and retained matrix (H5AD)'
    measurement = step.result.get('measurement')
    if measurement in ('fragment_counts', 'peak_counts', 'binary_accessibility'):
        return {'fragment_counts': 'Region fragment counts', 'peak_counts': 'Peak counts',
                'binary_accessibility': 'Binary accessibility'}[measurement] + ' (H5AD)'
    return default


def prepare(stream, role, *, destination=None):
    """Project reviewed fields without changing the accepted publication."""
    if role.endswith('.json'):
        import json
        from .sequence_delivery import metadata_bytes
        value = json.load(stream)
        if isinstance(value, dict):
            value.pop('session', None)
            if isinstance(value.get('receipt'), dict):
                value['receipt'].pop('session', None)
        return metadata_bytes(value)
    if role.endswith('.xls'):
        source = io.TextIOWrapper(stream, encoding='latin-1', newline='')
        try:
            for line in source:
                if not line.startswith('#'):
                    destination.write(line.encode('latin-1'))
        finally:
            source.detach()
        return
    if not role.endswith('.tsv'):
        raise ValueError('Unreviewed native text projection')
    from .dialogue_evidence import _unsafe_fact_value
    compression = (gzip.GzipFile(fileobj=destination, mode='wb', filename='', mtime=0, compresslevel=1)
                   if role == 'fragments.tsv' else nullcontext(destination))
    source = io.TextIOWrapper(stream, encoding='utf-8', newline='\n')
    try:
        with compression as output:
            target = io.TextIOWrapper(output, encoding='utf-8', newline='')
            try:
                writer = csv.writer(target, delimiter='\t')
                for row in csv.reader(source, delimiter='\t'):
                    for index, text in enumerate(row):
                        if _unsafe_fact_value(text):
                            row[index] = PRIVATE_LABEL
                        elif text.startswith(('=', '+', '-', '@')) and text not in ('+', '-'):
                            try:
                                float(text)
                            except ValueError:
                                row[index] = PRIVATE_LABEL
                    writer.writerow(row)
            finally:
                target.detach()
    finally:
        source.detach()


def _coordinate_figures(step, manifest):
    """Only the publishing owner can attest which plots use a given matrix."""
    from agent.tools.analysis import cell_representation, response_projection
    from agent.tools.analysis.cell_result import describe

    if step.tool_name != cell_representation.PROJECT:
        return {}
    view = describe(step.tool_name, step.result)
    info = manifest['provenance']
    sha = step.result[view['sha_field']]
    coordinates = dict(sha256=sha, field='obsm:' + view['coordinates'])
    facts = {k: info[k] for k in ('method', 'state_counts', 'plotted_rows', 'draw_order') if k in info}
    return {name: dict(coordinates=coordinates, coloring='result:' + field, shared_projection=True,
                       coordinate_reused=False, projection=facts)
            for name, field in response_projection.COLORINGS.items()}


def accepted_figures(app, turn, revision):
    from agent.orchestration.verification_authority import _accepted
    from agent.orchestration.prior_outputs import accepted_step_digest
    if revision is None:
        return ()
    from . import sequence_delivery
    service = app._application
    run = service.run_store.load(turn.run_id)
    locators = {}
    for output in revision.outputs:
        if output.run_id == turn.run_id:
            locators.setdefault(output.step_id, []).append(output)
    steps = {s.step_id: s for s in run.steps}
    sequences, figures = [], []
    for step_id, outputs in locators.items():
        output = outputs[0]
        step = steps[step_id]
        spec = service.registry.get(step.tool_name).scientific_delivery
        sequence = step.tool_name in sequence_delivery.SEQUENCE_TOOLS
        if not sequence and (spec is None or not spec.figures):
            continue
        accepted = _accepted(service.run_store, turn.run_id, step_id, state=run, registry=service.registry)
        step_sha = accepted_step_digest(step)
        if any(o.accepted_step_sha256 != step_sha for o in outputs):
            raise ValueError('Scientific figure anchor changed')
        if sequence:
            publication = sequence_delivery._accepted_publication(app, revision, turn, output, accepted=accepted)
        else:
            publication = _publication(app, revision, turn, output, accepted=accepted)
        root, manifest, sha, record = publication[6:10]
        pins = {Path(pin['path']).name: pin for pin in manifest['files']}
        coordinates = _coordinate_figures(step, manifest)
        roles = sequence_delivery.figure_roles(manifest) if sequence else spec.figures
        source = dict(tool_name=step.tool_name, role='native_scientific_figure', output=dict(name=output.name,
            run_id=turn.run_id, step_id=step_id, accepted_step_sha256=step_sha, revision_id=revision.revision_id))
        for name, kind in roles:
            if name not in pins and not sequence:
                continue
            pin = pins[name]
            path = Path(pin['path'])
            path.relative_to(root)
            if pin not in record['files']:
                raise ValueError('Scientific figure integrity changed')
            target = sequences if sequence else figures
            target.append(dict(path=str(path), sha256=pin['sha256'], metadata=dict(kind=kind, figure_id=name,
                **coordinates.get(name, {}), manifest_sha256=sha, revision_id=revision.revision_id,
                run_id=turn.run_id, step_ids=[step_id], output_names=[o.name for o in outputs], sources=[source])))
    return (*sequences, *figures)
