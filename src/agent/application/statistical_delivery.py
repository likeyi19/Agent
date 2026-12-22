"""Bind statistical H5ADs to the shared verified download path."""
import os
from pathlib import Path

from . import matrix_delivery as matrix

CONTRACT = 'statistical-h5ad-delivery.v1'
ROLE = 'statistical_export'
TOOLS = {
    'build_replicate_pseudobulk': ('pseudobulk_path', 'pseudobulk_sha256',
        'pseudobulk.h5ad', 'Replicate pseudobulk counts'),
    'run_replicate_differential_accessibility': ('da_path', 'da_sha256',
        'differential-accessibility.h5ad', 'Differential accessibility results'),
    'transfer_cell_labels': ('annotation_path', 'annotation_sha256',
        'transferred-labels.h5ad', 'Transferred cell labels'),
}


def accepted_statistical_result(service, session_id, revision, origin, output, *, step_id=None, step=None, binding=None):
    from agent.orchestration.verification_authority import _accepted_step
    from agent.orchestration.prior_outputs import accepted_step_digest
    from .interactive import _ScientificMatrixArtifact
    from .interactive_schemas import ScientificArtifactHandle
    from .session_state import digest
    run_id = revision.run_id if output is None else output.run_id
    step_id = step_id if output is None else output.step_id
    if step is None:
        step, _, state = _accepted_step(service._application.run_store, run_id, step_id)
        if state.lifecycle_status.value != 'SUCCEEDED':
            raise ValueError('No accepted statistical result.')
        anchor = accepted_step_digest(step)
    else:
        # The caller checked the Revision locator or recovery binding.
        source = binding or output
        anchor = source.accepted_step_sha256 if source else accepted_step_digest(step)
    key, checksum, filename, label = TOOLS[step.tool_name]
    if output is not None and (output.accepted_step_sha256 != anchor or output.output_key not in (key, checksum)):
        raise ValueError('The selected output does not identify this statistical file.')
    result = step.result
    sha = result[checksum]
    workspace = service._application._workspace
    root = workspace.runs / workspace.run_digest(run_id) / 'scientific'
    path = Path(result[key])
    with matrix._open_matrix_source(path, root) as stream:
        size = os.fstat(stream.fileno()).st_size
    identity = dict(session_id=session_id, revision_id=revision.revision_id,
        turn_id=origin.turn_id, run_id=run_id, step_id=step_id, accepted_step_sha256=anchor,
        role=ROLE, contract=CONTRACT, sha256=sha, size_bytes=size)
    ref = ScientificArtifactHandle(digest(identity), 'scientific_statistics', sha,
        revision.revision_id, origin.turn_id, size, filename, label,
        source_step=ScientificArtifactHandle.turn_source(revision, step))
    return _ScientificMatrixArtifact(ref, path, root, sha, size, CONTRACT, {}, ROLE)
