"""Private native worker bootstrap. No caller-supplied Python or shell code."""
import json
import os
from pathlib import Path
import sys
import traceback


def main():
    job_path = Path(sys.argv[1])
    job = json.loads(job_path.read_text())
    # Verify the selected mechanism before importing scientific packages or data.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    if job['backend'] == 'systemd' and len(sys.argv) == 2:
        from agent.tools._native_systemd import worker_boundary
        membership = worker_boundary(job)
    elif job['backend'] == 'managed' and len(sys.argv) == 3:
        from agent.tools._native_managed import worker_boundary
        membership = worker_boundary(int(sys.argv[2]))
        job_path.unlink()  # No descendant needs the private bootstrap after this point.
    else:
        raise RuntimeError('Invalid native worker bootstrap mechanism')
    (job_path.parent/'membership.json').write_text(json.dumps(membership))
    os.environ.clear()
    os.environ.update(job['environment'])  # Activated operator runtime, never printed.
    from agent.tools import _native_process as process
    from agent.tools._cancellation import cancellation_scope
    from agent.tools.data.authority_context import authority_operation, restore_worker_context, snapshot_worker_context
    from agent.schemas.orchestration import _serialize
    context = restore_worker_context(job.get('context'))
    from agent.orchestration.prior_outputs import prior_output_store
    from agent.orchestration.run_store import FileRunStore
    store = FileRunStore(job['store_root']) if job.get('store_root') else None
    token = process._CONTROLLED.set(True)
    try:
        from agent.tools.training_progress import scope
        with scope(job.get('training_attempt')), authority_operation(context), prior_output_store(store), cancellation_scope(None, files=job.get('cancellation_files', ())):
            result = dispatch(job['operation'], job['arguments'])
            response = dict(result=_serialize(result), context=snapshot_worker_context(context))
    except Exception as exc:
        traceback.print_exc()
        from agent.orchestration.registry import _classify_tool_exception
        classification = _classify_tool_exception(exc)
        response = dict(error=dict(type=type(exc).__name__, message=str(exc),
            category=classification.category.value, code=getattr(exc, 'code', classification.code)))
        if classification.public_diagnostic is not None and type(exc) is process.NativeExecutionError:
            response['error']['public_diagnostic'] = classification.public_diagnostic
    finally:
        process._CONTROLLED.reset(token)
    import resource
    usage = {}
    for key, who in (('worker', resource.RUSAGE_SELF), ('descendants', resource.RUSAGE_CHILDREN)):
        value = resource.getrusage(who)
        usage[key] = dict(user_seconds=value.ru_utime, system_seconds=value.ru_stime,
                          max_rss_kib=value.ru_maxrss)
    response['resource_usage'] = usage
    temporary = job_path.parent/'response.tmp'
    temporary.write_text(json.dumps(response, allow_nan=False))
    temporary.replace(job_path.parent/'response.json')
    if 'result' in response:
        (job_path.parent/'response-complete').touch()


def dispatch(operation, args):
    if operation == 'evaluate_reference_integration':
        from agent.tools.analysis.integration_evaluation import execute
        return execute(**args)
    if operation == 'cell_prediction_evaluation':
        from agent.tools.analysis.prediction_evaluation import execute
        return execute(**args)
    if operation == 'epizoo_sequence':
        from agent.tools.analysis.epizoo_sequence import execute
        return execute(**args)
    if operation == 'has_parameters':
        from agent.tools.models.weights import has_parameters
        return has_parameters(**args)
    if operation == 'cell_representation':
        from agent.tools.analysis.cell_representation import execute
        return execute(**args)
    if operation == 'native_callable':
        from agent.tools.analysis.native_callable import execute
        return execute(**args)
    if operation == 'command':
        from agent.tools._native_process import run
        args['log_path'] = Path(args['log_path'])
        return run(**args)
    if operation == 'annotation_observe':
        from agent.tools.analysis.annotation_input import observe
        return observe(**args)
    if operation == 'summarize_cell_observations':
        from agent.tools.analysis.observation_statistics import execute
        return execute(**args)
    if operation == 'split_cells':
        from agent.tools.analysis.cell_partition import execute
        return execute(**args)
    if operation == 'concat_cells':
        from agent.tools.analysis.cell_concatenation import execute
        return execute(**args)
    if operation == 'subset_cells':
        from agent.tools.analysis.cell_subsetting import execute
        return execute(**args)
    if operation == 'matrix':
        from agent.tools.analysis import native_matrix
        owner = {p.package: p for p in (native_matrix.SCANPY, native_matrix.EPISCANPY,
            native_matrix.SNAPATAC2, native_matrix.SIGNAC)}[args['package']]
        return owner.execute(args['values'], args['execution_identity'])
    if operation == 'variant_prioritization':
        from agent.tools.analysis import variant_prioritization
        return variant_prioritization.execute(**args)
    if operation in ('chromvar', 'chromvar_native', 'cicero_cds', 'go_enrichment', 'motif_enrichment', 'gwas_enrichment',
                     'sequence_attribution', 'regulatory_motifs', 'dna_variants', 'tf_target_enrichment'):
        from importlib import import_module
        return import_module('agent.tools.analysis.' + operation).execute(**args)
    raise ValueError('Unregistered internal native operation')


if __name__ == '__main__':
    main()
