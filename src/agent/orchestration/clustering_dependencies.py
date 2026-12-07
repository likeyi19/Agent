"""Resolve the verified grouping prerequisite of existing consumers."""
from agent.schemas import StepOutputRef, StepStatus
from agent.tools.analysis.cell_result import describe, unresolved_grouping

WAITING = 'CLUSTER_GROUPING_UNRESOLVED'
MESSAGE = 'Accept a retained clustering candidate or adjust the search to continue this step.'


def _operands(step):
    if step.tool_name == 'evaluate_cell_clustering':
        return 'analysis_path', step.arguments.get('cluster_key')
    if step.tool_name == 'annotate_scATAC_cell_types':
        if step.arguments.get('grouping_path') is not None:
            return 'grouping_path', None
        if step.arguments.get('group_column') is not None:
            return 'input_path', step.arguments['group_column']
    return None, None


def pending_grouping(step, planned, results, blocked):
    """Return the verified unresolved producer for a grouping-dependent step."""
    for dependency in step.depends_on:
        if dependency in blocked:
            return blocked[dependency]
    argument, field = _operands(step)
    reference = step.arguments.get(argument)
    seen = set()
    while isinstance(reference, StepOutputRef) and reference.output_key == 'matrix_path':
        producer = reference.step_id
        result = results.get(producer)
        if result is None or producer in seen:
            break
        seen.add(producer)
        tool = planned[producer].tool_name
        if missing := unresolved_grouping(tool, result):
            if field is None or field == missing:
                return producer
        descriptor = describe(tool, result)
        if (not descriptor or not descriptor['preserves_cell_identity']
                or descriptor['grouping'] and field in (None, descriptor['grouping'])):
            break
        reference = planned[producer].arguments.get(descriptor['input_argument'])
    return None


def deferred_source(step):
    if step.status is StepStatus.SKIPPED and step.error is not None and step.error.code == WAITING:
        return step.error.details.get('search_step_id')
    return None


def exact_deferred(step, result, planned, results, blocked):
    source = deferred_source(result)
    return source is not None and source == pending_grouping(step, planned, results, blocked)
