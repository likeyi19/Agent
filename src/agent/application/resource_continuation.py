"""Validate the configured definitions in saved Session snapshots."""
from .turn_decisions import IntentError
from .input_sets import ScientificInputSet


def catalog(input_sets):
    if (type(input_sets) is not tuple
            or any(not isinstance(s, ScientificInputSet) for s in input_sets)
            or len({s.input_set_id for s in input_sets}) != len(input_sets)):
        raise IntentError('invalid_prerequisite')
    return [item.definition() for item in input_sets]
