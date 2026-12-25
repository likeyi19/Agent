"""Read grounded literals in archived interpreter examples without planning a task."""
from agent.application.dialogue_execution import argument_value, _parameter_input
from agent.orchestration.native_parameters import input_name


def literal_values(registry, text, inputs, examples, *, field_choices=None):
    values = dict(inputs)
    for item in examples:
        name, spec = _parameter_input(registry, item.tool, item.argument)
        if function := getattr(item, 'native_function', None):
            name = input_name(item.tool, function, item.argument)
        values[name] = argument_value(item, spec, text, field_choices=field_choices)
    return values
