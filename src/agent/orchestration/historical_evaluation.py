"""Read retired declarations in saved Session and accepted Run records."""
from collections.abc import Mapping
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

from agent.orchestration.registry import (
    ArtifactSemanticKind, PlanningSourceEligibility, SemanticConsumerPortSpec, ToolRegistry,
    _planning_argument, _semantic_argument_port, _semantic_member, _semantic_request,
    _semantic_request_member, build_default_tool_registry,
)


def _read_only(**arguments):
    raise RuntimeError('Historical evaluation declarations are read-only.')


def _argument(types, **semantics):
    spec = _planning_argument(types, 'Historical evaluation declaration.', **semantics)
    return replace(spec, planning=replace(spec.planning, default_when_omitted=None))


@lru_cache(maxsize=4)
def declaration_registry(current=None):
    """Supply saved declaration types and source aliases without a runnable tool."""
    current = build_default_tool_registry() if current is None else current
    historical = {}
    replay_only = dict(function=_read_only, preparation_owner=None, durable_hooks=None)
    if current.contains('map_query_data'):
        mapping = current.get('map_query_data')
        historical[mapping.name] = replace(mapping, **replay_only,
            optional_arguments=dict(mapping.optional_arguments, query_truth_label=_argument(
                (str,), observation_source='dataset', scientific_parameter=True, conversational_exact_string=True)),
            semantic_planning=replace(mapping.semantic_planning, consumer_ports=(
                *mapping.semantic_planning.consumer_ports, _semantic_argument_port('query_truth_label', required=False))))
    if current.contains('predict_osp_response'):
        prediction = current.get('predict_osp_response')
        historical[prediction.name] = replace(prediction, **replay_only,
            optional_arguments=dict(prediction.optional_arguments,
                ot_max_iterations=_argument((int,), minimum=1, scientific_parameter=True)),
            application_inputs=prediction.application_inputs | {'ot_max_iterations'},
            semantic_planning=replace(prediction.semantic_planning, consumer_ports=(
                *prediction.semantic_planning.consumer_ports,
                _semantic_argument_port('ot_max_iterations', required=False))))
    if current.contains('transfer_cross_species_cell_labels'):
        transfer = current.get('transfer_cross_species_cell_labels')
        historical[transfer.name] = replace(transfer, **replay_only,
            optional_arguments=dict(transfer.optional_arguments, label_correspondence=_argument(
                (dict,), scientific_parameter=True, conversational_json_object=True)),
            semantic_planning=replace(transfer.semantic_planning, consumer_ports=(
                *transfer.semantic_planning.consumer_ports, _semantic_argument_port('label_correspondence', required=False))))
    if current.contains('evaluate_cell_predictions'):
        evaluation = current.get('evaluate_cell_predictions')
        figures = {
            'visualize_states': _argument((bool,), scientific_parameter=True),
            'classification_figure': _argument((str,), scientific_parameter=True, conversational_choice=True,
                                               choices=('composition', 'sankey', 'umap')),
            'classification_figures': _argument((str, list, tuple), scientific_parameter=True,
                                                conversational_exact_string=True),
        }
        evaluation = replace(evaluation, **replay_only, optional_arguments={**evaluation.optional_arguments, **figures},
            semantic_planning=replace(evaluation.semantic_planning, consumer_ports=(
                *evaluation.semantic_planning.consumer_ports,
                *(_semantic_argument_port(name, required=False) for name in figures))))
        historical[evaluation.name] = evaluation
    if current.contains('summarize_cell_observations'):
        statistics = current.get('summarize_cell_observations')
        figure = statistics.optional_arguments['figure']
        sources = {'comparison': 'comparison_path', 'additional': 'additional_path'}
        options = dict(statistics.optional_arguments,
            figure=replace(figure, choices=(*figure.choices, 'sankey')),
            sankey_stages=_argument((str, list, tuple), scientific_parameter=True, conversational_exact_string=True))
        options['sankey_sources'] = _argument((Mapping,))
        dataset = statistics.semantic_planning.consumer_ports[0]
        ports = []
        for role, name in sources.items():
            options[name] = _argument((str, Path), artifacts=(ArtifactSemanticKind.RAW_SCATAC,),
                                      source=PlanningSourceEligibility.REQUEST_INPUT_OR_UPSTREAM_RESULT)
            ports.append(SemanticConsumerPortSpec(role, (_semantic_member('dataset', name),), False,
                request_sources=(_semantic_request(name, _semantic_request_member('dataset', name)),),
                accepted_upstream_types=dataset.accepted_upstream_types, upstream_member_names=dataset.upstream_member_names))
        statistics = replace(statistics, **replay_only, optional_arguments=options,
            source_input_types=dict(statistics.source_input_types, **dict.fromkeys(sources, ('h5ad',))),
            source_encodings=dict(statistics.source_encodings, **dict.fromkeys(sources, ('h5ad',))),
            semantic_planning=replace(statistics.semantic_planning, consumer_ports=(
                *statistics.semantic_planning.consumer_ports, *ports, _semantic_argument_port('sankey_stages', required=False))))
        historical[statistics.name] = statistics
    return ToolRegistry(tuple(historical.get(name) or current.get(name) for name in current.names()))


def recorded_registry(registry, step):
    """Select the declaration reader only for a retired input on an accepted step."""
    args = step.arguments
    if step.tool_name == 'concat_cells' and 'input_paths' not in args:
        # Keep signed arguments intact. Reconstruct only the observed fields of
        # an old accepted step, never an executable version of its adapter.
        tool = registry.get(step.tool_name)
        fields = [key for key in args if key.startswith('input_') and key.endswith('_path')]
        port = tool.ordered_arguments['input_paths']
        if len(fields) < port.minimum_items or set(fields) != {f'input_{i+1}_path' for i in range(len(fields))}:
            return registry
        required = dict(tool.required_arguments)
        member = required.pop('input_paths')
        required.update(dict.fromkeys(fields, member))
        inputs = [p for p in tool.input_ports.values() if p != port]
        types = {}
        for field in fields:
            name = 'dataset_' + field.split('_')[1]
            types[name] = tool.source_input_types[port.name]
            inputs.append(SemanticConsumerPortSpec.supplied(name, (_semantic_member('dataset', field),),
                True, accepted_upstream_types=port.accepted_upstream_types))
        reader = replace(tool, function=_read_only, durable_hooks=None, preparation_owner=None,
            required_arguments=required, source_input_types=types, source_encodings=types,
            semantic_planning=replace(tool.semantic_planning, consumer_ports=tuple(inputs)))
        return ToolRegistry(tuple(reader if name == tool.name else registry.get(name) for name in registry.names()))
    if (step.tool_name == 'map_query_data' and 'query_truth_label' in args
            or step.tool_name == 'transfer_cross_species_cell_labels' and 'label_correspondence' in args
            or step.tool_name == 'predict_osp_response' and 'ot_max_iterations' in args
            or step.tool_name == 'evaluate_cell_predictions' and
            ('visualize_states' in args or 'classification_figure' in args or 'classification_figures' in args)
            or step.tool_name == 'summarize_cell_observations' and args.get('figure') == 'sankey'):
        return declaration_registry(registry)
    return registry
