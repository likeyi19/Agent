"""Raw tasks retain explicit downstream intent without supplying derived sources."""
from tests.argument_examples import literal_values
from types import SimpleNamespace

import pytest

from agent.application.local_resources import LocalResourceAdmission, ResourceAdmissionError


@pytest.fixture(params=['fastq', 'bam', 'fragments'])
def raw_binding(request, tmp_path):
    owner = LocalResourceAdmission(tmp_path / 'workspace', approved_source_roots=(tmp_path,))
    kind = request.param
    if kind == 'fastq':
        records = []
        for role in ('R1', 'R2', 'R3'):
            path = tmp_path / (role + '.fastq')
            path.write_bytes(b'@synthetic\nACGT\n+\nIIII\n')
            records.append(owner.register(role, path, input_type='fastq', label=role,
                attribution='Synthetic binding test only', fastq_member=dict(library_id='test',
                fastq_layout='tenx-atac-r1-r2-r3.v1', role=role, lane='001', chunk='001', compression='plain')))
        record = owner.register_fastq_collection('test', [r.resource_id for r in records],
            label='Synthetic collection', attribution='Binding test only')
        compose = owner.compose_native
    else:
        path = tmp_path / ('source.bam' if kind == 'bam' else 'source.fragments')
        path.write_bytes(b'Registered bytes are not scientific qualification')
        record = owner.register('source', path, input_type='bam' if kind == 'bam' else 'external_fragments',
            label='Synthetic source', attribution='Binding test only')
        compose = owner.compose_native
    return kind, lambda values: compose(record.resource_id, values)


def test_raw_task_accepts_explicit_analysis_parameters(raw_binding):
    kind, compose = raw_binding
    values = dict(run_snapatac2__tl_spectral__kwargs={'n_comps':30},
        run_snapatac2__pp_knn__kwargs={'n_neighbors':15}, run_snapatac2__tl_leiden__kwargs={'resolution':0.6},
        effective_genome_size=2736124898,genome_size_basis='Explicit compatible assembly estimate',
        run_scanpy__pp_pca__kwargs={'n_comps':30})
    binding = compose(values)
    assert all(binding.execution_inputs[k] == v for k, v in values.items())


@pytest.mark.parametrize('field,function', [('bam','pp.make_fragment_file'),('fragments','pp.import_fragments')])
def test_raw_source_scoped_parameters_use_the_exact_captured_native_input(field,function):
    value = {'barcode_tag': 'RG'} if field == 'bam' else {'min_num_fragments': 0}
    from agent.orchestration.semantic_compiler import SemanticPlanCompileError
    ops = {'one': native('run_snapatac2', function)}
    bind(ops, 'one', function, value)
    assert ops['one']['settings']['kwargs']['value'] == value
    for other in ('source.other', 'source.derived'):
        with pytest.raises(SemanticPlanCompileError, match='input changed'):
            bind(ops, 'one', function, value, source=other)
    with pytest.raises(SemanticPlanCompileError, match='input changed'):
        bind(ops, 'one', function, value, port='peaks')


def native(tool, function, source='source.raw'):
    return dict(tool_name=tool, sources=[dict(target_port='dataset', input_name=source),
                                        dict(target_port='function_name', choice=function)])


def bind(ops, step, function, value, *, port='dataset', source='source.raw'):
    from dataclasses import asdict
    from types import SimpleNamespace
    from agent.application.scientific_task import _apply_settings
    from agent.application.turn_decisions import ExplicitArgument
    from agent.orchestration import build_default_tool_registry
    row = ExplicitArgument('run_snapatac2', 'kwargs', value, native_function=function,
                           port=port, source=source, step_id=step)
    _apply_settings(SimpleNamespace(turn_id='turn', utterance='', snapshot={}),
                    dict(arguments=[asdict(row)]), build_default_tool_registry(), ops)


def test_raw_parameter_scope_keeps_tool_function_and_operation_independent():
    from agent.orchestration.semantic_compiler import SemanticPlanCompileError
    fn = 'pp.import_fragments'
    ops = dict(first=native('run_snapatac2', fn), second=native('run_snapatac2', fn),
               tool=native('run_scanpy', 'pp.pca'), function=native('run_snapatac2', 'pp.filter_cells'),
               other=native('run_snapatac2', fn, 'source.foreign'))
    value = {'min_num_fragments': 0}
    for key in (None, 'absent', 'tool', 'function', 'other'):
        with pytest.raises(SemanticPlanCompileError):
            bind(ops, key, fn, value)
    bind(ops, 'second', fn, value)
    assert ops.pop('second')['settings']['kwargs']['value'] == value
    assert all('settings' not in op for op in ops.values())


@pytest.mark.parametrize('tool,argument',[('unregistered_execution','parameter'),('call_scATAC_peaks','input_path')])
def test_raw_capture_does_not_authorize_unregistered_parameters_or_dataset_paths(tool,argument):
    from agent.application.turn_decisions import IntentError,ScopedArgument
    from agent.orchestration.registry import build_default_tool_registry
    with pytest.raises(IntentError,match='unsupported_intent'):
        literal_values(build_default_tool_registry(),'1',{},(ScopedArgument(tool,argument,'1',0,1),))


@pytest.mark.parametrize('values', [dict(input_path='/foreign.h5ad'), dict(embedding_path='/foreign.npy'),
    dict(analysis_path='/foreign.json'), dict(cell_ids_path='/foreign.tsv'), dict(overwrite=True),
    dict(unregistered_parameter=1),dict(effective_genome_size='not numeric')])
def test_raw_task_cannot_supply_derived_sources_or_overwrite(raw_binding, values):
    _, compose = raw_binding
    with pytest.raises(ResourceAdmissionError):
        compose(values)
