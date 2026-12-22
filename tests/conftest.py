"""Generic intent tests use a nonexecuting fixture catalog independent of science.

Those tests exercise source/parameter binding and withhold execution. Native
scATAC tests use the actual production catalog; this fixture does not restore
retired PCA execution or change any production module on disk.
"""
import sys
from pathlib import Path
import pytest

@pytest.fixture
def isolated_binding_catalog(monkeypatch):
    from agent.orchestration import registry as r
    from agent.application import local_resources
    from agent.tools import _native_process
    monkeypatch.setattr(_native_process,'call',lambda operation,arguments,local:local())
    registry = r.build_default_tool_registry()
    native = registry.get('run_snapatac2')
    dataset = r.SemanticConsumerPortSpec('dataset',(r._semantic_member('dataset','input_path'),),True,
        request_sources=(r._semantic_request('input_path',r._semantic_request_member('dataset','input_path')),),
        accepted_upstream_types=('raw_scatac_dataset.v1','scatac_matrix_h5ad.v1','native_matrix_h5ad.v1'))
    def forbidden(input_path, output_dir, n_components=None):
        pytest.fail('Generic binding fixture reached scientific execution')
    spec = r.ToolSpec(source_input_types={'dataset':('h5ad',)}, name='mock_embed_cells',function=forbidden,exception_classifier=r._classify_analysis_exception,
        required_arguments={key:native.required_arguments[key] for key in ('input_path','output_dir')},
        optional_arguments={'n_components':r._planning_argument((int,type(None)),
            'Explicit numeric value for binding tests only.',scientific_parameter=True)},
        result_contract=r.ResultContract('FixtureEmbeddingResult',
            {key:(str,) for key in ('embedding_path','cell_ids_path','analysis_path')},
            planning_fields={k:r._planning_result('Simulated fixture output',bindable=True) for k in ('embedding_path','cell_ids_path','analysis_path')}),
        recovery_policy_version='fixture-embedding-v1',
        planning=r._tool_planning(r.PlanningToolRole.OPERATION,'Nonexecuting test embedding fixture',capability_ids=('embedding_analysis',)),
        semantic_planning=r.SemanticToolSpec(consumer_ports=(dataset,r._semantic_argument_port('output_dir',required=True),
            r._semantic_argument_port('n_components',required=False)),
            producer_ports=(r.SemanticProducerPortSpec('embedding','cell_embedding_bundle.v1',
                (r._semantic_member('embedding','embedding_path'),r._semantic_member('cell_ids','cell_ids_path')),
                lineage_from_port='dataset'),)))
    extended = r.ToolRegistry(tuple(registry.get(n) for n in registry.names())+(spec,))
    # These owners intentionally use default catalog factories for saved intent
    # replay. Keep every view inside this test on the same explicit fixture.
    production_factory = r.build_default_tool_registry
    active = True
    def factory():
        # Imports made while the fixture is active can retain this callable.
        # Such aliases must return to the production catalog after teardown.
        return extended if active else production_factory()
    for module in list(sys.modules.values()):
        in_tests = str(getattr(module,'__file__','')).startswith(str(Path(__file__).parent) + '/')
        if module is None or not (getattr(module,'__name__','').startswith('agent.') or in_tests):
            continue
        if callable(getattr(module,'build_default_tool_registry',None)):
            monkeypatch.setattr(module,'build_default_tool_registry',factory)
    try:
        yield
    finally:
        active = False


@pytest.fixture
def native_research_subprocess(monkeypatch):
    """Real package subprocess; bypass only outer isolation in HTTP regressions."""
    from agent.tools import _native_process
    runtime = Path('/home/likeyi/program/agent-data/resources/runtimes/native-matrix-1/env/bin/python')
    if not runtime.is_file():
        pytest.skip('Optional SnapATAC2 runtime unavailable')
    monkeypatch.setenv('AGENT_SNAPATAC2_PYTHON', str(runtime))
    monkeypatch.setattr(_native_process, 'call', lambda operation, arguments, local: local())


@pytest.fixture
def marker_options_fixture(monkeypatch):
    """Small canonical catalog for preparation tests that withhold science."""
    from agent.tools.analysis import unified_annotation as marker
    monkeypatch.setattr(marker, 'resource_files', lambda resource: {})
    monkeypatch.setattr(marker, 'options', lambda resource: (
        {'NCBITaxon:9606': 'Homo sapiens', 'NCBITaxon:10090': 'Mus musculus',
         'NCBITaxon:7955': 'Danio rerio', 'NCBITaxon:9989': 'Rodentia'},
        {'UBERON:0001264': 'pancreas', 'UBERON:0000178': 'blood'}))


@pytest.fixture
def download_h5ad():
    """Exercise the Web snapshot owner with a fixture publication and its recorded digest."""
    from io import BytesIO
    from types import SimpleNamespace
    from agent.application.matrix_delivery import MatrixDownloadPreparer
    from agent.orchestration import build_default_tool_registry

    registry = build_default_tool_registry()
    preparer = MatrixDownloadPreparer(registry=registry)

    def download(tool, path, sha256, role='result.h5ad'):
        path = Path(path)
        artifact = SimpleNamespace(path=path, managed_root=path.parent, size_bytes=path.stat().st_size,
            sha256=sha256, contract=registry.get(tool).scientific_delivery.contract,
            role=role, manifest=dict(tool_name=tool))
        with preparer.prepare(artifact) as snapshot:
            return BytesIO(b''.join(snapshot.iter_chunks()))

    return download


@pytest.fixture
def matrix_worker(monkeypatch):
    """Exercise actual worker handoff and checks around a simulated operation."""
    from agent.tools import _native_process
    from agent.tools.analysis import native_matrix, native_matrix_worker as worker
    from agent.schemas.verification_authority import AuthorityError
    monkeypatch.setattr(_native_process, 'call', lambda operation, arguments, local: local())
    monkeypatch.setattr(sys, 'path', list(sys.path))
    monkeypatch.setattr(worker, 'installed_functions', lambda *args: ('simulated', {}))

    def simulate(operation):
        def native(self, args, stage, matrix, *, direct_input):
            def invoke(data, request, stage, sha, functions):
                output, receipt = operation(data)
                return output, dict(dict(measurement=None, layer_semantics={}, result_slots=[],
                    native_started_at='', native_finished_at='', timing_seconds=dict(native_call_including_asw=0)),
                    **receipt)
            monkeypatch.setattr(worker, 'invoke_operation', invoke)
            request = stage / 'request.json'
            native_matrix.write(request, dict(stage=str(stage), package=self.package, version=self.version,
                function_name=args['function_name'], kwargs=args.get('kwargs', {}), direct_input=direct_input))
            if worker.main(request):
                raise AuthorityError(native_matrix.read(stage / 'native-error.json')['message'])
            return native_matrix.read(stage / 'native-receipt.json')
        monkeypatch.setattr(native_matrix.MatrixPackage, 'native', native)
    return simulate
