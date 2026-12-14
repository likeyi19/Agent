from types import SimpleNamespace

import pytest

from agent.tools.analysis import cell_representation as owner
from agent.orchestration.scientific_inputs import ScientificInputRequired, ScientificDiagnostic


def prepared_context(**kwargs):
    return SimpleNamespace(coordinate_context=lambda *args, **options: {'conflicts': ()}, admitted={}, **kwargs)


def test_model_domain_leaves_unknown_input_organism_unresolved(tmp_path, monkeypatch):
    import anndata as ad
    import numpy as np
    from agent.application.preparation_state import question_mode, question_text
    from agent.orchestration import build_default_tool_registry
    from agent.orchestration.scientific_inputs import OperationPreparationContext

    registry = build_default_tool_registry()
    context = OperationPreparationContext(registry.get(owner.EMBED), 'embed', registry, {}, {}, {}, [], None, None, None)
    entries = [dict(kind='representation_model', id=method + species,
                    resource=dict(method=method, species=species, assembly=assembly))
               for method, species, assembly in [('epiagent', 'human', 'hg38'),
                   ('epizoo', 'human', 'hg38'), ('epizoo', 'mouse', 'mm10')]]
    monkeypatch.setattr(owner, 'library', lambda: SimpleNamespace(entries=lambda: entries, check=lambda entry: entry['resource']))
    path = tmp_path/'matrix.h5ad'
    ad.AnnData(np.eye(3)).write_h5ad(path)
    args = dict(input_path=str(path), method='epiagent')
    with pytest.raises(ScientificInputRequired) as question:
        owner.prepare_operation(args, context)
    requirement, = question.value.requirements
    row = dict(argument=requirement.argument, kind=requirement.kind, choices=requirement.choices)
    assert question_mode(row) == 'confirm'
    assert 'organism of the input cells' in question_text(row, 'en')
    assert '人类' in question_text(row, 'zh-CN')
    with pytest.raises(ScientificInputRequired) as multiple:
        owner.prepare_operation(dict(args, method='epizoo'), context)
    assert question_mode(dict(row, choices=multiple.value.requirements[0].choices)) == 'select'
    assert question_mode(dict(row, choices=())) == 'provide'
    qualified = OperationPreparationContext(registry.get(owner.EMBED), 'embed', registry, {},
                                            {'source_coordinates': {'species': 'human', 'assembly': 'hg38'}},
                                            {}, [], None, None, None)
    prepared = owner.prepare_operation(dict(args, matrix_semantics='fragment_counts'), qualified)
    assert prepared['species'] == 'human' and prepared['assembly'] == 'hg38'


@pytest.mark.parametrize(('method', 'species', 'assembly'), [
    ('epiagent', '人类', 'hg38'), ('epizoo', 'Mus musculus', 'mm10'),
])
def test_representation_uses_source_assembly_independently_of_species(tmp_path, monkeypatch, method, species, assembly):
    import anndata as ad
    import numpy as np
    from agent.orchestration import build_default_tool_registry
    from agent.orchestration.scientific_inputs import OperationPreparationContext

    entry = dict(kind='representation_model', id='base',
                 resource=dict(method=method, species=species, assembly=assembly))
    monkeypatch.setattr(owner, 'library', lambda: SimpleNamespace(entries=lambda: [entry], check=lambda e: e['resource']))
    registry = build_default_tool_registry()
    context = OperationPreparationContext(registry.get(owner.TRAIN), 'train', registry, {}, {}, {}, [], None, None, None)
    path = tmp_path / 'cells.h5ad'
    data = ad.AnnData(np.eye(3))
    data.uns['assembly'] = assembly
    data.write_h5ad(path)
    args = dict(method=method, species=species, input_path=str(path), matrix_semantics='fragment_counts')
    assert owner.prepare_operation(args, context, tool=owner.TRAIN)['assembly'] == assembly
    assert 'assembly' not in args
    with pytest.raises(ScientificInputRequired) as question:
        owner.prepare_operation(dict(args, assembly='hg19'), context, tool=owner.TRAIN)
    requirement, = question.value.requirements
    assert requirement.argument == 'assembly' and requirement.applicability['coordinate_conflict']
    assert question.value.bindings['assembly'] == 'hg19'


def test_resource_choices_and_measurement_are_bound_before_execution(monkeypatch):
    entries = []
    monkeypatch.setattr(owner, 'library', lambda: SimpleNamespace(entries=lambda: entries, check=lambda entry: entry['resource']))
    args = dict(method='epizoo', species='mouse', assembly='mm10', input_path='matrix')
    observed = {'measurement.X':'peak_counts'}
    context = prepared_context(properties=lambda *args: observed, existing=lambda _: None)
    def entry(identity):
        return dict(kind='representation_model', id=identity, resource=dict(method='epizoo', species='mouse', assembly='mm10'))
    with pytest.raises(ScientificDiagnostic, match='unavailable'):
        owner.prepare_operation(args,context)
    entries.append(entry('first'))
    assert owner.prepare_operation(args,context)['model_resource_id']=='first'
    entries.append(entry('second'))
    with pytest.raises(ScientificInputRequired) as exc:
        owner.prepare_operation(args,context)
    assert [offer['handle'] for offer in exc.value.requirements[0].offers] == ['first', 'second']
    args['model_resource_id']='second'
    assert owner.prepare_operation(args,context)['model_resource_id']=='second'
    observed.clear()
    assert 'matrix_semantics' not in owner.prepare_operation(args,context)
    observed['measurement.X']='log1p_transformed_measurement'
    with pytest.raises(ScientificDiagnostic):
        owner.prepare_operation(dict(args,matrix_semantics='fragment_counts'),context)


def test_preparation_checks_selected_files_and_compiler_ownership(tmp_path, monkeypatch):
    from agent.application.shared_resources import ScientificResourceLibrary
    from agent.orchestration import build_default_tool_registry
    from agent.tools._file_identity import file_closure

    catalog = ScientificResourceLibrary(tmp_path / 'library')
    files = {}
    for role in ('checkpoint', 'vocabulary', 'frequency'):
        path = tmp_path / role
        path.write_bytes(role.encode())
        files[role], = file_closure([path])
    resource = dict(method='epiagent', species='human', assembly='hg38', files=files)
    entry = catalog.install('representation_model', resource, label='Fixture', version='1',
                            provenance='Test bytes', usage='Preparation test')
    monkeypatch.setattr(owner, 'library', lambda: catalog)
    args = dict(method='epiagent', species='人类', assembly='hg38', input_path='matrix')
    context = prepared_context(properties=lambda *_: {'measurement.X': 'fragment_counts'})
    registry = build_default_tool_registry()
    for tool in (owner.TRAIN, owner.EMBED):
        spec = registry.get(tool)
        prepared = spec.preparation_owner(args, context)
        assert prepared['model_resource_id'] == entry['id']
        assert prepared['species'] == 'human'
        assert {key for key, value in prepared.items() if args.get(key) != value} <= spec.application_inputs
    (tmp_path / 'frequency').write_bytes(b'changed')
    with pytest.raises(ScientificDiagnostic, match='files'):
        owner.prepare_operation(args, context)


@pytest.mark.parametrize('species', ['人类', 'Human', 'Homo sapiens', '9606', 'NCBITaxon:9606'])
def test_pretrained_embedding_requires_source_assembly_before_binding_model(monkeypatch, species):
    entry = dict(kind='representation_model', id='original',
                 resource=dict(method='epiagent', species='human', assembly='hg38'))
    classifier = dict(entry, id='classifier', resource=dict(entry['resource'], files={'classes': {}}))
    catalog = SimpleNamespace(entries=lambda: [entry, classifier], check=lambda selected: selected['resource'])
    monkeypatch.setattr(owner, 'library', lambda: catalog)
    args = dict(method='epiagent', species=species, input_path='matrix')
    context = prepared_context(properties=lambda *_: {}, existing=lambda _: None)
    with pytest.raises(ScientificInputRequired) as question:
        owner.prepare_operation(args, context)
    assert question.value.requirements[0].choices == ('hg38',)
    assert 'assembly' not in question.value.bindings
    assert owner.prepare_operation(dict(args, assembly='hg38'), context) == dict(
        args, species='human', assembly='hg38', model_resource_id='original')
    assert args['species'] == species

    with pytest.raises(ScientificDiagnostic, match='specified model resource'):
        owner.prepare_operation(dict(args, model_resource_id='retired'), context)
    with pytest.raises(ScientificDiagnostic, match='compatible model resource.*hg19'):
        owner.prepare_operation(dict(args, assembly='hg19'), context)


def test_same_species_trained_model_retains_its_preprocessing(monkeypatch):
    from agent.schemas import StepOutputRef

    entry = dict(kind='representation_model', id='original',
                 resource=dict(method='epizoo', species='mouse', assembly='mm10'))
    catalog = SimpleNamespace(entries=lambda: [entry], check=lambda selected: selected['resource'])
    monkeypatch.setattr(owner, 'library', lambda: catalog)
    context = prepared_context(
        selected={'train': (owner.CLASSIFIER, dict(method='epizoo', species='mouse', model_resource_id='original'))},
        properties=lambda *_: {'measurement.X': 'fragment_counts'})
    args = dict(method='epizoo', species='Mus musculus', assembly='mm10', input_path='matrix',
                trained_model_path=StepOutputRef('train', 'manifest_path'))
    prepared = owner.prepare_operation(args, context, tool=owner.PREDICT)
    assert prepared['species'] == 'mouse'
    assert prepared['model_resource_id'] == 'original'


def test_fractional_values_require_a_measurement_when_native_tfidf_is_an_alternative(tmp_path):
    from agent.tools._file_identity import file_sha256
    from agent.tools.analysis.peak_h5ad import scientific_properties
    import anndata as ad
    import numpy as np

    path = tmp_path / 'matrix.h5ad'
    ad.AnnData(np.array([[0.0, 0.75], [0.4, 0.0]])).write_h5ad(path)
    context = SimpleNamespace(properties=scientific_properties,
                              existing=lambda _: SimpleNamespace(path=path, sha256=file_sha256(path)))
    args = dict(input_path=str(path))
    with pytest.raises(ScientificInputRequired) as question:
        owner._prepare_measurement(args, context, {}, native_tfidf=True)
    requirement, = question.value.requirements
    assert requirement.kind == 'resource'
    assert [row['parameter_change']['matrix_semantics'] for row in requirement.offers] == [
        'summed_peak_signal', 'native_tfidf']
    context.answers = {'matrix_semantics': requirement.offers[1]}
    prepared = owner._prepare_measurement(args, context, {}, native_tfidf=True)
    assert prepared == {'matrix_semantics': 'native_tfidf'}


def test_final_admission_accepts_normalized_species_and_rejects_a_species_change():
    from agent.application.structured_parameters import assert_parameter_projection
    from agent.application.turn_decisions import IntentError
    from agent.orchestration.registry import build_default_tool_registry

    registry = build_default_tool_registry()
    operation = SimpleNamespace(step_id='embed', tool_name=owner.EMBED, arguments={'species': 'human'})
    plan = SimpleNamespace(steps=(operation,))
    declaration = dict(tool=owner.EMBED, argument='species', value='人类')
    assert assert_parameter_projection(plan, (declaration,), registry, {}) == {('embed', 'species')}
    with pytest.raises(IntentError, match='planning_failed'):
        assert_parameter_projection(plan, (dict(declaration, value='小鼠'),), registry, {})


@pytest.mark.parametrize('method,override,expected', [
    ('epiagent', None, 64), ('epiagent', 11, 11), ('epizoo', None, 4),
])
def test_embedding_worker_passes_method_default_or_explicit_batch(tmp_path, monkeypatch, method, override, expected):
    import anndata as ad
    import numpy as np
    from agent.tools.data import model_ccre_matrix
    from agent.tools.models import epiagent, epizoo

    model_files = {}
    for name in ('checkpoint', 'frequency', 'vocabulary'):
        path = tmp_path/name
        path.write_bytes(name.encode())
        model_files[name] = {'path': str(path)}
    input_path = tmp_path/'input.h5ad'
    data = ad.AnnData(np.ones((2, 1)))
    data.write_h5ad(input_path)
    entry = dict(kind='representation_model', id='base', files=list(model_files.values()),
                 resource=dict(method=method, species='human', assembly='hg38', files=model_files))
    monkeypatch.setattr(owner, 'library', lambda: SimpleNamespace(get=lambda _: entry, check=lambda e: e['resource']))
    monkeypatch.setattr(model_ccre_matrix, 'measured_input',
        lambda path, sha, *args, **kwargs: (data, 'ordered_cCRE_matrix', path, sha))
    observed = []
    def embed(*args, **kwargs):
        observed.append(kwargs)
        return np.zeros((2, 512), dtype=np.float32)
    monkeypatch.setattr(epiagent, 'load_model', lambda *a, **kw: object())
    monkeypatch.setattr(epiagent, 'prepare', lambda *a, **kw: (data, [[4], [4]]))
    monkeypatch.setattr(epiagent, 'embed', embed)
    monkeypatch.setattr(epizoo, 'load_model', lambda *a, **kw: object())
    monkeypatch.setattr(epizoo, 'embed_cells', lambda *a, **kw: SimpleNamespace(embeddings=embed(*a, **kw)))
    monkeypatch.setattr(owner, 'call', lambda operation, arguments, local: local())

    args = dict(input_path=str(input_path), output_dir=str(tmp_path/'results'), method=method,
                species='human', assembly='hg38', model_resource_id='base', device='cpu')
    if override is not None:
        args['batch_size'] = override
    result = owner.OWNERS[owner.EMBED].execute(args)
    publication, _ = owner.OWNERS[owner.EMBED].load(result['manifest_path'])
    assert observed[0]['batch_size'] == publication['provenance']['batch_size'] == expected
    assert observed[0]['max_length'] == 8192


def test_ot_preparation_owns_only_registered_budgets():
    from agent.orchestration import build_default_tool_registry

    registry = build_default_tool_registry()
    assert {name for name in registry.names()
            if 'ot_max_iterations' in registry.get(name).application_inputs} == set(owner.OT_TOOLS)


@pytest.mark.parametrize('settings, expected', [({}, 2_000_000), ({'ot_max_iterations': 10_000_000}, 10_000_000)])
def test_osp_budget_survives_species_clarification(monkeypatch, settings, expected):
    from agent.orchestration import build_default_tool_registry

    tool = build_default_tool_registry().get(owner.OSP_PREDICT)
    monkeypatch.setattr(owner, 'library', lambda: SimpleNamespace(entries=lambda: []))
    args = dict(method='epiagent', query_population='by_condition', **settings)
    with pytest.raises(ScientificInputRequired) as question:
        tool.preparation_owner(args, prepared_context())
    assert question.value.requirements[0].argument == 'species'
    assert question.value.bindings == dict(args, ot_max_iterations=expected)
    assert question.value.bindings.keys() - args.keys() <= tool.application_inputs
