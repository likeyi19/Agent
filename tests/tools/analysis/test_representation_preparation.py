from types import SimpleNamespace

import pytest

from agent.tools.analysis import cell_representation as owner
from agent.orchestration.scientific_inputs import ScientificInputRequired, ScientificDiagnostic


def test_resource_choices_and_measurement_are_bound_before_execution(monkeypatch):
    entries = []
    monkeypatch.setattr(owner, 'library', lambda: SimpleNamespace(entries=lambda: entries, check=lambda entry: entry['resource']))
    args = dict(method='epizoo', species='mouse', assembly='mm10', input_path='matrix')
    observed = {'measurement.X':'peak_counts'}
    context = SimpleNamespace(properties=lambda *args: observed)
    def entry(identity):
        return dict(kind='representation_model', id=identity, resource=dict(method='epizoo', species='mouse', assembly='mm10'))
    with pytest.raises(ScientificDiagnostic, match='unavailable'):
        owner.prepare_operation(args,context)
    entries.append(entry('first'))
    assert owner.prepare_operation(args,context)['model_resource_id']=='first'
    entries.append(entry('second'))
    with pytest.raises(ScientificInputRequired) as exc:
        owner.prepare_operation(args,context)
    assert exc.value.requirements[0].choices == ('first','second')
    args['model_resource_id']='second'
    assert owner.prepare_operation(args,context)['model_resource_id']=='second'
    observed.clear()
    with pytest.raises(ScientificInputRequired) as exc:
        owner.prepare_operation(args,context)
    assert exc.value.requirements[0].argument=='matrix_semantics'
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
    args = dict(method='epiagent', species='human', assembly='hg38', input_path='matrix')
    context = SimpleNamespace(properties=lambda *_: {'measurement.X': 'fragment_counts'})
    registry = build_default_tool_registry()
    for tool in (owner.TRAIN, owner.EMBED):
        spec = registry.get(tool)
        prepared = spec.preparation_owner(args, context)
        assert prepared['model_resource_id'] == entry['id']
        assert prepared.keys() - args.keys() <= spec.application_inputs
    (tmp_path / 'frequency').write_bytes(b'changed')
    with pytest.raises(ScientificDiagnostic, match='files'):
        owner.prepare_operation(args, context)
