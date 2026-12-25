"""A response can be read and the composer used while a suggestion is pending."""
from test_annotation_tissue_browser import serve
from test_parameter_editor_browser import eventually, firefox
from test_submission_browser import browser_script, open_research_session
from test_resource_decisions import Reuse, backend, datasets, file_input, operation, product


def test_optional_shared_resource(tmp_path, firefox):
    model = Reuse()
    app = backend(tmp_path, model)
    app.create_session('session')
    path, = datasets(tmp_path, ['ab'])
    record = app.resources.register('study', path, input_type='h5ad', label='Synthetic study',
                                    session_id='session', attribution='fixture')
    key = 'source.' + record.resource_id
    model.proposal = lambda: dict(kind='plan', steps=[operation('read', model.target, file_input(key))],
                                  products=[product('read', 'n_cells')])
    result = app.submit_turn('session', 'question', 'Inspect the matrix.', expected_generation=0,
        attachment_ids=[record.resource_id],
        registered_input=app.resources.compose_group([record.resource_id], attachment_candidates=True))
    assert result.status == 'succeeded'
    calls = len(model.calls)
    with serve(backend(tmp_path, model)) as port:
        url = f'http://127.0.0.1:{port}'
        def script(code):
            return browser_script(firefox, "const panel=document.querySelector('.resource-suggestion');" + code)
        def buttons(count):
            eventually(lambda: script("return panel && panel.querySelectorAll('button').length") == count)
            assert script("return panel.dataset.objectId") == key
            assert not script("return document.querySelector('#submit-turn').disabled")
        open_research_session(firefox, url)
        buttons(2)
        assert 'Reusable sparse reference' in script("return panel.textContent")
        script("panel.querySelectorAll('button')[1].click()")
        buttons(1)
        assert not app.resources.library.entries()
        script("panel.querySelector('button').click()")
        buttons(2)
        script("panel.querySelector('button').click()")
        buttons(0)
        open_research_session(firefox, url)
        buttons(0)
    assert len(model.calls) == calls
    assert app.resources.library.entries()[0]['resource']['object_id'] == key
