"""File authority is checked for the selected argument, including on continuation."""
from pathlib import Path

import pytest

from test_direct_task import Script, service, operation, file_input, product, datasets


@pytest.mark.parametrize('mutate', ['unused','selected','foreign'])
def test_selected_registration_authority(tmp_path,mutate):
    model = Script()
    app = service(tmp_path, model)
    app.create_session('session')
    app.create_session('other')
    paths = datasets(tmp_path, ['ab','cd','ab'])
    ids = [app.resources.register(f'cells{i}', path, input_type='h5ad', label=f'Cells {i}',
        attribution='fixture',session_id='other' if i==2 else 'session').resource_id for i,path in enumerate(paths)]
    def propose():
        assert len(model.files) == 2 and 'source.'+ids[2] not in model.history
        if mutate != 'foreign':
            Path(paths[int(mutate=='unused')]).write_bytes(b'changed during planning')
        handle = 'source.'+ids[2] if mutate=='foreign' else model.files[0]
        return dict(kind='plan',steps=[operation('inspect',model.target,file_input(handle))],
                    products=[product('inspect')])
    model.proposal = propose
    view = app.submit_turn('session','inspect','Inspect the first input.',attachment_ids=ids[:2],
        registered_input=app.resources.compose_group(ids[:2], attachment_candidates=True),expected_generation=0)
    if mutate=='unused':
        assert view.status=='succeeded'
        run = app._application.run_store.load(view.run_id)
        assert run.steps[0].resolved_arguments['path']==paths[0]
    else:
        assert view.status=='failed' and not app._application.sessions.load('session').turns
        if mutate=='selected':
            assert view.error.code=='LOCAL_RESOURCE_INTEGRITY_INVALID'
