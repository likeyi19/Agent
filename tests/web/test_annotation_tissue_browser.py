"""Real Firefox tissue selection against the managed marker resource."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
from threading import Thread

import anndata as ad
import numpy as np
import pytest
import uvicorn

from agent.application import InteractiveAgentApplication
from agent.application.shared_resources import ScientificResourceLibrary
from agent.orchestration import PlanningModelProfile, build_default_tool_registry
from agent.providers import PlanningModelFactoryRegistry
from agent.tools.analysis import sequence_prediction, unified_annotation
from agent.web.app import create_app
from test_human_epizoo_mapping import WithholdScience
from test_parameter_editor_browser import eventually, firefox
from test_preparation_owner_contracts import Model


@contextmanager
def serve(service, port=0, **options):
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(('127.0.0.1', port))
    port = listener.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(create_app(service, **options), log_level='warning'))
    thread = Thread(target=lambda: server.run(sockets=[listener]), daemon=True)
    thread.start()
    try:
        eventually(lambda: server.started)
        yield port
    finally:
        server.should_exit = True
        thread.join(10)
        listener.close()


@pytest.mark.parametrize('language,anatomy,answer', [
    ('zh', '胸部样本', 'cardiovascular system'),
    ('en', None, 'Unknown tissue / No tissue restriction'),
    ('zh', None, 'prose'),
])
def test_annotation_scope_choice_from_managed_resource(tmp_path, monkeypatch, firefox, language, anatomy, answer):
    resource_root = Path(os.environ.get('AGENT_TEST_MARKER_LIBRARY',
        '/home/likeyi/program/agent-data/resources/library'))
    if not resource_root.is_dir():
        pytest.skip('Managed unified marker reference unavailable')
    library = ScientificResourceLibrary(resource_root)
    entry = unified_annotation.installed(library)
    _, tissues = unified_annotation.options(library.check(entry))
    monkeypatch.setattr(sequence_prediction, 'library', lambda: library)
    reply = '我不知道组织，使用全部组织。 Please reply in English.'

    class Annotation(Model):
        def complete(self, *, prompt, response_schema):
            payload = json.loads(prompt)
            if 'turn_schema_version' in payload:
                self.calls.append(payload)
                if payload['utterance'] == reply:
                    task = payload['dialogue']['current_task']
                    chosen = next(row for row in task['choices'] if row['label'].startswith('Unknown tissue'))
                    decision = dict(kind='set_arguments', task_id=task['task_id'], step_id=chosen['step_id'],
                        tool=chosen['tool'], choice=chosen['handle'], evidence='使用全部组织')
                    return json.dumps(dict(turn_schema_version=1, decision=decision, language=language))
                else:
                    decision = dict(kind='execute_plan', target='annotate_scATAC_cell_types',
                        candidates=['annotate_scATAC_cell_types'])
                return json.dumps(dict(turn_schema_version=1, decision=decision, language=language))
            if 'semantic_prompt_version' in payload:
                self.calls.append(payload)
                return json.dumps(dict(schema_version=4, decision=dict(kind='plan',
                products=[dict(name='annotation',step_id='labels',product='dataset',use=[])], steps=[
                    dict(step_id='labels', tool='annotate_scATAC_cell_types', control_dependencies=[],
                        sources=[dict(target=port, source=dict(kind='input', input=argument))
                            for port, argument in [('source', 'input_path'), ('group_column', 'group_column'),
                                                   ('gene_anno', 'gene_anno_path')]] +
                        [dict(target='species', source=dict(kind='value', value='human')),
                         dict(target='assembly', source=dict(kind='value',value='hg38')),
                         dict(target='activity_kwargs', source=dict(kind='json', json='{"use_x":true}'))] +
                        ([dict(target='tissue_context',source=dict(kind='value',value=anatomy))] if anatomy else []))])))
            return super().complete(prompt=prompt, response_schema=response_schema)

    model = Annotation()
    registry = build_default_tool_registry()

    def application():
        executor = WithholdScience(registry)
        service = InteractiveAgentApplication(tmp_path / 'workspace', registry=registry, executor=executor,
            approved_source_roots=(tmp_path,), model_profiles=(PlanningModelProfile('offline', 'scripted', model.model_id),),
            default_profile_id='offline',
            planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted': lambda _: model}))
        return service, executor

    service, executor = application()
    service.create_session('session')
    source, gene = tmp_path / 'peak.h5ad', tmp_path / 'genes.gtf'
    matrix = ad.AnnData(np.eye(4))
    matrix.obs['groups'] = ['A', 'A', 'B', 'B']
    matrix.obsm['X_umap'] = np.ones((4, 2))
    matrix.var_names = ['chr1:1-2', 'chr1:3-4', 'chr1:5-6', 'chr1:7-8']
    matrix.write_h5ad(source)
    gene.write_text('chr1\tsource\tgene\t1\t20\t.\t+\t.\tgene_id "G";\n')
    from agent.tools._file_identity import file_sha256
    utterance = ('请使用 GA-X 注释胸部样本的细胞类型。' if anatomy else '请使用 GA-X 注释细胞类型。') if language == 'zh' else 'Annotate the cell types using GA-X.'
    first = service.submit_turn('session', 'scope', utterance, expected_generation=0,
        execution_inputs=dict(input_path=str(source), group_column='groups',
            gene_anno_path=str(gene), gene_anno_sha256=file_sha256(gene)))
    assert first.status == 'clarification', first.to_dict()
    assert {c['value'] for c in first.clarification_choices} == set(tissues) | {'ALL'}
    assert len(model.calls) == 2
    sessions = service._application.sessions
    original, = sessions.load('session').interactions
    assert not executor.plans
    article = 'article[data-turn-id="scope"]'
    select = article + ' .clarification-select select'
    confirm = article + ' .clarification-select [data-requires-selection]'
    script = lambda code, *args: firefox.request('POST', firefox.path + '/execute/sync', dict(script=code, args=args))
    snapshots = os.environ.get('AGENT_ANNOTATION_TISSUE_SCREENSHOTS')
    witness = 'known' if anatomy else 'prose' if answer == 'prose' else 'missing'

    def open_session(port):
        firefox.request('POST', firefox.path + '/url', dict(url=f'http://127.0.0.1:{port}/'))
        eventually(lambda: firefox.request('GET', firefox.element('#submit-turn') + '/enabled'))
        if not script("return !!document.querySelector(arguments[0])", select):
            script("document.getElementById('session-input').value = 'session'; document.getElementById('reopen-form').requestSubmit();")
        eventually(lambda: firefox.element(select))

    with serve(service) as port:
        open_session(port)
        assert not firefox.request('GET', firefox.element(confirm) + '/enabled')
        text = firefox.request('GET', firefox.element(article + ' .assistant .message-text') + '/text')
        assert ('请选择细胞类型注释的组织范围' if language == 'zh' else 'Choose the tissue scope') in text
        assert (anatomy in text) if anatomy else ('当前数据的组织描述' not in text and 'Current anatomical description' not in text)
        choices = script("return Array.from(document.querySelector(arguments[0]).options, o => o.text)", select)
        assert len(choices) == len(tissues) + 2
        assert set(tissues.values()) <= set(choices)
        assert ('不知道组织 / 不限制组织范围' if language == 'zh' else 'Unknown tissue / No tissue restriction') in choices
        if snapshots:
            firefox.screenshot(Path(snapshots) / f'{language}-{witness}-desktop.png')

    # Reopen from a fresh application facade and HTTP server using persisted state.
    service, executor = application()
    with serve(service, port):
        firefox.request('POST', firefox.path + '/window/rect', dict(width=500, height=1100))
        open_session(port)
        question_turn, question_view = 'scope', first
        if anatomy:
            # Recheck through the same HTTP endpoint used after a resource change.
            script('''fetch('/api/v1/sessions/session/turns', {method: 'POST',
                headers: {'Content-Type':'application/json'}, body:JSON.stringify({
                turn_id:'recheck', expected_generation:0, utterance:'', resume_task_id:arguments[0]})})''',
                first.preparation_task_id)
            rechecked = eventually(lambda: next((i for i in sessions.load('session').interactions
                if i.preparation is not None and (i.submission or {}).get('resume_task_id') and i.presentation is not None), None))
            assert rechecked.preparation['task_id'] == original.preparation['task_id']
            question_turn = rechecked.turn_id
            question_view = service.turn('session', question_turn)
            assert question_view.status == 'clarification'
            article = f'article[data-turn-id="{question_turn}"]'
            select, confirm = article + ' .clarification-select select', article + ' .clarification-select [data-requires-selection]'
            open_session(port)
            eventually(lambda: firefox.element(select))
        script("document.querySelector(arguments[0]).scrollIntoView({block: 'center'});", article + ' .assistant')
        bounds = script("""const box = document.querySelector(arguments[0]).getBoundingClientRect();
            return [box.left, box.right, innerWidth, box.top, box.bottom, innerHeight];""", select + " + .selection-trigger")
        assert 0 <= bounds[0] < bounds[1] <= bounds[2] <= 520
        assert 0 <= bounds[3] < bounds[4] <= bounds[5]
        if snapshots:
            firefox.screenshot(Path(snapshots) / f'{language}-{witness}-narrow.png')
        if answer == 'prose':
            firefox.type('#utterance', reply)
            firefox.click('#submit-turn')
        else:
            option = next(c for c in question_view.clarification_choices if c['label'] == answer)
            firefox.click(select + ' + .selection-trigger')
            firefox.click(f'#selection-menu button[value="{option["handle"]}"]')
            firefox.click(confirm)
        latest = eventually(lambda: next((i for i in reversed(sessions.load('session').interactions)
            if i.turn_id not in ('scope', question_turn) and i.presentation is not None), None))
        persisted, = latest.preparation['answers']
        assert persisted['provenance'] == ('interpreted_choice' if answer == 'prose' else 'exact_submission')
        scope = 'UBERON:0004535' if answer == 'cardiovascular system' else 'ALL'
        assert persisted['value']['value'] == scope
        assert latest.preparation['task_id'] == original.preparation['task_id']
        assert latest.language == service.turn('session', latest.turn_id).language == language
        assert latest.language_source == ('authored' if answer == 'prose' else 'inherited')
        assert len(executor.plans) == 1
        actual = executor.plans[0].steps[0].arguments
        assert actual['tissue'] == scope and actual.get('tissue_context') == anatomy
        assert actual['activity_kwargs']['use_x'] is True
        assert sum('turn_schema_version' in call for call in model.calls) == (2 if answer == 'prose' else 1)
        assert sum('semantic_prompt_version' in call for call in model.calls) == 1
