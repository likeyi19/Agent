"""Native coordinate publication and accepted-figure delivery through AI Research."""
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from agent.application import InteractiveAgentApplication
from agent.orchestration import PlanningModelProfile
from agent.providers import PlanningModelFactoryRegistry
from agent.schemas import PriorOutputRef, StepOutputRef

from test_asw_selection import fixture_data
from test_execution_consolidation import Model, _scanpy_runtime


class PlotModel(Model):
    def __init__(self, *, same_run=False):
        super().__init__(umap=False, package='scanpy', retain_neighbors=True)
        self.same_run = same_run
        self.evidence = []

    def complete(self, *, prompt, response_schema):
        value = json.loads(prompt)
        question = value.get('user_request', value.get('question', ''))
        if 'turn_schema_version' in value:
            question = value['utterance']
            groups = value['dialogue']['result_groups']
            if question.startswith('Build'):
                if self.same_run:
                    fields = (('source:celltype', 'source:celltype_fine') if 'ambiguous' in question
                              else ('@reference',) if 'match the cell type count' in question else ('source:celltype',))
                    return self.execution(drawing=self.drawing('new', ('@grouping',), fields))
                return self.execution()
            if question.startswith('Evaluate'):
                group = next(g for g in groups if g.get('is_active'))
                decision = dict(kind='execute_plan', target='evaluate_cell_clustering',
                    input_results=[group['handle']], delivery=['explanation'])
                if 'established' in question:
                    reference, = [row for row in group['observation_choices'] if row['role'] == 'reference']
                    decision['retain_parameters'] = [dict(result=group['handle'], argument=reference['argument'],
                        consumer_tool='evaluate_cell_clustering', consumer_argument='label_key')]
                if 'celltype_alt instead' in question:
                    decision['arguments'] = [dict(tool='evaluate_cell_clustering', argument='label_key',
                        literal='celltype_alt', evidence='use celltype_alt instead', native_function=None)]
                return json.dumps(dict(turn_schema_version=1, decision=decision))
            if question.startswith('Compute'):
                function = 'scanpy.tl.umap' if 't-SNE' in question else 'scanpy.tl.leiden'
                group = next(g for g in groups if g.get('recorded_function') == function)
                return self.execution(group['handle'], self.drawing('new', ('@grouping',), ('source:celltype',))
                                      if 'with color' in question else None)
            handle = next(g['handle'] for g in groups if g.get('cell_capabilities', {}).get('coordinates'))
            variants = {
                'Plain': ((), 'separate'),
                'Single': ((('source:celltype',),), 'separate'),
                'Panels': ((('@grouping',), ('source:celltype',)), 'panels'),
                'Partial': ((('source:celltype',), ('result:unknown',)), 'separate'),
                'Choose': ((('@grouping',), ('source:celltype', 'source:celltype_fine')), 'separate'),
            }
            fields, layout = variants['Plain' if question == 'Plain t-SNE' else question]
            return json.dumps(dict(turn_schema_version=1, decision=dict(kind='answer_scientific',
                target=dict(output=handle, subject=None), comparison=None, focus='question',
                visualization=self.drawing(handle, *fields, layout=layout))))
        if 'dialogue_schema_version' in value:
            self.evidence.append(value['evidence'])
            offered = value['evidence'].get('summary_candidates', ())
            summary = [r['id'] for r in offered if r['field'] == 'n_cells'][:1]
            return json.dumps(dict(support='supported', summary=summary, paragraphs=[dict(
                kind='limitation', text='See the accepted result.', citations=[], comparisons=[])]))
        if 'output_selection_schema_version' in value:
            step = value['steps'][-1]['step_id']
            if step == 'evaluation':
                return json.dumps(dict(outputs=[dict(name='evaluation', step_id=step, output_key='report_path')], retain=[]))
            outputs = [dict(name='layout' if step == 'umap' else 'clusters', step_id=step, output_key='matrix_path')]
            if 'requested_output_uses' in value:
                outputs[0]['use'] = value['requested_output_uses']
            result = dict(outputs=outputs)
            if 'retained_outputs' in value:
                result['retain'] = []
            return json.dumps(result)
        context = value.get('active_outputs')
        if question.startswith('Evaluate'):
            source = next(row['handle'] for row in context if row.get('function_name') == 'scanpy.tl.umap'
                          or row.get('semantic_type') == 'native_matrix_h5ad.v1')
            sources = [dict(target=port, source=dict(kind='context', handle=source))
                       for port in ('analysis', 'ground_truth_dataset')]
            if 'celltype_alt instead' in question:
                sources.append(dict(target='label_key', source=dict(kind='input', input='label_key')))
            return json.dumps(dict(schema_version=4, decision=dict(kind='plan', steps=[
                dict(step_id='evaluation', tool='evaluate_cell_clustering', control_dependencies=[], sources=sources)])))
        if self.same_run or not context:
            original = self.umap
            self.umap = self.same_run
            try:
                planned = json.loads(super().complete(prompt=prompt, response_schema=response_schema))
                steps = planned['decision']['steps']
                del steps[0]  # Existing PCA coordinates are the actual neighbors operand.
                steps[0]['sources'][0]['source'] = dict(kind='input', input='input_path')
                return json.dumps(planned)
            finally:
                self.umap = original
        handles = context
        source = next(row['handle'] for row in handles if row['handle'].startswith('ctx.'))
        return json.dumps(dict(schema_version=4, decision=dict(kind='plan', steps=[
            dict(step_id='umap', tool='run_scanpy', control_dependencies=[], sources=[
                dict(target='dataset', source=dict(kind='context', handle=source)),
                dict(target='function_name', source=dict(kind='registered_choice',
                     choice='tl.tsne' if 't-SNE' in question else 'tl.umap')),
            ])])))

    @staticmethod
    def drawing(handle, *fields, layout='separate'):
        return dict(kind='coordinate_plot', coordinates=handle, layout=layout,
                    colorings=[dict(labels='coordinates', fields=list(options)) for options in fields])

    @staticmethod
    def execution(handle=None, drawing=None):
        decision = dict(kind='execute_plan', target='run_scanpy', delivery=['explanation'])
        if handle is not None:
            decision['input_results'] = [handle]
        if drawing:
            decision['delivery'].append('visualization')
            decision['visualization'] = drawing
        return json.dumps(dict(turn_schema_version=1, decision=decision))


def application(tmp_path, monkeypatch, *, same_run=False, matched_clusters=False):
    _scanpy_runtime(monkeypatch)
    from agent.tools import _native_process
    monkeypatch.setattr(_native_process, 'call', lambda operation, arguments, local: local())
    model = PlotModel(same_run=same_run)
    profile = PlanningModelProfile('plots', 'scripted', model.model_id)
    app = InteractiveAgentApplication(tmp_path/'workspace', model_profiles=(profile,),
        default_profile_id='plots', planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted': lambda _: model}))
    app.create_session('plots')
    data = fixture_data()
    data.obsm['X_pca'] = np.random.default_rng(29).normal(size=(90, 6))
    if matched_clusters:
        data.obsm['X_pca'] = np.repeat(np.eye(3), 30, axis=0).astype('float64')
    data.obs['celltype'] = pd.Categorical(['Progenitor', 'Mature', None] * 30,
                                         categories=['Progenitor', 'Mature', 'Unused'])
    data.obs['celltype_fine'] = pd.Categorical(['Alpha', 'Beta', 'Gamma'] * 30)
    data.obs['celltype_alt'] = pd.Categorical(['Early', 'Late'] * 45)
    path = tmp_path/'measured.h5ad'
    data.write_h5ad(path)
    return app, model, path


def test_same_run_delivers_independent_figures(tmp_path, monkeypatch):
    app, model, source = application(tmp_path, monkeypatch, same_run=True)
    turn = app.submit_turn('plots', 'first', 'Build a graph, cluster and plot UMAP by grouping and cell type.',
                           expected_generation=0, execution_inputs={'input_path': str(source)})
    assert turn.status == 'succeeded', turn.to_dict()
    state = app._application.sessions.load('plots')
    run = app._application.run_store.load(turn.run_id)
    assert isinstance(run.plan.steps[-1].arguments['input_path'], StepOutputRef)
    assert len(state.revisions) == 1
    figures = app.presentation_artifact_handles('plots', 'first')
    assert len(figures) == 2, turn.to_dict()
    assert model.evidence[-1]['delivery']['visualization'] == 'delivered'


def test_multicoloring_and_reference_count_survive_exact_clarification(tmp_path, monkeypatch):
    app, model, source = application(tmp_path, monkeypatch, same_run=True, matched_clusters=True)
    first = app.submit_turn('plots', 'first', 'Build neighbors, match the cell type count with Leiden, and plot UMAP.',
        expected_generation=0, execution_inputs={'input_path': str(source)}, parameter_overrides=[
            dict(tool='run_scanpy', native_function='tl.leiden', argument='target_count_source', value='reference')])
    assert first.status == 'clarification', first.to_dict()
    selected = next(c for c in first.clarification_choices if c.get('value') == 'celltype_fine')
    assert selected['field_presentation']['count'] == 3
    normal_completion = model.complete
    calls = []

    def completion(*, prompt, response_schema):
        value = json.loads(prompt)
        assert 'output_selection_schema_version' in value or 'dialogue_schema_version' in value
        calls.append(value)
        return normal_completion(prompt=prompt, response_schema=response_schema)

    monkeypatch.setattr(model, 'complete', completion)
    answer = dict(question_turn_id=first.turn_id, handle=selected['handle'])
    turn = app.submit_turn('plots', 'answer', '', expected_generation=0, clarification_choice=answer)
    assert turn.status == 'succeeded', turn.to_dict()
    assert app.submit_turn('plots', 'answer', '', expected_generation=0, clarification_choice=answer) == turn
    run = app._application.run_store.load(turn.run_id)
    neighbors, clusters, umap = run.plan.steps
    assert 'target_reference_field' not in neighbors.arguments and 'target_reference_field' not in umap.arguments
    assert clusters.arguments['target_reference_field'] == 'celltype_fine'
    evidence = run.steps[1].result['parameters']['parameter_selection']
    assert evidence['target_count'] == evidence['actual_count'] == 3
    assert evidence['matched'] and len(app.presentation_artifact_handles('plots', 'answer')) == 2
    assert {source['field'] for figure in app.presentation_artifact_handles('plots', 'answer')
            for source in figure.figure['sources'] if source['role'] == 'categories'} == {
                'result:leiden', 'result:celltype_fine'}
    state = app._application.sessions.load('plots')
    assert len(state.turns) == 1
    assert state.interactions[0].preparation['candidate_id'] == state.interactions[1].preparation['candidate_id']
    assert len(calls) == 2 and model.evidence[-1]['delivery']['visualization'] == 'delivered'


def test_completed_request_owns_drawing_actions_and_upstream_facts(tmp_path, monkeypatch):
    app, model, source = application(tmp_path, monkeypatch, same_run=True, matched_clusters=True)
    first = app.submit_turn('plots', 'request', 'Build and plot UMAP with ambiguous coloring.',
        expected_generation=0, execution_inputs={'input_path': str(source)}, parameter_overrides=[
            dict(tool='run_scanpy', native_function='tl.leiden', argument='target_count_source', value='reference')])
    assert first.status == 'clarification' and not first.result_actions
    reference = next(c for c in first.clarification_choices if c.get('value') == 'celltype_fine')
    plotted = app.submit_turn('plots', 'coloring', '', expected_generation=0,
        clarification_choice=dict(question_turn_id='request', handle=reference['handle']))
    assert plotted.status == 'clarification', plotted.to_dict()
    assert plotted.revision_id and not plotted.result_actions and not plotted.request_steps
    colored = next(c for c in plotted.clarification_choices if c['label'] == 'celltype')
    completed = app.submit_turn('plots', 'drawn', '', expected_generation=1,
        clarification_choice=dict(question_turn_id='coloring', handle=colored['handle']))
    assert completed.status == 'answered', completed.to_dict()
    assert completed.run_id is None and completed.revision_id is None
    assert completed.preparation_answers == ({'text': 'celltype'},)
    assert completed.result_actions == {
        'details': plotted.revision_id, 'continue': plotted.revision_id, 'adjust': plotted.revision_id}
    assert not app.turn('plots', 'coloring').result_actions
    assert not app.turn('plots', 'coloring').request_steps
    assert [step.function_name for step in completed.request_steps[:-1]] == [
        'scanpy.pp.neighbors', 'scanpy.tl.leiden', 'scanpy.tl.umap']
    assert all(step.run_id == plotted.run_id for step in completed.request_steps[:-1])
    assert completed.request_steps[-1].presentation_turn_id == 'drawn'
    assert [r.revision_id for r in app.reopen_session('plots').revisions] == [plotted.revision_id]
    fields = {c['field']: c['value'] for c in model.evidence[-1]['claims']}
    assert fields['parameters.parameter_selection.target_count'] == fields['parameters.parameter_selection.actual_count'] == 3
    assert fields['parameters.parameter_selection.target_source.observed_categories'] == 3
    assert fields['parameters.parameter_selection.matched'] is True
    summary = {row['key']: row['value'] for row in app.revision('plots', plotted.revision_id).summary}
    assert summary['target_count'] == summary['n_groups'] == summary['reference_category_count'] == 3
    assert summary['target_matched'] is True
    assert app.presentation_artifact_handles('plots', 'drawn')

    unresolved = app.submit_turn('plots', 'ambiguous', 'Evaluate with one of the available label fields.', expected_generation=1)
    assert unresolved.status == 'clarification' and not unresolved.result_actions
    reused = app.submit_turn('plots', 'reuse', 'Evaluate using the established labels.', expected_generation=1)
    assert reused.status == 'succeeded', reused.to_dict()
    step, = app._application.run_store.load(reused.run_id).steps
    assert step.resolved_arguments['label_key'] == 'celltype_fine'
    app.activate_revision('plots', 'restore', plotted.revision_id, expected_generation=2)
    changed = app.submit_turn('plots', 'change', 'Evaluate again, use celltype_alt instead.', expected_generation=3)
    assert changed.status == 'succeeded', changed.to_dict()
    step, = app._application.run_store.load(changed.run_id).steps
    assert step.resolved_arguments['label_key'] == 'celltype_alt'


def test_cross_revision_recolor_panel_partial_and_exact_answer(tmp_path, monkeypatch):
    app, model, source = application(tmp_path, monkeypatch)
    first = app.submit_turn('plots', 'cluster', 'Build the graph and clusters.',
                            expected_generation=0, execution_inputs={'input_path': str(source)})
    assert first.status == 'succeeded', first.to_dict()
    second = app.submit_turn('plots', 'coordinates', 'Compute and retain coordinates only.', expected_generation=1)
    assert second.status == 'succeeded', second.to_dict()
    assert not app.artifact_handles('plots', second.revision_id) or not any(
        a.figure for a in app.artifact_handles('plots', second.revision_id))
    run = app._application.run_store.load(second.run_id)
    assert len(run.steps) == 1 and isinstance(run.plan.steps[0].arguments['input_path'], PriorOutputRef)
    coordinate = Path(run.steps[0].result['matrix_path'])
    original = coordinate.read_bytes()
    assert ad.read_h5ad(coordinate).obsm['X_umap'].shape == (90, 2)

    for name, expected in [('Plain', 1), ('Single', 1), ('Panels', 1), ('Partial', 1)]:
        turn = app.submit_turn('plots', name, name, expected_generation=2)
        assert turn.status == 'answered', turn.to_dict()
        assert turn.result_actions == {'details': second.revision_id}
        assert len(app.presentation_artifact_handles('plots', name)) == expected
        delivery = model.evidence[-1]['delivery']
        assert delivery['visualization'] == ('partial' if name == 'Partial' else 'delivered')
        assert all('figure_id' in p for p in delivery['plots'] if p['status'] == 'delivered')
    pending = app.submit_turn('plots', 'choose', 'Choose', expected_generation=2)
    assert pending.status == 'clarification', pending.to_dict()
    assert [r['count'] for r in pending.response.visualization_options] == [2, 3]
    choice = pending.clarification_choices[0]
    complete = app.submit_turn('plots', 'chosen', '', expected_generation=2,
        clarification_choice=dict(question_turn_id='choose', handle=choice['handle']))
    assert complete.status == 'answered', complete.to_dict()
    figures = app.presentation_artifact_handles('plots', 'chosen')
    assert len(figures) == 2
    assert {next(s['field'] for s in r.figure['sources'] if s.get('role') == 'categories')
            for r in figures} == {'result:leiden', 'source:celltype'}
    order = {r.figure['correspondence']['cell_order_sha256'] for r in figures}
    assert len(order) == 1
    assert coordinate.read_bytes() == original
    state = app._application.sessions.load('plots')
    assert state.generation == 2 and len(state.turns) == 2
    assert app.revision('plots', first.revision_id).summary

    from agent.report import visualization
    def fail_render(*args):
        raise ValueError('Renderer unavailable')
    with monkeypatch.context() as patch:
        patch.setattr(visualization, '_render_figure', fail_render)
        unavailable = app.submit_turn('plots', 'failure', 'Single', expected_generation=2)
        assert not app.presentation_artifact_handles('plots', 'failure')
        assert unavailable.run_id is None and model.evidence[-1]['delivery']['visualization'] == 'unavailable'
    artifact, = [a for a in app.scientific_artifact_handles('plots', second.revision_id)
                 if a.filename.endswith('.h5ad')]
    with app.prepare_scientific_artifact('plots', second.revision_id, artifact.handle) as download:
        saved = tmp_path/'saved.h5ad'
        saved.write_bytes(b''.join(download.iter_chunks()))
    assert saved.read_bytes() == original

    # The same accepted coordinate reader and renderer also handle native t-SNE.
    tsne = app.submit_turn('plots', 'compute_tsne', 'Compute t-SNE coordinates only.', expected_generation=2)
    assert tsne.status == 'succeeded', tsne.to_dict()
    tsne_run = app._application.run_store.load(tsne.run_id)
    assert tsne_run.steps[0].result['function_name'] == 'scanpy.tl.tsne'
    plotted = app.submit_turn('plots', 'plot_tsne', 'Plain t-SNE', expected_generation=3)
    assert plotted.status == 'answered', plotted.to_dict()
    figure, = app.presentation_artifact_handles('plots', 'plot_tsne')
    assert figure.figure['kind'] == 'tsne_coordinates'


def uploaded_layouts(tmp_path, monkeypatch):
    model = PlotModel()
    app = InteractiveAgentApplication(tmp_path/'workspace', approved_source_roots=(tmp_path,),
        model_profiles=(PlanningModelProfile('plots', 'scripted', model.model_id),), default_profile_id='plots',
        planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted': lambda _: model}))
    app.create_session('plots')
    path = tmp_path/'supplied.h5ad'
    xy = np.arange(8, dtype=np.float32).reshape(4, 2)
    obs = pd.DataFrame(dict(cell_type=pd.Categorical(['A', 'B', None, 'A'], categories=['B', 'A']),
        score=[2., np.nan, 4., 8.], batch=['a','b','c','d'], unrelated=[9]*4), index=['x','x','y','z'])
    ad.AnnData(obs=obs, obsm=dict(X_umap=xy, X_tsne=-xy)).write_h5ad(path)
    record = app.resources.register('supplied',path,input_type='h5ad',label='Supplied',session_id='plots',attribution='test')
    binding = app.resources.compose_group([record.resource_id], attachment_candidates=True)

    def complete(*, prompt, response_schema):
        request = json.loads(prompt)
        slots = request['dialogue']['coordinate_slots']
        assert set(slots) == {'source.0:X_umap', 'source.0:X_tsne'}
        assert set(response_schema['$defs']['existing_layout']['enum']) == set(slots)
        slot = 'source.0:' + request['utterance']
        drawing = model.drawing(slot, ('source:cell_type',), ('source:score',), layout='panels')
        if slot.endswith('tsne'):
            drawing = model.drawing(slot, ('source:batch','source:cell_type'))
        return json.dumps(dict(turn_schema_version=1, language='en', decision=dict(kind='answer_scientific',
            target=dict(output=slot, subject=None), comparison=None, focus='question', visualization=drawing)))
    monkeypatch.setattr(model, 'complete', complete)
    return app, path, record, binding, xy, obs


def test_source_changed_after_read_prevents_publication(tmp_path, monkeypatch):
    from agent.report import visualization

    app, path, record, binding, _, _ = uploaded_layouts(tmp_path, monkeypatch)
    project = visualization._coordinate_plot_projections

    def change_after_read(layout, plots):
        projections = project(layout, plots)
        with path.open('ab') as stream:
            stream.write(b'changed')
        return projections

    monkeypatch.setattr(visualization, '_coordinate_plot_projections', change_after_read)
    turn = app.submit_turn('plots', 'first', 'X_umap', expected_generation=0, registered_input=binding,
                           attachment_ids=[record.resource_id])
    assert path.read_bytes().endswith(b'changed')
    assert not list(tmp_path.rglob(visualization.ANALYSIS_VISUALIZATION_BUNDLE_DIRNAME))
    assert not turn.response.artifacts


def test_uploaded_layouts_without_analysis_or_unique_names(tmp_path, monkeypatch):
    from agent.report import visualization
    from agent.tools.analysis import categorical
    from agent.tools._file_identity import file_sha256
    import hashlib

    app, path, record, binding, xy, obs = uploaded_layouts(tmp_path, monkeypatch)
    rendered, columns = [], []
    render, read = visualization._render_figure, categorical.selected_observations
    def draw(projection, path):
        rendered.append(projection.data)
        render(projection, path)
    def selected(handle, fields, **kwargs):
        columns.append(tuple(fields))
        return read(handle, fields, **kwargs)
    monkeypatch.setattr(visualization, '_render_figure', draw)
    monkeypatch.setattr(categorical, 'selected_observations', selected)
    turn = app.submit_turn('plots', 'first', 'X_umap', expected_generation=0, registered_input=binding,
                           attachment_ids=[record.resource_id])
    assert turn.status == 'answered', turn.to_dict()
    first, second = rendered[0].value
    assert first.data.coordinates is second.data.coordinates
    np.testing.assert_array_equal(first.data.coordinates, xy)
    assert first.data.category_labels[:2] == ('B', 'A')
    np.testing.assert_array_equal(second.data.continuous_values, obs.score)
    assert columns == [(), ('cell_type', 'score')]
    figure, = app.presentation_artifact_handles('plots', 'first')
    assert figure.figure['coordinates']['sha256'] == file_sha256(path)
    assert figure.figure['correspondence']['basis'] == 'same_registered_artifact'
    assert not figure.figure['step_ids']
    content = app.presentation_artifact_content('plots','first',figure.handle)
    assert content.data.startswith(b'\x89PNG') and hashlib.sha256(content.data).hexdigest() == figure.sha256
    turn = app.submit_turn('plots', 'second', 'X_tsne', expected_generation=0)
    assert turn.status == 'clarification', turn.to_dict()
    choice = turn.clarification_choices[0]
    answer = app.submit_turn('plots', 'chosen', '', expected_generation=0,
        clarification_choice=dict(question_turn_id='second', handle=choice['handle']))
    assert answer.status == 'answered', answer.to_dict()
    np.testing.assert_array_equal(rendered[-1].coordinates, -xy)
    assert not app._application.sessions.load('plots').turns
    assert not app.reopen_session('plots').revisions


def test_two_selected_layouts_share_each_fit_across_colorings(tmp_path, monkeypatch):
    app, model, source = application(tmp_path, monkeypatch, same_run=True)
    complete = model.complete

    def two_layouts(*, prompt, response_schema):
        request = json.loads(prompt)
        reply = json.loads(complete(prompt=prompt, response_schema=response_schema))
        if 'semantic_prompt_version' in request:
            steps = reply['decision']['steps']
            steps.append(dict(step_id='tsne', tool='run_scanpy', control_dependencies=[], sources=[
                steps[-1]['sources'][0],
                dict(target='function_name', source=dict(kind='registered_choice', choice='tl.tsne')),
                dict(target='use_rep', source=dict(kind='registered_choice', choice='X_pca'))]))
        if 'output_selection_schema_version' in request:
            reply['outputs'] = [dict(name=step, step_id=step, output_key='matrix_path',
                                     use=['visualization_coordinates']) for step in ('umap', 'tsne')]
        return json.dumps(reply)

    monkeypatch.setattr(model, 'complete', two_layouts)
    turn = app.submit_turn('plots', 'both', 'Build a graph, cluster and plot UMAP and t-SNE by grouping and cell type.',
                           expected_generation=0, execution_inputs={'input_path':str(source)})
    assert turn.status == 'succeeded', turn.to_dict()
    delivery = model.evidence[-1]['delivery']
    assert len(app.presentation_artifact_handles('plots', 'both')) == 4, delivery
    assert [p['status'] for p in delivery['plots']] == ['delivered'] * 4
    assert delivery['coordinates']['names'] == ['umap', 'tsne']


@pytest.mark.parametrize('plot, reordered_cells', [(False, None), (True, None), (True, 90), (True, 65)])
def test_evaluation_tables_and_coordinates_across_turns(tmp_path, monkeypatch, plot, reordered_cells):
    from agent.tools.analysis import prediction_evaluation, annotation_evaluation
    app, model, path = application(tmp_path, monkeypatch)
    data = ad.read_h5ad(path)
    data.obsm['X_umap'] = data.obsm['X_pca'][:, :2]
    data.write_h5ad(path)
    predictions, inputs, expected = path, {}, data
    if reordered_cells:
        predictions = tmp_path/'predictions.h5ad'
        expected = data[::-1][:reordered_cells].copy()
        expected.write_h5ad(predictions)
        inputs['coordinates_path'] = str(path)
    monkeypatch.setattr(prediction_evaluation, 'call', lambda tool, args, local: local())
    tool = prediction_evaluation.TOOL
    original = model.complete

    def complete(*, prompt, response_schema):
        request = json.loads(prompt)
        if 'turn_schema_version' in request:
            if request['utterance'].startswith('Evaluate'):
                decision = dict(kind='execute_plan', target=tool, delivery=['explanation'])
            else:
                result, = request['dialogue']['result_groups']
                handle = result['handle']
                assert {'confusion', 'per-class'} <= set(result['evaluation_views'])
                if request['utterance'].startswith('Recolor'):
                    slot, = result['cell_capabilities']['coordinate_slots']
                    fields = ([('source:celltype',), ('source:celltype_alt',)]
                              if request['utterance'] == 'Recolor source' else [('result:Prediction',)])
                    drawing = model.drawing(handle + ':' + slot, *fields)
                else:
                    drawing = dict(kind='evaluation_plot', source=handle, views=['confusion','per-class'])
                decision = dict(kind='answer_scientific', target=dict(output=handle, subject=None),
                                comparison=None, focus='question', visualization=drawing)
            return json.dumps(dict(turn_schema_version=1, decision=decision))
        if 'output_selection_schema_version' in request:
            return json.dumps(dict(outputs=[dict(name='scores', step_id='score', output_key='manifest_path')]))
        if 'dialogue_schema_version' in request:
            return original(prompt=prompt, response_schema=response_schema)
        sources = [dict(target=k, source=dict(kind='input', input=v)) for k,v in
                   [('predictions','input_path'), ('reference_label','reference_label'), ('prediction_label','prediction_label')]]
        if reordered_cells:
            sources.append(dict(target='coordinates', source=dict(kind='input', input='coordinates_path')))
        sources.append(dict(target='plot',source=dict(kind='input', input='plot')))
        sources.append(dict(target='evaluation',source=dict(kind='registered_choice',choice='classification')))
        return json.dumps(dict(schema_version=4, decision=dict(kind='plan', steps=[
            dict(step_id='score', tool=tool, control_dependencies=[], sources=sources)])))

    monkeypatch.setattr(model, 'complete', complete)
    first = app.submit_turn('plots', 'first', 'Evaluate classification', expected_generation=0,
        execution_inputs=dict(input_path=str(predictions), reference_label='celltype_fine',
                              prediction_label='celltype_alt', plot=plot, **inputs))
    assert first.status == 'succeeded', first.to_dict()

    def forbidden(*a, **kw):
        pytest.fail('No upstream work during presentation')
    monkeypatch.setattr(annotation_evaluation, 'evaluate_frames', forbidden)
    monkeypatch.setattr(prediction_evaluation, '_execute', forbidden)
    import scanpy as sc
    monkeypatch.setattr(sc.tl, 'umap', forbidden)
    step, = app._application.run_store.load(first.run_id).steps
    folder = Path(step.result['metrics_path']).parent
    assert (folder/'confusion.png').exists() == plot
    assert (folder/'layout.h5ad').exists() == plot
    if plot:
        from agent.tools.analysis import categorical
        reads = []
        read = categorical.selected_observations
        def capture(handle, fields, **kwargs):
            if Path(handle.filename) == path:
                reads.append(list(fields))
            return read(handle, fields, **kwargs)
        monkeypatch.setattr(categorical, 'selected_observations', capture)
        from agent.report import visualization
        project = visualization._coordinate_plot_projections
        def check(layout, plots):
            for panel in plots:
                if panel['field'].startswith('source:'):
                    field = panel['field'].split(':')[1]
                    np.testing.assert_array_equal(panel['coordinates'], expected.obsm['X_umap'])
                    pd.testing.assert_series_equal(panel['labels'], expected.obs[field], check_categorical=False)
            return project(layout, plots)
        monkeypatch.setattr(visualization, '_coordinate_plot_projections', check)
        turn = app.submit_turn('plots', 'source', 'Recolor source', expected_generation=1)
        assert len(app.presentation_artifact_handles('plots', 'source')) == 2, turn.to_dict()
        assert reads == [['celltype', 'celltype_alt']]
        data.obs['celltype'] = 'changed'
        data.write_h5ad(path)
        app.submit_turn('plots', 'changed', 'Recolor source', expected_generation=1)
        assert not app.presentation_artifact_handles('plots', 'changed')
        assert reads == [['celltype', 'celltype_alt']]
    path.unlink()
    for request, count in [('Plot', 2)] + ([('Recolor', 1)] if plot else []):
        turn = app.submit_turn('plots', request, request, expected_generation=1)
        assert turn.run_id is None and turn.status == 'answered', turn.to_dict()
        assert len(app.presentation_artifact_handles('plots', request)) == count, turn.to_dict()
    assert len(app.reopen_session('plots').revisions) == 1


BINARY_CONFUSION = 'reference,A,B\nA,1,0\nB,0,0\n'


@pytest.mark.parametrize('table, views, expected, units', [
    ('label\tsupport\tprecision\trecall\tf1\n001\t5\t1\t1\t1\nNA\t2\t1\t1\t1\n', ['per-class'], 1, None),
    ('reference \\ prediction\t001\tNA\n001\t3\t1\nNA\t0\t0\n', ['confusion','confusion-reference-normalized'], 2, None),
    ('reference,A,B\nA,0.75,0.25\nB,0,0\n', ['confusion-reference-normalized'], 1, None),
    ('reference,A,B\nA,0.75,0.25\nB,0,0\n', ['confusion'], 0, None),
    (',A,B\nA,3,1\nB,0,0\n', ['confusion-reference-normalized'], 0, None),
    ('ccre_id,pearson_r\nA,0.5\nB,NA\n', ['cell-corr'], 0, None),
    ('ccre_id,pearson_r\nA,0.5\nB,NA\n', ['feature-corr'], 1, None),
    ('label,precision,recall,f1\nA,1,1,1\n', ['confusion-reference-normalized'], 0, None),
    (BINARY_CONFUSION, ['confusion'], 0, None),
    ('reference,A,B\nA,1.0,0.0\nB,0.0,1.0\n', ['confusion'], 0, None),
    (BINARY_CONFUSION, ['confusion-reference-normalized'], 1, None),
    (BINARY_CONFUSION, ['confusion', 'confusion-reference-normalized'], 2, 'counts'),
    (BINARY_CONFUSION, ['confusion'], 0, 'fractions'),
    (BINARY_CONFUSION, ['confusion-reference-normalized'], 1, 'fractions'),
])
def test_supplied_evaluation_table_without_scientific_run(tmp_path, monkeypatch, table, views, expected, units):
    model = PlotModel()
    app = InteractiveAgentApplication(tmp_path/'workspace', approved_source_roots=(tmp_path,),
        model_profiles=(PlanningModelProfile('plots', 'scripted', model.model_id),), default_profile_id='plots',
        planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted': lambda _: model}))
    app.create_session('plots')
    path = tmp_path/'provided.tsv'
    path.write_text(table)
    record = app.resources.register('stats', path, input_type='attachment', label='Per class', session_id='plots',
                                    attribution='test')
    binding = app.resources.compose_group([record.resource_id], attachment_candidates=True)

    from agent.tools.models import scientific_figures
    read = scientific_figures.read_plot_table
    reads = []
    def read_once(*args, **kwargs):
        reads.append(args[0])
        return read(*args, **kwargs)
    monkeypatch.setattr(scientific_figures, 'read_plot_table', read_once)
    draw = scientific_figures.confusion
    def check(values, actual, inferred, *, normalized, **kwargs):
        row = [1, 0] if table == BINARY_CONFUSION else [.75, .25] if normalized else [3, 1]
        np.testing.assert_array_equal(values, [row, [0, 0]])
        assert list(actual) == list(inferred)
        return draw(values, actual, inferred, normalized=normalized, **kwargs)
    monkeypatch.setattr(scientific_figures, 'confusion', check)

    request = 'Draw ' + ', '.join(views)
    if units:
        request += f'. The supplied values are {units}.'

    def complete(self, *, prompt, response_schema):
        drawing = dict(kind='evaluation_plot', source='source.0', views=views)
        if units:
            drawing['confusion_input'] = dict(value=units, evidence=f'The supplied values are {units}.')
        return json.dumps(dict(turn_schema_version=1, decision=dict(kind='answer_scientific',
            target=dict(output='source.0', subject=None), comparison=None, focus='question', visualization=drawing)))
    monkeypatch.setattr(PlotModel, 'complete', complete)
    result = app.submit_turn('plots', 'table', request, expected_generation=0, registered_input=binding)
    assert result.run_id is None and len(reads) == 1
    assert result.status == ('answered' if expected else 'clarification'), result.to_dict()
    assert len(app.presentation_artifact_handles('plots', 'table')) == expected
