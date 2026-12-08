"""Native coordinate publication and accepted-figure delivery through AI Research."""
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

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

    # The same accepted coordinate reader and renderer also handle native t-SNE.
    tsne = app.submit_turn('plots', 'compute_tsne', 'Compute t-SNE coordinates only.', expected_generation=2)
    assert tsne.status == 'succeeded', tsne.to_dict()
    tsne_run = app._application.run_store.load(tsne.run_id)
    assert tsne_run.steps[0].result['function_name'] == 'scanpy.tl.tsne'
    plotted = app.submit_turn('plots', 'plot_tsne', 'Plain t-SNE', expected_generation=3)
    assert plotted.status == 'answered', plotted.to_dict()
    figure, = app.presentation_artifact_handles('plots', 'plot_tsne')
    assert figure.figure['kind'] == 'tsne_coordinates'
