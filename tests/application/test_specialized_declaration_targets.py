"""Saved ICTA failure and legal entry targets, without providers or native science."""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import pytest

from agent.application.turn_decisions import IntentError, decision_schema, parse_decision
from agent.schemas.orchestration import _serialize
from agent.orchestration import build_default_tool_registry
from test_interpretation_protocol import accepts, context
from test_preparation_owner_contracts import Model, setup

SAVED = json.loads((Path(__file__).parent/'fixtures/icta_g1_failed_interpretation.json').read_text())
CASES = [('bam', None, 'run_snapatac2'), ('fragments', None, 'run_snapatac2'),
         ('fastq', None, 'run_chromap'), ('annotation', None, 'annotate_scATAC_cell_types'),
         ('epizoo', 'inference', 'epizoo_embed_cells'),
         ('epizoo', 'initialization', 'adapt_epizoo_species'),
         ('epizoo', 'posttraining_initialized', 'posttrain_epizoo_model')]


def proposal(field, operation, target):
    declared={}
    if field=='fastq': declared['members']=[]
    if operation is not None: declared['operation']=operation
    decision=dict(kind='execute_plan',target=target,candidates=[target],context='none',
        input_results=[],references=[],delivery=['explanation'],unfulfilled=[],visualization=None,
        comparison=None,retain_parameters=[],**{field:declared})
    if field in ('bam','fragments','fastq'): decision['annotation']=None
    if field=='annotation': decision['context']='none'
    return dict(turn_schema_version=1,decision=decision)


@pytest.fixture(scope='module')
def registry():return build_default_tool_registry()


@pytest.mark.parametrize('field,operation,target', CASES)
def test_specialized_declarations_are_not_an_execution_protocol(registry,field,operation,target):
    old = proposal(field,operation,target)
    assert not accepts(decision_schema(context(registry)),old)
    with pytest.raises(IntentError):
        parse_decision(json.dumps(old))


def test_historical_failed_proposal_keeps_its_identity(registry):
    assert hashlib.sha256(SAVED['response'].encode()).hexdigest()==SAVED['response_sha256']
    with pytest.raises(IntentError):
        parse_decision(SAVED['response'],utterance=SAVED['utterance'])


def test_retired_raw_capability_and_implementation_are_absent(registry):
    import agent.tools as tools
    import agent.tools.data as data
    assert 'inspect_raw_scATAC' not in registry.names()
    assert not hasattr(tools,'inspect_raw_scATAC') and not hasattr(data,'RawScATACInspection')
    for name in ('raw_scatac.py','raw_scatac_manifest.py','_raw_bam.py'):
        assert not (Path(data.__file__).parent/name).exists()
    assert {'run_snapatac2','run_chromap','inspect_scATAC','annotate_scATAC_cell_types'}<=set(registry.names())
    from agent.tools.data import _raw_fastq
    assert not hasattr(_raw_fastq,'inspect_fastq_inputs') and not hasattr(_raw_fastq,'observe_fastq_sources')


class G1Model(Model):
    def complete(self,*,prompt,response_schema):
        value=json.loads(prompt)
        if 'turn_schema_version' in value:
            self.calls.append(value)
            self.files = value['dialogue']['current_turn_sources']
            valid=dict(turn_schema_version=1,language='en',decision=dict(kind='execute_plan',
                target='run_snapatac2',candidates=['run_snapatac2','inspect_scATAC'],
                input_files=self.files,input_results=[]))
            assert accepts(response_schema,valid)
            return json.dumps(valid,ensure_ascii=False)
        if 'semantic_prompt_version' in value:
            self.calls.append(value)
            def step(name,function,parent=None):
                source=dict(kind='input',input=self.files[0]) if parent is None else dict(kind='step_port',step=parent,source_port='fragments' if parent=='extract' else 'dataset')
                return dict(step_id=name,tool='run_snapatac2',sources=[dict(target='dataset',source=source),
                    dict(target='function_name',source=dict(kind='registered_choice',choice=function))] + ([dict(target='species',source=dict(kind='value',value='human'))] if name=='extract' else []),control_dependencies=[])
            steps=[step('extract','pp.make_fragment_file'),step('import','pp.import_fragments','extract'),
                   step('tiles','pp.add_tile_matrix','import'),dict(step_id='explore',tool='inspect_scATAC',
                   sources=[dict(target='dataset',source=dict(kind='step_port',step='tiles',source_port='dataset'))],control_dependencies=[])]
            assert 'n_cells' in value['products']['inspect_scATAC']['choices']
            products = [dict(name='Cell count', step_id=steps[-1]['step_id'], product='n_cells', use=[])]
            return json.dumps(dict(schema_version=4,decision=dict(kind='plan',steps=steps, products=products)))
        return super().complete(prompt=prompt,response_schema=response_schema)


def test_complete_g1_objective_and_exact_source_reach_candidate_preparation(tmp_path):
    model=G1Model();app,executor=setup(tmp_path,model)
    source=tmp_path/'opaque.attachment';source.write_bytes(b'Offline source identity fixture; never decode as BAM')
    record=app.resources.register('source',source,input_type='attachment',label='input.bam',
        attribution='Offline contract witness',session_id='session')
    result=app.submit_turn('session','g1',SAVED['utterance'],expected_generation=0,
        registered_input=app.resources.compose_group([record.resource_id],attachment_candidates=True))
    assert result.status=='clarification',result.to_dict()
    state=app._application.sessions.load('session');interaction=state.interactions[-1]
    assert interaction.utterance==SAVED['utterance']
    extract=state.current_task['operations'][0]
    assert extract['sources'][0]['input_name']=='source.'+record.resource_id
    assert any(row.get('value')=='human' for row in extract['sources'])
    assert interaction.preparation['task_id']==state.active_task_id
    assert not executor.plans and not state.turns and not state.revisions
    interpreter=next(c for c in model.calls if 'turn_schema_version' in c)
    planner=next(c for c in model.calls if 'semantic_prompt_version' in c)
    assert interpreter['utterance']==SAVED['utterance']
    assert SAVED['utterance'] in json.dumps(planner,ensure_ascii=False)
    assert extract['sources'][0]['registration'] == record.record_sha256
    assert str(source) not in json.dumps(planner,ensure_ascii=False)
    assert 'inspect_scATAC' in json.dumps(_serialize(state.current_task),ensure_ascii=False)
