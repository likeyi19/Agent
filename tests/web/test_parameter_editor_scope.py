"""Exercise the production editor projection and serializer, including source scopes."""
import json

import pytest

from agent.application.turn_decisions import ExplicitArgument
from agent.application.structured_parameters import catalog, declarations
from agent.orchestration import build_default_tool_registry
from test_static import STATIC, _javascript_value


def editor_declaration(option, value, *, code=None, revision_steps=None):
    code = code or (STATIC / 'app.js').read_text()
    functions = code[code.index('async function openResultParameters('):code.index('async function refreshRequestOptions(')]
    metadata = (dict(generation=0, steps=revision_steps) if revision_steps is not None else
                dict(tools=catalog(build_default_tool_registry(), option['tool'], option.get('native_function'))))
    script = '''
    const state={session:{session_id:'session',generation:0}},nodes={};
    class Node {
      constructor(){this.children=[];this.value='';this.listeners={};this.dataset={};this.isConnected=true;} append(...items){this.children.push(...items);}
      replaceChildren(...items){this.children=items;} setAttribute(){}
      addEventListener(event,fn){this.listeners[event]=fn;} showModal(){}
      get childElementCount(){return this.children.length;}
    }
    const document={documentElement:{lang:"en"},createElement:()=>new Node()},element=id=>nodes[id]||(nodes[id]=new Node());
    function selectOptions(){} function showError(error){throw error;}
    const readableLabel=text=>text, shortIdentity=x=>x, evidenceValueNode=()=>new Node();
    const updateControls=()=>{}, newTurnId=()=>'turn';

    const result={};
    function startSubmission(body){
      result.overrides=body.parameter_overrides;result.question=body.clarification_choice;
    }
    const api=async()=>(METADATA);const sessionPath=id=>'/sessions/'+id;
    '''.replace('METADATA', json.dumps(metadata)) + functions + '''
    function fillDialog(){
      const expand=node=>{if(node.listeners.toggle){node.open=true;node.listeners.toggle();}node.children.forEach(expand);};
      expand(element('parameter-steps'));
      const row=state.parameterEditor.rows.find(r=>STEP===null || r.stepId===STEP);row.input.value=VALUE;
      result.overrides=JSON.parse(JSON.stringify(collectedParameters()));
      result.question=state.parameterEditor.question;
    }
    if (REVISION) openResultParameters('revision').then(fillDialog);
    else {
      const form=requestedParameterControl(OPTION, 'question');
      Promise.resolve().then(async()=>{
        await Promise.resolve();
        if (form.listeners.submit) {
          form.children[0].children[0].value=VALUE;
          form.listeners.submit({preventDefault(){}});
        } else {
          form.children[0].listeners.click();
          fillDialog();
        }
      });
    }
    result;
    '''.replace('REVISION', json.dumps(revision_steps is not None)).replace('OPTION', json.dumps(option)).replace(
        'STEP', json.dumps(option.get('step_id'))).replace('VALUE', json.dumps(value))
    return _javascript_value(script)


@pytest.mark.parametrize('tool,function,argument,member,value,expected', [
    ('run_snapatac2', 'pp.make_fragment_file', 'kwargs', 'barcode_tag', 'RG', {'barcode_tag': 'RG'}),
    ('run_snapatac2', 'pp.make_fragment_file', 'kwargs', 'barcode_regex', '(?P<barcode>[ACGT]+)', {'barcode_regex': '(?P<barcode>[ACGT]+)'}),
    ('run_scanpy', 'pp.scale', 'count_slot', None, 'layers/counts', 'layers/counts'),
    ('annotate_scATAC_cell_types', None, 'maximum_levels', None, '3', 3),
    ('run_scanpy', 'pp.scale', 'gene_activity', None, 'false', False),
    ('run_scanpy', 'pp.scale', 'kwargs', 'zero_center', 'false', {'zero_center': False}),
])
def test_canonical_operand_port_is_not_explicit_source_scope(tool, function, argument, member, value, expected):
    option = dict(tool=tool, step_id='selected', argument=argument, port=argument,
        requirement_id='exact-requirement', task_id='exact-task', handle='spp.exact-question.exact-requirement')
    if function:
        option['native_function'] = function
    if member:
        option['member'] = member
    result = editor_declaration(option, value)
    declaration, = result['overrides']
    expected_declaration = dict(tool=tool, step_id='selected', argument=argument, value=expected)
    if function:
        expected_declaration['native_function'] = function
    assert declaration == expected_declaration
    assert result['question'] == dict(question_turn_id='question', handle=option['handle'])
    declarations([declaration], build_default_tool_registry())


@pytest.mark.parametrize('source', ['source.0', None])
def test_noncanonical_editor_retains_source_scope_and_strict_validation(source):
    option = dict(tool='run_scanpy', native_function='pp.scale', argument='kwargs', member='max_value',
        port='dataset', handle='parameter.value_exact')
    if source:
        option['source'] = source
    declaration, = editor_declaration(option, '4')['overrides']
    assert declaration['port'] == 'dataset'
    if source:
        assert declaration['source'] == source
        assert ExplicitArgument(**declaration).source == source
    else:
        assert 'source' not in declaration
        with pytest.raises(ValueError, match='Incomplete explicit source scope'):
            ExplicitArgument(**declaration)


def test_resource_qualified_declarations_keep_existing_strict_contract():
    resource_id = 'local-' + 'a' * 64
    declaration = dict(tool='run_scanpy', native_function='pp.scale', argument='kwargs',
        value={'max_value': 4}, port='dataset', resource_id=resource_id)
    assert ExplicitArgument(**declaration).resource_id == resource_id
    del declaration['port']
    with pytest.raises(ValueError, match='Incomplete explicit source scope'):
        ExplicitArgument(**declaration)


def test_result_editor_keeps_exact_selected_step_for_repeated_native_function():
    steps = [dict(step_id=step, tool='run_snapatac2', native_function='tl.leiden', parameters=[
        dict(argument='resolution', kwarg=True, recorded=True, value=1., description='Recorded setting')])
        for step in ('first', 'other')]
    result = editor_declaration(dict(argument='kwargs', step_id='other'), '.7', revision_steps=steps)
    assert result['overrides'] == [dict(tool='run_snapatac2', native_function='tl.leiden',
        step_id='other', argument='kwargs', value={'resolution': .7})]
    assert 'question' not in result


def test_revision_editor_preserves_supply_states_and_typed_choice_values():
    code = (STATIC / 'app.js').read_text()
    serializer = code[code.index('function parameterValue('):code.index('async function refreshRequestOptions(')]
    script = """
    const state = {parameterEditor: {rows: []}};
    function row(argument, originalType, type, raw, value, spec = {}) {
      return {tool:'run_scanpy', stepId:'scale', nativeFunction:'pp.scale',
        valueType: originalType, typeInput:{value:type}, raw, input:{value},
        spec:{argument, kwarg:true, ...spec}, validation:{show(message){this.error=message;}}};
    }
    state.parameterEditor.rows = [
      row('omitted', 'auto', 'auto', '', ''),
      {...row('nullable', 'auto', 'auto', '', ''), nullValue:true, edited:true},
      row('text', 'auto', 'string', '', '', {types:['str']}),
      row('number', 'auto', 'number', '', '0'),
      row('choice', 'choice', 'choice', '', '1', {choices:['7', 7]}),
      row('original', 'number', 'number', '4', '4', {recorded:true, value:4}),
      {...row('default_null', 'integer', 'integer', '', '', {recorded:true,value:null}), nullValue:true},
      {...row('explicit_null', 'integer', 'integer', '', '', {recorded:true,value:null}), nullValue:true, edited:true},
      {...row('cleared_number', 'integer', 'integer', '5', '', {recorded:true,value:5,supplied:true}), nullValue:true, edited:true},
      row('null_text', 'string', 'string', '', 'null', {recorded:true,value:null,types:['str']}),
      {...row('empty_text', 'string', 'string', '', '', {recorded:true,value:null}), edited:true},
      {...row('retained_null', 'integer', 'integer', '', '', {recorded:true,value:null,supplied:true}), nullValue:true, edited:true},
      row('empty_array', 'array', 'array', '', '[]', {recorded:true,value:null}),
      row('empty_object', 'object', 'object', '', '{}', {recorded:true,value:null}),
      row('tuple_operand', 'array', 'array', '', '["Label",["a"]]', {recorded:true,value:null}),
      {...row('cleared_array', 'array', 'array', '["old"]', '', {recorded:true,value:['old']}), nullValue:true, edited:true},
      {...row('cleared_object', 'object', 'object', '{}', '', {recorded:true,value:{}}), nullValue:true, edited:true},
    ];
    const overrides = collectedParameters();
    const invalid = row('invalid', 'auto', 'number', '', 'A');
    state.parameterEditor.rows.push(invalid);
    let rejected = false;
    try { collectedParameters(); } catch (error) { rejected = error.message === invalid.validation.error; }
    return {overrides, rejected};
    """
    result = _javascript_value('(() => {' + serializer + script + '})()')
    assert result == dict(rejected=True, overrides=[dict(tool='run_scanpy',
        step_id='scale', native_function='pp.scale', argument='kwargs',
        value={'nullable': None, 'text': '', 'number': 0, 'choice': 7,
               'explicit_null': None, 'cleared_number': None, 'null_text': 'null', 'empty_text': '',
               'empty_array': [], 'empty_object': {}, 'tuple_operand': ['Label', ['a']],
               'cleared_array': None, 'cleared_object': None})])


def test_shared_parameter_modes_describe_only_concrete_json_types():
    from agent.tools.analysis.native_callable_worker import signature_metadata

    def operation(count: int | None = None, group: tuple[str, list[str]] | None = None,
                  settings: dict[str, str] | None = None, dimensions: int | list[int] | None = None):
        pass

    specs = signature_metadata(operation)
    assert all(spec['nullable'] for spec in specs.values())
    code = (STATIC / 'app.js').read_text()
    modes = code[code.index('function editorValueTypes('):code.index('const targetSearchAdvanced')]
    values = [dict(types=spec['editor_types'], nullable=spec['nullable']) for spec in specs.values()]
    assert _javascript_value(modes + f'{json.dumps(values)}.map(editorValueTypes)') == [
        ['integer'], ['array'], ['object'], ['integer', 'array'],
    ]
