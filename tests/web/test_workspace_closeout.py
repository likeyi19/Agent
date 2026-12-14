"""Presentation-only regressions. No Session, Provider or executor is constructed."""
import json

from test_static import HierarchyPage, STATIC, _javascript_value


def test_assistant_and_history_project_safe_mixed_language_markdown():
    source = (STATIC / 'app.js').read_text()
    functions = source[source.index('function assistantText'):source.index('function guidanceNode')]
    text = '**8,584 个细胞** · `A*B`\n后续\n\n- 中文 **result**\n- <img onerror=x>\n\n2. literal \\*text\\*'
    values = _javascript_value('(()=>{' + functions + '''
      const document={createTextNode:text=>text,createElement:localName=>({localName,children:[],
        append(...v){this.children.push(...v)},prepend(){},set textContent(v){this.children=[v]}})};
      const element=()=>({content:{cloneNode(){return {}}}});
      const flatten=n=>typeof n==="string"?n:n.children.map(flatten).join("");
      const serialize=n=>({tag:n.localName,text:flatten(n),children:n.children.filter(c=>typeof c!=="string").map(serialize)});
      const value=messageNode("Agent",TEXT,"assistant","zh-CN").children[1];
      return {blocks:value.children.map(serialize),lang:value.lang,start:value.children[2].start,
        literal:flatten(messageNode("Researcher",TEXT,"user").children[1])};
    })()'''.replace('TEXT', json.dumps(text)))
    paragraph, items, ordered = values['blocks']
    assert [paragraph['tag'], items['tag'], ordered['tag']] == ['p', 'ul', 'ol']
    assert paragraph['text'] == '8,584 个细胞 · A*B\n后续'
    assert [n['tag'] for n in paragraph['children']] == ['strong', 'code']
    assert [n['text'] for n in items['children']] == ['中文 result', '<img onerror=x>']
    assert not items['children'][1]['children']
    assert ordered['text'] == 'literal *text*' and values['start'] == 2
    assert values['lang'] == 'zh-CN' and values['literal'] == text
    assert 'const original = assistantText(savedText, savedLanguage)' in source


def test_plan_notes_combine_requirements_and_drop_empty_or_repeated_explanations():
    source = (STATIC / 'app.js').read_text()
    functions = source[source.index('function guidanceNode'):source.index('function formatBytes')]
    result = _javascript_value('(()=>{' + functions + '''
      const document={createElement:tag=>({tag, dataset:{}, children:[],append(...nodes){this.children.push(...nodes)},addEventListener(){}})};
      const uiMessage=(l,k)=>k,bindMessage=(n,id)=>{n.textContent=id;return n};
      const base={option:1,candidate_id:'cand',origin_turn_id:'turn',capability:'method',text:'use method',
        limitations:['use method',' '],base_revision_id:null};
      const readiness={accepted_evidence_handles:[],explicit_request_source_choices:[],
        required_ports_without_supplied_request_source:['counts'],required_scientific_parameters:[]};
      const plans=[base,{...base,readiness},{...base,limitations:['Important limitation']}];
      return plans.map(p=>guidanceNode({candidates:[p],limitations:[]},'en').children[1].children
        .filter(n=>n.tag==='details').map(n=>[n.children[0].textContent,n.children.at(-1).children.map(f=>f.textContent)]));
    })()''')
    assert result == [[], [['guidance.planPreparation', ['guidance.requiredPorts', 'counts']]],
                      [['guidance.planNotes', ['Important limitation']]]]


def test_actions_and_pickers_use_their_scoped_owners():
    page = HierarchyPage((STATIC / 'index.html').read_text())
    assert 'uploaded-dialog' in page.ancestors['resource-choice']
    assert 'uploaded-dialog' in page.ancestors['uploaded-choices']
    assert 'attachment-dialog' in page.ancestors['advanced-uploads']
    assert not {'registered-input-controls', 'shared-reference-controls', 'private-reference-choices'} & page.ancestors.keys()
    source = (STATIC / 'app.js').read_text()
    history = source[source.index('function renderHistory'):source.index('function updateControls')]
    assert '(liveHere ? stages : actions).append(progress)' in history and 'response.append(actions)' in history
    assert 'if (turn.steps?.length)' in history and 'stepProgress(turn.steps, turn.status, false, language)' in history
    assert '(response || article).append(steps)' not in history
    assert 'if (state.continuationRevision === resultRevision)' in history
    close = source[source.index('function closeContinuation'):source.index('async function continueFromResult')]
    assert 'state.continuationRevision = null' in close and 'state.selectedResults' not in close
    assert 'selected-result-inputs' in page.ancestors and 'turn-form' in page.ancestors['selected-result-inputs']


def test_composer_scroll_focus_indicators_and_results_hierarchy():
    page = HierarchyPage((STATIC / 'index.html').read_text())
    tags = {a['id']: a for _, a in page.tags if 'id' in a}
    assert 'composer-resize' not in tags
    assert tags['utterance']['aria-describedby'] == 'composer-help'
    assert 'figure-description' not in tags
    assert 'hidden' in tags['figure-full-size']
    css = (STATIC / 'styles.css').read_text()
    def rule(selector):
        return css.split(selector + ' {', 1)[1].split('}', 1)[0]
    assert 'resize: none' in rule('#utterance') and 'overflow-y: auto' in rule('#utterance')
    assert 'border-top:' in rule('#revision-view > details') and 'border-top:' in rule('#evidence-panel')
    assert 'border-' not in rule('.scientific-file') and 'border-top:' not in rule('.scientific-state details')
    assert 'object-fit: contain' in rule('#figure-content')
    assert ':root[data-focus-modality="pointer"] :is(select,' in css
    assert 'select:focus-visible' in css


def test_result_selection_can_close_reopen_and_remove_the_exact_output():
    source = (STATIC / 'app.js').read_text()
    code = source[source.index('function closeContinuation'):source.index('async function openResultParameters')]
    labels = source[source.index('function referenceSuffix'):source.index('function renderResearcher')]
    chips = source[source.index('function renderSelectedResults'):source.index('function inputContext')]
    result = _javascript_value('(()=>{' + code + labels + chips + '''
      const nodes={};
      function node(){return {children:[],dataset:{},append(...n){this.children.push(...n)},
        replaceChildren(...n){this.children=n},get childElementCount(){return this.children.length},
        querySelector(){return element('trigger')},focus(){},addEventListener(k,fn){this[k]=fn}}}
      const document={createElement:node,createTextNode:v=>v,activeElement:{closest:()=>({dataset:{turnId:'turn'}})}};
      const element=id=>nodes[id]??=node();
      const selected={revision_id:'earlier',output_name:'counts',accepted_step_sha256:'accepted-hash'};
      const other={revision_id:'another',output_name:'counts',accepted_step_sha256:'other-hash'};
      const state={session:{session_id:'s',active_revision_id:'latest',generation:2},selectedResults:[selected,other]};
      const results=[selected,other].map(identity=>({identity,reference:{label:'counts.h5ad'}}));
      state.requestOptions={results};
      let activation;
      const sessionPath=id=>id,newTurnId=()=>'new',api=async(_,method,body)=>{
        activation=body;return {...state.session,active_revision_id:body.revision_id}};
      const displaySession=view=>{state.session=view},refreshRequestOptions=async()=>({results,generation:2});
      const bindMessage=()=>{},bindMessageLabel=()=>{},renderHistory=()=>{},saveConveniences=()=>{},
        showWorkspacePanel=()=>{},inputContext=renderSelectedResults;
      const observed={};
      (async()=>{
        element('utterance').value='pending draft';
        await continueFromResult('earlier');observed.open=state.continuationRevision;
        await continueFromResult('earlier');observed.closed=state.continuationRevision;
        observed.kept=state.selectedResults.length;
        await continueFromResult('earlier');observed.reopened=state.continuationRevision;
        element('selected-result-inputs').children[0].children[1].click();
        observed.afterRemoval=state.selectedResults;observed.activation=activation;
        observed.draft=element('utterance').value;
      })().catch(e=>observed.error=String(e));return observed;
    })()''')
    assert result == {
        'open': 'earlier', 'closed': None, 'kept': 2, 'reopened': 'earlier', 'draft': 'pending draft',
        'afterRemoval': [{'revision_id': 'another', 'output_name': 'counts', 'accepted_step_sha256': 'other-hash'}],
        'activation': {'turn_id': 'new', 'revision_id': 'earlier', 'expected_generation': 2}}


def test_composer_measures_content_after_draft_changes_and_width_reflow():
    source = (STATIC / 'app.js').read_text()
    code = source[source.index('function resizeComposer'):source.index('function setupWorkspaceSplit')]
    result = _javascript_value('(()=>{' + code + '''
      let observe, measuredHeight = 128, measurements = 0;
      const input = {style:{}, scrollTop:25, get scrollHeight() {
        if (this.style.height !== '0px') throw Error('Old height affects measurement');
        measurements++;
        return measuredHeight;
      }};
      const element = () => input;
      class ResizeObserver {constructor(callback) {observe = width => callback([{contentRect:{width}}]);} observe() {}}
      setComposerDraft('restored draft');
      const restored = input.style.height;
      setupComposerResize();
      observe(400);
      measuredHeight = 81;
      observe(500);
      observe(500);
      const rewrapped = input.style.height;
      measuredHeight = 58;
      resizeComposer();
      const shrunk = input.style.height;
      setComposerDraft('');
      return [restored, rewrapped, shrunk, input.style.height, input.scrollTop, measurements];
    })()''')
    assert result == ['128px', '81px', '58px', '', 25, 4]


def test_workspace_split_preserves_the_visible_turn_when_earlier_messages_rewrap():
    source = (STATIC / 'app.js').read_text()
    code = source[source.index('function setupWorkspaceSplit'):source.index('function placePaneControls')]
    result = _javascript_value('(()=>{' + code + '''
      const events = {};
      let turnTop = 300;
      const history = {scrollTop:268, scrollHeight:1600, clientHeight:500,
        getBoundingClientRect:()=>({top:0,bottom:500}), contains:()=>true,
        children:[{dataset:{turnId:'visible'}, getBoundingClientRect:()=>({
          top:turnTop-history.scrollTop, bottom:turnTop-history.scrollTop+150})}]};
      const layout = {clientWidth:1440, getBoundingClientRect:()=>({left:0}),
        style:{setProperty:(_,value)=>{turnTop=parseFloat(value)<50?300:700;}}};
      const splitter = {dataset:{}, addEventListener:(key,fn)=>{events[key]=fn;},
        setAttribute(){}, setPointerCapture(){}, hasPointerCapture:()=>true};
      const element = id => ({'conversation-history':history,'research-layout':layout,'workspace-splitter':splitter})[id];
      const matchMedia = () => ({matches:false});
      const localStorage = {getItem:()=>null, setItem(){}};
      class ResizeObserver {observe() {}}
      setupWorkspaceSplit();
      const positions = [];
      for (let i=0; i<3; i++) {
        events.pointerdown({button:0,isPrimary:true,pointerId:1});
        events.pointermove({pointerId:1,clientX:1080});
        positions.push(history.scrollTop);
        events.pointermove({pointerId:1,clientX:420});
        positions.push(history.scrollTop);
        events.lostpointercapture();
      }
      events.keydown({key:'End',preventDefault(){}});
      positions.push(history.scrollTop);
      return positions;
    })()''')
    assert result == [668, 268, 668, 268, 668, 268, 668]


def test_atx_levels_inline_format_literal_and_fenced_lines():
    source = (STATIC / 'app.js').read_text()
    functions = source[source.index('function assistantText'):source.index('function guidanceNode')]
    text = '\n'.join('   ' + '#' * i + ' **标题** `x` ###' for i in range(1, 7))
    text += '\n#literal\n####### extra\n    # indented\n\\# escaped\n```\n# fenced\n```\n# <img onerror=x>'
    blocks = _javascript_value('(()=>{' + functions + '''
      const document={createTextNode:text=>text,createElement:tag=>({tag,localName:tag,children:[],
        append(...v){this.children.push(...v)},set textContent(v){this.children=[v]}})};
      const flatten=n=>typeof n==="string"?n:n.children.map(flatten).join("");
      return assistantText(TEXT,"zh-CN").children.map(n=>[n.tag,flatten(n),n.children.map(c=>c.tag)]);
    })()'''.replace('TEXT', json.dumps(text)))
    assert [n[0] for n in blocks] == ['h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'p', 'h1']
    assert all(n[1] == '标题 x' and [t for t in n[2] if t] == ['strong', 'code'] for n in blocks[:6])
    assert '# fenced' in blocks[-2][1] and blocks[-1][1] == '<img onerror=x>'
