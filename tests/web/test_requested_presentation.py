"""Execute the existing browser owners with bounded DOM/transport substitutes.

No scientific/source qualification is delegated to these display tests. Owner API
and export tests independently retain those contracts.
"""
import json
import re

import pytest
from test_static import STATIC, _javascript_value


def functions(start, end):
    source = (STATIC / 'app.js').read_text()
    return source[source.index(start):source.index(end)]


def fixture_script():
    return '''
    const state = {session:{session_id:'session', turns:[
      {turn_id:'older',revision_id:null,utterance:'First labels',response:{text:'First supplied labels'}},
      {turn_id:'latest',revision_id:null,utterance:'Other labels and data',response:{text:'Latest supplied labels'}},
      {turn_id:'unrelated',revision_id:null,utterance:'Other source',response:{text:'Unrelated'}}
    ]}, revision:{revision_id:'r',artifacts:[],scientific_artifacts:[],result_groups:[]},
      scientificFiles:new Map(), artifactPreview:false};
    const figure = (turn, revision='r', handle=turn) => ({handle,turn_id:turn,revision_id:null,
      artifact_type:'analysis_figure',figure:{manifest_sha256:handle,figure_id:handle,
        sources:[{role:'coordinates',output:{revision_id:revision}}]}});
    const cache = (turn,presentations,artifacts=[]) => state.scientificFiles.set(
      JSON.stringify(['session',turn,null]),{presentations,artifacts});
    const composition = {handle:'export',turn_id:'latest',revision_id:null,
      artifact_type:'scientific_composition', contents:{representations:[{accepted_output:{revision_id:'r'}}]}};
    const dom = {};
    const element = id => dom[id] || (dom[id]={value:'@latest', options:[], dataset:{},
      append(option){this.options.push(option);option.remove=()=>{this.options=this.options.filter(o=>o!==option);};},
      replaceChildren(...nodes){this.nodes=nodes;},textContent:'',hidden:false});
    const document = {documentElement:{lang:"en"}, createElement:tag=>({tag,nodes:[],events:{},dataset:{},
      setAttribute(k,v){this[k]=v;},focus(){},get childElementCount(){return this.nodes.length;},append(...nodes){this.nodes.push(...nodes);},addEventListener(event,fn){this.events[event]=fn;}})};
    const readableLabel=x=>x, shortIdentity=x=>x;
    const resultLabel=x=>x;
    const artifactPath=(session,revision,handle,turn)=>`/${session}/${revision || turn}/${handle}`;
    const scientificArtifactPath=artifactPath;
    let views=[], inventories=[], clears=0;
    const clearArtifactView=()=>{clears++;};
    const viewArtifact=(session,revision,artifact,reveal)=>views.push({session,revision,handle:artifact.handle,reveal});
    const renderArtifacts=revision=>inventories.push(revision);
    const textList=x=>x;
    '''


def run_render(body):
    code = (functions('function summaryRows', 'function formatBytes')
            + functions('const UI_CATALOG', 'function preparationButton')
            + functions('function distinctFigureArtifacts', 'function scientificArtifactPath'))
    return _javascript_value('(() => {' + fixture_script() + code + body + '})()')


def test_latest_requested_output_uses_conversation_order_not_http_completion_order():
    result = run_render('''
      cache('latest',[figure('latest')],[composition]);
      cache('unrelated',[figure('unrelated','other')]);
      cache('older',[figure('older')]);
      renderResultSelection();
      return {views,inventory:inventories.at(-1),text:dom['result-facts'].nodes.map(n=>n.textContent)};
    ''')
    assert result['views'] == []  # Inline gallery does not select a scientific result.
    assert [a['handle'] for a in result['inventory']['scientific_artifacts']] == ['export']
    assert [a['handle'] for a in result['inventory']['artifacts']] == ['older', 'latest']


def test_explicit_historical_presentation_and_manual_artifact_preview_survive_later_inventory():
    result = run_render('''
      cache('older',[figure('older')]);
      element('result-selection').value='@turn:older';
      renderResultSelection();
      cache('latest',[figure('latest')],[composition]);
      renderResultSelection();
      state.artifactPreview=true;
      element('result-selection').value='@latest';
      renderResultSelection();
      return {views,clears};
    ''')
    assert result == dict(views=[], clears=2)


def test_multiple_requested_figures_are_displayed_without_arbitrary_generic_fallback():
    result = run_render('''
      state.revision.artifacts=[{handle:'native',artifact_type:'analysis_figure',revision_id:'r',
        figure:{manifest_sha256:'native',figure_id:'native',sources:[],output_names:['umap']}}];
      cache('latest',[figure('latest','r','one'),figure('latest','r','two')]);
      renderResultSelection(); return {views,inventory:inventories.at(-1),
        figures:dom['result-figures'].nodes[0].nodes
          .filter(n=>n.tag==='figure').map(n=>n.nodes.find(c=>c.tag==='img').src)};
    ''')
    assert result['views'] == []
    assert [a['handle'] for a in result['inventory']['artifacts']] == ['one', 'two', 'native']
    assert result['figures'] == ['/api/v1/session/latest/one', '/api/v1/session/latest/two', '/api/v1/session/r/native']


def test_revision_displays_its_figure_using_the_turn_route_and_deduplicates_cached_registration():
    result = run_render('''
      const owning = state.session.turns[1];
      owning.revision_id = 'r';
      const plot = {...figure('latest','older-revision'), sha256:'exact'};
      state.revision.artifacts = [plot];
      renderResultSelection();
      const beforeCache = inventories.at(-1).artifacts.map(a=>a.handle);
      state.scientificFiles.set(JSON.stringify(['session','latest','r']),
        {presentations:[plot],artifacts:[]});
      renderResultSelection();
      const gallery = dom['result-figures'].nodes[0];
      return {beforeCache, downloads:inventories.at(-1).artifacts.map(a=>a.handle),
        previews:gallery.nodes.filter(n=>n.tag==='figure').map(n=>n.nodes.find(c=>c.tag==='img').src)};
    ''')
    assert result == dict(beforeCache=['latest'], downloads=['latest'], previews=['/api/v1/session/latest/latest'])


def test_native_figure_and_its_exact_scientific_file_have_one_download_row():
    result = run_render('''
      state.revision.run_id = 'native';
      const source = {run_id:'native',step_id:'plot',figure_kind:'paga_connectivity'};
      const presentation = {handle:'figure',revision_id:'r',artifact_type:'analysis_figure',sha256:'image',
        figure:{kind:'paga_connectivity',manifest_sha256:'manifest',figure_id:'paga.png',output_names:[],
          sources:[{role:'native_scientific_figure',output:source}]}};
      const exported = {handle:'export',filename:'paga.png',sha256:'image',source_step:source};
      state.revision.artifacts=[presentation];
      state.revision.scientific_artifacts=[exported,{...exported,handle:'different-bytes',sha256:'other'}];
      renderResultSelection();
      const inventory=inventories.at(-1);
      return {figures:inventory.artifacts.map(a=>a.handle), files:inventory.scientific_artifacts.map(a=>a.handle)};
    ''')
    assert result == dict(figures=['figure'], files=['different-bytes'])


def test_figure_titles_use_recorded_levels_fields_and_stable_fallbacks():
    code = (
        functions('function shortIdentity', 'function messageNode')
        + functions('function readableLabel', 'function statusLabel')
        + functions('const UI_CATALOG', 'function preparationButton')
        + functions('function annotationLevelLabel', 'function resultFigureGallery')
    )
    result = _javascript_value('(() => {' + code + '''
      const figure = (handle, kind, fields={}) => ({handle,artifact_type:'analysis_figure',
        figure:kind ? {kind,...fields} : null});
      const figures = [
        figure('composition','annotation_composition'),
        figure('final','annotation_umap',{annotation_level:'final'}),
        figure('six','annotation_umap',{annotation_level:6}),
        figure('condition','umap_categorical',{sources:[{role:'categories',field:'condition'}]}),
        figure('batch','umap_categorical',{sources:[{role:'categories',field:'source:batch'}]}),
        figure('panels','umap_categorical',{sources:[
          {role:'categories',field:'result:leiden'}, {role:'categories',field:'source:Cell_type (HSC)'}]}),
        figure('unknown','umap_categorical'),
        figure('gene','marker_activity_umap',{activity:{genes:['CD3D']}}),
        figure('tsne','tsne_categorical',{sources:[{role:'categories',field:'batch'}]}),
        figure('11111111'+'1'.repeat(56),'qc_metrics'),
        figure('22222222'+'2'.repeat(56),'qc_metrics'),
        figure('legacy-handle-old-one'), figure('legacy-handle-old-two'),
      ];
      const names = (rows, language) => Object.fromEntries(figureTitles(rows, language));
      return [names(figures,'en'), names([...figures].reverse(),'other'), names(figures,'zh')];
    })()''')
    english, fallback, chinese = result
    assert english == fallback
    assert english['composition'] == 'Cell-type composition'
    assert english['final'] == 'UMAP · Final annotation'
    assert english['six'] == 'UMAP · Level 6' and chinese['six'] == 'UMAP · 第 6 层'
    assert english['condition'] == chinese['condition'] == 'UMAP · condition'
    assert english['batch'] == 'UMAP · batch'
    assert english['panels'] == 'UMAP · leiden / Cell_type (HSC)'
    assert english['gene'] == 'UMAP · CD3D'
    assert english['tsne'] == 't-SNE · batch'
    assert english['unknown'] == 'UMAP · categorical field'
    assert len(set(english.values())) == len(english)
    assert english['legacy-handle-old-one'].startswith('Analysis figure · ')
    assert english['1' * 64].endswith('11111111…1111')


def test_presentation_association_requires_exact_coordinates_or_export_references():
    result = run_render('''
      cache('older',[figure('older','other')]);
      const wrongPublisher=figure('forged');
      const wrongRole=figure('latest');wrongRole.figure.sources[0].role='categories';
      const native=figure('latest');native.revision_id='r';
      cache('latest',[wrongPublisher,wrongRole,native],[{...composition,contents:{source_sha256:'r'}}]);
      return presentationChoices();
    ''')
    assert result == []


def test_revision_has_no_secondary_presentation_selection():
    source = (STATIC / 'app.js').read_text()
    assert 'renderPresentationChoices' not in source
    assert 'resultChoice' not in source


def test_tab_conveniences_do_not_follow_another_tabs_session_or_draft():
    read = functions('function readConveniences', 'function recentSessions')
    save = functions('function saveConveniences', 'async function api')
    result = _javascript_value('(() => {' + read + save + '''
      const STORAGE_KEY='display';
      const storage=()=>({data:{},getItem(k){return this.data[k]||null;},setItem(k,v){this.data[k]=v;}});
      const first=storage(),second=storage();let sessionStorage=first;
      const state={session:{session_id:'macaque',active_revision_id:'new'},viewedRevisionId:'old',
        reasoningEfforts:new Map()};
      const presentedActiveRevision=view=>view.active_revision_id, localSubmission=()=>null;
      const dom={utterance:{value:'Continue macaque'},'research-layout':{dataset:{panel:'results'}}};
      const element=id=>dom[id]||(dom[id]={value:''});
      saveConveniences();
      sessionStorage=second;state.session.session_id='zebrafish';element('utterance').value='Fish draft';saveConveniences();
      const fish=readConveniences();sessionStorage=first;const macaque=readConveniences();
      return {fish,macaque};
    })()''')
    assert result['fish']['sessionId'] == 'zebrafish'
    assert result['macaque']['sessionId'] == 'macaque'
    assert result['macaque']['draft'] == 'Continue macaque'
    assert result['macaque']['viewedRevisionId'] == 'old'
    assert 'resultChoice' not in result['macaque']
    assert set(result['macaque']) == {'sessionId', 'profileId', 'polledTurnId', 'draft',
                                      'inputSetId', 'viewedRevisionId', 'workspacePanel'}
    source = (STATIC / 'app.js').read_text()
    # Shared discovery remains browser-local; active context/attachments are tab-local.
    assert 'localStorage.getItem(RECENT_SESSIONS_KEY)' in source
    assert 'localStorage.setItem(RECENT_SESSIONS_KEY' in source
    accesses = re.findall(r'localStorage\.(\w+)\((\w+)', source)
    assert sorted(accesses) == sorted([('getItem', key) for key in ('THEME_KEY', 'RECENT_SESSIONS_KEY', 'UI_LOCALE_KEY', 'WORKSPACE_SPLIT_KEY')]
                                      + [('setItem', key) for key in ('THEME_KEY', 'RECENT_SESSIONS_KEY', 'UI_LOCALE_KEY', 'WORKSPACE_SPLIT_KEY')]
                                      + [('removeItem', 'UI_LOCALE_KEY')])
    assert 'sessionStorage.getItem(`agent.web.attachments.${sessionId}`)' in source


def test_accepted_result_replaces_its_parent_once_when_saved_response_arrives():
    code = functions('function revisionIsPresentable', 'async function refreshCurrentSession')
    result = _javascript_value('(() => {' + code + '''
      const state={session:{session_id:'s',active_revision_id:'parent'},viewedRevisionId:'parent',
        revision:{revision_id:'parent'},attachmentSession:'s'};
      const terminal=turn=>!!turn.response;
      const nodes={};const element=id=>nodes[id]||(nodes[id]={});
      const shortIdentity=x=>x,resultLabel=x=>x;
      const refreshRequestOptions=()=>{},rememberSession=()=>{},renderHistory=()=>{},renderRevisionHistory=()=>{},
        renderRevisionContext=()=>{},renderResultNavigation=()=>{},updateControls=()=>{},localizeChrome=()=>{};
      const loads=[];const clearRevisionView=()=>{};
      const loadRevision=id=>{loads.push(id);state.revision={revision_id:id};state.viewedRevisionId=id;};
      const view={session_id:'s',active_revision_id:'r',generation:1,
        revisions:[{revision_id:'parent'},{revision_id:'r',parent_revision_id:'parent',turn_id:'t'}],
        turns:[{turn_id:'t',status:'finalizing',response:null}]};
      displaySession(view);
      const completed={...view,turns:[{turn_id:'t',status:'succeeded',response:{text:'Saved response'}}]};
      displaySession(completed);displaySession(completed);
      return loads;
    })()''')
    assert result == ['r']


def test_summary_and_inline_figures_precede_download_details():
    html = (STATIC / 'index.html').read_text()
    assert html.index('id="result-choice"') < html.index('id="artifact-viewer"')
    assert html.index('id="result-facts"') < html.index('id="artifact-viewer"') < html.index('id="artifact-panel"')


def test_gallery_preserves_all_distinct_figures_and_exact_group_association():
    result = run_render('''
      const native=(name,output,handle=name)=>({handle,revision_id:'r',turn_id:'science',
        artifact_type:'analysis_figure',figure:{kind:'umap_leiden',sources:[],
        manifest_sha256:name,figure_id:name,output_names:[output]}});
      state.revision.artifacts=[native('unrelated','other'),native('same','chosen'),
        native('same','chosen','report-copy'),...Array.from({length:7},(_,i)=>native(`f${i}`,'chosen'))];
      const selected=resultFigureArtifacts({outputs:[{name:'chosen'}]});
      const gallery=resultFigureGallery(selected);
      const cards=gallery.nodes.filter(n=>n.tag==='figure');
      const first=cards[0],image=first.nodes.find(n=>n.tag==='img');
      const src=image.src;
      const children=first.nodes.map(n=>n.tag);
      image.events.error();

      return {selected:selected.map(a=>a.handle),cards:cards.length,src,hidden:image.hidden,
        error:first.nodes.at(-1).textContent,children,
        notes:gallery.nodes.filter(n=>n.tag==='p').map(n=>n.textContent),views,empty:resultFigureGallery([])};
    ''')
    assert result['selected'] == ['same'] + [f'f{i}' for i in range(7)]
    assert result['cards'] == 8 and result['empty'] is None
    assert result['src'] == '/api/v1/session/r/same'
    assert result['hidden'] and 'unavailable' in result['error']
    assert result['children'] == ['div', 'img']
    assert result['notes'] == []
    assert result['views'] == []


def test_summary_formats_scientific_values_and_semantics_without_changing_raw_values():
    code = (functions('function summaryLocaleKey', 'function renderResultSelection')
            + functions('function formatExecutionDuration', 'function updateProgressText'))
    values = _javascript_value('(() => {' + code + '''
      const rows = [
        {key:'n_cells', value:2034},
        {key:'nmi', value:0.6067253608278698},
        {key:'statistic', value:0},
        {key:'statistic', value:1.23456e-12},
        {key:'assignment_rate', value:.123456, format:'percentage'},
        {key:'elapsed', value:65.2, format:'duration'},
        {key:'average_method', value:'arithmetic'},
        {key:'cell_order_preserved', value:true},
        {key:'metric_backend', value:'scikit-learn'}
      ];
      return [rows.map(r=>summaryFactValue(r,'en')), rows.map(r=>summaryFactValue(r,'zh-CN')),
        summaryFactLabel({key:'n_predicted_clusters',label:'fallback'},'zh-CN'), rows[1].value];
    })()''')
    assert values[0] == ['2,034', '0.607', '0', '1.23E-12', '12.35%', '1m 05s', 'Arithmetic mean', 'Yes', 'scikit-learn']
    assert values[1][6:9] == ['算术平均', '是', 'scikit-learn']
    assert values[2:] == ['预测簇数', 0.6067253608278698]


def test_annotation_levels_and_inspection_share_the_locale_bound_heading():
    result = run_render("""
      const files = ['final',6].map(level=>({artifact_type:'analysis_figure',handle:String(level),
        revision_id:'r',figure:{kind:'annotation_umap',annotation_level:level}}));
      const gallery = resultFigureGallery(files,'en');
      const options = gallery.nodes.find(n=>n.tag==='label').nodes.find(n=>n.tag==='select').nodes;
      const header = gallery.nodes.find(n=>n.tag==='figure').nodes[0];
      const [title,inspect] = header.nodes;
      manualLocale = 'zh-CN';
      inspect.events.click();
      return {options:options.map(n=>n.localeText('en')), viewer:views[0].reveal('en'),
        title:title.localeText('en'), accessible:inspect.presentationLabelSuffix('en')};
    """)
    assert result['options'][1].endswith('第 6 层')
    assert result['options'][0] == result['title'] == result['viewer']
    assert result['accessible'] == ': ' + result['title']


def test_pending_preview_is_scoped_to_its_gallery_and_error_advances_queue():
    result = run_render('''
      function cards(revision) {
        const files = ['one', 'two'].map(handle => ({
          handle, revision_id:revision, source_step:{figure_kind:'distribution'},
          figure:{kind:'distribution',sources:[]}
        }));
        return resultFigureGallery(files).nodes.filter(n => n.tag === 'figure')
          .map(card => card.nodes.find(n => n.tag === 'img'));
      }
      const old = cards('old');
      for (const img of old) img.isConnected = true;
      const observed = {};
      (async () => {
        await Promise.resolve();
        observed.first = old.map(img => img.src || null);
        for (const img of old) img.isConnected = false;
        const next = cards('new');
        for (const img of next) img.isConnected = true;
        await Promise.resolve();
        observed.switched = next.map(img => img.src || null);
        if (!next[0].src) return;
        next[0].events.error();
        old[0].events.load();
        // Let the pending image promises and their successors settle.
        for (let i = 0; i < 5; i++) await Promise.resolve();
        observed.next = next[1].src;
        observed.detached = old[1].src || null;
      })();
      return observed;
    ''')
    assert result == dict(first=['/api/v1/session/old/one', None],
                          switched=['/api/v1/session/new/one', None],
                          next='/api/v1/session/new/two', detached=None)


def test_summary_renders_selected_exact_metrics_and_keeps_accepted_evidence_intact():
    values = functions('function evidenceValueNode', 'function captureConversationUi')
    result = run_render(values + '''
      document.createTextNode=text=>({textContent:text});
      const facts = [
        {field:'n_cells',status:'available',value:569},
        {field:'group_summary',status:'available',value:[{group:'0',n_cells:203,primary_annotation:'B cells'}]},
        {field:'metrics',status:'available',value:{nmi:0.1234567890123456}},
        {field:'unavailable_metric',status:'unavailable',reason:'No independent reference'}];
      state.revision.result={text:'Saved scientific response'};
      state.revision.summary=[
        {field:'n_cells',key:'n_cells',label:'Cells',value:569,sources:['Evaluation']},
        {field:'metrics.nmi',key:'nmi',label:'NMI',value:0.1234567890123456,sources:['Evaluation']}];
      state.revision.result_groups=[{handle:'a',outputs:[{name:'evaluation'}],label:'Evaluation',
        evidence:{facts,field_labels:{},coverage:[],limitations:['Independent reference unavailable.']}}];
      renderResultSelection();
      return {nodes:dom['result-facts'].nodes,evidence:state.revision.result_groups[0].evidence};
    ''')
    rendered = json.dumps(result['nodes'])
    assert '569' in rendered and '0.123' in rendered and '0.123456789012346' not in rendered
    assert result['evidence']['facts'][2]['value']['nmi'] == 0.1234567890123456
    assert '203' not in rendered and 'Saved scientific response' not in rendered
    assert 'B cells' in json.dumps(result['evidence'])
    assert 'No independent reference' in json.dumps(result['evidence'])


def test_summary_formats_execution_duration_without_mutating_the_fact():
    duration = functions('function formatExecutionDuration', 'function updateProgressText')
    result = run_render(duration + """
      const fact = {key:'runtime_seconds',format:'duration',value:637.9397000540048};
      return [summaryFactValue(fact, 'zh-CN', {}), fact.value,
              summaryFactValue({value:0.1 + 0.2}, 'en', {})];
    """)
    assert result == ['10m 38s', 637.9397000540048, '0.3']


def test_shared_summary_localizes_semantic_facts_and_preserves_native_identifiers():
    result = run_render("""
      const facts = [
        {key:'embedding_dim',value:512,label:'Embedding dimensions'},
        {key:'model_state',value:'pretrained',label:'Model training state'},
        {key:'preparation',value:'ordered_cCRE_matrix',label:'Model input preparation'},
        {key:'model_type',value:'EpiAgent',label:'Model'}];
      const project = () => facts.map(f=>[summaryFactLabel(f, 'zh-CN'),summaryFactValue(f, 'zh-CN')]);
      const automatic = project();
      manualLocale = 'en';
      const english = project();
      manualLocale = 'zh-CN';
      return [automatic, english, project(), facts.map(f=>f.value)];
    """)
    zh = [['嵌入维度', '512'], ['模型训练状态', '已预训练'], ['模型输入准备', '已排序的 cCRE 矩阵'], ['Model', 'EpiAgent']]
    assert result == [zh, [['Embedding dimensions', '512'], ['Model training state', 'Pretrained'],
                           ['Model input preparation', 'Ordered cCRE matrix'], ['Model', 'EpiAgent']],
                      zh, [512, 'pretrained', 'ordered_cCRE_matrix', 'EpiAgent']]


def test_training_metrics_use_the_shared_localized_labels():
    result = run_render("""
      const facts = [
        {key:'executed_iterations', value:50},
        {key:'optimizer_updates', value:50},
        {key:'amp_skipped_updates', value:0},
        {key:'checkpoint_optimizer_updates', value:50}];
      return ['zh-CN', 'en', 'ja'].map(language => facts.map(f => [
        summaryFactLabel(f, language), summaryFactValue(f, language), f.value]));
    """)
    assert result == [
        [['训练迭代次数', '50', 50], ['成功更新次数', '50', 50], ['AMP 跳过次数', '0', 0],
         ['检查点训练成功更新次数', '50', 50]],
        [['Executed training iterations', '50', 50], ['Successful optimizer updates', '50', 50],
         ['Updates skipped by AMP', '0', 0], ['Successful optimizer updates during checkpoint training', '50', 50]],
        [['実行した学習反復回数', '50', 50], ['オプティマイザーの更新成功回数', '50', 50],
         ['AMP による更新スキップ回数', '0', 0], ['チェックポイント学習時のオプティマイザー更新成功回数', '50', 50]],
    ]


def test_nested_summary_labels_localize_without_changing_scientific_identity():
    result = run_render("""
      const facts = [
        {field:'metrics.cell_corr.mean', label:'Cell-wise Pearson correlations · Mean', value:-.2},
        {field:'metrics.feature_corr.median', label:'cCRE-wise Pearson correlations · Median', value:0},
        {field:'metrics.cell_type_corr.q1', label:'Pearson correlations with measured cell-type means · Q1', value:.1},
        {field:'metrics.cell_corr.treated.q3', label:'Cell-wise Pearson correlations / Treated · Q3', value:.2},
        {field:'metrics.cell_corr.evaluated', label:'Cell-wise Pearson correlations · Evaluated', value:32},
        {field:'integration_metrics.harmony.mean', label:'Harmony · Mean', value:.3}
      ].map(fact => ({...fact, key:fact.field}));
      const labels = () => facts.map(fact => summaryFactLabel(fact, 'en'));
      const english = labels();
      manualLocale = 'zh-CN';
      return {english, chinese:labels(), fields:facts.map(fact=>fact.field), values:facts.map(fact=>fact.value)};
    """)
    assert result['english'][0] == 'Cell-wise Pearson correlations · Mean'
    assert result['chinese'] == [
        '逐细胞 Pearson 相关性 · 均值', '逐 cCRE Pearson 相关性 · 中位数',
        '与实测细胞类型均值的 Pearson 相关性 · Q1', '逐细胞 Pearson 相关性 / Treated · Q3',
        '逐细胞 Pearson 相关性 · 评估数', 'Harmony · 均值',
    ]
    assert result['fields'][3] == 'metrics.cell_corr.treated.q3'
    assert result['values'] == [-.2, 0, .1, .2, 32, .3]


def test_retained_groups_and_duplicate_numeric_summary_are_not_new_outputs():
    result = run_render('''
      renderResultArtifacts = () => [];
      renderResultTables = () => {};
      const group=(handle,n)=>({handle,label:handle,outputs:[{name:handle}],
        parameters:[],derived_from:[],
        evidence:{facts:[{field:'n_cells',status:'available',value:n}],field_labels:{},coverage:[],limitations:[]}});
      const old = {...state.revision,revision_id:'older',result_groups:[group('old',900)],
        summary:[{field:'n_cells',key:'n_cells',label:'Cells',value:900,sources:['old']}]};
      state.session.revisions=[old,state.revision];
      state.revision.result_groups=[group('new',128)];
      state.revision.summary=[{field:'n_cells',key:'n_cells',label:'Cells',value:128,sources:['new']}];
      renderResultSelection();
      const current = dom['result-facts'].nodes;
      state.revision = old;
      renderResultSelection();
      return {current,older:dom['result-facts'].nodes};
    ''')
    assert json.dumps(result['older']).count('900') == 1
    text = json.dumps(result['current'])
    assert '900' not in text
    assert text.count('128') == 1
    assert 'undefined' not in text


def test_methods_use_exact_steps_even_when_functions_repeat_and_outputs_are_missing():
    values = functions('function evidenceValueNode', 'function captureConversationUi')
    methods = functions('function renderResultMethods', 'function renderRevision(')
    result = run_render(values + methods + '''
      const group = (handle) => ({handle, label:handle, outputs:[{name:handle}],
        parameters:{random_state:0}, derived_from:[],
        evidence:{facts:[
          {field:'n_cells', status:'available', value:42},
          {field:'n_features', status:'available', value:128},
          {field:'function_name', status:'available', value:'snapatac2.tl.umap'},
        ], field_labels:{}, coverage:[], source:{output_locator:{step_id:handle}}}});
      state.revision.result_groups = [group('primary')];
      state.revision.summary = [
        {field:'n_cells',key:'n_cells',label:'Cells',value:42,sources:['primary']},
        {field:'n_features',key:'n_features',label:'Features',value:128,sources:['primary']}];
      const step = step_id => ({step_id, tool_name:'run_snapatac2', status:'SUCCEEDED',
        function_name:'snapatac2.tl.umap'});
      const method = (step_id, value) => ({step_id, context:{}, parameters:[
        {name:'random_state', value, origin:'recorded_effective'}], provenance:{step_id, run_id:'run-id'}});
      state.revision.steps = [step('terminal'), step('intermediate')];
      state.revision.methods = [method('intermediate', 13), method('terminal', 24)];
      renderResultSelection();
      renderResultMethods(state.revision, x=>x);
      return {summary:dom['result-facts'].nodes, methods:dom['result-operations'].nodes,
        provenance:state.revision.methods[0].provenance};
    ''')
    summary, methods = map(json.dumps, (result['summary'], result['methods']))
    assert len(result['summary']) == 1
    assert summary.count('42') == summary.count('128') == 1
    assert 'snapatac2.tl.umap' not in summary and methods.count('snapatac2.tl.umap') == 2
    assert [row['dataset']['stepId'] for row in result['methods']] == ['intermediate', 'terminal']
    assert 'random_state' in methods and 'run-id' not in methods
    assert '"13"' in json.dumps(result['methods'][0]) and '"24"' in json.dumps(result['methods'][1])
    assert 'run-id' in json.dumps(result['provenance'])


def test_shared_download_rows_show_names_sizes_and_actions_without_technical_metadata():
    renderer = (functions('function formatBytes', 'function resultLabel')
                + functions('function referenceSuffix', 'function sameSelectedResult')
                + functions('function scientificArtifactPath', 'async function viewArtifact'))
    result = _javascript_value('(() => {' + renderer + '''
      const newNode = tag => ({tag,nodes:[],dataset:{},textContent:'',
        get childElementCount(){return this.nodes.length;},
        append(...nodes){this.nodes.push(...nodes);},replaceChildren(...nodes){this.nodes=nodes;},
        appendChild(node){this.nodes.push(node);return node;},
        setAttribute(k,v){this[k]=v;},addEventListener(){}});
      const document = {createElement:newNode};
      const element = id => ({content:{cloneNode:()=>newNode(id)}});
      const state = {session:{session_id:'s',language:'de',revisions:[{revision_id:'r',number:4}]}};
      const revisionPath=(s,r)=>`/sessions/${s}/revisions/${r}`;
      const artifactPath=(s,r,h)=>`${revisionPath(s,r)}/artifacts/${h}`;
      const data={artifact_type:'scientific_matrix',title:'Accessibility matrix (H5AD)',
        filename:'result.h5ad',size_bytes:1572864,handle:'matrix',revision_id:'r',
        description:'Private test provenance',source_step:{content_type:'application/octet-stream',step_id:'internal-step'}};
      const model={...data,artifact_type:'scientific_model',title:'Model configuration',
        filename:'config.json',size_bytes:null,handle:'model',source_step:{data_output:false}};
      const report={artifact_type:'analysis_report',handle:'report',revision_id:'r',download_filename:'agent-report-report.txt'};
      const figure={artifact_type:'analysis_figure',handle:'figure',revision_id:'r',download_filename:'agent-figure-figure.png'};
      const list=newNode('ul');
      renderArtifacts({artifacts:[report,figure],scientific_artifacts:[data,model]},list,()=> 'UMAP');
      const childText = node => node.textContent + node.nodes.map(childText).join('');
      const row = element => [childText(element.nodes[1]), element.nodes[2]['aria-label']];
      const primary=list.nodes[0].nodes.map(row);
      const additional=list.nodes[1].nodes[0].nodes.slice(1).map(row);
      const download=list.nodes[0].nodes[0].nodes[2];
      const older={...data,handle:'older',source_step:{revision_number:3}};
      renderArtifacts({artifacts:[report],scientific_artifacts:[data,older,model,data]},list,()=> 'UMAP');
      const duplicates=list.nodes[0].nodes.slice(0,2).map(row);
      return {primary,additional,duplicates,href:download.href,filename:download.download};
    })()''')
    assert result == {
        'primary': [
            ['result.h5adWissenschaftliche Daten und Tabellen · 1,5 MiB', 'Herunterladen · result.h5ad'],
            ['agent-report-report.txtTechnischer Bericht', 'Herunterladen · agent-report-report.txt'],
            ['agent-figure-figure.pngUMAP', 'Herunterladen · agent-figure-figure.png'],
        ],
        'additional': [['config.jsonWissenschaftliche Daten und Tabellen', 'Herunterladen · config.json']],
        'duplicates': [
            ['result.h5ad · Ergebnis 4Wissenschaftliche Daten und Tabellen · 1,5 MiB', 'Herunterladen · result.h5ad · Ergebnis 4'],
            ['result.h5ad · Ergebnis 3Wissenschaftliche Daten und Tabellen · 1,5 MiB', 'Herunterladen · result.h5ad · Ergebnis 3'],
        ],
        'href': '/api/v1/sessions/s/revisions/r/scientific-artifacts/matrix',
        'filename': 'result.h5ad',
    }


def test_integration_and_mapping_summaries_distinguish_accuracy_and_agreement():
    labels = run_render("""
      const facts = [
        {field:'integration_metrics.X_epiagent_rdi.ari', key:'integration_metrics.X_epiagent_rdi.ari',
          label:'Integrated EpiAgent · ARI'},
        {field:'mapping_metrics.agreement',key:'agreement'},
        {field:'metrics.accuracy', key:'accuracy',population:'cosine'},
        {field:'metrics.accuracy', key:'label_agreement',population:'L2 / cosine'}];
      return facts.map(fact => summaryFactLabel(fact, 'zh-CN'));
    """)
    assert labels == ['整合后的 EpiAgent · ARI', 'L2 与余弦预测一致率', 'cosine · 准确率', 'L2 / cosine · 标签一致率']
