"""Offline catalog, immutable content and local browser delivery contracts."""
from copy import deepcopy
import json

import pytest

from agent import locales
from agent.locales import check
from test_static import STATIC, _javascript_value


def sample():
    source = {'figure.caption': '<b>PNG</b> {name} · {name}', 'conversation.title': 'Conversation'}
    target = dict(generated=True, locale='zh-CN', messages={
        'figure.caption': '<b>PNG</b> {name} · {name}', 'conversation.title': '对话'},
        sourceDigests={k: check.digest(v) for k, v in source.items()})
    return source, target, dict(protected=['PNG'], terms={'^Conversation$': '对话'})


@pytest.mark.parametrize(('change', 'reason'), [
    ('missing', 'missing messages'), ('extra', 'extra messages'), ('empty', 'empty translation'),
    ('missingSlot', 'placeholder mismatch'), ('renamedSlot', 'placeholder mismatch'),
    ('markup', 'altered HTML tags'), ('identifier', 'protected identifier'),
    ('stale', 'stale source digest'), ('terminology', 'expected glossary term'),
])
def test_checker_rejects_invalid_locale(change, reason):
    source, target, glossary = sample()
    assert check.validate(source, target, glossary) == []
    messages = target['messages']
    if change == 'missing':
        del messages['figure.caption']
    elif change == 'extra':
        messages['extra.id'] = 'x'
    elif change == 'stale':
        source['figure.caption'] += '.'
    elif change == 'terminology':
        messages['conversation.title'] = '聊天'
    else:
        original = messages['figure.caption']
        messages['figure.caption'] = {
            'empty': '  ', 'missingSlot': original.replace('{name}', '', 1),
            'renamedSlot': original.replace('{name}', '{id}'), 'markup': original.replace('b>', 'i>'),
            'identifier': original.replace('PNG', 'PDF'),
        }[change]
    assert any(reason in error for error in check.validate(source, target, glossary))


def test_chinese_prose_allows_source_names_and_rejects_a_korean_upload_hint():
    source = {'attachment.fileLimits': 'Files in 연구 · {size}'}
    target = {'generated': True, 'locale': 'zh-CN', 'sourceDigests': {
        key: check.digest(value) for key, value in source.items()},
        'messages': {'attachment.fileLimits': '연구 中的文件 · {size}'}}
    glossary = {'terms': {}, 'protected': []}
    assert check.validate(source, target, glossary) == []
    target['messages']['attachment.fileLimits'] = '메시지당 최대 16개 파일 · 파일당 {size}'
    assert check.validate(source, target, glossary) == ['attachment.fileLimits: unexpected script in zh-CN prose']


def test_duplicate_id_reports_the_offending_key(tmp_path):
    candidate = tmp_path / 'duplicate.json'
    candidate.write_text('{"action.send":"one","action.send":"two"}')
    with pytest.raises(ValueError, match=r'duplicate ID.*action.send'):
        check.read(candidate)


def test_runtime_and_first_paint_are_deterministic():
    source = check.read(check.ROOT / 'en.json')
    catalogs = {tag: locales._catalog(tag) for tag in locales.catalog_names()}
    js, html = (STATIC / 'app.js').read_text(), (STATIC / 'index.html').read_text()
    assert check.main([]) == 0
    assert check.generated_assets(catalogs, js, html) == (js, html)
    assert check.html_defaults('<button data-presentation-text="action.send">Changed</button>', source).endswith('>Send</button>')
    for old in ('PREPARATION_TEXT_ZH', 'preparationText(', 'Native Functions · '):
        assert old not in js
    with pytest.raises(ValueError, match='missing English'):
        check.html_defaults('<button data-presentation-text="missing.id">Send</button>', source)
    with pytest.raises(ValueError, match='missing English'):
        check.generated_assets(catalogs, js + '\nuiMessage(language, "missing.id");', html)


@pytest.mark.parametrize(('language', 'expected'), [
    (None, 'en'), ('en-US', 'en'), ('ZH-cn', 'zh-CN'), ('zh-Hans', 'zh-CN'), ('zh', 'zh-CN'),
    ('zh-Hans-TW', 'zh-CN'), ('zh-Hant-CN', 'zh-TW'), ('zh-TW', 'zh-TW'), ('zh_Hans', 'en'),
    ('zh-not-a-locale', 'en'), ('de', 'de'), ('en', 'en'), ('en-GB', 'en'),
    ('zh-SG', 'zh-CN'), ('zh-HK', 'zh-TW'), ('zh-MO', 'zh-TW'), ('zh-Hant', 'zh-TW'),
    ('ja-JP', 'ja'), ('ko-KR', 'ko'), ('fr-FR', 'fr'), ('fr-CA', 'fr'), ('de-DE', 'de'),
    ('de-AT', 'de'), ('es-ES', 'es'), ('es-MX', 'es'), ('fr-CA-u-nu-latn', 'fr'),
    ('pt-BR', 'en'), ('de-1901-1901', 'en'), ('fr-u-ca-u-nu', 'en'), ('fr-', 'en'),
])
def test_browser_and_server_resolve_the_same_ui_locale(language, expected):
    assert locales.resolve_locale(language) == expected
    assert _javascript_value(f'resolveLocale({json.dumps(language)})') == expected


def test_individual_fallback_named_slots_and_literal_interpolation():
    script = """(() => {
      const id = "guidance.historical", cn = UI_CATALOG["zh-CN"], result = [], name = "$&{id}<b>";
      result.push(uiMessage("zh", id, {id:name}));
      for (const invalid of [undefined, null, [], "", "no slot", "{other}", "{id}{id}", "<b>{id}</b>"]) {
        cn[id] = invalid;
        result.push(uiMessage("zh", id, {id:name}));
      }
      cn["downloads.png"] = "下载 PDF";
      result.push(uiMessage("zh", "downloads.png"), uiMessage("zh", "action.send"));
      cn["native.omitted"] = "未知";
      result.push(uiMessage("zh", "native.omitted"));
      return result;
    })()"""
    en = 'Captured revision: $&{id}<b>'
    assert _javascript_value(script) == ['记录时的版本：$&{id}<b>', *[en]*8, 'Download original PNG', '发送', 'Omitted']


def test_server_falls_back_per_id_and_keeps_dynamic_values(monkeypatch):
    source, target, _ = sample()
    target = deepcopy(target['messages'])
    monkeypatch.setattr(locales, '_catalog', lambda tag: source if tag == 'en' else target)
    try:
        for value in (None, '', '{other}', '<b>PDF</b> {name} · {name}'):
            target['figure.caption'] = value
            locales._template.cache_clear()
            assert locales.message('zh', 'figure.caption', name='{raw}') == '<b>PNG</b> {raw} · {raw}'
            assert locales.message('zh', 'conversation.title') == '对话'
    finally:
        locales._template.cache_clear()


def test_public_error_translation_is_scoped_to_code_and_captured_text():
    assert _javascript_value("""(() => {
      const code = "INTERACTIVE_REFERENCE_INVALID";
      return ["error.missingReference", "error.savedEvidence"].map(id =>
        publicErrorMessage({code, message:UI_CATALOG.en[id]}, "zh") === UI_CATALOG["zh-CN"][id])
        .concat(publicErrorMessage({code,message:"action.send"}, "zh"),
                publicErrorMessage({code:"OTHER",message:"Send"}, "zh"));
    })()""") == [True, True, 'action.send', 'Send']


def test_saved_message_language_and_text_are_independent_of_document_locale():
    js = (STATIC / 'app.js').read_text()
    message_node = js[js.index('function assistantText'):js.index('function guidanceNode')]
    render = js[js.index('function renderHistory'):js.index('function updateControls')]
    assert 'messageNode(wording("conversation.researcher"), turn.utterance, "user", turn.language_source === "authored" ? turn.language : "")' in render
    assert 'text === savedText ? savedLanguage' in render
    result = _javascript_value('(() => {' + message_node + '''
      const document = {documentElement:{lang:"zh-CN"}, createTextNode:textContent=>({textContent}),
        createElement(localName){return {localName,children:[], append(...nodes){this.children.push(...nodes)},prepend(){},
          get textContent(){return this.children.map(n=>n.textContent).join("")},set textContent(text){this.children=[{textContent:text}]}}}};
      const element = () => ({content:{cloneNode(){return {};}}});
      return ["Send", "action.send", "原始回答：TP53"].map(text => {
        const msg=messageNode("Agent", text, "assistant","en").children[1];
        return [msg.textContent,msg.lang,document.documentElement.lang];
      });
    })()''')
    assert result == [[text, 'en', 'zh-CN'] for text in ('Send', 'action.send', '原始回答：TP53')]


def test_chrome_update_and_missing_catalog_are_entirely_local():
    script = (STATIC / 'app.js').read_text()
    chrome = script[script.index('function labelAppearance'):script.index('function preparationButton')]
    result = _javascript_value('(() => {' + chrome + '''
      const button = {textContent:"Send", dataset:{presentationText:"action.send"}, setAttribute(){}};
      const element = () => button;
      const document = {body:{dataset:{mode:"research"}}, documentElement:{dataset:{},lang:"en"},
        querySelectorAll: selector => selector === "[data-presentation-text]" ? [button] : []};
      globalThis.fetch = () => {throw Error("Unexpected network request");};
      localizeChrome("zh-CN");
      const chinese = button.textContent;
      delete UI_CATALOG["zh-CN"];
      localizeChrome("zh");
      return [chinese, button.textContent, document.documentElement.lang];
    })()''')
    assert result == ['发送', 'Send', 'en']


@pytest.mark.parametrize(('raw', 'expected'), [
    ('ZH-hANS-cn', 'zh-Hans-CN'), ('de-de', 'de-DE'), ('es-419', 'es-419'),
    ('fr-FR-u-nu-latn', 'fr-FR-u-nu-latn'), ('other', None), ('und', None), ('zh_CN', None),
    ('fr-a', None), ('de-1901-1901', None), ('fr-u-ca-u-nu', None), (['en'], None), ('', None),
])
def test_language_tag_validation(raw, expected):
    from agent.application.responses import language_tag
    assert language_tag(raw) == expected


def test_resolution_uses_installed_catalogs_and_preserves_undetermined_context(monkeypatch):
    monkeypatch.setattr(locales, 'catalog_names', lambda: ('en', 'zh-CN', 'fr'))
    for raw, expected in [('und', 'zh-CN'), (None, 'zh-CN'), ('zh-HK', 'en'), ('fr-FR', 'fr')]:
        assert locales.resolve_locale(raw, 'zh-CN') == expected
        assert _javascript_value('(() => { delete UI_CATALOG["zh-TW"]; UI_CATALOG.fr = {}; return resolveLocale('
                                 + json.dumps(raw) + ', "zh-CN"); })()') == expected


@pytest.mark.parametrize('locale', ['en', 'zh-CN'])
def test_python_and_web_use_the_same_exact_public_error_bindings(locale):
    values = [(code, locales.message('en', identity), locales.message(locale, identity))
              for code, ids in locales.PUBLIC_ERROR_IDS.items() for identity in ids]
    values.extend([('INTERACTIVE_REFERENCE_INVALID', 'unrecognized <reference>', 'unrecognized <reference>'),
                   ('UNKNOWN', 'Send', 'Send')])
    for code, raw, expected in values:
        assert (locales.localized_public_error(locale, code, raw) or raw) == expected
    assert _javascript_value(json.dumps(values) + '.map(([code, message]) => publicErrorMessage({code, message}, '
                             + json.dumps(locale) + '))') == [expected for _, _, expected in values]


@pytest.mark.parametrize('language', ['en', 'zh-CN'])
def test_upload_limit_presentation_matches_only_the_complete_producer_message(language):
    from agent.application.uploads import MAX_UPLOAD_BYTES, UploadError

    code = 'UPLOAD_TOO_LARGE'
    static = UploadError(code).message
    cases = [(code, static, locales.message(language, 'error.uploadTooLarge'))]
    for limit in (1, 123456789, MAX_UPLOAD_BYTES):
        wire = UploadError(code, max_bytes=limit).message
        assert wire == (f'The configured per-file upload limit is {limit} bytes. '
                        'Ask the operator to review upload_max_bytes for this input.')
        expected = locales.message(language, 'error.uploadTooLargeDetailed', max_bytes=limit)
        assert f'{limit} ' + ('字节' if language == 'zh-CN' else 'bytes') in expected
        cases.append((code, wire, expected))
    wire = UploadError(code, max_bytes=42).message
    invalid_limits = ('-1', '0', '01', '１', '1.0', '1\n', '{max_bytes}')
    for altered in ('unrecognized <b>A&B</b>', ' ' + wire, wire + '\n', wire.replace('bytes.', 'KB.'),
                    *(wire.replace('42', bad) for bad in invalid_limits)):
        cases.append((code, altered, altered))
    cases.append(('UNKNOWN', wire, wire))
    for error_code, raw, expected in cases:
        assert (locales.localized_public_error(language, error_code, raw) or raw) == expected
    assert _javascript_value(json.dumps(cases) + '.map(([code, message]) => publicErrorMessage({code, message}, '
                             + json.dumps(language) + '))') == [expected for _, _, expected in cases]


def test_upload_limit_handler_preserves_english_wire_code_and_status():
    from unittest.mock import Mock
    from fastapi.testclient import TestClient
    from agent.application import InteractiveAgentApplication
    from agent.application.uploads import UploadError
    from agent.web.app import create_app

    app = create_app(Mock(spec=InteractiveAgentApplication))

    @app.get('/fixture/failure')
    def failure(limit: int | None = None):
        raise UploadError('UPLOAD_TOO_LARGE', max_bytes=limit)

    with TestClient(app) as client:
        for params, expected in [
            ({}, 'The attachment exceeds the configured upload size limit.'),
            ({'limit': 314159}, 'The configured per-file upload limit is 314159 bytes. '
             'Ask the operator to review upload_max_bytes for this input.'),
        ]:
            response = client.get('/fixture/failure', params=params, headers={'Accept-Language': 'zh-CN'})
            assert response.status_code == 413
            assert response.json() == {'error': {'code': 'UPLOAD_TOO_LARGE', 'message': expected}}


def test_additional_locale_discovery_and_glossary_are_data_driven(monkeypatch):
    # Exercise generic resource discovery with directory entries in memory.
    from pathlib import PurePath
    from types import SimpleNamespace
    names = ('en.json', 'zz.json', 'zz.glossary.json', '__init__.py')
    monkeypatch.setattr(locales, 'files', lambda _: SimpleNamespace(iterdir=lambda: map(PurePath, names)))
    locales.catalog_names.cache_clear()
    try:
        assert locales.catalog_names() == ('en', 'zz') and locales.resolve_locale('zz-AA') == 'zz'
        source = {'action.test': 'Select {id}'}
        translations = {'action.test': 'Approved {id}'}
        monkeypatch.setattr(locales, '_catalog', lambda name: source if name == 'en' else translations)
        monkeypatch.setattr(locales, 'glossary', lambda _: {'terms': {'Select': 'Approved'}, 'protected': ['ID']})
        assert locales.message('zz-AA', 'action.test', id='ID:A') == 'Approved ID:A'
        translations['action.test'] = 'Unreviewed {id}'
        locales._template.cache_clear()
        assert locales.message('zz-AA', 'action.test', id='ID:A') == 'Select ID:A'
        script = """(() => {
          UI_CATALOG.en["action.test"] = "Select {id}";
          UI_CATALOG.zz = {"action.test":"Approved {id}"};
          UI_RULES.zz = {terms:[[/Select/i,"Approved"]],protected:/ID/g};
          const read = () => uiMessage("zz-AA","action.test",{id:"ID:A"});
          const valid=read(); UI_CATALOG.zz["action.test"]="Unreviewed {id}";
          return [valid, read()];
        })()"""
        assert _javascript_value(script) == ['Approved ID:A', 'Select ID:A']
    finally:
        locales.catalog_names.cache_clear()
        locales._template.cache_clear()
        locales.protected_pattern.cache_clear()


def test_every_installed_catalog_validates_and_ships_the_same_messages():
    source = check.read(check.ROOT / 'en.json')
    names = locales.catalog_names()
    assert {'en', 'zh-CN', 'zh-TW', 'ja', 'ko', 'fr', 'de', 'es'} <= set(names)
    assert _javascript_value('Object.keys(UI_CATALOG).sort()') == sorted(names)
    for name in names:
        if name == 'en':
            continue
        translation = check.read(check.ROOT / (name + '.json'))
        assert check.validate(source, translation, locales.glossary(name), name) == []
        assert _javascript_value(f'UI_CATALOG[{json.dumps(name)}]') == translation['messages']


def test_ui_preference_persists_only_installed_catalogs_and_handles_storage_failures():
    assert _javascript_value('''(() => {
      const values = new Map();
      globalThis.localStorage = {getItem: key => values.get(key),
        setItem: (key, value) => values.set(key, value), removeItem: key => values.delete(key)};
      const locales = Object.keys(UI_CATALOG);
      if (manualLocale !== null || displayLocale("ja-JP") !== "ja") return false;
      for (const tag of locales) {
        if (!saveLocalePreference(tag) || readLocalePreference() !== tag || values.size !== 1 ||
            values.get("agent.web.ui-locale.v1") !== tag || displayLocale("zh") !== tag ||
            displayLocale(null) !== tag || displayLocale("unknown") !== tag ||
            uiMessage("zh", "toolbar.language") !== UI_CATALOG[tag]["toolbar.language"]) return false;
      }
      if (saveLocalePreference("missing") || !saveLocalePreference("") || values.size ||
          displayLocale("zh-Hant") !== "zh-TW" || displayLocale(null) !== "en") return false;
      values.set(UI_LOCALE_KEY, "not-installed");
      if (readLocalePreference() !== null) return false;
      Object.defineProperty(globalThis, "localStorage", {get() {throw Error("blocked");}});
      return readLocalePreference() === null && saveLocalePreference("de") && displayLocale("zh") === "de"
        && saveLocalePreference("") && displayLocale("ja") === "ja";
    })()''')


def test_selector_discovers_generated_catalog_and_uses_endonyms_without_display_names():
    js = (STATIC / 'app.js').read_text()
    names = js[js.index('const nativeNames ='):js.index('function labelAppearance')]
    options = js[js.index('function installedMenuLocales'):js.index('for (const tag of ["", ...installedMenuLocales()')]
    assert _javascript_value('(() => {' + names + options + '''
      const Intl = {};
      const before = installedMenuLocales();
      UI_CATALOG.zz = {};
      delete UI_CATALOG.fr;
      const after = installedMenuLocales();
      return before.slice(0, 8).map(nativeLocaleName).concat(after.includes("zz"), after.includes("fr"), nativeLocaleName("zz"));
    })()''') == ['English', '简体中文', '繁體中文', '日本語', '한국어', 'Français', 'Deutsch', 'Español',
                 True, False, 'zz']


def test_menu_keyboard_focus_dismissal_and_selection_use_the_browser_preference():
    js = (STATIC / 'app.js').read_text()
    navigation = js[js.index('function navigateToolbarMenu'):js.index('modelChoice.addEventListener("click"')]
    events = js[js.index('function closeLanguageMenu'):js.index('const recentMenu =')]
    setup = """
      const callbacks = new Map();
      const document = {activeElement:null, body:{}, addEventListener:(name, fn) => callbacks.set(name, fn)};
      function control() {
        return {dataset:{}, events:{}, attrs:{}, children:[],
          setAttribute(k,v){this.attrs[k]=v}, addEventListener(k,fn){this.events[k]=fn},
          focus(){document.activeElement=this}, append(n){this.children.push(n)},
          closest(){return this}, contains(n){return this.children.includes(n)},
          querySelector(){return this.children.find(o=>o.attrs['aria-checked']==='true')},
          querySelectorAll(){return this.children}};
      }
      document.createElement = control;
      const languageToggle = control(), languageMenu = control();
      languageMenu.hidden = true;
      languageToggle.parentElement = control();
      languageToggle.parentElement.children.push(languageToggle, languageMenu);
      const state = {session:{language:'zh-CN'}}, nativeNames={};
      const dismissRecent=()=>{}, closeModelMenu=()=>{}, nativeLocaleName=tag=>tag;
      const refreshLocalePreference=()=>languageMenu.children.forEach(n=>
        n.setAttribute('aria-checked', String(n.value===(manualLocale||''))));
    """
    assert _javascript_value('(() => {' + setup + navigation + events + """
      const key = k => languageMenu.events.keydown({key:k,currentTarget:languageMenu,preventDefault(){}});
      languageToggle.events.click();
      const opened = !languageMenu.hidden && document.activeElement.value==='' && languageToggle.attrs['aria-expanded']==='true';
      key('End'); const last = document.activeElement === languageMenu.children.at(-1);
      key('ArrowDown'); const wrapped = document.activeElement.value==='';
      key('ArrowUp'); const up = document.activeElement === languageMenu.children.at(-1);
      key('Home'); const home = document.activeElement.value==='';
      key('Escape'); const closed = languageMenu.hidden && document.activeElement===languageToggle;
      languageToggle.events.click();
      languageMenu.events.click({target:languageMenu.children.find(n=>n.value==='fr')});
      languageToggle.events.click();
      const checked = document.activeElement.value==='fr' && languageMenu.children.filter(n=>n.attrs['aria-checked']==='true').length===1;
      callbacks.get('click')({target:document.body});
      return [opened, last, wrapped, up, home, closed, checked, languageMenu.hidden, document.activeElement===languageToggle];
    })()""") == [True] * 9


def test_pending_and_batch_import_refresh_stale_catalogs_together(tmp_path, monkeypatch, capsys):
    for invalid in ('../fr', 'zh-tw', 'und', 'fr-u', 'fr-u-ca-u-nu'):
        with pytest.raises(ValueError, match='target locale'):
            check.target_name(invalid)
    source = {'action.test': 'Choose a file'}
    (tmp_path / 'en.json').write_text(json.dumps(source))
    script = check.BEGIN + '\n' + check.END
    (tmp_path / 'app.js').write_text(script)
    (tmp_path / 'index.html').write_text('<b data-presentation-text="action.test">Choose</b>')
    monkeypatch.setattr(check, 'ROOT', tmp_path)
    monkeypatch.setattr(check, 'STATIC', tmp_path)
    monkeypatch.setattr(check, 'catalog_names', lambda: ('en', 'fr', 'de'))
    monkeypatch.setattr(check, 'check_server_references', lambda _: None)
    monkeypatch.setattr(check, 'read_glossary', lambda _: {'protected': [], 'terms': {}})
    monkeypatch.setattr(check, 'protected_pattern', lambda _: r'(?!)')
    candidates = []
    for tag, text in [('fr', 'Choisir un fichier'), ('de', 'Datei wählen')]:
        target = dict(generated=True, locale=tag, messages={'action.test': text},
                      sourceDigests={'action.test': check.digest('Choose')})
        (tmp_path / (tag + '.json')).write_text(json.dumps(target))
        path = tmp_path / ('candidate-' + tag)
        target['sourceDigests']['action.test'] = check.digest(source['action.test'])
        path.write_text(json.dumps(target))
        candidates.append(str(path))
    assert check.main(['--pending', 'fr']) == 0
    assert json.loads(capsys.readouterr().out)['action.test']['english'] == 'Choose a file'
    with pytest.raises(ValueError, match='stale source digest'):
        check.main(['--import-locale', candidates[0]])
    assert (tmp_path / 'app.js').read_text() == script
    assert check.main(['--import-locale', *candidates]) == 0
    assert check.main([]) == 0
