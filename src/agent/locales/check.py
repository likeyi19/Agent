"""Check local resources, import a digest-bound locale, or rebuild first-paint assets.

Run PYTHONPATH=src python -m agent.locales.check [--write | --import-locale FILE ...].
Use --pending [LOCALE] to export missing or changed English messages for translation.
The candidate file has the same messages/sourceDigests structure as zh-CN.json.
"""
import argparse
import ast
from collections import Counter
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re
import sys

from . import (PUBLIC_ERROR_IDS, CATALOG_ALIASES, LOCALE_TAG, SLOT, TAG, catalog_names,
               glossary as read_glossary, matching_prefix, protected_pattern)


ROOT = Path(__file__).resolve().parent
STATIC = ROOT.parent / 'web' / 'static'
ID = re.compile(r'[a-z][a-zA-Z0-9]*(?:\.[a-z][a-zA-Z0-9]*)+')
# Only flag distinctive scripts in ordinary translated copy. Exact source
# terms, glossary terms, names and placeholders are allowed in any locale.
FOREIGN_SCRIPT = {'zh': re.compile(r'[가-힣ぁ-ヺ]+'), 'ja': re.compile(r'[가-힣]+'),
                  'ko': re.compile(r'[ぁ-ヺ]+'),
                  **dict.fromkeys(('de', 'fr', 'es'), re.compile(r'[ぁ-ヺ가-힣一-鿿]+'))}
BEGIN = '// BEGIN generated UI catalog'
END = '// END generated UI catalog'


def unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f'duplicate ID or property {key!r}')
        obj[key] = value
    return obj


def read(path):
    return json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique)


def digest(text):
    return sha256(text.encode()).hexdigest()


def validate(source, locale, glossary, name='zh-CN'):
    if not isinstance(source, dict) or not source:
        raise ValueError('English source must be a nonempty object')
    if not isinstance(locale, dict):
        raise ValueError('locale must be an object')
    if locale.get('generated') is not True or locale.get('locale') != name:
        raise ValueError(f'expected generated {name} locale')
    messages, digests = locale['messages'], locale['sourceDigests']
    if not isinstance(messages, dict) or not isinstance(digests, dict):
        raise ValueError('messages and sourceDigests must be objects')
    errors = []
    for label, values in [('messages', messages), ('source digests', digests)]:
        for key in sorted(source.keys() - values.keys()):
            errors.append(f'{key}: missing {label}')
        for key in sorted(values.keys() - source.keys()):
            errors.append(f'{key}: extra {label}')
    for key, en in source.items():
        if not ID.fullmatch(key) or not isinstance(en, str) or not en.strip():
            errors.append(f'{key}: invalid ID or empty English source')
            continue
        if digests.get(key) != digest(en):
            errors.append(f'{key}: stale source digest')
        target = messages.get(key)
        if not isinstance(target, str) or not target.strip():
            errors.append(f'{key}: empty translation')
            continue
        if any(re.search('[{}]', SLOT.sub('', value)) for value in (en, target)):
            errors.append(f'{key}: malformed placeholder')
        if Counter(SLOT.findall(en)) != Counter(SLOT.findall(target)):
            errors.append(f'{key}: placeholder mismatch')
        if TAG.findall(en) != TAG.findall(target):
            errors.append(f'{key}: altered HTML tags')
        for token in glossary['protected']:
            pattern = rf'(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])'
            count = len(re.findall(pattern, en))
            if count and count != len(re.findall(pattern, target)):
                errors.append(f'{key}: protected identifier {token}')
        unexpected = FOREIGN_SCRIPT.get(name.split('-')[0])
        if unexpected:
            prose = SLOT.sub('', target)
            for literal in (*glossary['protected'], *glossary['terms'].values(), *unexpected.findall(en)):
                prose = prose.replace(literal, '')
            if unexpected.search(prose):
                errors.append(f'{key}: unexpected script in {name} prose')
        for pattern, term in glossary['terms'].items():
            if re.search(pattern, en, re.I | re.ASCII) and term not in target:
                errors.append(f'{key}: expected glossary term {term}')
    return errors


def html_defaults(html, source):
    # Annotated text elements own a single text node. Dynamic owners can mark
    # their initial default separately so runtime never overwrites their state.
    def replace_tag(match):
        tag, content = match.groups()
        bindings = re.findall(r' data-(?:default|presentation)-(text|label|placeholder|title)="([^"]+)"', tag)
        for role, key in bindings:
            if key not in source:
                raise ValueError(f'{key}: missing English HTML message')
            if role == 'text':
                content = escape(source[key], quote=False)
            else:
                attr = 'aria-label' if role == 'label' else role
                tag, count = re.subn(r' '+attr+r'="[^"]*"', lambda _: f' {attr}="{escape(source[key], quote=True)}"', tag)
                if count != 1:
                    raise ValueError(f'{key}: expected one {attr} attribute')
        return tag + content
    return re.sub(r'(<[A-Za-z][^<>]*>)([^<>]*)', replace_tag, html)


def generated_assets(catalogs, js, html):
    source = catalogs['en']
    before, section = js.split(BEGIN)
    _, after = section.split(END)
    consumers = before + after
    # Check semantic literals in finite lookup tables as well as direct calls.
    namespaces = {k.split('.')[0] for k in source}
    for key in re.findall(r"""["']([a-z]\w*\.[a-z]\w*)["']""", consumers):
        if key.split('.')[0] in namespaces and key not in source:
            raise ValueError(f'{key}: missing English JavaScript message')
    for key in re.findall(r"""(?:wording|nativeLabel|chromeMessage)\(["']([^"']*)["']\)""", consumers):
        if key not in source:
            raise ValueError(f'{key}: invalid literal message reference')
    for key in re.findall(r"""(?:uiMessage|bindMessage|nativeMessageOption|nativeMessage)\((?:"[^"\n]*"|'[^'\n]*'|[^,"'\n]+),\s*["']([^"']+)["']""", consumers):
        if key not in source:
            raise ValueError(f'{key}: missing English JavaScript message')
    tables = json.dumps(catalogs, sort_keys=True, ensure_ascii=False, indent=2)
    rules = {tag: dict(terms=list(read_glossary(tag)['terms'].items()), protected=protected_pattern(tag))
             for tag in sorted(catalogs) if tag != 'en'}
    runtime = (f'{BEGIN}\nconst UI_CATALOG = {tables};\n'
               f'const PUBLIC_ERROR_IDS = {json.dumps(PUBLIC_ERROR_IDS)};\n'
               f'const UI_ALIASES = {json.dumps(CATALOG_ALIASES)};\n'
               f'const UI_LOCALE_TAG = new RegExp({json.dumps("^" + LOCALE_TAG + "$")}, "i");\n'
               f'const UI_RULES = {json.dumps(rules, ensure_ascii=False)};\n'
               'for (const rule of Object.values(UI_RULES)) {\n'
               '  rule.terms = rule.terms.map(([pattern, term]) => [new RegExp(pattern, "i"), term]);\n'
               '  rule.protected = new RegExp(rule.protected, "g");\n'
               f'}}\n{END}')
    return before + runtime + after, html_defaults(html, source)


def check_server_references(source):
    owners = (ROOT.parent / 'application' / 'preparation_state.py', ROOT.parent / 'application' / 'interactive.py',
              ROOT.parent / 'application' / 'turns.py', ROOT.parent / 'application' / 'cluster_refinement.py',
              ROOT.parent / 'application' / 'annotation_preparation.py', ROOT.parent / 'tools' / 'analysis' / 'motif_inputs.py',
              ROOT.parent / 'web' / 'app.py')
    for ids in PUBLIC_ERROR_IDS.values():
        for identity in ids:
            if identity not in source:
                raise ValueError(f'{identity}: missing English error message')
    for path in owners:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if (node.value.startswith(('preparation.', 'error.', 'downloadError.')) and ID.fullmatch(node.value)
                        and node.value not in source):
                    raise ValueError(f'{path.name}:{node.lineno}: missing English message {node.value}')


def target_name(name):
    prefix = matching_prefix(name)
    if not prefix:
        raise ValueError('expected a valid generated target locale')
    base, *subtags = prefix.lower().split('-')
    canonical = '-'.join([base, *(part.title() if len(part) == 4 else part.upper() for part in subtags)])
    if name == 'en' or base in ('und', 'zxx', 'mul') or name != canonical + name[len(prefix):].lower():
        raise ValueError(f'{name}: expected a canonical generated target locale')
    return name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--write', action='store_true')
    modes.add_argument('--import-locale', type=Path, nargs='+', metavar='FILE')
    modes.add_argument('--pending', nargs='?', const='zh-CN', metavar='LOCALE')
    args = parser.parse_args(argv)
    source = read(ROOT / 'en.json')
    if args.pending is not None:
        name = target_name(args.pending)
        path = ROOT / (name + '.json')
        locale = read(path) if path.exists() else {'messages': {}, 'sourceDigests': {}}
        pending = {k: {'english': en, 'sourceDigest': digest(en)} for k, en in source.items()
                   if locale['sourceDigests'].get(k) != digest(en) or not locale['messages'].get(k)}
        print(json.dumps(pending, ensure_ascii=False, indent=2))
        return 0
    imports = {}
    for path in args.import_locale or ():
        locale = read(path)
        name = target_name(locale.get('locale') if isinstance(locale, dict) else None)
        if name in imports:
            raise ValueError(f'{name}: duplicate import')
        imports[name] = locale
    catalogs = {'en': source}
    for name in sorted((set(catalog_names()) | imports.keys()) - {'en'}):
        target_name(name)
        locale = imports[name] if name in imports else read(ROOT / (name + '.json'))
        errors = validate(source, locale, read_glossary(name), name)
        if errors:
            raise ValueError(name + ': ' + '\n'.join(errors))
        catalogs[name] = locale['messages']
    check_server_references(source)
    js, html = STATIC / 'app.js', STATIC / 'index.html'
    script, page = generated_assets(catalogs, js.read_text(), html.read_text())
    outputs = [(ROOT / (name + '.json'), json.dumps(locale, indent=2, sort_keys=True, ensure_ascii=False) + '\n')
               for name, locale in imports.items()]
    outputs.extend([(js, script), (html, page)])
    for target, content in outputs:
        if not target.exists() or target.read_text() != content:
            if args.write or args.import_locale:
                target.write_text(content)
            else:
                raise ValueError(f'{target.name}: generated asset drift')
    print(f'{len(source)} messages per catalog validated: {", ".join(sorted(catalogs))}.')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, KeyError, TypeError, OSError) as exc:
        sys.exit(str(exc))
