"""Two consumer ports can select distinct objects even when their file locations coincide."""
from agent.application.scientific_context import ScientificContext
from types import SimpleNamespace


def test_source_facts_belong_to_the_selected_object():
    files = {'source.' + name: dict(source_path='/same', resource_id=name, record_sha256=name * 64)
             for name in ('a', 'b')}
    facts = {k: dict(species=v) for k,v in zip(files, ('human','mouse'))}
    sources = {'label': [dict(target_port=p, input_name=h)
                         for p,h in zip(('source','activity'),files)]}
    view = ScientificContext(None, None, (), {}, tuple(files.values()), facts, sources, 'label', files)
    assert view.source_facts('/same', port=SimpleNamespace(name='source')) == dict(species='human')
    assert view.source_facts('/same', port=SimpleNamespace(name='activity')) == dict(species='mouse')
    assert view.source_facts('/same') == {}
