"""Exercise real library selection and preparation without changing installed science."""
from copy import deepcopy
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import pytest

from agent.application.annotation_preparation import prepare_operation
from agent.application.reference_supplementation import ReferenceSupplementError
from agent.application.shared_resources import ScientificResourceLibrary
from agent.orchestration.scientific_inputs import ScientificInputRequired
from agent.schemas.verification_authority import AuthorityError
from agent.tools._file_identity import file_sha256
from agent.tools.analysis import hierarchical_annotation as publication
from agent.tools.analysis import sequence_prediction, unified_annotation as marker


def install(lib, version, *, extra=False, incompatible=False):
    folder = lib.root / version
    folder.mkdir()
    database = folder / 'markers.sqlite'
    vocabulary = folder / 'hgnc.tsv'
    with sqlite3.connect(database) as db:
        db.execute('PRAGMA application_id = 1095191890')
        db.execute(f'PRAGMA user_version = {marker.SCHEMA}')
        for name, columns in marker.REQUIRED_COLUMNS.items():
            if incompatible and name == 'genes':
                columns = columns - {'gene_symbol'}
            types = {'record_count': 'INTEGER', 'reference_count': 'INTEGER'}
            definitions = ', '.join(f"{c} {types.get(c, 'TEXT')}" for c in sorted(columns))
            db.execute(f"CREATE TABLE {name} ({definitions})")
        db.execute("INSERT INTO species VALUES ('NCBITaxon:9606','Homo sapiens')")
        db.execute("INSERT INTO tissues VALUES ('UBERON:0000178','blood')")
        if extra:
            db.execute("INSERT INTO tissues VALUES ('UBERON:0001264','pancreas')")
            db.execute("""INSERT INTO marker_support
                (species_id, scope_key, cell_type_id, gene_id, record_count, reference_count)
                VALUES ('NCBITaxon:9606','ALL','fixture-cell','fixture-gene',2,1)""")
            db.execute("""INSERT INTO cell_types (cell_type_id, cell_type_name, cl_id, cl_relation)
                VALUES ('fixture-cell','Fixture cell','','unmapped')""")
            db.execute('CREATE TABLE fixture_storage (content BLOB)')
            db.execute('INSERT INTO fixture_storage VALUES (zeroblob(65536))')
    vocabulary.write_text('\t'.join(sorted(marker.HGNC_COLUMNS)) + '\n')
    return lib.install(marker.KIND, dict(schema_version=marker.SCHEMA,
        database=dict(path=str(database), sha256=file_sha256(database)),
        approved_hgnc=dict(path=str(vocabulary), sha256=file_sha256(vocabulary))),
        version=version, label='SQLite fixture', provenance='Isolated test catalog 測試', usage='Test only')


@pytest.fixture
def library(tmp_path, monkeypatch):
    lib = ScientificResourceLibrary(tmp_path / 'library')
    monkeypatch.setattr(sequence_prediction, 'library', lambda: lib)
    monkeypatch.setattr(publication, 'library', lambda: lib)
    monkeypatch.delenv('AGENT_UNIFIED_MARKER_REFERENCE_ID', raising=False)
    return lib


def test_managed_install_places_marker_and_hgnc_in_their_scientific_categories(tmp_path):
    source = install(ScientificResourceLibrary(tmp_path / 'source-index'), 'fixture-release')
    library = ScientificResourceLibrary(tmp_path / 'deployment' / 'library')
    metadata = {key: source[key] for key in ('version', 'label', 'provenance', 'usage')}
    entry = library.install(marker.KIND, source['resource'], own_files=True, **metadata)
    database = Path(entry['resource']['database']['path'])
    vocabulary = Path(entry['resource']['approved_hgnc']['path'])
    assert database.is_relative_to(library.root.parent / 'databases/marker-reference/fixture-release')
    assert vocabulary.is_relative_to(library.root.parent / 'references/gene-annotations/hgnc')
    assert {p.name for p in library.root.iterdir()} == {'index.json', '.index.lock'}
    assert library.install(marker.KIND, source['resource'], own_files=True, **metadata) == entry
    marker.qualify(library.check(entry))


def prepare(tool, arguments, answers):
    return prepare_operation(arguments, SimpleNamespace(tool=tool, sessions=None, selected={}, receipts=[],
        step_id='labels', answers=answers, admitted={}, coordinate_context=lambda *a, **kw: {}))


def test_resolve_and_prepare_scope(library, monkeypatch):
    tool = SimpleNamespace(name=publication.TOOL)
    with pytest.raises(ValueError, match='No managed unified marker reference'):
        prepare(tool, {}, {})
    first = install(library, 'catalog-a')
    assert marker.installed(library) == first
    with pytest.raises(ScientificInputRequired) as pending:
        prepare(tool, {}, {})
    offered = pending.value.requirements
    species, = offered
    assert species.argument == 'species'
    assert [o['value'] for o in species.offers] == ['NCBITaxon:9606']

    second = install(library, 'catalog-b', extra=True)
    assert first['resource']['database']['sha256'] != second['resource']['database']['sha256']
    assert Path(first['resource']['database']['path']).stat().st_size != Path(second['resource']['database']['path']).stat().st_size
    with pytest.raises(ValueError, match='Multiple managed unified marker references'):
        prepare(tool, {}, {})
    monkeypatch.setenv('AGENT_UNIFIED_MARKER_REFERENCE_ID', second['id'])
    assert marker.installed(library) == second
    resource = library.check(second)
    reference = marker.load_reference(resource['database']['path'], 'NCBITaxon:9606', marker.ALL,
                                      approved_hgnc=resource['approved_hgnc']['path'])
    assert reference.support == {'fixture-cell': {'fixture-gene': (2, 1)}}
    from agent.schemas import StepOutputRef
    arguments = dict(species='human', group_column='groups', activity_path=StepOutputRef('activity', 'matrix_path'))
    with pytest.raises(ScientificInputRequired) as pending:
        prepare(tool, arguments, {})
    tissue, = pending.value.requirements
    assert tissue.argument == 'tissue'
    assert {o['value'] for o in tissue.offers} == {'UBERON:0000178', 'UBERON:0001264', 'ALL'}
    assert tissue.applicability['marker_reference_id'] == second['id']
    selected = next(offer for offer in tissue.offers if offer['value'] == 'UBERON:0001264')
    monkeypatch.setenv('AGENT_UNIFIED_MARKER_REFERENCE_ID', first['id'])
    continued = prepare(tool, arguments, {'tissue': selected})
    assert continued['marker_reference_id'] == second['id']
    assert continued['tissue'] == 'UBERON:0001264'
    monkeypatch.setenv('AGENT_UNIFIED_MARKER_REFERENCE_ID', second['id'])
    arguments['tissue'] = 'pancreas'
    assert prepare(tool, arguments, {})['tissue'] == 'UBERON:0001264'
    with pytest.raises(ScientificInputRequired) as pending:
        prepare(tool, dict(arguments, marker_reference_id=first['id']), {})
    assert {o['value'] for o in pending.value.options} == {'UBERON:0000178', 'ALL'}
    with pytest.raises(ScientificInputRequired) as pending:
        prepare(tool, {'marker_reference_id': first['id'], 'tissue': "I'm not sure"}, {})
    assert [r.argument for r in pending.value.requirements] == ['species']
    monkeypatch.setenv('AGENT_UNIFIED_MARKER_REFERENCE_ID', 'missing')
    with pytest.raises(ValueError, match='selected managed unified marker reference is unavailable'):
        prepare(tool, {}, {})
    assert marker.installed(library, first['id'], use_default=False) == first


def test_incompatible_schema_and_changed_bytes(library):
    with pytest.raises(ValueError, match='Incompatible unified marker database table genes'):
        install(library, 'incompatible', incompatible=True)
    entry = install(library, 'catalog')
    path = Path(entry['resource']['approved_hgnc']['path'])
    assert library.check(entry) == entry['resource']
    original = path.read_bytes()
    path.write_bytes(original.replace(b'status', b'STATUS'))
    assert path.stat().st_size == len(original)
    with pytest.raises(ReferenceSupplementError):
        library.check(entry)
    with pytest.raises(ValueError, match='Scientific resource bytes changed'):
        prepare(SimpleNamespace(name=publication.TOOL), {}, {})


def test_publication_pins_bound_release_after_default_switch(library, monkeypatch):
    first = install(library, 'catalog-a')
    second = install(library, 'catalog-b', extra=True)
    monkeypatch.setenv('AGENT_UNIFIED_MARKER_REFERENCE_ID', second['id'])
    args = dict(marker_reference_id=first['id'], species='NCBITaxon:9606', tissue=marker.ALL)
    facts = dict(id=first['id'], version=first['version'], species=args['species'], tissue=args['tissue'],
                 **first['resource'])
    manifest = dict(arguments=args, sources=first['files'])
    publication.verify_marker_reference(manifest, dict(facts, descriptor=first))
    publication.verify_marker_reference(manifest, facts)  # Phase 8B evidence shape.
    for change in (dict(descriptor=second), dict(tissue='UBERON:0000178'), dict(approved_hgnc=second['resource']['approved_hgnc'])):
        forged = dict(facts, descriptor=first)
        forged.update(change)
        with pytest.raises(AuthorityError):
            publication.verify_marker_reference(manifest, forged)
    forged = deepcopy(first)
    forged['provenance'] = 'Different issuer'
    with pytest.raises(AuthorityError):
        publication.verify_marker_reference(manifest, dict(facts, descriptor=forged))
    sources = deepcopy(first['files'])
    sources[0]['size_bytes'] += 1
    with pytest.raises(AuthorityError):
        publication.verify_marker_reference(dict(manifest, sources=sources), dict(facts, descriptor=first))


def test_standalone_hgnc_identity_and_ambiguity(library, tmp_path):
    from agent.locales import localized_public_error
    from agent.orchestration.scientific_inputs import ScientificDiagnostic
    from agent.tools.analysis.perturbation_panel import hgnc_resource, identities, vocabulary

    def check_error(code):
        with pytest.raises(ScientificDiagnostic) as failure:
            hgnc_resource(library)
        assert failure.value.code == code
        assert 'HGNC' in localized_public_error('zh-CN', code, str(failure.value))

    def register(name, contents):
        path = tmp_path / name
        path.write_text(contents)
        return library.install('approved_hgnc', dict(approved_hgnc=dict(path=str(path), sha256=file_sha256(path))),
                               own_files=True, label='Approved genes', provenance='Test fixture', usage='Test', version=name)

    check_error('HGNC_RESOURCE_MISSING')
    with pytest.raises(ValueError, match='columns'):
        register('bad', 'symbol\nA\n')
    first = ('hgnc_id\tsymbol\tensembl_gene_id\tentrez_id\talias_symbol\tprev_symbol\tstatus\n'
             'HGNC:1\tA\tENSG1\t1\tshared\told-A\tApproved\n'
             'HGNC:2\tB\tENSG2\t2\tshared\t\tApproved\n')
    entry = register('first', first)
    ref = hgnc_resource(library)
    assert ref == library.check(entry)['approved_hgnc']
    from agent.application.shared_resources import resource_evidence
    assert not resource_evidence(entries=library.entries())
    assert entry['id'] in {row['id'] for row in library.overview()}
    assert Path(ref['path']).is_relative_to(tmp_path / 'references/gene-annotations/hgnc')
    vocab = vocabulary(ref['path'])
    resolved, unmatched = identities(['A', 'HGNC:1', 'ENSG1', 'old-A', 'shared', 'unknown'], vocab, allow_unmatched=True)
    assert set(resolved.values()) == {'HGNC:1'}
    assert unmatched['shared']['candidate_hgnc_ids'] == ['HGNC:1', 'HGNC:2']
    assert unmatched['unknown']['status'] == 'unresolved'
    register('same', first)
    assert hgnc_resource(library)['sha256'] == ref['sha256']
    Path(ref['path']).write_text('corrupt')
    check_error('HGNC_RESOURCE_INVALID')
    Path(ref['path']).write_text(first)
    register('second', first.replace('old-A', 'former-A'))
    check_error('HGNC_RESOURCE_AMBIGUOUS')
    assert hgnc_resource(library, expected=ref['sha256'])['sha256'] == ref['sha256']


def test_hgnc_component_does_not_open_marker_database(library):
    from agent.tools.analysis.perturbation_panel import hgnc_resource
    entry = install(library, 'fixture')
    Path(entry['resource']['database']['path']).unlink()
    assert hgnc_resource(library) == entry['resource']['approved_hgnc']


def test_pt_training_requires_pinned_gears_file(library, monkeypatch):
    from agent.locales import localized_public_error
    from agent.orchestration.scientific_inputs import ScientificDiagnostic
    from agent.tools.analysis import perturbation_panel as panel

    install(library, 'markers')
    go = library.root.parent / panel.GO_PATH
    go.parent.mkdir(parents=True)
    for code in ('PT_GO_MISSING', 'PT_GO_INVALID'):
        with pytest.raises(ScientificDiagnostic) as error:
            panel.training_resources(library)
        assert error.value.code == code
        assert '6153417' in localized_public_error('zh-CN', code, str(error.value))
        go.write_bytes(b'changed')
    monkeypatch.setattr(panel, 'GO_SHA256', file_sha256(go))
    refs = panel.training_resources(library)
    assert refs['go']['path'] == str(go)
    assert refs['hgnc'] == panel.hgnc_resource(library)


def test_pt_preparation_localizes_unavailable_model(library):
    from agent.application.shared_resources import scientific_resource_scope
    from agent.locales import localized_public_error
    from agent.orchestration.scientific_inputs import ScientificDiagnostic
    from agent.tools.analysis import cell_representation as owner

    with scientific_resource_scope(library), pytest.raises(ScientificDiagnostic) as error:
        owner.prepare_operation(dict(method='epiagent', species='human', assembly='hg38'),
                                SimpleNamespace(), tool=owner.PT_TRAIN)
    assert error.value.code == 'PT_MODEL_INVALID'
    assert 'hg38' in localized_public_error('zh-CN', error.value.code, str(error.value))
