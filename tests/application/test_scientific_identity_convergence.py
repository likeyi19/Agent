"""Canonical identities, exact reference offers and optional annotation scope."""
from types import SimpleNamespace

import pytest

from agent.application.annotation_preparation import preparer
from agent.application.native_raw_handoff import _component, _source_inputs
from agent.application.raw_handoff import AnnotationDeclaration, FragmentsDeclaration, declaration, declaration_dict
from agent.orchestration import build_default_tool_registry
from agent.orchestration.scientific_inputs import OperationPreparationContext, ScientificDiagnostic, ScientificInputRequired
from agent.schemas import StepOutputRef
from agent.tools.analysis import macs3, sequence_prediction, unified_annotation
from agent.tools.data.scatac_reference import canonical_species, species_match


HUMAN = 'NCBITaxon:9606'
MOUSE = 'NCBITaxon:10090'
HEART = 'UBERON:0004535'
TISSUES = {HEART: 'cardiovascular system', 'UBERON:0001264': 'pancreas'}


@pytest.mark.parametrize('value', ['human', 'Human', 'Homo sapiens', '人类', 9606, '9606', HUMAN])
def test_canonical_species_controls_reference_offers_and_macs3(value):
    assert canonical_species(value) == HUMAN
    catalog = {str(n): dict(label=str(n), default=False, assembly='hg38',
        species=dict(scientific_name='Homo sapiens', taxonomy_id=9606),
        components=dict(chrom_sizes=dict(path=f'/{n}.fai', sha256=str(n), contig_count=n)))
        for n in (194, 455)}
    with pytest.raises(ScientificInputRequired) as error:
        _component(dict(catalog=catalog, selected=None, custom={}, species=value, assembly='hg38'), 'chrom_sizes')
    assert [row['component']['contig_count'] for row in error.value.options] == [194, 455]
    declarations = dict(species=value, assembly='hg38')
    assert macs3.recommendation_for({}, declarations, macs3.GRCH38_PRIMARY) == 'hs'
    assert macs3.recommendation_for({}, dict(declarations, assembly='hg19'), macs3.GRCH38_PRIMARY) is None
    assert macs3.recommendation_for(dict(exclude_contigs=['chrX']), declarations, macs3.GRCH38_PRIMARY) is None


@pytest.mark.parametrize('value', ['Mouse', 'Mus musculus', '小鼠', 10090, MOUSE])
def test_mouse_assembly_stays_distinct(value):
    assert canonical_species(value) == MOUSE
    assert not species_match(value, HUMAN)
    assert macs3.recommendation_for({}, dict(species=value, assembly='mm10'), macs3.GRCM38_PRIMARY) == 'mm'
    assert macs3.recommendation_for({}, dict(species=value, assembly='mm39'), macs3.GRCM38_PRIMARY) is None


@pytest.mark.parametrize('taxon,identity,name,assembly,alias,contigs', [
    (9606, HUMAN, 'Homo sapiens', 'hg38', 'hs', macs3.GRCH38_PRIMARY),
    (10090, MOUSE, 'Mus musculus', 'mm10', 'mm', macs3.GRCM38_PRIMARY),
])
def test_normalized_taxonomy_ids_share_reference_and_parameter_decisions(
        monkeypatch, taxon, identity, name, assembly, alias, contigs):
    entry = dict(id='pinned', version='phase6b-v2')
    monkeypatch.setattr(sequence_prediction, 'library', lambda: SimpleNamespace(check=lambda _: {}))
    monkeypatch.setattr(unified_annotation, 'installed', lambda *_: entry)
    monkeypatch.setattr(unified_annotation, 'options', lambda _: ({identity: name}, TISSUES))
    registry = build_default_tool_registry()
    tool = registry.get('annotate_scATAC_cell_types')
    component = dict(path='/fixture.fai', sha256='a' * 64)
    catalog = dict(fixture=dict(label='Fixture', default=False, assembly=assembly,
        species=dict(scientific_name=name, taxonomy_id=taxon), components=dict(chrom_sizes=component)))
    outputs = []
    for value in (taxon, float(taxon)):
        raw = FragmentsDeclaration(species=value, assembly=assembly)
        assert type(raw.species) is int and canonical_species(raw.species) == identity
        original = declaration_dict(raw)
        assert original['species'] == taxon and declaration(original, 'fragments') == raw
        context = OperationPreparationContext(tool, 'annotation', registry, {},
            dict(source_coordinates=dict(species=raw.species, assembly=raw.assembly)), {}, [], None, None, {})
        coordinates = context.coordinate_context(None, observe=False)
        assert coordinates['species_id'] == identity
        chosen = _component(dict(catalog=catalog, selected=None, custom={}, **coordinates), 'chrom_sizes')
        assert chosen == (component, 'fixture', 'automatic')
        size = macs3.settings({}, contigs, coordinates)
        assert size['effective_genome_size'] == macs3.RECOMMENDATIONS[alias]['size']
        prepare = preparer(None, None, dict(source_coordinates=coordinates,
            annotation=declaration_dict(AnnotationDeclaration(species=value, tissue_scope='ALL'))))
        annotation = prepare(tool, dict(group_column='groups', activity_path=StepOutputRef('activity', 'matrix_path')), {})
        assert annotation['species'] == identity
        outputs.append((original, coordinates, _source_inputs(raw, {}, {}), chosen, size, annotation))
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize('value', [True, False, float('nan'), float('inf'), float('-inf'), 9606.5, 0, -1])
def test_species_declaration_constructors_reject_invalid_numeric_ids(value):
    with pytest.raises(ValueError):
        FragmentsDeclaration(species=value)


def test_textual_species_declarations_keep_their_original_spelling():
    for value in ('Human', '人类', 'Mus musculus', '小鼠', '9606', HUMAN):
        raw = FragmentsDeclaration(species=value, assembly='hg38')
        saved = declaration_dict(raw)
        assert saved['species'] == value and declaration(saved, 'fragments').species == value


@pytest.mark.parametrize('value,expected', [
    ('Heart', HEART), ('心脏', HEART), ('房室结', HEART), ('atrioventricular node', HEART),
    ('UBERON:0000948', HEART), (HEART, HEART), ('UBERON:0002352', None),
    ('unreviewed tissue', None), (None, None), ('ALL', 'ALL'), ('unknown tissue', 'ALL'),
])
def test_scope_uses_unambiguous_accepted_mappings(value, expected):
    assert unified_annotation.tissue_scope(value, TISSUES) == expected
    assert unified_annotation.tissue_scope(value, {}) == ('ALL' if expected == 'ALL' else None)


@pytest.mark.parametrize('value,species,expected', [
    ('人类心脏', HUMAN, HEART), ('human heart', HUMAN, HEART),
    ('Homo sapiens atrioventricular node', HUMAN, HEART),
    ('Mus musculus pancreas', MOUSE, 'UBERON:0001264'), ('小鼠心脏', MOUSE, HEART),
    ('小鼠心脏', HUMAN, None), ('human heart', MOUSE, None),
    ('humanheart', HUMAN, None), ('human or mouse heart', HUMAN, None),
    ('human artery', HUMAN, None), ('human heart', None, None),
])
def test_combined_anatomical_context_preserves_canonical_species(value, species, expected):
    assert unified_annotation.tissue_scope(value, TISSUES, species=species) == expected


@pytest.mark.parametrize('anatomy,override,expected', [
    ('atrioventricular node', None, HEART),
    ('心脏', 'ALL', 'ALL'),
    ('心脏', 'unknown tissue', 'ALL'),
    ('心脏', '不限组织', 'ALL'),
    ('人类心脏', None, HEART),
    ('atrioventricular node', 'UBERON:0001264', 'UBERON:0001264'),
    ('unreviewed tissue', None, None),
    (None, None, None),
    ('human artery', None, None),
    ('mouse heart', None, None),
])
def test_annotation_uses_exact_source_context_and_keeps_anatomy(monkeypatch, anatomy, override, expected):
    entry = dict(id='pinned', version='phase6b-v2')
    monkeypatch.setattr(sequence_prediction, 'library', lambda: SimpleNamespace(check=lambda _: {}))
    monkeypatch.setattr(unified_annotation, 'installed', lambda *_: entry)
    monkeypatch.setattr(unified_annotation, 'options', lambda _: ({HUMAN: 'Homo sapiens', MOUSE: 'Mus musculus'}, TISSUES))
    declared = declaration_dict(AnnotationDeclaration(tissue_scope=override))
    arguments = dict(group_column='groups', activity_path=StepOutputRef('activity', 'matrix_path'))
    tool = build_default_tool_registry().get('annotate_scATAC_cell_types')
    source = dict(species='Homo sapiens', assembly='hg38', tissue_context=anatomy)
    prepare = preparer(None, None, dict(annotation=declared, source_coordinates=source))
    # An ordinary Planner proposal never establishes permission for ALL.
    arguments['tissue'] = 'ALL'
    if expected is None:
        with pytest.raises(ScientificInputRequired) as error:
            prepare(tool, arguments, {})
        question, = error.value.requirements
        assert question.argument == 'tissue'
        assert question.applicability['tissue_context'] == anatomy
        assert [choice['value'] for choice in question.offers] == [*TISSUES, 'ALL']
        exact = dict(handle=f'annotation-tissue:pinned:{HEART}', value=HEART)
        assert preparer(None, None, dict(annotation=declared, source_coordinates=source),
            requirement_bindings={'tissue': exact})(tool, arguments, {})['tissue'] == HEART
    else:
        prepared = prepare(tool, arguments, {})
        assert prepared['species'] == HUMAN and prepared['tissue'] == expected
        assert prepared.get('tissue_context') == anatomy
    assert canonical_species('unresolved organism') is None
    with pytest.raises(ScientificDiagnostic, match='conflicts'):
        prepare(tool, dict(arguments, species='mouse'), {})
    with pytest.raises(ScientificInputRequired) as error:
        preparer(None, None, dict(annotation=declared))(tool, arguments, {})
    assert [need.argument for need in error.value.requirements] == ['species']


def test_size_lower_bound_is_the_registered_parameter_contract():
    from agent.application.structured_parameters import catalog
    registry = build_default_tool_registry()
    tool = registry.get(macs3.TOOL)
    rows = catalog(registry, tool.name)[0]['parameters']
    spec = tool.optional_arguments['effective_genome_size']
    assert next(row['minimum'] for row in rows if row['argument']=='effective_genome_size') == spec.minimum == 1
    for value in (0, -1, float('nan')):
        with pytest.raises(ValueError, match='finite and at least'):
            spec.validate('effective_genome_size', value)
    spec.validate('effective_genome_size', 2900000000)


def test_accepted_annotation_preserves_exact_parameter_attribution():
    from agent.application.dialogue_evidence import _Unavailable, _explicit_user_parameter_facts
    from agent.application.session_state import Interaction
    from agent.schemas import PlanStep

    tool = 'annotate_scATAC_cell_types'
    registry = build_default_tool_registry()
    sessions = SimpleNamespace(_application=SimpleNamespace(registry=registry))
    utterance = '使用人类和心脏范围进行细胞注释。'
    incoming = {'species': '人类', 'tissue': '心脏'}
    admitted = dict(kind='execute', operation='plan', request_id='annotation', inputs=incoming,
        arguments=[dict(tool=tool, argument=name, literal=value, start=utterance.index(value),
                        end=utterance.index(value) + len(value))
                   for name, value in incoming.items()])
    interaction = Interaction('turn', utterance, None, 0, {}, status='admitted', admitted=admitted)
    state = SimpleNamespace(turns=(SimpleNamespace(turn_id='turn', run_id='annotation:run'),),
                            interactions=(interaction,))
    planned = PlanStep('annotation', tool, {'species': HUMAN, 'tissue': HEART})
    run = SimpleNamespace(run_id='annotation:run', request_id='annotation', plan=SimpleNamespace(steps=(planned,)))
    step = SimpleNamespace(tool_name=tool, step_id=planned.step_id, resolved_arguments=planned.arguments)
    fact, = _explicit_user_parameter_facts(sessions, state, run, step, planned)
    assert fact.value['parameters'] == dict(species='explicit_user_instruction', tissue='explicit_user_instruction')
    step.resolved_arguments = dict(planned.arguments, tissue='ALL')
    with pytest.raises(_Unavailable, match='session_parameter_binding_mismatch'):
        _explicit_user_parameter_facts(sessions, state, run, step, planned)


@pytest.mark.parametrize('literal', ['人类', 'Homo sapiens', '9606'])
def test_embedding_evidence_reuses_scoped_species_projection(literal):
    from agent.application.dialogue_evidence import _Unavailable, _explicit_user_parameter_facts
    from agent.application.session_state import Interaction
    from agent.schemas import PlanStep

    tool = 'extract_cell_embeddings'
    registry = build_default_tool_registry()
    sessions = SimpleNamespace(_application=SimpleNamespace(registry=registry))
    utterance = f'{literal} EpiAgent'
    admitted = dict(kind='execute', operation='plan', request_id='embedding',
        inputs={'species': literal, 'method': 'epiagent'}, arguments=[
            dict(tool=tool, argument='species', literal=literal, start=0, end=len(literal)),
            dict(tool=tool, argument='method', literal='EpiAgent', start=len(literal)+1,
                 end=len(utterance), value='epiagent')])
    interaction = Interaction('turn', utterance, None, 0, {}, status='admitted', admitted=admitted)
    state = SimpleNamespace(turns=(SimpleNamespace(turn_id='turn', run_id='embedding:run'),),
                            interactions=(interaction,))
    planned = PlanStep('embedding', tool, {'species': 'human', 'method': 'epiagent'})
    run = SimpleNamespace(run_id='embedding:run', request_id='embedding', plan=SimpleNamespace(steps=(planned,)))
    step = SimpleNamespace(tool_name=tool, step_id=planned.step_id, resolved_arguments=planned.arguments)
    fact, = _explicit_user_parameter_facts(sessions, state, run, step, planned)
    assert fact.value['parameters'] == dict(species='explicit_user_instruction', method='explicit_user_instruction')
    assert interaction.admitted['inputs']['species'] == literal
    for altered in ({'species': 'mouse'}, {'species': literal}, {'method': 'epizoo'}):
        step.resolved_arguments = dict(planned.arguments) | altered
        with pytest.raises(_Unavailable, match='session_parameter_binding_mismatch'):
            _explicit_user_parameter_facts(sessions, state, run, step, planned)
