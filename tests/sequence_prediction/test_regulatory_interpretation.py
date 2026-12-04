from types import SimpleNamespace

import pytest

from agent.orchestration.registry import build_default_tool_registry
from agent.orchestration.scientific_inputs import ScientificInputRequired
from agent.tools.analysis import regulatory_motifs, sequence_attribution


def test_canonical_pair_picker_uses_actual_model_groups(monkeypatch):
    a = sequence_attribution
    tool = build_default_tool_registry().get(a.TOOL)
    context = SimpleNamespace(tool=tool)
    monkeypatch.setattr(a.model_owner, 'prepare_prediction', lambda arguments, context: arguments)
    monkeypatch.setattr(a.sequence, 'library', lambda: SimpleNamespace(entries=lambda: [
        dict(kind='sequence_predictor', id='model-id', label='Trained model',
             resource=dict(family='EpiZooSeq', bundle=dict(path='managed-model')))]))
    monkeypatch.setattr(a.model_bundle, 'bundle_metadata',
                        lambda _: dict(groups=['Actual group A', 'Actual group B']))
    args = dict(sequence='ACGT', sequence_model_resource='Trained model', pair_mode='independent')
    with pytest.raises(ScientificInputRequired) as raised:
        a.prepare_operation(args, context)
    requirement, = raised.value.requirements
    offers = requirement.applicability['selection_builder']['items']
    assert requirement.argument == 'pair_choices'
    assert [row['group'] for row in offers] == ['Actual group A', 'Actual group B']
    result = a.combinations(dict(args, pair_choices=[offers[1]['value']]),
                            [dict(sequence_id='sequence-1', original_header='inline sequence')],
                            ['Actual group A', 'Actual group B'])
    assert result == (('sequence-1', 'Actual group B'),)


def test_explicit_pairs_preserve_order_without_cartesian_product():
    rows = [dict(sequence_id='sequence-1', original_header='first'),
            dict(sequence_id='sequence-2', original_header='second')]
    args = {'pairs': {'pairs': [{'sequence': 'second', 'group': 'B'}, {'sequence': 'first', 'group': 'A'}]}}
    assert sequence_attribution.combinations(args, rows, ['A', 'B']) == (
        ('sequence-2', 'B'), ('sequence-1', 'A'))
    members = dict(sequence_1='second', group_1='B', sequence_2='first', group_2='A')
    assert sequence_attribution.combinations({'pairs': members}, rows, ['A', 'B']) == (
        ('sequence-2', 'B'), ('sequence-1', 'A'))


def test_native_offset_maps_reverse_genomic_alignment(tmp_path):
    (tmp_path / 'tomtom.tsv').write_text(
        '\t'.join(regulatory_motifs.NATIVE_FIELDS) + '\n'
        'candidate-1\tknown\t-2\t0.01\t0.02\t0.04\t4\tACGTAC\tGTAC\t-\n')
    candidates = [dict(id='candidate-1', attribution_id='attribution-1', start=10)]
    profiles = {'attribution-1': (
        dict(sequence_id='sequence-1'),
        dict(interval=dict(chrom='chr1', start=100, end=130, strand='-')), None, None)}
    match, = regulatory_motifs._matches(tmp_path, candidates, {'candidate-1': {'width': 6}},
                                       {'known': {'width': 4, 'name': 'TF'}}, profiles)
    assert (match['aligned_start'], match['aligned_end']) == (12, 16)
    assert (match['genomic_start'], match['genomic_end'], match['genomic_orientation']) == (114, 118, '+')


@pytest.mark.parametrize(('nominal', 'strand', 'dna', 'first', 'physical'), [
    ((-2, 4), '+', 'NNACGT', 2, [None, None, 0, 1, 2, 3]),
    ((-2, 4), '-', 'ACGTNN', 0, [3, 2, 1, 0, None, None]),
    ((6, 12), '+', 'ACGTNN', 0, [6, 7, 8, 9, None, None]),
    ((6, 12), '-', 'NNACGT', 2, [None, None, 9, 8, 7, 6]),
    ((3, 7), '+', 'ACGT', 0, [3, 4, 5, 6]),
])
def test_track_padding_is_not_a_genomic_base(nominal, strand, dna, first, physical):
    owner = sequence_attribution
    row = dict(sequence=dna, **owner.track_coordinates('chr1', 10, *nominal, strand, dna))
    assert row['genomic_sequence_span'] == [first, first + 4]
    assert [row['nominal_interval'][key] for key in ('start', 'end')] == list(nominal)
    assert owner.padding_mask(row).tolist() == [position is None for position in physical]
    for index, position in enumerate(physical):
        actual = owner.interval(row, index, index+1)
        if position is None:
            assert actual is None
        else:
            assert (actual['start'], actual['end'], actual['sequence_overlap']) == (position, position+1, [index, index+1])
    overlap = owner.interval(row, 1, 5)
    positions = [position for position in physical[1:5] if position is not None]
    assert (overlap['start'], overlap['end']) == (min(positions), max(positions)+1)


def test_candidate_alignment_retains_sequence_span_through_padding(tmp_path):
    (tmp_path / 'tomtom.tsv').write_text(
        '\t'.join(regulatory_motifs.NATIVE_FIELDS) + '\n'
        'candidate-1\tknown\t0\t0.01\t0.02\t0.04\t4\tNNAC\tGTAC\t-\n')
    owner = sequence_attribution
    record = dict(sequence_id='window-1-', sequence='NNACGT',
                  **owner.track_coordinates('chr1', 10, 6, 12, '-', 'NNACGT'))
    profiles = {'attribution-1': (dict(sequence_id='window-1-'), record, None, None)}
    match, = regulatory_motifs._matches(tmp_path, [dict(id='candidate-1', attribution_id='attribution-1', start=0)],
                                       {'candidate-1': {'width': 4}}, {'known': {'width': 4, 'name': 'TF'}}, profiles)
    assert (match['aligned_start'], match['aligned_end']) == (0, 4)
    assert (match['genomic_start'], match['genomic_end'], match['genomic_orientation']) == (8, 10, '+')
