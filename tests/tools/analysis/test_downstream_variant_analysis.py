import csv
import gzip

import pytest

from agent.tools.analysis import variant_prioritization as owner


def mutation(index, score, gene, *, ccre='chr1:0-100', sample=None):
    return dict(population='selected', match=str(index), input_index=str(index), directional_loa=score,
                record=dict(chrom='chr1', pos=index+1, ref='A', alt='G', ccre=ccre, sample=sample),
                gene_id=gene, gene_name=gene, is_tier1=gene in ('shared', 'left'))


def test_comparison_preserves_repeated_hits_and_unevaluated_members():
    prov = {key: 'same' for key in owner.CONTROLS} | dict(model_resource='same')
    first = [mutation(1, 3, 'shared'), mutation(2, 3, 'shared'), mutation(3, 1, 'left')]
    second = [mutation(1, 3, 'shared'), mutation(2, 1, 'shared'), mutation(4, 4, 'right')]
    sets = [dict(label=label, rows=rows, provenance=prov, populations={'selected': 'exact'}, variant_identity='same')
            for label, rows in zip(('A','B'), (first,second))]
    grouped = owner._group_rows(sets, dict(populations=None, mutation_cancers=None, stratify_mutation_cancer=False))
    for row in first + second:
        row['high_impact'] = True
    comparisons, mutations, genes = owner._comparison(sets, grouped, annotated=True, with_drivers=True)
    result, = comparisons
    assert result['differences'] == ['evaluated_mutations']
    assert result['evaluated_shared'] == result['high_impact_shared'] == 2
    assert result['high_impact_a_unpaired'] == result['high_impact_b_unpaired'] == 1
    missing_a = next(row for row in mutations if not row['evaluated_a'])
    assert missing_a['high_impact_a'] is None
    assert result['evaluation_coverage'] == 'partial'
    assert result['all']['n_a'] == result['all']['n_b'] == 2
    assert result['all']['n_shared'] == 1
    assert result['all']['additional_gene_percent_a'] is None
    assert result['all']['additional_hit_percent_a'] is None
    assert not any(row['scope'] == 'tier1' and row['gene_id'] == 'right' for row in genes)
    left_gene = next(row for row in genes if row['scope'] == 'all' and row['gene_id'] == 'left')
    assert left_gene['candidate_a'] is True and left_gene['candidate_b'] is None


@pytest.mark.parametrize('covered', [True, False])
def test_missing_population_differs_from_evaluated_population_with_no_candidates(covered):
    prov = {key: 'same' for key in owner.CONTROLS} | dict(model_resource='same')
    first = [mutation(1, 3, 'shared')]
    second = [mutation(1, 1, None)] if covered else []
    sets = [dict(label=label, rows=rows, provenance=prov, populations={'selected': 'exact'} if rows else {},
                 variant_identity='same') for label, rows in zip(('A', 'B'), (first, second))]
    grouped = owner._group_rows(sets, dict(populations=None, mutation_cancers=None, stratify_mutation_cancer=False))
    for row in first + second:
        row['high_impact'] = True
    comparisons, mutations, genes = owner._comparison(sets, grouped, annotated=True, with_drivers=True)
    result, = comparisons
    assert result['evaluation_coverage'] == ('complete' if covered else 'missing_operand')
    assert result['tier1']['n_b'] == (0 if covered else None)
    assert result['tier1']['additional_hit_percent_a'] == (100 if covered else None)
    assert genes[0]['candidate_b'] is (False if covered else None)
    assert mutations[0]['evaluated_b'] == covered
    assert mutations[0]['high_impact_b'] is (True if covered else None)


def test_publication_table_keeps_unsplit_variant_and_gene_units(tmp_path, monkeypatch):
    prov = dict(model='EpiZoo', model_state='pretrained', assembly='hg38', species='human')
    rows = [mutation(1, 1.0, 'same'), mutation(2, 2.0, 'same'), mutation(3, 2.0, 'same')]
    sources = [dict(label='A', rows=rows, provenance=prov, populations={'selected':'exact'},
                    sha256='a'*64, table_sha256='b'*64, variant_identity='c'*64, n_input=3, n_unscored=0)]
    def assignments(effects, annotation, census):
        for row in effects:
            row.update(distance=0, nearest_ties=[], cosmic_symbols=['same'], cosmic_gene_ids=['COSG1'], is_tier1=True)
        return {'same': {'same'}}
    monkeypatch.setattr(owner, '_gene_assign', assignments)
    annotation = dict(id='gtf', label='GTF', version='1', provenance='fixture', resource={})
    census = dict(id='cgc', label='CGC', version='fixture', provenance='fixture', resource={})
    result, _ = owner._analyze(tmp_path, dict(populations=None, mutation_cancers=None,
        stratify_mutation_cancer=False, figure_limit=3, top_fraction=.025), sources, annotation, census)
    assert result['n_high_impact'] == 2
    assert result['summary']['tests'][0]['a'] == 2
    assert result['summary']['tests'][0]['c'] == 1
    with gzip.open(tmp_path/'prioritization.tsv.gz', 'rt') as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        assert len(reader.fieldnames) == len(set(reader.fieldnames))
        assert len(list(reader)) == 3
    with (tmp_path/'candidate-genes.tsv').open() as stream:
        gene, = list(csv.DictReader(stream, delimiter='\t'))
    assert gene['n_high_impact_mutations'] == '2'


def test_preparation_preserves_declared_labels_and_pins_resource_identities(monkeypatch):
    from types import SimpleNamespace

    refs = {'gtf-id': dict(id='gtf-id', kind='gene_annotation', label='GENCODE v49 Basic',
                           resource=dict(species='human', assembly='GRCh38')),
            'cgc-id': dict(id='cgc-id', kind='cosmic_gene_census', label='COSMIC v103',
                           resource=dict(species='human', assembly='GRCh38'))}
    library = SimpleNamespace(entries=lambda: list(refs.values()), get=refs.__getitem__,
                              check=lambda entry: entry['resource'])
    monkeypatch.setattr(owner, 'library', lambda: library)
    monkeypatch.setattr(owner.dna_variants, 'load', lambda *args: (
        dict(result=dict(summary=dict(populations={'all': 2})),
             provenance=dict(species='human', assembly='hg38')), None))
    context = SimpleNamespace(answers={}, accepted_input=lambda port, args: args,
                              existing=lambda path: SimpleNamespace(path=path, sha256='scoring-sha'))
    operation = owner.OWNERS[owner.ENRICHMENT]
    args = operation.prepare(dict(scores_path='scores', gene_annotation_id='GENCODE v49 Basic',
                                  driver_census_id='COSMIC v103'), context)
    from agent.orchestration.registry import build_default_tool_registry
    from agent.schemas import PlanStep
    step = PlanStep('enrichment', owner.ENRICHMENT, dict(args, output_dir='/result'))
    build_default_tool_registry().validate_arguments(step.tool_name, step.arguments)
    assert args['gene_annotation_id'] == 'GENCODE v49 Basic'
    assert args['driver_census_id'] == 'COSMIC v103'
    assert args['resource_binding']['driver_census_id'] == dict(selection='COSMIC v103', identity='cgc-id')
    assert operation.resources(args, {('human', 'hg38')})['driver_census_id']['id'] == 'cgc-id'
    refs['replacement'] = dict(refs.pop('cgc-id'), id='replacement')
    with pytest.raises(ValueError, match='bound licensed COSMIC'):
        operation.resources(args, {('human', 'hg38')})
