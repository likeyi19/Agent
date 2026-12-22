"""Numerical checks for exact cCRE parameter and landscape publications."""
from collections import Counter
import gzip
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest

from agent.application.shared_resources import ScientificResourceLibrary, scientific_resource_scope
from agent.tools._file_identity import file_closure
from agent.tools.analysis import ccre_annotations, ccre_evolution as evo, ccre_pairs
from agent.tools.analysis.sequence_prediction import write
from agent.tools.data import gene_relationships

BEDTOOLS = pytest.mark.skipif(shutil.which('bedtools') is None, reason='native bedtools unavailable')


@pytest.fixture
def joint(tmp_path):
    import torch
    from agent.tools.analysis.cell_representation import OWNERS
    from agent.tools.analysis import species_model

    pytest.importorskip('epizoo')
    pub = OWNERS[species_model.POSTTRAIN].publication
    root = tmp_path / 'model'
    root.mkdir()
    regions = [
        ('anchor', 0, 'chr1:7-11', 6, 'shared'),
        ('partner', 0, 'chr1:20-24', 6, 'shared'),
        ('partner', 1, 'chr1:25-29', 6, 'shared'),
        ('anchor', 1, 'chr1:13-17', 7, 'anchor_specific'),
        ('anchor', 2, 'chr1:17-21', 8, 'anchor_specific'),
        ('partner', 2, 'chr1:27-31', 9, 'partner_specific'),
        ('partner', 3, 'chr1:29-33', 10, 'partner_specific'),
        ('partner', 4, 'chr1:30-34', 11, 'partner_specific'),
    ]
    with gzip.open(root / 'joint-members.tsv.gz', 'wt') as out:
        pd.DataFrame(regions, columns=('role', 'original_index', 'region', 'joint_token', 'category')).to_csv(
            out, index=False, sep='\t')
    checkpoint = torch.tensor([[80 + row, -row, row] for row in range(12)], dtype=torch.float32)
    checkpoint[6:] = torch.tensor([[0, 1, 0], [8, 0, 3], [1, 1, 7], [8, 0, 1], [0, 0, 9], [-6, 1, 6]])
    torch.save({'ccre_emb.weight': checkpoint, 'seq_emb.weight': checkpoint + 8}, root / 'model.pth')
    training = dict(vocabulary_kind='joint', model_state='posttrained', token_offset=6, n_features=6,
        architecture={'vocab_size': 12, 'ccre_offset': 6, 'emb_dim': 3})
    for role, species, taxonomy, assembly, count in (
            ('anchor', 'Homo sapiens', 9606, 'hg38', 3), ('partner', 'Danio rerio', 7955, 'danRer11', 5)):
        training[role] = dict(identity=dict(scientific_name=species, taxonomy_id=taxonomy), species=species,
                              assembly=assembly, n_features=count)
    record = dict(contract=pub.contract, profile=pub.profile, native_completion='succeeded',
                  arguments=dict(output_dir=str(root)), training=training, output_files=[])
    for name in pub.files(record):
        if not (root / name).exists():
            (root / name).write_text(name)
    record['files'] = file_closure(root / name for name in pub.files(record))
    manifest = root / 'manifest.json'
    pin = write(manifest, record)
    result = evo.execute(evo.EXTRACT, dict(trained_model_path=str(manifest), trained_model_sha256=pin,
                                         output_dir=str(tmp_path / 'embeddings')), {'fixture': 'extract'})
    return checkpoint[6:].numpy(), result


def test_checkpoint_exact_rows_and_independent_native_landscape(tmp_path, joint):
    import anndata as ad
    import scanpy as sc
    pytest.importorskip('louvain')

    expected, upstream = joint
    root = tmp_path / 'embeddings'
    data = ad.read_h5ad(root / 'ccre-embeddings.h5ad')
    assert data.X is None and data.uns['entity_type'] == 'ccre_token'
    assert data.obs_names.tolist() == [str(token) for token in range(6, 12)]
    np.testing.assert_array_equal(data.obsm[evo.REPRESENTATION], expected)
    assert upstream['summary']['category_counts'] == dict(shared=1, anchor_specific=2, partner_specific=3)
    assert upstream['summary']['original_members'] == 8
    args = dict(embeddings_path=upstream['manifest_path'], embeddings_sha256=upstream['manifest_sha256'],
                output_dir=str(tmp_path / 'landscape'), n_neighbors=3)
    result = evo.execute(evo.LANDSCAPE, args, {'fixture': 'landscape'})
    evo.OWNERS[evo.LANDSCAPE].verify_result(args, result)
    observed = ad.read_h5ad(tmp_path / 'landscape/ccre-landscape.h5ad')
    sc.pp.neighbors(data, n_neighbors=3, use_rep=evo.REPRESENTATION, metric='euclidean', random_state=0)
    sc.tl.louvain(data, resolution=1.0, random_state=0, flavor='vtraag')
    sc.tl.umap(data, n_components=2, random_state=0)
    np.testing.assert_array_equal(observed.obs.louvain, data.obs.louvain)
    np.testing.assert_allclose(observed.obsm['X_umap'], data.obsm['X_umap'], atol=1e-6)
    assert (observed.obsp['connectivities'] != data.obsp['connectivities']).nnz == 0
    assert sum(x['category_counts']['shared'] for x in result['summary']['clusters']) == 1


@BEDTOOLS
def test_promoter_strands_all_members_and_denominators(tmp_path, joint):
    import anndata as ad
    pytest.importorskip('louvain')
    _, upstream = joint
    library = ScientificResourceLibrary(tmp_path / 'library')
    annotations = (
        ('Homo sapiens', 'hg38', '1\tfixture\ttranscript\t5\t10\t.\t+\t.\tgene_id "A"; transcript_id "TA";\n'),
        ('Danio rerio', 'danRer11', 'chr1\tfixture\tgene\t17\t25\t.\t-\t.\tID=gene:B;Name=Bgene\n'
         'chr1\tfixture\tmRNA\t17\t25\t.\t-\t.\tID=transcript:TB;Parent=gene:B\n'),
    )
    ids = []
    for species, assembly, contents in annotations:
        path = tmp_path / (assembly + '.gtf')
        path.write_text(contents)
        pin, = file_closure([path])
        ids.append(library.install('gene_annotation', dict(species=species, assembly=assembly,
            file={key: pin[key] for key in ('path', 'sha256')}),
            label=assembly, version='fixture', provenance='controlled input', usage='test')['id'])
    args = dict(embeddings_path=upstream['manifest_path'], embeddings_sha256=upstream['manifest_sha256'],
                output_dir=str(tmp_path / 'promoters'), n_neighbors=3, promoter_analysis=True,
                anchor_annotation_id=ids[0], partner_annotation_id=ids[1])
    with scientific_resource_scope(library):
        result = evo.execute(evo.LANDSCAPE, args, {'fixture': 'promoter'})
    hits = pd.read_csv(tmp_path / 'promoters/promoter-hits.tsv.gz', sep='\t')
    assert set(hits.original_index) == {1} and set(hits.role) == {'partner'}
    assert set(hits.gene_id) == {'B'} and set(hits.tss) == {24}
    assert set(hits.promoter_start) == {25} and set(hits.promoter_end) == {2525}
    one, = [row for row in result['summary']['clusters'] if row['shared_tokens']]
    assert one['promoter_shared_tokens'] == 1 and one['fraction_of_shared'] == 1
    assert one['fraction_of_all'] == 1 / one['tokens']
    for row in result['summary']['clusters']:
        if not row['shared_tokens']:
            assert row['fraction_of_shared'] is None and row['fraction_of_all'] == 0
    data = ad.read_h5ad(tmp_path / 'promoters/ccre-landscape.h5ad')
    assert data.obs.index[data.obs.promoter_proximal_shared].tolist() == ['6']


@BEDTOOLS
def test_nearest_tss_coordinate_and_ties(tmp_path):
    members = pd.DataFrame({'region': ['chr1:18-22', 'chr1:1-3', 'chr2:5-9']})
    anno = tmp_path / 'annotation.gtf'
    anno.write_text('1\ta\ttranscript\t16\t30\t.\t+\t.\tgene_id "ENSG0001.2"; transcript_id "T1";\n'
                    '1\ta\ttranscript\t4\t26\t.\t-\t.\tgene_id "ENSG0002"; transcript_id "T2";\n')
    hits = list(ccre_annotations.annotate_members(members, anno, tmp_path, promoter=False))
    points = {(row[0], row[5], row[10]) for row in hits}
    assert points == {(0, 'ENSG0001.2', 5), (0, 'ENSG0002', 5), (1, 'ENSG0001.2', 13)}
    promoters = list(ccre_annotations.annotate_members(members, anno, tmp_path, promoter=True))
    assert [(row[0], row[5], row[3:5]) for row in promoters] == [(1, 'ENSG0001.2', (0, 15))]


def test_faiss_top_k_matches_direct_cosine_and_seeded_random():
    pytest.importorskip('faiss')
    values = np.array([[2, 1, 7], [7, -3, 1], [1, 2, 3], [2, 0, -2], [1, -3, 8]], dtype='float32')
    query, candidates = np.array([3, 4]), np.array([0, 1, 2])
    _, (best, scores), (random, random_scores) = next(ccre_pairs.pair_batches(values, query, candidates,
        5, np.random.default_rng(0)))
    normalized = values / np.linalg.norm(values, axis=1, keepdims=True)
    direct = normalized[query] @ normalized[candidates].T
    np.testing.assert_array_equal(best, np.argsort(-direct, axis=1))
    np.testing.assert_allclose(scores, np.take_along_axis(direct, best, 1), atol=1e-6)
    np.testing.assert_allclose(random_scores, np.take_along_axis(direct, random, 1), atol=1e-6)
    assert all(len(set(row)) == 3 for row in random)
    _, _, (second, _) = next(ccre_pairs.pair_batches(values, query, candidates, 5, np.random.default_rng(0)))
    np.testing.assert_array_equal(random, second)
    assert not list(ccre_pairs.pair_batches(values, query, np.array([], dtype=int), 5, np.random.default_rng(0)))


def test_relationship_registration_namespace_maps_and_native_fisher(tmp_path):
    from scipy.stats import fisher_exact

    path = tmp_path / 'relationships.tsv'
    path.write_text('# species_a=Homo sapiens\n# namespace_a=ensembl_gene\n'
        '# species_b=Danio rerio\n# namespace_b=annotation_gene\n# version=r1\n# source=fixture\n'
        'gene_a\tgene_b\trecord_type\nA\tB\trelationship\nA\tC\trelationship\n'
        'D\tC\trelationship\ncustom1\tA\tmap_a\n')
    resource = gene_relationships.descriptor(path)
    catalog = ScientificResourceLibrary(tmp_path / 'library')
    chosen = catalog.install('gene_relationship', resource, label='h-f r1', version='r1',
                             provenance='fixture', usage='test', own_files=True)
    loaded, pairs, maps = gene_relationships.read(catalog.check(chosen)['file']['path'])
    assert loaded['version'] == 'r1' and len(pairs) == 3
    left = ccre_pairs._gene_sets({1: [{'gene_id': 'custom1', 'ensembl_gene_id': ''}],
        2: [{'gene_id': 'unavailable', 'ensembl_gene_id': ''}]}, 'ensembl_gene', maps['a'])
    right = ccre_pairs._gene_sets({3: [{'gene_id': 'B'}, {'gene_id': 'C'}], 4: [{'gene_id': 'other'}]},
                                 'annotation_gene', maps['b'])
    assert ccre_pairs.relationship_evidence(left[1], right[3], pairs, 'anchor') == ('supported', (('A', 'B'), ('A', 'C')))
    assert ccre_pairs.relationship_evidence(right[3], left[1], pairs, 'partner') == ('supported', (('B', 'A'), ('C', 'A')))
    assert ccre_pairs.relationship_evidence(left[2], right[3], pairs, 'anchor')[0] == 'unresolved'
    assert ccre_pairs.relationship_evidence(left[1], right[4], pairs, 'anchor')[0] == 'no_recorded_relationship'
    embedding = Counter(supported=9, no_recorded_relationship=5, unresolved=10)
    random = Counter(supported=2, no_recorded_relationship=16, unresolved=6)
    result = ccre_pairs.fisher(embedding, random)
    exact = fisher_exact([[9, 5], [2, 16]], alternative='greater')
    assert result['denominators'] == [14, 18]
    assert result['odds_ratio'] == exact.statistic and result['p_value'] == exact.pvalue
    assert ccre_pairs.fisher(Counter(), Counter())['odds_ratio'] is None


def test_homology_request_admits_a_grounded_scientific_choice():
    from agent.application.turn_decisions import ScalarChoiceArgument, admit_scientific_argument
    from agent.orchestration import build_default_tool_registry

    registry = build_default_tool_registry()
    argument = registry.get(evo.MACRO).optional_arguments['homology_analysis']
    assert argument.choices == ('include', 'omit')
    utterance = 'Compare nearest-gene homology against random candidate pairs.'
    literal = 'nearest-gene homology'
    start = utterance.index(literal)
    choice = ScalarChoiceArgument(evo.MACRO, 'homology_analysis', literal, start, start + len(literal), 'include')
    assert admit_scientific_argument(choice, utterance, argument) == 'include'


def test_refine_categorical_landscape_and_recompute_union_top_k(tmp_path, joint, monkeypatch):
    import anndata as ad
    from scipy.sparse import csr_matrix
    from agent.tools.analysis import ccre_refinement
    from agent.tools.analysis.cluster_mapping import identity, regroup

    vectors, extracted = joint

    def fixed_groups(data, _options):
        data.obs['louvain'] = pd.Categorical(['C', 'A', 'B', 'B', 'A', 'D'])
        data.obsp['connectivities'] = csr_matrix(np.eye(6, k=1) + np.eye(6, k=-1))
        data.obsp['distances'] = data.obsp['connectivities'].copy()
        data.obsm['X_umap'] = np.arange(12).reshape(6, 2)
        return {'fixture': 'explicit group assignments'}

    monkeypatch.setattr(evo, 'native_landscape', fixed_groups)

    def run(tool, source, name, **options):
        prefix = evo.PARENT[tool]
        args = {prefix + '_path': source['manifest_path'], prefix + '_sha256': source['manifest_sha256'],
                'output_dir': str(tmp_path / name), **options}
        result = evo.execute(tool, args, {'fixture': name})
        evo.OWNERS[tool].verify_result(args, result)
        return result

    def data(name):
        return ad.read_h5ad(tmp_path / name / 'ccre-landscape.h5ad')

    landscape = run(evo.LANDSCAPE, extracted, 'landscape')
    original = data('landscape')
    evidence = ccre_refinement.evidence(landscape['manifest_path'], landscape['manifest_sha256'])
    pair = next(row for row in evidence['pairs'] if row['groups'] == ['A', 'B'])
    a, b = vectors[[1, 4]].mean(0), vectors[[2, 3]].mean(0)
    np.testing.assert_allclose(pair['centroid_cosine'], a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    assert pair['graph_weight'] == 2 and pair['normalized_graph_weight'] == .5
    proposed = {'A': 'AB', 'B': 'AB', 'C': 'CD', 'D': 'CD'}
    proposal = dict(mapping=proposed, evidence=evidence, reasons=[])
    accepted = run(evo.MERGE, landscape, 'accepted', mapping=proposed, proposal=proposal)
    edited_map = {'A': 'AB', 'B': 'AB', 'C': 'C', 'D': 'CD'}
    edited = run(evo.MERGE, landscape, 'edited', mapping=edited_map, proposal=proposal)
    final_map = {'AB': 'combined', 'C': 'C', 'CD': 'combined'}
    final = run(evo.MERGE, edited, 'final', mapping=final_map)
    assert accepted['summary']['proposal_edited'] is False
    assert edited['summary']['proposal_edited'] is True
    for name, result, mapping, source in (
            ('accepted', accepted, proposed, original), ('edited', edited, edited_map, original),
            ('final', final, final_map, data('edited'))):
        observed = data(name)
        summary = result['summary']
        expected = regroup(source.obs[summary['source_grouping_field']], mapping)
        np.testing.assert_array_equal(observed.obs[summary['grouping_field']], expected)
        pd.testing.assert_frame_equal(original.obs, observed.obs[original.obs.columns])
        np.testing.assert_array_equal(original.obsm['X_umap'], observed.obsm['X_umap'])
        for graph in original.obsp:
            assert (original.obsp[graph] != observed.obsp[graph]).nnz == 0
        assert sum(row['tokens'] for row in summary['clusters']) == 6
        assert sum(summary['member_counts'].values()) == 8
        assert sum(row['category_counts']['shared'] for row in summary['clusters']) == 1
    assert 'ccre_refined_1' in data('final').obs
    assert identity({'A': 'A', 'B': 'B'})
    with pytest.raises(ValueError, match='already identical'):
        run(evo.MERGE, landscape, 'identity', mapping={key: key for key in proposed})

    prior = run(evo.MACRO, landscape, 'prior-pairs', clusters=['A', 'B'], k=1)
    post = run(evo.MACRO, final, 'new-pairs', clusters=['combined'], k=1)
    assert prior['summary']['comparisons'][0]['candidate_tokens'] == 1
    assert post['summary']['comparisons'][0]['candidate_tokens'] == 3
    pairs = pd.read_csv(tmp_path / 'new-pairs/candidate-pairs.tsv.gz', sep='\t')
    prior_pairs = pd.read_csv(tmp_path / 'prior-pairs/candidate-pairs.tsv.gz', sep='\t')
    partner = [9, 10, 11]
    normalized = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    scores = normalized[[1, 2]] @ normalized[np.array(partner) - 6].T
    assert pairs.set_index('query_joint_token')['candidate_joint_token'].to_dict() == dict(
        zip([7, 8], np.asarray(partner)[scores.argmax(1)], strict=True))
    assert not pairs['candidate_joint_token'].equals(prior_pairs['candidate_joint_token'])


def test_confirmed_clusters_have_existing_parameter_and_presentation_contracts():
    from agent.application.cluster_refinement import PREFIX, STEP, defer_bound_pairing
    from agent.application.interactive_schemas import PresentedResponse
    from agent.application.structured_parameters import declarations
    from agent.orchestration.registry import build_default_tool_registry
    from agent.schemas import AgentPlan, PlanStep, StepOutputRef

    mapping = {'0': 'Mixed', '1': 'Mixed'}
    registry = build_default_tool_registry()
    assert declarations([dict(tool=evo.MERGE, step_id=STEP, argument='mapping', value=mapping)],
                        registry)[0].value == mapping
    merge = PlanStep(STEP, evo.MERGE, dict(mapping=mapping, proposal={'mapping': mapping},
        landscape_path='/landscape/manifest.json', landscape_sha256='a' * 64, output_dir='/refined'))
    registry.validate_arguments(evo.MERGE, merge.arguments)
    proposal = dict(mapping=mapping, reasons=[], handle=PREFIX + 'a' * 64, generation=1,
                    grouping_field='louvain', revision_id='b' * 64, base_revision_id='b' * 64, evidence={})
    outcome = PresentedResponse('answer', 'answered', 'Review', cluster_refinement=proposal)
    assert PresentedResponse.from_dict(outcome.to_dict()) == outcome
    landscape = PlanStep('landscape', evo.LANDSCAPE, {})
    pairing = PlanStep('pairing', evo.MACRO, dict(clusters='all', k=2, output_dir='/old',
        landscape_path=StepOutputRef('landscape', 'manifest_path'),
        landscape_sha256=StepOutputRef('landscape', 'manifest_sha256')), ('landscape',))
    plan = AgentPlan('prepared', 'request', 'compiler', (landscape, pairing))
    admitted, ready = defer_bound_pairing({'tool': evo.LANDSCAPE, 'delivery': ['cluster_refinement']}, plan)
    assert ready.steps == (landscape,)
    assert admitted['cluster_followup']['options'] == dict(clusters='all', k=2)
    assert defer_bound_pairing({'tool': evo.LANDSCAPE}, plan)[1] == plan
    from agent.application.preparation_state import question_text
    question = dict(argument='clusters', applicability=dict(multiple_selection=[{'value': 'Mixed'}],
                                                           grouping_field='ccre_refined_2'))
    assert question_text(question).startswith('Select one or more refined groups.')


def test_grouping_figure_palette_retains_exact_memberships():
    from agent.tools.analysis.ccre_figures import grouping_colors

    obs = pd.DataFrame({'louvain': pd.Categorical(['1', '1', '2', '3', '4', '5', '6']),
                        'refined': pd.Categorical(['1', '1', '2', '2', '4', 'New', 'New'])})
    original, refined = grouping_colors(obs, 'refined')
    assert refined['1'] == original['1'] and refined['4'] == original['4']
    assert refined['2'] not in original.values() and refined['New'] not in original.values()
    assert len(set(refined.values())) == len(refined)
    assert grouping_colors(obs, 'louvain') == (original, original)


def test_refinement_confirmation_uses_the_session_ui_locale():
    from agent.application.cluster_refinement import _confirmation_text

    assert _confirmation_text('ja-JP', applied=True, paired=True, before=8, after=5) == (
        '確認済みのグループ分けを公開しました（8 → 5 グループ）。macro-cCRE ペアも公開しました。')
    assert _confirmation_text('en', applied=False, paired=False, before=8, after=8) == (
        'Retained the selected grouping (8 groups).')
    assert _confirmation_text('zh-CN', applied=True, paired=False, before=8, after=5) == (
        '已发布确认的分组（8 → 5 组）。')


def test_attached_joint_parameters_and_members_without_training(tmp_path, joint):
    import anndata as ad
    from agent.tools._file_identity import file_sha256
    expected, _ = joint
    source = tmp_path/'model'
    config = tmp_path/'species.json'
    write(config,dict(anchor=dict(species='human',assembly='hg38'),partner=dict(species='zebrafish',assembly='danRer11'),
                      ccre_offset=6))
    members = pd.read_csv(source/'joint-members.tsv.gz',sep='\t')
    files = dict(weights=source/'model.pth', joint_members=source/'joint-members.tsv.gz',model_config=config)
    for role,key in [('anchor','anchor_vocabulary'),('partner','model_vocabulary')]:
        regions = members[members.role==role].sort_values('original_index').region
        files[key] = tmp_path/(role+'.bed')
        regions.str.split('[:-]',expand=True).to_csv(files[key],sep='\t',header=False,index=False)
    args = dict(output_dir=str(tmp_path/'attached'))
    for key, path in files.items():
        args[key+'_path'] = str(path)
        args[key+'_sha256'] = file_sha256(path)
    result = evo.execute(evo.EXTRACT,args,{'fixture':'attached'})
    evo.OWNERS[evo.EXTRACT].verify_result(args,result)
    data = ad.read_h5ad(tmp_path/'attached/ccre-embeddings.h5ad')
    np.testing.assert_array_equal(data.obsm[evo.REPRESENTATION],expected)
    assert 'model_manifest_sha256' not in data.uns
