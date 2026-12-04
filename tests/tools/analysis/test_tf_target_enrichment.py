import csv
import json
from zipfile import ZipFile

import pytest

from agent.orchestration.registry import build_default_tool_registry
from agent.tools._file_identity import file_sha256
from agent.tools.analysis import metascape_results as native, msbio, tf_target_enrichment as owner, tf_target_inputs as inputs


def archive(path, *, member='Fine tuned', include_detail=True):
    with ZipFile(path, 'w') as report:
        report.writestr('/'.join(native.QC_TABLE),
            f'GO,Description,CategoryID,_MEMBER_Zero shot,_MEMBER_{member},_LogP_Zero shot,_LogP_{member},LogP,Log(q-value)\n'
            'ID1,Shared display name,16,1,0,-4.57,0,-4.57,-2\n'
            'ID2,Shared display name,16,1,1,-3.44,-4.14,-4.14,-2\n')
        if include_detail:
            report.writestr('/'.join(native.ALL_LISTS_TABLE),
                'GO,Description,CategoryID,GeneList,LogP,Log(q-value),GeneID,Hits,#GeneInGOAndHitList\n'
                'ID2,Shared display name,16,Fine tuned,-4.14,-3,7157,TP53,1\n')


def test_exact_lists_import_missing_native_cells_and_replot(tmp_path):
    tool = build_default_tool_registry().get(owner.TOOL)
    assert tool.native_functions is None
    assert any('variant_candidate_genes.v1' in port.accepted_upstream_types
               for port in tool.semantic_planning.consumer_ports)
    gene_sets = {'Zero shot': ['BRCA1', 'TP53', 'TP53'], 'Fine tuned': ['TP53', 'ETS1']}
    prepared = owner._execute(dict(output_dir=str(tmp_path/'prepare'), gene_sets=gene_sets), None)
    assert prepared['status'] == 'prepared'
    assert (tmp_path/'prepare'/'metascape-input.csv').read_text() == 'Zero shot,Fine tuned\nBRCA1,TP53\nTP53,ETS1\nTP53,\n'
    supplied = tmp_path/'report.zip'
    archive(supplied)
    args = dict(output_dir=str(tmp_path/'import'), prepared_path=prepared['manifest_path'],
                prepared_sha256=prepared['manifest_sha256'], archive_path=str(supplied),
                archive_sha256=file_sha256(supplied), submitted_path=prepared['table_path'],
                submitted_sha256=prepared['table_sha256'])
    imported = owner._execute(args, None)
    assert imported['status'] == 'imported' and imported['n_reported'] == 3
    table = tmp_path/'import'/'tf-target-statistics.tsv'
    with table.open() as stream:
        terms = {(row['term_id'], row['list_name']): row for row in csv.DictReader(stream, delimiter='\t')}
    assert terms['ID1', 'Fine tuned']['status'] == 'not_reported'
    assert terms['ID1', 'Fine tuned']['log10_p'] == ''
    assert terms['ID2', 'Zero shot']['log10_q'] == ''
    assert terms['ID2', 'Fine tuned']['log10_q'] == '-3.0'
    assert terms['ID2', 'Fine tuned']['target_gene_ids'] == '7157'
    assert (tmp_path/'import'/'native-results.zip').read_bytes() == supplied.read_bytes()
    supplied.unlink()
    replot = tmp_path/'figure-only'
    result = owner._execute(dict(args, output_dir=str(replot), plot_source_path=imported['manifest_path'],
                                plot_source_sha256=imported['manifest_sha256'], top_terms=1), None)
    assert result['n_reported'] == 3
    assert (replot/'tf-target-statistics.tsv').read_bytes() == table.read_bytes()
    assert (replot/'tf-targets.png').read_bytes() != (tmp_path/'import'/'tf-targets.png').read_bytes()


def test_submission_rejects_changed_gene_list_and_custom_background(tmp_path):
    prepared = inputs.gene_lists(dict(gene_sets={'Zero shot': ['BRCA1', 'TP53']}))
    path = tmp_path/'submitted.csv'
    path.write_text('Zero shot\nBRCA1\nMYC\n')
    with pytest.raises(ValueError, match='differ from the prepared'):
        inputs.check_submission(path, prepared)
    path.write_text('Zero shot,_BACKGROUND\nBRCA1,TP53\nTP53,TP53\n')
    with pytest.raises(ValueError, match='no custom background'):
        inputs.check_submission(path, prepared)


def test_archive_requires_native_term_identity_and_exact_list_membership(tmp_path):
    path = tmp_path/'report.zip'
    archive(path, member='Other')
    with pytest.raises(ValueError, match='membership columns differ'):
        native.read_archive(path, {'Zero shot': {}, 'Fine tuned': {}})
    archive(path)
    with pytest.raises(ValueError, match='no verifiable'):
        with ZipFile(path, 'w') as report:
            report.writestr('/'.join(native.ALL_LISTS_TABLE), 'GO,Description,CategoryID,GeneList,LogP\nBRCA1,TRRUST,34,Study,-3\n')
        native.read_archive(path, {'Study': {}})


def test_real_contract_candidate_projection_keeps_non_tier1_and_unevaluated_identity(tmp_path):
    from agent.tools.analysis import variant_prioritization as upstream
    root = tmp_path/'parent'
    root.mkdir()
    candidates = root/'candidate-genes.tsv'
    candidates.write_text('result\tpopulation\tselection_cancer\tgene_id\tgene_name\tis_tier1\tn_high_impact_mutations\n'
                          'A\tKIRC\t\tENSG1\tTP53\tTrue\t1\n'
                          'A\tKIRC\t\tENSG2\tTP53\tFalse\t2\n'
                          'B\tKIRC\t\tENSG3\tMYC\tFalse\t2\n')
    for name in ('prioritization.tsv.gz', 'comparisons.json', 'driver-tests.tsv', 'driver-membership.tsv'):
        (root/name).touch()
    source = upstream.OWNERS[upstream.ENRICHMENT]
    models = {label: dict(model=model, model_state=state, scoring_manifest_sha256=label*64, species='human')
              for label, model, state in [('A', 'EpiZoo', 'pretrained'), ('B', 'EpiZooCancer', 'fine-tuned')]}
    pops = [dict(result=label, population=pop, selection_cancer=None) for label, pop in
            [('A', 'KIRC'), ('B', 'KIRC'), ('B', 'Other')]]
    published = source.publish(root, dict(output_dir=str(root)), None, 0, [], dict(summary=dict(populations=pops)), dict(models=models))
    bound = dict(tool=source.TOOL, manifest_sha256=published['manifest_sha256'], table_sha256=published['genes_sha256'])
    args = dict(output_dir=str(tmp_path/'prepare'), candidates_path=str(candidates), candidate_bindings={'candidates': bound})
    owner._execute(args, None)
    lists = json.loads((tmp_path/'prepare'/'gene-lists.json').read_text())
    assert lists['lists']['List1']['genes'] == ['TP53']
    assert lists['lists']['List1']['source']['model_state'] == 'pretrained'
    assert lists['lists']['List3']['genes'] == ['MYC']
    assert lists['lists']['List3']['source']['model_state'] == 'fine-tuned'
    assert [(entry['source']['result'], entry['source']['population'], entry['status'])
            for entry in lists['unavailable']] == [
                ('A', 'Other', 'not_evaluated'), ('B', 'Other', 'no_assigned_candidate_genes')]
    assert len(lists['lists']['List1']['members']) == 2
    candidates.write_text('tampered')
    with pytest.raises(ValueError, match='Content identity mismatch'):
        owner._execute(dict(args, output_dir=str(tmp_path/'tampered')), None)


def test_single_list_preserves_reported_memberships_and_explicit_p_value(tmp_path):
    source = tmp_path/'input.tsv'
    source.write_text('gene_id\tgroup\nTP53\tStudy\nBRCA1\tStudy\n')
    submitted = tmp_path/'submitted.csv'
    submitted.write_text('Study\nTP53\nBRCA1\n')
    archive_path = tmp_path/'results.zip'
    with ZipFile(archive_path, 'w') as report:
        report.writestr('/'.join(native.QC_TABLE),
            'GO,Description,CategoryID,_MEMBER_Study,_LogP_Study,Log(q-value),P-value,Enrichment,GeneID,Hits,#GeneInGOAndHitList\n'
            'TF1,Reported TF target,16,1,-400,-399.5,1e-400,4.2,7157,TP53,1\n')
    out = tmp_path/'published'
    result = owner._execute(dict(output_dir=str(out), study_path=str(source), study_sha256=file_sha256(source),
        group_column='group', archive_path=str(archive_path), archive_sha256=file_sha256(archive_path),
        submitted_path=str(submitted), submitted_sha256=file_sha256(submitted)), None)
    assert result['n_lists'] == result['n_reported'] == 1
    with (out/'tf-target-statistics.tsv').open() as stream:
        row, = list(csv.DictReader(stream, delimiter='\t'))
    assert row['p_value'] == '1e-400' and row['log10_q'] == '-399.5'
    from types import SimpleNamespace
    from agent.application.dialogue_evidence import DetailRequest, _detail
    step = SimpleNamespace(tool_name=owner.TOOL, result=result,
                           verification=SimpleNamespace(artifact_authority=None))
    _, term = _detail(None, step, DetailRequest('grouped_results', subject='TF1'))
    reported, = term.value['groups']
    assert (reported['list_name'], reported['status'], reported['p_value']) == ('Study', 'reported', '1e-400')
    assert term.artifact_sha256 == file_sha256(out/'tf-target-statistics.tsv')
    assert row['target_gene_ids'] == '7157' and row['overlap_count'] == '1'
    assert (out/'tf-targets.png').is_file()


def test_native_empty_completion_preserves_the_manual_archive_boundary(tmp_path):
    path = tmp_path/'report.zip'
    with ZipFile(path, 'w') as report:
        report.writestr('/'.join(native.ALL_LISTS_MEMBERSHIP), '_PATTERN_,_RANK_,GO,Description,GiniIndex\n')
    assert native.read_archive(path, {'Study': {}}, completed_native=True) == []
    with pytest.raises(ValueError, match='no verifiable'):
        native.read_archive(path, {'Study': {}})


@pytest.mark.parametrize(('members', 'error'), [
    ({}, 'missing Enrichment_GO/GO_membership.csv'),
    ({'AnalysisReport.html': '<html></html>'}, 'missing Enrichment_GO/GO_membership.csv'),
    ({'Enrichment_GO/GO_membership.csv': ''}, 'unmodified Metascape CSV'),
    ({'Enrichment_GO/GO_membership.csv': 'GO,Description\n'}, 'Invalid native MSBio'),
    ({'Enrichment_GO/GO_membership.csv': '_PATTERN_,_RANK_,GO,Description,GiniIndex\nM1,1,TF1,Term,0\n'},
     'membership columns differ'),
    ({'Enrichment_GO/GO_membership.csv': '_PATTERN_,_RANK_,GO,Description,GiniIndex\n',
      'Enrichment_GO/GO_AllLists.csv': 'CategoryID,GO,Description,LogP\n'}, 'incomplete or disagree'),
    ({'Enrichment_GO/GO_membership.csv': '_PATTERN_,_RANK_,GO,Description,GiniIndex\n',
      'Enrichment_QC/QC_GO_AllLists.csv': 'broken'}, 'incomplete or disagree'),
    ({'Enrichment_GO/GO_membership.csv': '_PATTERN_,_RANK_,GO,Description,GiniIndex,_MEMBER_Study,_LogP_Study\n'
                                        'M1,1,TF1,Term,0,1,-4\n'}, 'incomplete or disagree'),
])
def test_completed_native_rejects_incomplete_result_archives(tmp_path, members, error):
    path = tmp_path/'report.zip'
    with ZipFile(path, 'w') as report:
        for name, content in members.items():
            report.writestr(name, content)
    with pytest.raises(ValueError, match=error):
        native.read_archive(path, {'Study': {}}, completed_native=True)


def test_native_enrichment_options_override_only_requested_defaults():
    expected = dict(l_GO=True, S_go_category=[16], l_QC=True, S_qc_category=[16])
    assert msbio.native_options({}, {}) == {'enrichment': expected}
    settings = dict(min_overlap=9, min_enrichment=3.5, p_cutoff=0.0003)
    assert msbio.native_options(settings, {}) == {'enrichment': expected | settings}


def test_tf_download_descriptors_admit_native_and_imported_labels():
    from agent.application.interactive_schemas import ScientificArtifactHandle

    spec = build_default_tool_registry().get(owner.TOOL).scientific_delivery
    common = ['gene-lists.json', 'metascape-input.csv', 'native-results.zip',
              'tf-target-statistics.tsv', 'metascape-provenance.json']
    for status, reports, labels in (
            ('native_completed', common, ('Native MSBio output files', 'MSBio release, settings and source identities')),
            ('imported', common + ['original-submission.txt'], ('Original Metascape report archive',
                                                                'Metascape report, settings and source identities'))):
        manifest = dict(output_files=reports, result=dict(status=status, summary=dict(has_figure=False)))
        definitions = spec.file_definitions(manifest)
        for filename, label in zip(('native-results.zip', 'metascape-provenance.json'), labels):
            assert definitions[filename][0] == label
            handle = ScientificArtifactHandle('a'*64, spec.artifact_type, 'b'*64, 'revision', 'turn',
                                              1, filename, label)
            assert handle.label == label
