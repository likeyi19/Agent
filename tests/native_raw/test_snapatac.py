"""Native raw dispatch, scientific semantics and authority without production replay."""
import hashlib
import json
import os
from pathlib import Path

import anndata as ad
import pytest

from agent.tools.analysis.native_matrix import SNAPATAC2, NativeInvocationError
from agent.schemas.verification_authority import AuthorityError
from agent.tools._cancellation import cancellation_scope, ToolWorkCancelled


@pytest.fixture
def inputs(tmp_path):
    source = tmp_path/'source.data'
    source.write_text('# explicitly simulated; position/barcode order is arbitrary\n'
        'chr1\t4900\t5100\tB-1\t300\nchr1\t4940\t4960\tA-1\t2\nchr1\t4900\t5100\tA-1\t1\n'
        'chrM\t2\t20\tA-1\t1\n')
    sizes = tmp_path/'sizes'; sizes.write_text('chr1\t10000\nchr2\t100\nchrM\t50\n')
    peaks = tmp_path/'regions'; peaks.write_text('chr1\t4920\t5080\nchr1\t4890\t5110\nchr1\t5090\t5120\nchr2\t0\t10\n')
    annotation = tmp_path/'annotation.gtf'
    annotation.write_text('chr1\tfixture\ttranscript\t5001\t6000\t.\t+\t.\tgene_id "G"; transcript_id "T"; gene_name "G"; transcript_name "T"; transcript_type "protein_coding";\n')
    return dict(source=source, sizes=sizes, peaks=peaks, annotation=annotation, root=tmp_path)


@pytest.fixture
def native():
    if os.environ.get('RUN_RAW_NATIVE_QUALIFICATION') != '1':
        pytest.skip('Explicit native runtime qualification')
    assert os.environ.get('AGENT_SNAPATAC2_PYTHON'), 'Supply the isolated installed runtime'


def call(inputs, name, input_path=None, **kwargs):
    return SNAPATAC2.execute(dict(input_path=str(input_path or inputs['source']), output_dir=str(inputs['root']/('out-'+name.replace('.','-'))),
        function_name=name, **kwargs), 'test-execution')


def imported(inputs):
    return call(inputs, 'pp.import_fragments', chrom_sizes_path=str(inputs['sizes']),
        kwargs=dict(sorted_by_barcode=False, min_num_fragments=0), species='human', assembly='hg38')


def test_catalog_uses_one_native_owner_and_no_old_executable_registry():
    from agent.orchestration import build_default_tool_registry
    from agent.orchestration.semantic_compiler import build_semantic_compiler_contract
    registry = build_default_tool_registry(); catalog = registry.get('run_snapatac2').native_functions
    assert {'pp.make_fragment_file','pp.import_fragments','metrics.tsse','pp.filter_cells','pp.make_peak_matrix'} <= set(dict(catalog.functions))
    assert 'tl.spectral' in dict(catalog.functions)
    for name in ('prepare_scATAC_fragments','prepare_scATAC_bam_fragments','import_scATAC_fragments','compute_scATAC_qc','select_scATAC_cells','build_scATAC_cell_by_ccre','build_scATAC_cell_by_features'):
        assert not registry.contains(name)
        with pytest.raises(LookupError): registry.get(name)
    contract = build_semantic_compiler_contract(registry)
    assert any(rule.producer_tool_name == 'run_chromap' and rule.consumer_tool_name == 'run_snapatac2' for rule in contract.step_output_channels)


def test_raw_native_kwargs_are_forwarded_without_scientific_repair(inputs):
    for name, kwargs in [('pp.make_fragment_file',dict(min_mapq=-9,shift_left=17,shift_right=2)),
                         ('pp.filter_cells',dict(min_counts=-1,min_tsse=None)),
                         ('pp.make_peak_matrix',dict(counting_strategy='native-rejects-this'))]:
        args = dict(input_path=str(inputs['source']), output_dir=str(inputs['root']/'out'),function_name=name,kwargs=kwargs)
        assert SNAPATAC2.native_arguments(args) == kwargs


@pytest.mark.parametrize('kw', [dict(peak_file='/etc/passwd'),dict(tempdir='/etc'),dict(file='/etc/passwd'),dict(whitelist='/etc/passwd')])
def test_native_files_cannot_enter_through_kwargs(inputs, kw):
    with pytest.raises(ValueError): call(inputs,'pp.make_peak_matrix',kwargs=kw)


def test_source_and_resource_checksum_precede_native_execution(inputs, monkeypatch):
    monkeypatch.setattr(SNAPATAC2,'native',lambda *a: pytest.fail('Changed input reached native science'))
    with pytest.raises(AuthorityError,match='bytes changed'):
        call(inputs,'pp.import_fragments',input_sha256='0'*64,chrom_sizes_path=str(inputs['sizes']))
    with pytest.raises(AuthorityError,match='bytes changed'):
        call(inputs,'pp.import_fragments',chrom_sizes_path=str(inputs['sizes']),chrom_sizes_sha256='0'*64)


def test_native_default_and_explicit_declarations_do_not_require_legacy_profiles(inputs):
    from agent.application.raw_handoff import FragmentsDeclaration, BamDeclaration, requirements
    from agent.application.local_resources import RegisteredInputGroup
    d=FragmentsDeclaration(source='source.0',species='human',assembly='hg38')
    binding=RegisteredInputGroup((dict(resource_id='local-'+'a'*64,record_sha256='b'*64,source_path=str(inputs['source']),source_sha256='c'*64,input_type='attachment',label='simulated fragments'),),{},attachment_candidates=True)
    questions,_=requirements(binding,d,())
    assert not any('support' in q or 'library' in q or 'profile' in q for q in questions)


def test_unaccepted_old_receipt_cannot_gain_authority(inputs):
    from agent.tools.data.raw_history import accepted
    with pytest.raises(AuthorityError,match='existing accepted execution'):
        accepted('bam_fragment_production',inputs['source'],'0'*64)


def test_native_import_and_all_count_units(native, inputs):
    before=inputs['source'].read_bytes(); result=imported(inputs)
    raw=ad.read_h5ad(result['matrix_path'])
    assert list(raw.obs_names)==['A-1','B-1'] and raw.shape==(2,0)
    assert raw.obs.n_fragment.tolist()==[2,1]  # Mito excluded from native n_fragment.
    assert raw.obs.frac_dup.tolist()==pytest.approx([.25,299/300])
    assert result['parameters']['kwargs']==dict(sorted_by_barcode=False,min_num_fragments=0)
    for strategy,expected in [('fragment',[[2,2,1,0],[1,1,1,0]]),('insertion',[[2,4,1,0],[0,2,1,0]]),('paired-insertion',[[1,2,1,0],[0,1,1,0]])]:
        out=SNAPATAC2.execute(dict(input_path=result['matrix_path'],output_dir=str(inputs['root']/strategy),function_name='pp.make_peak_matrix',
            peaks_path=str(inputs['peaks']),kwargs=dict(counting_strategy=strategy)))
        matrix=ad.read_h5ad(out['matrix_path'])
        assert matrix.X.toarray().tolist()==expected
        assert list(matrix.obs_names)==list(raw.obs_names)
        assert matrix.var.start.tolist()==[4920,4890,5090,0] and matrix.var.end.tolist()==[5080,5110,5120,10]
        assert matrix.uns['species']=='human' and matrix.uns['assembly']=='hg38'
        assert 'fragment_paired' not in matrix.obsm  # Native matrix contains counts, not a duplicated fragment store.
    assert inputs['source'].read_bytes()==before


def test_native_errors_and_cancellation_publish_no_manifest(native,inputs):
    with pytest.raises(NativeInvocationError,match='barcode_tag'):
        call(inputs,'pp.make_fragment_file')
    assert not list(inputs['root'].rglob('manifest.json'))
    with cancellation_scope(lambda:True),pytest.raises(ToolWorkCancelled): imported(inputs)
    assert not list(inputs['root'].rglob('manifest.json'))
    assert not list(inputs['root'].rglob('.native-snapatac2-*'))


def test_native_qc_filtering_and_exact_source_preservation(native,inputs):
    result=imported(inputs); source=Path(result['matrix_path']); before=source.read_bytes()
    qc=call(inputs,'metrics.tsse',input_path=source,gene_anno_path=str(inputs['annotation']))
    native_qc=ad.read_h5ad(qc['matrix_path']); assert 'tsse' in native_qc.obs
    selected=call(inputs,'pp.filter_cells',input_path=qc['matrix_path'],kwargs=dict(min_counts=2,min_tsse=0))
    assert list(ad.read_h5ad(selected['matrix_path']).obs_names)==['A-1']
    assert selected['parameters']['effective_native_parameters']['min_tsse']==0
    assert source.read_bytes()==before


def test_single_end_import_storage_and_receipt_match_selected_contract(native,inputs):
    from agent.tools.analysis.peak_h5ad import scientific_properties
    kwargs=dict(is_paired=False,sorted_by_barcode=False,min_num_fragments=0,n_jobs=1)
    source=inputs['root']/'single-end.tsv'
    source.write_text('chr1\t4900\t4950\tB-1\t1\t+\nchr1\t4940\t4990\tA-1\t1\t-\n')
    result=call(inputs,'pp.import_fragments',input_path=source,chrom_sizes_path=str(inputs['sizes']),kwargs=kwargs)
    properties=SNAPATAC2.scientific_contract(dict(function_name='pp.import_fragments',kwargs=kwargs)).outputs['dataset']
    assert result['measurement']==properties['measurement']=='native_single_end_insertions'
    keys=('x','storage_kind','paired_fragments','obsm.fragment_single','obs.n_fragment','obs.tsse')
    assert scientific_properties(result['matrix_path'],keys)=={key:properties[key] for key in keys}


def test_native_recovery_is_read_only_and_bound_to_exact_execution(native,inputs,monkeypatch):
    result=imported(inputs)
    args=dict(input_path=str(inputs['source']),output_dir=str(inputs['root']/'out-pp-import_fragments'),function_name='pp.import_fragments',
        chrom_sizes_path=str(inputs['sizes']),kwargs=dict(sorted_by_barcode=False,min_num_fragments=0),species='human',assembly='hg38')
    monkeypatch.setattr(SNAPATAC2,'native',lambda *a:pytest.fail('Recovery repeated native science'))
    assert SNAPATAC2.recover(args,'test-execution')==result
    with pytest.raises(AuthorityError): SNAPATAC2.recover(args,'unrelated-execution')
    Path(result['matrix_path']).write_bytes(b'corrupt')
    with pytest.raises(AuthorityError): SNAPATAC2.recover(args,'test-execution')


def test_chromap_presence_switches_cannot_silently_become_defaults():
    from agent.tools.data.chromap_native import cli_arguments
    assert cli_arguments({'MAPQ-threshold':-9,'Tn5-shift':True})==['--MAPQ-threshold','-9','--Tn5-shift']
    for value in (False,None,0):
        with pytest.raises(ValueError,match='presence-only'):
            cli_arguments({'preset':'atac','Tn5-shift':value})
    with pytest.raises(ValueError,match='requires one'):
        cli_arguments({'preset':None})


def test_native_h5ad_handoff_cannot_follow_unbound_external_storage(inputs,monkeypatch):
    import h5py
    import pandas as pd
    path=inputs['root']/'linked.h5ad'
    ad.AnnData(obs=pd.DataFrame(index=['A'])).write_h5ad(path)
    with h5py.File(path,'a') as handle:
        handle['obsm']['unbound']=h5py.ExternalLink('/unoffered/reference.h5','/fragments')
    monkeypatch.setattr(SNAPATAC2,'native',lambda *a:pytest.fail('Unsafe storage reached native code'))
    with pytest.raises(ValueError,match='Indirect'):
        call(inputs,'pp.filter_cells',input_path=path)


def test_native_tiles_and_explicit_ordmag_keep_independent_returns(native, inputs):
    import numpy as np
    source = imported(inputs)
    before = Path(source['matrix_path']).read_bytes()
    tiles = call(inputs, 'pp.add_tile_matrix', input_path=source['matrix_path'])
    output = ad.read_h5ad(tiles['matrix_path'])
    assert output.n_obs == 2 and output.n_vars > 0
    assert tiles['measurement'] == 'paired_insertion_counts'
    assert tiles['parameters']['effective_native_parameters']['bin_size'] == 500
    called = call(inputs, 'pp.call_cells', input_path=source['matrix_path'],
        kwargs=dict(use_rep='n_fragment', inplace=False))
    retained = ad.read_h5ad(called['matrix_path'])
    assert retained.obs_names.tolist() == ['A-1','B-1']
    assert called['result_slots'] == ['uns.agent_native_return']
    indices = retained.uns['agent_native_return']
    assert np.asarray(indices).dtype.kind in 'iu'
    assert called['parameters']['population']['applied'] is False
    assert Path(source['matrix_path']).read_bytes() == before


def test_native_ordmag_accepts_ordered_json_vector(native,inputs):
    source=imported(inputs)
    result=call(inputs,'pp.call_cells',input_path=source['matrix_path'],
        kwargs=dict(use_rep=[2,1],inplace=False))
    assert result['parameters']['effective_native_parameters']['use_rep']==[2,1]
    assert result['result_slots']==['uns.agent_native_return']


@pytest.mark.parametrize('source_kind', ['list', 'named_table'])
def test_native_peak_matrix_accepts_explicit_regions(native,inputs,source_kind):
    source=imported(inputs)
    path = source['matrix_path']
    regions = ['chr1:4900-5100']
    if source_kind == 'named_table':
        import shutil
        import h5py
        import pandas as pd
        from anndata.io import write_elem

        path = str(inputs['root'] / 'named-regions.h5ad')
        shutil.copyfile(source['matrix_path'], path)
        with h5py.File(path, 'r+') as handle:
            write_elem(handle['uns'], 'requested_regions', pd.DataFrame({'region': regions}))
        regions = 'requested_regions'
    result=call(inputs,'pp.make_peak_matrix',input_path=path,kwargs=dict(use_rep=regions))
    assert result['n_features']==1
    assert result['measurement']=='paired_insertion_counts'


def test_query_fragment_counts_use_native_in_memory_return(native, inputs, monkeypatch):
    from agent.tools.data.model_ccre_matrix import measured_input
    from agent.tools._file_identity import file_sha256
    import numpy as np
    source = Path(imported(inputs)['matrix_path'])
    bed = inputs['peaks']
    # Inspect the private native stage before the preparation owner removes it.
    dispatch = SNAPATAC2.native
    workspaces = []

    def inspect_stage(args, stage, matrix, **kwargs):
        workspaces.append(stage.parent)
        assert stage.parent.stat().st_mode & 0o077 == 0
        if len(workspaces) == 2:
            try:
                return dispatch(args, stage, matrix, fragment_rows=[999])
            finally:
                assert (stage.parent/'native-failure.log').is_file()
        result = dispatch(args, stage, matrix, **kwargs)
        assert (stage.parent/'native.log').is_file()
        assert not list(stage.parent.rglob('*.h5ad'))
        return result

    monkeypatch.setattr(SNAPATAC2, 'native', inspect_stage)
    def count():
        return measured_input(source, file_sha256(source),
            dict(path=str(bed),sha256=file_sha256(bed)), context=None,
            assembly='hg38',reference_assembly='hg38')

    matrix, route, parent, pin = count()
    with pytest.raises(NativeInvocationError):
        count()
    assert workspaces[0] != workspaces[1] and not any(path.exists() for path in workspaces)
    assert route=='fragment_overlap_counts' and parent==str(source) and pin==file_sha256(source)
    assert list(matrix.obs_names)==['A-1','B-1']
    np.testing.assert_array_equal(matrix.X.toarray(), [[2,2,1,0],[1,1,1,0]])
