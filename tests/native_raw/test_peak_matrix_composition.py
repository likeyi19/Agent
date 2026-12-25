"""Current native peak handoffs; no retired raw producer or counting execution."""
from pathlib import Path
import os

import anndata as ad
import pytest

from agent.orchestration.registry import build_default_tool_registry
from agent.tools.analysis import macs3


def test_peak_matrix_keeps_direct_bed_requests_and_accepts_native_caller_regions():
    registry=build_default_tool_registry()
    from agent.orchestration.semantic_compiler import OutputBinding
    def bind(producer, consumer, target):
        port = registry.get(consumer).input_ports[target]
        output = next(o for o in registry.get(producer).semantic_planning.producer_ports if port.accepts_output(o))
        return OutputBinding.resolve(output, port)
    forward = bind('run_snapatac2', 'call_scATAC_peaks', 'dataset')
    back = bind('call_scATAC_peaks', 'run_snapatac2', 'peaks')
    assert [(m.output_key,m.argument_name) for m in forward.members]==[('matrix_path','input_path')]
    assert [(m.output_key,m.argument_name) for m in back.members]==[('peaks_path','peaks_path'),('peaks_sha256','peaks_sha256')]
    # Library components and uploaded BEDs already use these same request rules.
    native=registry.get('run_snapatac2');port=next(p for p in native.semantic_planning.consumer_ports if p.name=='peaks')
    assert port.request_sources[0].selector=='peaks_path'
    assert {m.input_name for m in port.request_sources[0].members}=={'peaks_path','peaks_sha256'}
    assert not port.required
    assert not any(registry.contains(n) for n in ('build_scATAC_cell_by_features','import_scATAC_fragments'))
    peak_inputs=registry.get('call_scATAC_peaks').required_arguments
    assert 'input_path' in peak_inputs and 'fragments_manifest_path' not in peak_inputs


def test_native_peak_source_change_is_rejected_before_export(tmp_path,monkeypatch):
    source=tmp_path/'source.h5ad';source.write_bytes(b'changed')
    from agent.tools.analysis import native_callable
    monkeypatch.setattr(native_callable,'executable',lambda *a:pytest.fail('Changed source reached native export'))
    with pytest.raises(Exception,match='changed'):
        macs3.prepare_fragments(dict(input_path=str(source),input_sha256='0'*64),tmp_path)


@pytest.mark.parametrize('alias', ['hs', 'mm'])
def test_genome_size_recommendation_is_source_scoped_and_yields_to_explicit_values(tmp_path, alias):
    from hashlib import sha256
    from agent.orchestration.scientific_inputs import OperationPreparationContext, ScientificInputRequired
    from agent.schemas import StepOutputRef

    registry = build_default_tool_registry()
    tool = registry.get(macs3.TOOL)
    recommendation = macs3.RECOMMENDATIONS[alias]
    contigs = recommendation['primary']
    source = tmp_path / 'chrom.sizes'
    source.write_text(''.join(f'{name}\t{size}\n' for name, size in contigs.items()))
    declarations = {'species': recommendation['species'], 'assembly': recommendation['assembly_alias']}
    imported = dict(declarations, function_name='pp.import_fragments', chrom_sizes_path=str(source),
                    chrom_sizes_sha256=sha256(source.read_bytes()).hexdigest())
    selected = {'import': ('run_snapatac2', imported)}
    context = OperationPreparationContext(tool, 'peaks', registry, selected, {}, {}, [], None, None)
    args = dict(input_path=StepOutputRef('import', 'matrix_path'))
    prepared = macs3.prepare_operation(args, context)
    assert prepared == dict(args, genome_size_recommendation=alias)
    parameters = macs3.settings(prepared, contigs, declarations)
    assert parameters['effective_genome_size'] == recommendation['size']
    assert parameters['genome_size_origin'] == f"macs3_{recommendation['assembly'].lower()}_recommendation"
    assert f'({alias})' in parameters['genome_size_basis'] and 'non-N' in parameters['genome_size_basis']
    with pytest.raises(ValueError, match='effective genome size'):
        macs3.settings(dict(args, genome_size_recommendation={'hs': 'mm', 'mm': 'hs'}[alias]), contigs, declarations)

    explicit = dict(args, effective_genome_size=2500000000)
    assert macs3.prepare_operation(explicit, context) == explicit
    parameters = macs3.settings(explicit, contigs, declarations)
    assert parameters['effective_genome_size'] == 2500000000
    assert parameters['genome_size_origin'] == 'explicit'
    assert parameters['genome_size_basis'] == 'Explicitly supplied effective genome size.'
    custom = macs3.settings(dict(explicit, genome_size_basis='Study mappability calculation'), contigs, declarations)
    assert custom['genome_size_basis'] == 'Study mappability calculation'
    edited = dict(prepared, effective_genome_size=2400000000, genome_size_basis='Earlier computation')
    macs3.revise_size_settings(edited, {'effective_genome_size'})
    assert macs3.captured_recommendation(edited) is None
    assert macs3.settings(edited, contigs, declarations)['genome_size_basis'] == 'Explicitly supplied effective genome size.'
    revised_scope = dict(prepared, exclude_contigs=['chrY'])
    with pytest.raises(ValueError, match='effective genome size'):
        macs3.revise_size_settings(revised_scope, {'exclude_contigs'})
    revised_scope.update(effective_genome_size=2300000000, genome_size_basis='Recomputed for analyzed chromosomes')
    macs3.revise_size_settings(revised_scope, {'exclude_contigs', 'effective_genome_size', 'genome_size_basis'})
    assert macs3.settings(revised_scope, contigs, declarations)['genome_size_basis'] == 'Recomputed for analyzed chromosomes'

    for incompatible in (dict(args, exclude_contigs=['chrY']), dict(args, genome_size_basis='Unpaired basis')):
        with pytest.raises(ScientificInputRequired) as error:
            macs3.prepare_operation(incompatible, context)
        assert [row.argument for row in error.value.requirements] == ['effective_genome_size']
    for scope, sizes in ((dict(declarations, species='unrecognized'), contigs),
                         (dict(declarations, assembly='hg19'), contigs),
                         (dict(declarations, assembly='mm39'), contigs),
                         (declarations, {'chr1': contigs['chr1']}), ({}, contigs)):
        with pytest.raises(ValueError, match='effective genome size'):
            macs3.settings({}, sizes, scope)


def test_different_h5ad_sources_share_supported_reference_recommendation(tmp_path):
    import numpy as np
    import pandas as pd
    from agent.orchestration.scientific_inputs import OperationPreparationContext

    registry = build_default_tool_registry()
    tool = registry.get(macs3.TOOL)
    context = OperationPreparationContext(tool, 'peaks', registry, {}, {}, {}, [], None, None)
    for cells in (2, 8):
        path = tmp_path / f'mouse-{cells}.h5ad'
        data = ad.AnnData(np.ones((cells, 2)))
        primary = macs3.GRCM38_PRIMARY
        data.uns.update(species='mouse', assembly='GRCm38', reference_sequences=pd.DataFrame({
            'reference_seq_name': list(primary), 'reference_seq_length': list(primary.values())}))
        data.write_h5ad(path)
        assert macs3.prepare_operation({'input_path': str(path)}, context)['genome_size_recommendation'] == 'mm'


@pytest.mark.parametrize('alias', [None, 'hs', 'mm'], ids=['explicit-size', 'grch38-approximation', 'grcm38-approximation'])
def test_native_macs_to_peak_matrix_and_supplied_bed(native_runtime,tmp_path,monkeypatch,alias):
    """Real small native MACS3 output feeds the sole native count implementation."""
    import numpy as np
    from agent.tools.analysis.native_matrix import SNAPATAC2
    fragments=tmp_path/'fragments.tsv'
    with fragments.open('w') as f:
        for cell in ('opaque_a','opaque_b','opaque_c'):
            for region in (5000,15000):
                for offset in range(120):
                    f.write(f'chr1\t{region+offset}\t{region+offset+80}\t{cell}\t1\n')
    recommendation = macs3.RECOMMENDATIONS[alias] if alias else {}
    genome = recommendation.get('primary', {'chr1': 100000})
    assembly = recommendation.get('assembly_alias', 'simulated')
    # Native revalidation uses the original declaration carried by the H5AD.
    species = {'hs': 'Homo sapiens', 'mm': 'Mus musculus'}.get(alias, 'human')
    sizes = tmp_path/'sizes'
    sizes.write_text(''.join(f'{name}\t{length}\n' for name, length in genome.items()))
    size_args = (dict(genome_size_recommendation=alias) if alias else dict(effective_genome_size=100000,
        genome_size_basis='Explicit simulated single-contig qualification genome; not human biology'))
    from agent.orchestration import AgentPlan,AgentRequest,PlanStep,StepOutputRef,AgentRuntime,FileRunStore
    from agent.orchestration.prior_outputs import bind_output
    from agent.application.source_observations import accepted_scientific_context
    from agent.schemas import PriorOutputRef
    from agent.schemas.orchestration import _serialize
    registry=build_default_tool_registry();store=FileRunStore(tmp_path/'run_state')
    candidate=AgentPlan('native-peaks','native-peaks','Simulated native scientific integration',(
        PlanStep('import','run_snapatac2',dict(function_name='pp.import_fragments',input_path=str(fragments),
            output_dir=str(tmp_path/'import'),chrom_sizes_path=str(sizes),species=species,assembly=assembly,
            tissue_context='atrioventricular node',
            kwargs=dict(sorted_by_barcode=False,min_num_fragments=0))),
        PlanStep('peaks','call_scATAC_peaks',dict(input_path=StepOutputRef('import','matrix_path'),
            output_dir=str(tmp_path/'peaks'),**size_args),('import',)),
        PlanStep('matrix','run_snapatac2',dict(function_name='pp.make_peak_matrix',
            input_path=StepOutputRef('import','matrix_path'),output_dir=str(tmp_path/'called-matrix'),
            peaks_path=StepOutputRef('peaks','peaks_path'),peaks_sha256=StepOutputRef('peaks','peaks_sha256'),
            kwargs=dict(counting_strategy='fragment')),('import','peaks'))))
    state=AgentRuntime(registry=registry,run_store=store).run_prepared(AgentRequest('native-peaks',None,{}),candidate)
    assert state.status.value=='SUCCEEDED',state.errors
    assert all(step.verification.passed for step in state.steps)
    imported,peaks,called=[_serialize(step.result) for step in state.steps]
    args=_serialize(state.steps[1].resolved_arguments)
    assert bind_output(store,registry,state.run_id,'peaks','peaks').semantic_type=='scatac_peaks.v2'
    assert peaks['n_peaks']>0 and peaks['n_barcodes']==3
    assert peaks['total_source_support'] is None and peaks['assembly']==assembly
    matrix = PriorOutputRef(bind_output(store, registry, state.run_id, 'matrix', 'dataset'), 'matrix_path')
    context = accepted_scientific_context(matrix, registry, store=store, reference_roles=('chrom_sizes',))
    assert context['coordinates'] == dict(species=species, assembly=assembly,
        species_id=recommendation.get('species_id', 'NCBITaxon:9606'), tissue_context='atrioventricular node')
    assert len(context['references']['chrom_sizes']) == 1
    parameters = peaks['parameters']
    expected_size = recommendation.get('size', 100000)
    assert parameters['effective_genome_size'] == expected_size
    assert parameters['genome_size_origin'] == (f"macs3_{recommendation['assembly'].lower()}_recommendation" if alias else 'explicit')
    receipt = macs3.read(tmp_path/'peaks'/'native-receipt.json')
    assert receipt['parameters'] == parameters
    assert receipt['command'][receipt['command'].index('-g') + 1] == str(expected_size)
    assert peaks['source_identity']['sha256']==imported['matrix_sha256']
    # The identical ordinary supplied BED must have exactly identical native counts.
    # Existing regions must remain usable when the optional caller is unavailable.
    monkeypatch.setenv('AGENT_MACS3_EXECUTABLE',str(tmp_path/'unavailable-macs3'))
    monkeypatch.setattr(macs3,'native',lambda *_:pytest.fail('Existing regions invoked MACS3'))
    supplied=tmp_path/'researcher.bed';supplied.write_bytes(Path(peaks['peaks_path']).read_bytes())
    direct=SNAPATAC2.execute(dict(function_name='pp.make_peak_matrix',input_path=imported['matrix_path'],
        output_dir=str(tmp_path/'supplied-matrix'),peaks_path=str(supplied),
        kwargs=dict(counting_strategy='fragment')),'supplied-matrix')
    from agent.application.shared_resources import ScientificResourceLibrary
    from agent.application.native_raw_handoff import bind_operation
    from agent.application.shared_resources import resource_evidence
    from agent.orchestration import AgentPlan,PlanStep
    library=ScientificResourceLibrary(tmp_path/'library')
    entry=library.install('regions',dict(species=species,assembly=assembly,coordinate_system='zero_based_half_open',
        file=dict(path=str(supplied),sha256=peaks['peaks_sha256'])),label='Installed reference regions',
        version='simulated',provenance='Explicit technical fixture',usage='test')
    candidate=AgentPlan('reference','reference','Count against existing reference regions',(
        PlanStep('matrix','run_snapatac2',dict(function_name='pp.make_peak_matrix',input_path=imported['matrix_path'],
            output_dir=str(tmp_path/'reference-matrix'),kwargs=dict(counting_strategy='fragment'))),))
    step, = candidate.steps
    bound=bind_operation(step.tool_name,step.arguments['function_name'],step.arguments,
        dict(catalog=resource_evidence(entries=library.entries()),component_selections=dict(peaks=entry['id']),
             species=species,assembly=assembly),step_id=step.step_id)
    reference=SNAPATAC2.execute(_serialize(bound),'reference-matrix')
    a=ad.read_h5ad(called['matrix_path']);b=ad.read_h5ad(direct['matrix_path'])
    assert a.obs_names.equals(b.obs_names) and a.var_names.equals(b.var_names)
    assert (a.X!=b.X).nnz==0 and np.issubdtype(a.X.dtype,np.integer)
    c=ad.read_h5ad(reference['matrix_path'])
    assert a.obs_names.equals(c.obs_names) and a.var_names.equals(c.var_names) and (a.X!=c.X).nnz==0
    rows=[line.split('\t') for line in Path(peaks['peaks_path']).read_text().splitlines()]
    assert a.var_names.tolist()==[f'{c}:{s}-{e}' for c,s,e,*_ in rows]
    # This source has 240 retained fragments in each cell, independent of labels.
    assert a.n_obs==3 and np.asarray(a.X.sum(axis=1)).ravel().tolist()==[240]*3
    macs3.verify_result(args,peaks)
    publication,_=macs3.load(peaks['manifest_path'],peaks['manifest_sha256'])
    assert macs3.recover(args,publication['execution_identity'])==peaks


@pytest.fixture
def native_runtime():
    if os.environ.get('RUN_RAW_NATIVE_QUALIFICATION')!='1':pytest.skip('Explicit native runtime qualification')
