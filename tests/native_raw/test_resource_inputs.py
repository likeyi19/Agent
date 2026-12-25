"""Function-specific resource binding; small technical fixtures, no biology claims."""
from agent.orchestration.semantic_compiler import ScientificInputRequired
import hashlib
import json
import os
from types import SimpleNamespace

import anndata as ad
import pytest

from agent.application.input_sets import ScientificInputSet
from agent.application.native_raw_handoff import bind_operation
from agent.application.shared_resources import resource_evidence
from agent.orchestration import AgentPlan, PlanStep, StepOutputRef
from agent.tools.analysis.native_matrix import SNAPATAC2
from agent.tools.data import scatac_reference as ref


def pin(path):
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


@pytest.fixture
def inputs(tmp_path):
    fasta=tmp_path/'genome';fasta.write_text('>chr1\n'+'A'*10000+'\n')
    fai=tmp_path/'fai';fai.write_text('chr1\t10000\t6\t10000\t10001\n')
    bed=tmp_path/'regions';bed.write_text('chr1\t4970\t5010\nchr1\t5100\t5150\nchr1\t5200\t5400\n')
    bed2=tmp_path/'other-regions';bed2.write_text('chr1\t4900\t5500\n')
    gtf=tmp_path/'genes.gtf';gtf.write_text('chr1\tfixture\ttranscript\t5001\t6000\t.\t+\t.\tgene_id "G"; transcript_id "T"; gene_name "G"; transcript_name "T"; transcript_type "protein_coding";\n')
    source=tmp_path/'fragments';source.write_text(''.join(f'chr1\t{4990-i%11}\t{5200+i}\t{bc}\t1\n' for bc,count in [('B',250),('A',1100)] for i in range(count)))
    bundle=ref.build_scatac_reference_bundle(species='human',target_assembly='hg38',fasta_path=fasta,fai_path=fai,ccre_bed_path=bed)
    pointer=ref.publish_scatac_reference_bundle(bundle,tmp_path/'reference.json')
    full=ScientificInputSet('full','Human exact cCRE release 1',dict(reference_bundle_path=pointer['manifest_path'],reference_bundle_sha256=pointer['manifest_sha256']),fragments_companion=True)
    def component(name,port,path,**kw):
        return ScientificInputSet(name,name,dict(species='human',assembly='hg38',**{port+'_path':str(path),port+'_sha256':pin(path)['sha256']}),**kw)
    return SimpleNamespace(root=tmp_path,fasta=fasta,fai=fai,bed=bed,bed2=bed2,gtf=gtf,source=source,full=full,
        genome=component('genome','chrom_sizes',fai),regions=component('regions','peaks',bed),genes=component('genes','gene_anno',gtf),component=component)


def receipt(inputs, choices, **selection):
    return dict(catalog=resource_evidence(choices), component_selections=selection,
                species='human', assembly='hg38')


def plan(inputs,*functions):
    steps=[]
    for i,fn in enumerate(functions):
        args=dict(function_name=fn,input_path=str(inputs.source) if i==0 else StepOutputRef(str(i-1),'matrix_path'),output_dir=str(inputs.root/('out-'+str(i))))
        if fn=='pp.import_fragments':args['fragment_order']='unknown'
        steps.append(PlanStep(str(i),'run_snapatac2',args,() if i==0 else (str(i-1),)))
    return AgentPlan('plan','task','scripted method choices',tuple(steps))


@pytest.mark.parametrize('function,port,resource,file', [
    ('pp.import_fragments','chrom_sizes','full','fai'),
    ('pp.import_fragments','chrom_sizes','genome','fai'),
    ('pp.make_peak_matrix','peaks','regions','bed'),
    ('pp.make_peak_matrix','peaks','full','bed'),
    ('metrics.tsse','gene_anno','genes','gtf')])
def test_native_input_uses_selected_identity_and_component(inputs,function,port,resource,file):
    tool = 'run_snapatac2'
    catalog = (inputs.genome, inputs.full, inputs.regions, inputs.genes)
    unselected = receipt(inputs,catalog)
    with pytest.raises(ScientificInputRequired) as missing:
        bind_operation(tool,function,{},unselected,step_id='first')
    offers = missing.value.requirements[0].offers
    assert {r['handle'] for r in offers} == {k for k, row in unselected['catalog'].items()
                                             if port in row['components']}
    assert resource in {r['handle'] for r in offers}
    records = []
    args = bind_operation(tool,function,{},dict(unselected,component_selections={port:resource}),
                          step_id='first',bindings=records)
    assert args[port+'_path'] == str(getattr(inputs,file))
    assert args[port+'_sha256'] == pin(getattr(inputs,file))['sha256']
    assert [(r['resource'],r['step_id'],r['port']) for r in records] == [(resource,'first',port)]
    assert bind_operation(tool,'tl.spectral',{},unselected,step_id='other') == {}


@pytest.mark.parametrize('selection',['missing','regions','unrelated'])
def test_invalid_explicit_preference_is_never_substituted(inputs,selection):
    other = ScientificInputSet('unrelated','Other genome',dict(inputs.genome.execution_inputs,assembly='hg19'))
    request = receipt(inputs,(inputs.full,other,inputs.regions),chrom_sizes=selection)
    with pytest.raises(ScientificInputRequired) as error:
        bind_operation('run_snapatac2','pp.import_fragments',{},request,step_id='import')
    assert [o['handle'] for o in error.value.requirements[0].offers] == ['full']


def test_accepted_peak_caller_regions_are_not_replaced_by_reference_discovery(inputs):
    peak = StepOutputRef('call','peaks_path')
    args = dict(peaks_path=peak)
    assert bind_operation('run_snapatac2','pp.make_peak_matrix',args,
                          receipt(inputs,(inputs.full,)),step_id='matrix') == args


def test_native_dictionary_cannot_override_an_explicit_reference(inputs):
    args = dict(kwargs=dict(chrom_sizes={'chr1':10000}))
    assert bind_operation('run_snapatac2','pp.import_fragments',args,
                          receipt(inputs,()),step_id='read') == args
    with pytest.raises(ScientificInputRequired):
        bind_operation('run_snapatac2','pp.import_fragments',args,
                       receipt(inputs,(inputs.full,),chrom_sizes='full'),step_id='read')


@pytest.mark.parametrize('tool,function',[('run_snapatac2','pp.make_gene_matrix'),
                                          ('run_episcanpy','tl.geneactivity')])
def test_gene_activity_uses_selected_annotation_only(inputs,tool,function):
    request = receipt(inputs,(inputs.genes,),gene_anno='genes')
    args = bind_operation(tool,function,{},request,step_id='activity')
    assert args['gene_anno_sha256'] == pin(inputs.gtf)['sha256']
    with pytest.raises(ScientificInputRequired):
        bind_operation(tool,function,{},dict(request,assembly='hg19'),step_id='activity')


@pytest.mark.skipif(os.environ.get('RUN_RAW_NATIVE_QUALIFICATION')!='1',reason='Explicit native runtime qualification')
def test_real_native_functions_receive_independent_exact_components(inputs):
    calls=plan(inputs,'pp.import_fragments','metrics.tsse','pp.make_peak_matrix')
    request=receipt(inputs,(inputs.genome,inputs.regions,inputs.genes),chrom_sizes='genome',peaks='regions',gene_anno='genes')
    last=None
    for step in calls.steps:
        args=bind_operation(step.tool_name,step.arguments['function_name'],step.arguments,request,step_id=step.step_id)
        if last is not None:args['input_path']=last['matrix_path']
        last=SNAPATAC2.execute(args,'component-test')
        roles=last['source_identity']['references']
        expected={'pp.import_fragments':'chrom_sizes','metrics.tsse':'gene_anno','pp.make_peak_matrix':'peaks'}[args['function_name']]
        assert roles==[dict(role=expected,sha256=pin({'chrom_sizes':inputs.fai,'gene_anno':inputs.gtf,'peaks':inputs.bed}[expected])['sha256'])]
    matrix=ad.read_h5ad(last['matrix_path'])
    assert matrix.shape==(2,3) and list(matrix.obs_names)==['A','B']


def test_chromap_consumed_file_pin_is_checked_before_native_invocation(inputs):
    from agent.tools.data.chromap_native import execute
    from agent.schemas.verification_authority import AuthorityError
    with pytest.raises(AuthorityError,match='identity changed'):
        execute(dict(reference_path=str(inputs.fasta),reference_sha256='f'*64,function_name='index',output_dir=str(inputs.root/'unused')))
    assert not (inputs.root/'unused').exists()


def test_explicit_scientific_species_name_uses_its_recorded_field_without_alias_inference(inputs):
    from agent.application.native_raw_handoff import _context_matches
    row=dict(species={'scientific_name':'Danio rerio','taxonomy_id':7955},assembly='danRer11')
    assert _context_matches(row,dict(species='Danio rerio',assembly='danRer11'))
    assert not _context_matches(row,dict(species='guessed common alias',assembly='danRer11'))


def test_mapped_fasta_constrains_downstream_sizes_without_substitution(inputs):
    request = receipt(inputs,(inputs.full,inputs.genome),chrom_sizes='genome')
    request['source_reference'] = pin(inputs.fasta)
    with pytest.raises(ScientificInputRequired) as failure:
        bind_operation('run_snapatac2','pp.import_fragments',{},request,step_id='read')
    assert [row['handle'] for row in failure.value.requirements[0].offers] == ['full']
    request['component_selections']['chrom_sizes'] = 'full'
    bound = bind_operation('run_snapatac2','pp.import_fragments',{},request,step_id='read')
    assert bound['chrom_sizes_sha256']==pin(inputs.fai)['sha256']


def test_native_owner_missing_offer_keeps_registered_operand(inputs):
    from agent.application.native_raw_handoff import bind_operation, _component
    from agent.application.operation_questions import _owner_requirements
    from agent.orchestration import build_default_tool_registry
    captured=receipt(inputs,())
    with pytest.raises(ScientificInputRequired) as failure:
        bind_operation('run_snapatac2','metrics.tsse',{'function_name':'metrics.tsse'},
                       captured,step_id='tsse')
    rows=_owner_requirements('candidate','tsse',build_default_tool_registry().get('run_snapatac2'),
                             {'function_name':'metrics.tsse'},failure.value)
    assert len(rows)==1
    requirement=rows[0]
    assert (requirement['port'],requirement['argument'],requirement['step_id'])==('gene_anno','gene_anno_path','tsse')
    assert not requirement['offers']
    assert requirement['applicability']['assembly']=='hg38'
    assert 'tsse:declaration:assembly' in requirement['dependencies']
    with pytest.raises(ScientificInputRequired) as mapping:
        _component(captured,'reference')
    assert mapping.value.requirements[0].port=='reference'
    assert mapping.value.requirements[0].argument=='reference_path'


def test_owner_operands_do_not_collapse_shared_resource_offers(inputs):
    from agent.application.native_raw_handoff import bind_operation
    from agent.application.operation_questions import _owner_requirements
    from agent.orchestration import build_default_tool_registry
    from agent.orchestration.semantic_compiler import ScientificInputRequirement
    tool=build_default_tool_registry().get('run_snapatac2')
    # A source can supply independent ports. The owner contract preserves both
    # even when their opaque resource handle is identical.
    same=dict(handle='resource.full',label='Pinned shared resource')
    error=ScientificInputRequired(
        ScientificInputRequirement('chrom_sizes','chrom_sizes_path',offers=(dict(same,port='chrom_sizes'),)),
        ScientificInputRequirement('gene_anno','gene_anno_path',offers=(dict(same,port='gene_anno'),)))
    rows=_owner_requirements('candidate','operation',tool,{'function_name':'pp.import_fragments'},error)
    assert {row['port'] for row in rows}=={'chrom_sizes','gene_anno'}
    assert len({row['requirement_id'] for row in rows})==2
    invalid=ScientificInputRequired(ScientificInputRequirement('gene_anno','chrom_sizes_path'))
    with pytest.raises(ValueError,match='unregistered operand'):
        _owner_requirements('candidate','operation',tool,{},invalid)
    alternatives=(inputs.genes,inputs.component('other-genes','gene_anno',inputs.bed2))
    first=bind_operation(tool.name,'metrics.tsse',{'function_name':'metrics.tsse'},
        receipt(inputs,alternatives,gene_anno='genes'),step_id='first')
    second=bind_operation(tool.name,'metrics.tsse',{'function_name':'metrics.tsse'},
        receipt(inputs,alternatives,gene_anno='other-genes'),step_id='second')
    assert first['gene_anno_sha256']==pin(inputs.gtf)['sha256']
    assert second['gene_anno_sha256']==pin(inputs.bed2)['sha256']


def test_chromap_function_output_lineage_preserves_declared_read_library(inputs):
    from agent.orchestration.preparation_dependencies import operation_sources
    from agent.orchestration import build_default_tool_registry
    registry=build_default_tool_registry()
    args=dict(function_name='map',reference_path='/reference',read1_path=['/lane1/r1','/lane2/r1'],
        read2_path=['/lane1/r2','/lane2/r2'],barcode_path=['/lane1/bc','/lane2/bc'],output_dir='/out')
    operations=(PlanStep('map','run_chromap',args),PlanStep('consume','run_snapatac2',dict(
        function_name='pp.import_fragments',input_path=StepOutputRef('map','fragments_path'))))
    assert operation_sources('map',operations,registry,lineage=True)==args['read1_path']
    assert operation_sources('consume',operations,registry,lineage=True)==args['read1_path']
    assert '/reference' in operation_sources('consume',operations,registry)
    catalog=registry.get('run_chromap').native_functions
    assert catalog.output_available(args,'fragments_path') and not catalog.output_available(args,'index_path')
    index=PlanStep('index','run_chromap',dict(args,function_name='index'))
    assert operation_sources('index',(index,),registry,lineage=True)==['/reference']
