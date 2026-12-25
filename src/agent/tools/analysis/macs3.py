"""Native single-population MACS3 FRAG calling; no peak or counting algorithm."""
import math
import os
from collections.abc import Mapping
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from agent.schemas.orchestration import _serialize
from agent.schemas.verification_authority import AuthorityError, VerifiedArtifactAuthority, digest
from agent.tools.data.authority_context import current, owned_verification
from agent.tools._file_identity import pins as file_pins
from .sequence_prediction import read, write, arguments, library

TOOL = 'call_scATAC_peaks'
KIND = 'scatac_peaks'
LEGACY_CONTRACT = 'macs3-scatac-peaks.v1'
CONTRACT = 'macs3-scatac-peaks.v2'
POLICY = 'macs3-native-fragment-population-v2'
LEGACY_POLICY = 'macs3-frag-unit-record-v1'
LEGACY_PROFILE = digest(dict(contract=LEGACY_CONTRACT, native='MACS3 3.1.0', format='FRAG', max_count=1,
    population='one namespace', coordinates='already Tn5-adjusted; no shift'))
PROFILE = digest(dict(contract=CONTRACT, native='MACS3 3.1.0', format='FRAG', max_count=1,
    population='selected native fragment-backed H5AD', export='snapatac2.ex.export_fragments',
    coordinates='already Tn5-adjusted; no shift'))
VERIFIER = dict(id='agent.macs3-native-completion', compatibility_version='1')
LIMITATIONS = ('Experimental pooled-population enrichment peaks, not replicate-level differential accessibility, '
    'cell-type truth or biological validation. Native p/q fields are -log10 probabilities; narrowPeak score '
    'is a native display score, not a fragment count. Source support is not independent molecule count. '
    'The selected H5AD defines the pooled population; its QC and donor history remain upstream evidence. '
    'No second Tn5 shift, coverage truncation, threshold relaxation or weighted-support inference is performed. '
    'Native fragment storage does not establish original read-pair duplicate support.')
FILES = ('peaks_peaks.narrowPeak', 'peaks_summits.bed', 'peaks_peaks.xls', 'features.bed',
         'distributions.png', 'metadata.json', 'native-receipt.json')
FACT_FIELDS = ('n_peaks','n_barcodes','n_observed_barcodes','n_fragment_records','total_source_support','population',
    'species','assembly','contigs','parameters','native_statistics','source_identity','limitations')
RESULT_FIELDS = dict(status=(str,),contract_version=(str,),manifest_path=(str,),manifest_sha256=(str,),
    peaks_path=(str,),peaks_sha256=(str,),cells_path=(str,),cells_sha256=(str,),
    n_peaks=(int,),n_barcodes=(int,),n_observed_barcodes=(int,),n_fragment_records=(int,),
    total_source_support=(type(None),),population=(str,),species=(str,dict,type(None)),assembly=(str,type(None)),
    contigs=(list,),parameters=(dict,),native_statistics=(dict,),source_identity=(dict,),limitations=(str,))

def _primary_lengths(autosomes, lengths):
    return dict(zip((f'chr{chrom}' for chrom in (*range(1, autosomes + 1), 'X', 'Y')), lengths, strict=True))


# MACS3 3.1.0 Utilities.Constants.EFFECTIVEGS associates each value with an
# assembly. UCSC primary chromosome lengths check the matching reference scope.
GRCH38_PRIMARY = _primary_lengths(22, (
     248956422, 242193529, 198295559, 190214555, 181538259, 170805979, 159345973,
     145138636, 138394717, 133797422, 135086622, 133275309, 114364328, 107043718,
     101991189, 90338345, 83257441, 80373285, 58617616, 64444167, 46709983,
     50818468, 156040895, 57227415))
GRCM38_PRIMARY = _primary_lengths(19, (
    195471971, 182113224, 160039680, 156508116, 151834684, 149736546, 145441459,
    129401213, 124595110, 130694993, 122082543, 120129022, 120421639, 124902244,
    104043685, 98207768, 94987271, 90702639, 61431566, 171031299, 91744698))
RECOMMENDATIONS = {
    'hs': dict(species='human', species_id='NCBITaxon:9606', assembly='GRCh38', assembly_alias='hg38', size=2913022398, primary=GRCH38_PRIMARY),
    'mm': dict(species='mouse', species_id='NCBITaxon:10090', assembly='GRCm38', assembly_alias='mm10', size=2652783500, primary=GRCM38_PRIMARY),
}
MINIMUM_SIZE = 1
SIZE_QUESTION = ('Enter an effective genome size in bases for this assembly and analysis scope '
                 '(the number of bases considered mappable for peak calling).')


def recommendation_for(args, declarations, contigs):
    from agent.tools.data.scatac_reference import canonical_species
    if args.get('exclude_contigs') or args.get('genome_size_basis') is not None or not isinstance(contigs, Mapping):
        return None
    species = canonical_species(declarations.get('species'))
    return next((alias for alias, row in RECOMMENDATIONS.items()
                 if species == row['species_id']
                 and declarations.get('assembly') in (row['assembly'], row['assembly_alias'])
                 and all(contigs.get(name) == length for name, length in row['primary'].items())), None)


def captured_recommendation(args):
    # The earlier marker occurs in the immutable, accepted human plan.
    return args.get('genome_size_recommendation') or ('hs' if args.get('use_grch38_genome_size') is True else None)


def revise_size_settings(args, edits):
    """Keep an old basis only while its value and scope still apply."""
    if 'effective_genome_size' in edits:
        args.pop('use_grch38_genome_size', None)
        args.pop('genome_size_recommendation', None)
    if edits & {'effective_genome_size', 'exclude_contigs'} and 'genome_size_basis' not in edits:
        args.pop('genome_size_basis', None)
    if 'exclude_contigs' in edits and args['exclude_contigs'] and args.get('effective_genome_size') is None:
        raise ValueError(SIZE_QUESTION)


def settings(args, contigs, declarations=None):
    excluded = args.get('exclude_contigs', [])
    if (not isinstance(excluded, list) or any(not isinstance(name, str) or name not in contigs for name in excluded)
            or len(set(excluded)) != len(excluded)):
        raise ValueError('Excluded contigs must be distinct exact names in the source genome')
    size = args.get('effective_genome_size')
    basis = args.get('genome_size_basis')
    if basis is not None and (not isinstance(basis, str) or not basis.strip()):
        raise ValueError('A custom effective genome size basis must be nonempty')
    if size is None:
        alias = recommendation_for(args, declarations or {}, contigs)
        expected = captured_recommendation(args)
        if alias is None or expected not in (None, alias):
            raise ValueError(SIZE_QUESTION)
        row = RECOMMENDATIONS[alias]
        size = row['size']
        origin = f"macs3_{row['assembly'].lower()}_recommendation"
        basis = (f"MACS3 3.1.0 callpeak {row['species']} ({alias}) recommendation for {row['assembly']}, "
                 "from the deepTools non-N base count. Conventional approximation; no sample-specific mappability estimate.")
    else:
        origin = 'explicit'
        if basis is None:
            basis = 'Explicitly supplied effective genome size.'
    excluded_names = set(excluded)
    analyzed_length = sum(length for name, length in contigs.items() if name not in excluded_names)
    if isinstance(size, bool) or not isinstance(size, (int, float)) or not math.isfinite(size) or not MINIMUM_SIZE <= size <= analyzed_length:
        raise ValueError('Effective genome size must be positive and within the analyzed contig scope')
    q = args.get('qvalue',0.05)
    if isinstance(q,bool) or not isinstance(q,(int,float)) or not math.isfinite(q) or not 0 < q < 1:
        raise ValueError('Native peak-calling q-value cutoff must be strictly between zero and one')
    return dict(format='FRAG',max_count=1,count_policy='one native exported fragment record',effective_genome_size=size,
        genome_size_basis=basis,genome_size_origin=origin,qvalue=q,exclude_contigs=excluded,shift=0,paired_fragment_mode=True,
        local_background=True,control='none',version='3.1.0',threads=2,process_backend='auto')


def prepare_fragments(args,stage):
    """Use native fragment storage directly; no retired canonical import contract."""
    from . import peak_h5ad
    from .native_callable import executable
    from agent.tools._native_process import run
    source=file_pins([args['input_path']])[0]
    if args.get('input_sha256') is not None and source['sha256']!=args['input_sha256']:
        raise AuthorityError('Selected fragment-backed H5AD changed')
    peak_h5ad.inspect(args['input_path'],require_matrix=False,max_logical_bytes=None)
    worker=Path(__file__).with_name('macs3_fragments_worker.py')
    python=executable('snapatac2')
    implementation=file_pins([worker,python.resolve()])
    request=dict(input_path=args['input_path'],stage=str(stage),exclude_contigs=args.get('exclude_contigs',[]))
    write(stage/'export-request.json',request)
    code=run([str(python),'-I',str(worker),str(stage/'export-request.json')],stage/'export.log',environment=dict(os.environ))
    if code:
        shutil.copyfile(stage/'export.log',stage.parent/'native-export-failure.log')
        raise RuntimeError('Native SnapATAC2 fragment export failed; diagnostics retained')
    exported=read(stage/'export-receipt.json');contigs=exported['contigs']
    parameters=settings(args,contigs,exported['declarations'])
    summary=dict(n_barcodes=exported['n_cells'],n_observed_barcodes=exported['n_observed_barcodes'],
        n_fragment_records=exported['n_fragment_records'],total_source_support=None,
        population='pooled exact selected native H5AD cells',source_identity=source,
        species=exported['declarations'].get('species'),assembly=exported['declarations'].get('assembly'),
        contigs=exported['analyzed_contigs'],parameters=parameters)
    lineage=dict(source=source,export=exported,native_input=file_pins([stage/'input.frag'])[0],
        preparation='native export; original coordinates and barcode IDs; explicit contig exclusions only; no second shift')
    return contigs,summary,lineage,[source,*implementation]


def native(parameters,stage):
    executable=Path(os.environ.get('AGENT_MACS3_EXECUTABLE') or library().root.parent/'runtimes/macs3/env/bin/macs3').resolve()
    if not executable.is_file():raise ValueError('Provision the optional isolated MACS3 3.1.0 runtime')
    runtime=executable.parent.parent.parent/'runtime.json'
    pin=read(runtime)
    from agent.tools.data.scatac_fragments_v2_verifier import take_snapshots, check_snapshots
    snapshots=take_snapshots([runtime,*(r['path'] for r in pin['files'])])
    if (pin['version']!='3.1.0' or str(executable) not in {p['path'] for p in pin['files']}
            or file_pins(p['path'] for p in pin['files'])!=pin['files']):
        raise AuthorityError('Pinned MACS3 runtime changed')
    version=subprocess.run([str(executable),'--version'],capture_output=True,text=True,check=True).stdout.strip()
    if version!='macs3 3.1.0':raise ValueError('MACS3 release differs from the qualified 3.1.0 runtime')
    command=[str(executable),'callpeak','-t',str(stage/'input.frag'),'-f','FRAG','--max-count','1',
        '--threads','2','--process-backend','auto','-g',str(parameters['effective_genome_size']),'-q',str(parameters['qvalue']),'-n','peaks','--outdir',str(stage)]
    start=time.monotonic()
    from agent.tools._native_process import run
    code = run(command, stage/'native.log', environment=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'))
    if code:
        shutil.copyfile(stage/'native.log',stage.parent/'native-failure.log')
        raise RuntimeError('Native MACS3 failed; diagnostics retained, no fallback or threshold change')
    check_snapshots(snapshots)
    return dict(completion='succeeded',version=version,command=command,parameters=parameters,
        elapsed_seconds=time.monotonic()-start,runtime=dict(version=pin['version'],python=pin['python'],identity=file_pins([runtime])[0]),log_sha256=file_pins([stage/'native.log'])[0]['sha256'])


def inspect_peaks(stage,contigs):
    """Check native output coordinates/fields; never recompute enrichment statistics."""
    rows=[];ids=set()
    with (stage/'peaks_peaks.narrowPeak').open() as stream:
        for line in stream:
            fields=line.rstrip('\n').split('\t')
            if len(fields)!=10:raise AuthorityError('Invalid native narrowPeak record')
            chrom,start,end,name,score,strand,fold,p,q,summit=fields
            start,end,score,summit=map(int,(start,end,score,summit));fold,p,q=map(float,(fold,p,q))
            if (chrom not in contigs or not 0<=start<end<=contigs[chrom] or name in ids or strand!='.'
                or not all(math.isfinite(v) and v>=0 for v in (fold,p,q)) or score<0 or not 0<=summit<end-start):
                raise AuthorityError('Native peaks contain invalid coordinates or statistics')
            ids.add(name);rows.append((chrom,start,end,name,score,fold,p,q,summit))
            if len(rows)>2_000_000:raise ValueError('Peak vocabulary exceeds the existing feature-reference bound')
    summits=(stage/'peaks_summits.bed').read_text().splitlines()
    if len(summits)!=len(rows):raise AuthorityError('Native summit count differs from narrowPeak')
    for row,line in zip(rows,summits):
        f=line.split('\t')
        if len(f)!=5 or f[:4]!=[row[0],str(row[1]+row[8]),str(row[1]+row[8]+1),row[3]]:
            raise AuthorityError('Native summit coordinates/identity differ from narrowPeak')
    # XLS explicitly uses 1-based closed positions, including the absolute summit.
    xls=[l for l in (stage/'peaks_peaks.xls').read_text().splitlines() if l and not l.startswith('#')]
    if not xls or len(xls)-1!=len(rows):raise AuthorityError('Native XLS count differs from narrowPeak')
    for row,line in zip(rows,xls[1:]):
        f=line.split('\t')
        if f[:5]!=[row[0],str(row[1]+1),str(row[2]),str(row[2]-row[1]),str(row[1]+row[8]+1)] or f[-1]!=row[3]:
            raise AuthorityError('Native XLS one-based coordinates differ from narrowPeak')
    return rows


def execute(values,execution_identity=None):
    args=arguments(values);root=Path(args['output_dir']);root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):raise ValueError('Output directory is not empty; recovery does not rerun science')
    with tempfile.TemporaryDirectory(prefix='.macs3-',dir=root) as temp:
        stage=Path(temp);contigs,summary,lineage,sources=prepare_fragments(args,stage)
        receipt=native(summary['parameters'],stage);rows=inspect_peaks(stage,contigs)
        for name in FILES[:3]:shutil.copyfile(stage/name,root/name)
        shutil.copyfile(stage/'cells.tsv',root/'cells.tsv')
        if (stage/'native.log').exists():shutil.copyfile(stage/'native.log',root/'native.log')
        with (root/'features.bed').open('w') as stream:
            for chrom,start,end,*_ in rows:stream.write(f'{chrom}\t{start}\t{end}\t{chrom}:{start}-{end}\n')
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        axes[0].hist([r[2]-r[1] for r in rows],bins=50);axes[0].set_xlabel('Native peak length (bp)')
        axes[1].hist([r[5] for r in rows],bins=50);axes[1].set_xlabel('Native fold enrichment')
        for ax in axes:ax.set_ylabel('Peaks')
        fig.suptitle(f'MACS3: {len(rows):,} experimental peaks');fig.tight_layout();fig.savefig(root/'distributions.png',dpi=150);plt.close(fig)
        summary.update(status='succeeded',contract_version=CONTRACT,n_peaks=len(rows),limitations=LIMITATIONS,
            native_statistics=dict(narrowPeak_coordinates='zero-based half-open',xls_coordinates='one-based closed',
                probability_fields='-log10(p) and -log10(q)',score='native display score; not counts',
                empty=not bool(rows),feature_order='original native narrowPeak order; coordinate IDs'))
        write(root/'native-receipt.json',receipt)
        write(root/'metadata.json',dict(summary=summary,lineage=lineage))
        pins={p['path']:p for p in sources}
        if file_pins(pins)!=sorted(pins.values(),key=lambda p:p['path']):raise AuthorityError('Sources changed during native execution')
    files=[root/name for name in (*FILES,'cells.tsv')]
    if (root/'native.log').exists():files.append(root/'native.log')
    value=dict(contract=CONTRACT,profile=PROFILE,arguments=args,execution_identity=execution_identity,result=summary,
        lineage=lineage,files=file_pins(files),sources=sorted(pins.values(),key=lambda p:p['path']),native_completion='succeeded')
    for output in files:
        with output.open('rb') as stream:os.fsync(stream.fileno())
    path=root/'manifest.json';sha=write(path,value)
    from agent.tools.data.scatac_qc_reference import _fsync_dir
    _fsync_dir(root)
    if current() is not None:current().register_execution(KIND,root,execution_identity)
    return verify_publication(path,expected_sha256=sha)


def call_scATAC_peaks(*,input_path,output_dir,effective_genome_size=None,genome_size_basis=None,
    input_sha256=None,qvalue=None,exclude_contigs=None,genome_size_recommendation=None,use_grch38_genome_size=None):
    return execute({k:v for k,v in locals().items() if v is not None})


def load(path,sha=None):
    context = current()
    value = context.read_manifest(path, sha, read) if context is not None else read(path, sha)
    root = Path(path).parent
    # Historical v1 publications retain their exact files and profile; no old execution path.
    legacy=value['contract']==LEGACY_CONTRACT
    expected={str(root/name) for name in FILES}|({str(root/'population/manifest.json'),str(root/'population/cells.tsv.gz')} if legacy else {str(root/'cells.tsv')})
    if legacy and value['result']['n_peaks']:expected.add(str(root/'reference.json'))
    if any(r['path']==str(root/'native.log') for r in value['files']):expected.add(str(root/'native.log'))
    if (value['contract'] not in (CONTRACT,LEGACY_CONTRACT) or value['profile']!=(LEGACY_PROFILE if legacy else PROFILE) or root!=Path(value['arguments']['output_dir'])
            or Path(path).name!='manifest.json' or value['native_completion']!='succeeded'
            or {r['path'] for r in value['files']}!=expected or len(value['files'])!=len(expected)):
        raise AuthorityError('Invalid peak publication identity or membership')
    return value, sha if sha is not None else file_pins([path])[0]['sha256']


def result(value,path,sha):
    if value['contract']==LEGACY_CONTRACT:
        return dict(value['result'],manifest_path=str(path),manifest_sha256=sha,
            reference_manifest_path=value['reference']['manifest_path'],reference_manifest_sha256=value['reference']['manifest_sha256'],
            cells_manifest_path=value['cells']['manifest_path'],cells_manifest_sha256=value['cells']['manifest_sha256'])
    root=Path(path).parent
    pins={r['path']:r['sha256'] for r in value['files']}
    return dict(value['result'],manifest_path=str(path),manifest_sha256=sha,
        peaks_path=str(root/'features.bed'),peaks_sha256=pins[str(root/'features.bed')],
        cells_path=str(root/'cells.tsv'),cells_sha256=pins[str(root/'cells.tsv')])


@owned_verification(KIND)
def verify_publication(path,*,expected_sha256):
    value,sha=load(path,expected_sha256)
    if file_pins(r['path'] for r in value['files']+value['sources'])!=sorted(value['files']+value['sources'],key=lambda r:r['path']):
        raise AuthorityError('Peak publication or source integrity changed')
    return result(value,path,sha)


def verify_result(args,output):
    value,sha=load(output['manifest_path'],output['manifest_sha256'])
    if value['arguments']!=arguments(args) or _serialize(output)!=verify_publication(output['manifest_path'],expected_sha256=sha):
        raise AuthorityError('Peak result differs from its producing request')


def recover(args,execution_identity):
    args=arguments(args);path=Path(args['output_dir'])/'manifest.json';value,sha=load(path)
    if value['arguments']!=args or value['execution_identity']!=execution_identity:raise AuthorityError('Recovery cannot authorize a native retry')
    return verify_publication(path,expected_sha256=sha)


def describe(path,sha,context):
    value,actual=load(path,sha);files=context.files([path,*(r['path'] for r in value['files'])])
    if [r for r in files if r['path']!=str(path)]!=value['files']:raise AuthorityError('Peak artifact integrity changed')
    identity=dict(kind=KIND,manifest=value,files=files,historical_sources=value['sources'],upstream={},
        execution_identity=context.execution_for(KIND,path),profile=value['profile'],verifier=VERIFIER,qualification={})
    return dict(kind=KIND,manifest_path=str(path),manifest_sha256=actual,manifest=value,proof_identity=identity,
        files=files,historical_sources=value['sources'],upstream={},profile=value['profile'],verifier=VERIFIER,qualification={})


def reuse_result(kind,description,proof,kwargs):return result(description['manifest'],description['manifest_path'],description['manifest_sha256'])
def proof_metadata(kind,output,context):return dict(output)


def publication_record(context,tool_name,args,output,execution_identity,result_metadata):
    value,sha=load(output['manifest_path'],output['manifest_sha256'])
    if (tool_name!=TOOL or value['execution_identity']!=execution_identity or value['arguments']!=arguments(args)
            or _serialize(result_metadata)!=_serialize(output) or result(value,output['manifest_path'],sha)!=_serialize(output)):
        raise AuthorityError('Peak publication lacks its exact producing execution')
    description,key=context.describe(KIND,Path(output['manifest_path']),sha)
    return VerifiedArtifactAuthority(dict(schema_version=2,artifact_type='agent.'+KIND,artifact_contract=value['contract'],
        publication_path=output['manifest_path'],manifest_sha256=sha,files=description['files'],execution_identity=execution_identity,
        arguments_sha256=digest(arguments(args)),receipt_sha256=sha,upstream={'producer_inputs':digest(description['proof_identity'])},
        resources=dict(scientific_proof_sha256=key,manifest_identity=value,result_metadata=_serialize(output)),science_profile=value['profile'],
        producer_qualification={},verifier=VERIFIER,scope='scientific_correctness.v1',completion='succeeded',
        integrity_scope='artifact_integrity_lineage_historical_sources.v1',source_policy='historical_verified_sources.v1',historical_sources=description['historical_sources']))


DELIVERY_FILES = {
    'peaks_peaks.narrowPeak': ('Native MACS3 narrowPeak', 'text/plain; charset=utf-8'),
    'peaks_summits.bed': ('Native peak summits', 'text/plain; charset=utf-8'),
    'peaks_peaks.xls': ('Native peak statistics (private command paths omitted)', 'text/tab-separated-values; charset=utf-8'),
    'features.bed': ('Exact ordered experimental peak features', 'text/plain; charset=utf-8'),
    'cells.tsv': ('Exact ordered native peak-calling population', 'text/tab-separated-values; charset=utf-8'),
    'distributions.png': ('Peak length and enrichment distributions', 'image/png'),
    'metadata.json': ('Peak parameters, population and provenance', 'application/json'),
    'native-receipt.json': ('Native MACS3 completion and runtime identity', 'application/json'),
}


def source_scope(source, context):
    from agent.schemas import StepOutputRef
    from agent.application.source_observations import identity_parent
    from agent.tools._file_identity import checked_file
    seen = set()
    while isinstance(source, StepOutputRef) and source.step_id not in seen:
        seen.add(source.step_id)
        name, args = context.selected.get(source.step_id, (None, {}))
        if name == 'run_snapatac2' and args.get('function_name') == 'pp.import_fragments':
            contigs = args.get('kwargs', {}).get('chrom_sizes', {})
            path = args.get('chrom_sizes_path')
            if path is None and 'chrom_sizes' not in args.get('kwargs', {}):
                return args, {}, (source.step_id, 'chrom_sizes_path')
            if isinstance(path, (str, Path)) and Path(path).stat().st_size <= 1024**2:
                pin = args.get('chrom_sizes_sha256')
                if not isinstance(pin, str):
                    return {}, {}, None
                checked_file(path, pin)
                with open(path) as stream:
                    rows = [line.split() for line in stream if line.strip()]
                contigs = {row[0]: int(row[1]) for row in rows if len(row) in (2, 5)}
                checked_file(path, pin)
                if len(contigs) != len(rows):
                    return {}, {}, None
            return args, contigs, None
        source = identity_parent(source, context.selected, context.registry, coordinate_lineage=True)
    existing = context.existing(source)
    if existing is None:
        return {}, {}, None
    import h5py
    from .peak_h5ad import inspect, metadata_item
    checked_file(existing.path, existing.sha256)
    paths = ('uns/species', 'uns/assembly', 'uns/reference_sequences/reference_seq_name',
             'uns/reference_sequences/reference_seq_length')
    with h5py.File(existing.path) as handle:
        species, assembly = (metadata_item(handle, path) for path in paths[:2])
        reference = 'uns/reference_sequences/'
        names = metadata_item(handle, reference + 'reference_seq_name')
        lengths = metadata_item(handle, reference + 'reference_seq_length')
        if not (all(isinstance(item, h5py.Dataset) for item in (species, assembly, names, lengths))
                and species.shape == assembly.shape == () and species.dtype.kind in ('O', 'S', 'i', 'u')
                and assembly.dtype.kind in ('O', 'S') and names.ndim == 1
                and names.shape == lengths.shape and len(names) <= 4096
                and names.dtype.kind in ('O', 'S') and lengths.dtype.kind in ('i', 'u')):
            return {}, {}, None
        inspect(handle, require_matrix=False, metadata_paths=paths, max_logical_bytes=1024**2)
        identity = int(species[()]) if species.dtype.kind in ('i', 'u') else species.asstr()[()]
        declarations = dict(species=identity, assembly=assembly.asstr()[()])
        contigs = dict(zip(names.asstr()[:], lengths[:], strict=True))
        if len(contigs) != len(names):
            return {}, {}, None
    checked_file(existing.path, existing.sha256)
    return declarations, contigs, None


def prepare_operation(arguments, context):
    """Ask only for an unresolved scientific value on the selected source."""
    from dataclasses import replace
    from agent.orchestration.scientific_inputs import parameter_requirements, ScientificInputRequired
    if arguments.get('effective_genome_size') is None:
        try:
            declarations, contigs, prerequisite = source_scope(arguments.get('input_path'), context)
        except (OSError, ValueError):
            declarations, contigs, prerequisite = {}, {}, None
        recommendation = recommendation_for(arguments, declarations, contigs)
        if recommendation is None:
            need, = parameter_requirements(context.tool, ('effective_genome_size',))
            waiting = () if prerequisite is None else (prerequisite,)
            raise ScientificInputRequired(replace(need, messages=(SIZE_QUESTION,), waiting_on=waiting))
        return dict(arguments, genome_size_recommendation=recommendation)
    return arguments
def scientific_contract(arguments):
    from agent.orchestration.scientific_inputs import ScientificContract
    return ScientificContract(inputs={'dataset':{'format':'h5ad','paired_fragments':True}},
                              outputs={'peaks':{'format':'bed','table_format':'BED'}},
                              parameters={'required_ports': () if captured_recommendation(arguments) in RECOMMENDATIONS
                                          else ('effective_genome_size',)},
                              effects={'peak_population':'selected_fragment_dataset'})


def parameter_fields(item, arguments, context):
    for field in item['parameters']:
        if field['argument'] == 'genome_size_basis':
            field['editable'] = 'effective_genome_size' in arguments


def edit_arguments(args, edits, recorded, previous, upstream_changed):
    revise_size_settings(args, set(edits))
