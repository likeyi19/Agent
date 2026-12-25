"""One persistent library for common references; task uploads stay in Session storage.

Installation is the explicit sharing boundary. Scientific owners qualify once;
lookup projects exact immutable identities without replay or legal-document checks.
The remaining local-record functions read history and retain private task resources.
"""
from pathlib import Path
from agent.tools.data import go_resources
from agent.schemas.orchestration import _serialize
from .session_state import canonical, digest
from .reference_supplementation import _fail
from contextlib import contextmanager
from contextvars import ContextVar

EPIAGENT_CLASSIFIER_SCOPES = {'EpiAgent-B': 'brain', 'EpiAgent-NT': 'other'}

_SCIENTIFIC_LIBRARY = ContextVar('scientific_resource_library', default=None)


@contextmanager
def scientific_resource_scope(library):
    """Share the deployment library with scientific execution in this operation."""
    token = _SCIENTIFIC_LIBRARY.set(library)
    try:
        yield
    finally:
        _SCIENTIFIC_LIBRARY.reset(token)


def current_scientific_library():
    return _SCIENTIFIC_LIBRARY.get()


def redistribution_files(files):
    """Exclude exact implementation identities, never a filename extension."""
    from agent.tools.data import regulatory_feature_reference, scatac_reference, chromap_reference_index, scatac_qc_reference
    implementations = {m.__file__ for m in (regulatory_feature_reference, scatac_reference,
        chromap_reference_index, scatac_qc_reference)}
    return [row for row in files if row['path'] not in implementations]


def validate_review(value, files, *, legacy=True):
    """Read historical review metadata; new resource installation has no review protocol."""
    if not isinstance(value, dict) or not {'operator', 'provenance', 'reuse_basis'} <= set(value):
        _fail('Invalid historical resource review.')


def _qc_closure(path, sha):
    from agent.tools.data import scatac_qc_reference as owner
    _, bundle, _ = owner.load_scatac_qc_reference_bundle(path, expected_sha256=sha)
    # Existing human/mouse QC scope only; no new annotation parser or format.
    if bundle.contract_version != 'scatac-qc-reference-bundle.v1':
        _fail('This resource handoff supports the existing qualified human/mouse QC bundle.')
    parent = _qc_parent(bundle)
    pins = {r.path: r.sha256 for r in (bundle.parent_manifest, bundle.annotation.resource,
        bundle.tss, bundle.lineage, parent.genome.fasta, parent.genome.fai, parent.ccre.bed)}
    pins[str(path)] = sha
    if parent.annotation is not None:
        pins[parent.annotation.resource.path] = parent.annotation.resource.sha256
    return bundle, pins


def _qc_parent(bundle):
    """Read exact owner lineage without reconstructing or qualifying references."""
    from agent.tools.data._fragment_reference import load
    parent = load(bundle.parent_manifest.path, bundle.parent_manifest.sha256)
    if (parent.reference_identity_sha256 != bundle.parent_reference_identity_sha256
            or parent.genome.ordered_contig_sha256 != bundle.ordered_contig_sha256
            or (parent.species, parent.target_assembly) != (bundle.species, bundle.assembly)):
        _fail('QC scope lineage differs from its qualified parent genome.')
    return parent


def persist(resources, inputs, *, session_id, origin_turn_id, label, qualification=None, publication_source=None):
    """Publish one private owner-qualified reference in the existing catalog."""
    from agent.tools.data.authority_context import VerificationContext
    inputs = _serialize(inputs)
    if set(inputs) == {'qc_reference_manifest_path', 'qc_reference_manifest_sha256'}:
        source = inputs['qc_reference_manifest_path']
        bundle, pins = _qc_closure(source, inputs['qc_reference_manifest_sha256'])
        from agent.tools.data._barcode_qc_binding import resource_qualification
        qualification = resource_qualification(bundle)
        from agent.tools.data import scatac_qc_reference
        # Source reconstruction is a qualification step, not a discovery/read step.
        scatac_qc_reference.reinspect_scatac_qc_reference_bundle_sources(bundle)
        profile = bundle.contract_version
        paths = []
    else:
        _fail('Only the existing QC reference contract is supported.')
    files = VerificationContext().files([*pins, *paths])
    if any(row['sha256'] != pins[row['path']] for row in files if row['path'] in pins):
        _fail('Scientific source bytes differ from the qualified resource pins.')
    q = dict(contract='qualified-scientific-reference.v1', profile=profile, inputs=inputs,
             files=files, qualification=qualification, session_id=session_id,
             origin_turn_id=origin_turn_id, scope='session', review=None)
    return resources.register('scientific-reference:' + digest(q), source,
        input_type='scientific_reference', label=label, attribution='Private qualified scientific reference; no result authority.',
        reference_qualification=q, session_id=session_id)


def validate_record(record):
    from agent.tools.data.scatac_reference import _sha
    q = _serialize(record.reference_qualification)
    if (set(q) != {'contract', 'profile', 'inputs', 'files', 'qualification', 'session_id', 'origin_turn_id', 'scope', 'review'}
            or q['contract'] != 'qualified-scientific-reference.v1'
            or q['scope'] not in ('session', 'deployment')
            or not isinstance(q['qualification'], dict) or not q['qualification']):
        _fail('Invalid scientific resource qualification.')
    key = {'scatac-annotation-peak-resources.v1': 'annotation_spec',
           'scatac-qc-reference-bundle.v1': 'qc_reference_manifest'}.get(q['profile'])
    if (key is None or set(q['inputs']) != {key+'_path', key+'_sha256'}
            or (q['inputs'][key+'_path'], q['inputs'][key+'_sha256']) != (record.source_path, record.source_sha256)
            or not isinstance(q['files'], list) or not 2 <= len(q['files'])):
        _fail('Unknown or inconsistent scientific reference version.')
    for name in ('session_id', 'origin_turn_id'):
        if type(q[name]) is not str or not q[name]: _fail('Missing private origin.')
    paths = set()
    for row in q['files']:
        if (set(row) != {'path', 'sha256', 'size_bytes'} or not Path(row['path']).is_absolute()
                or row['path'] in paths or type(row['size_bytes']) is not int or row['size_bytes'] < 1):
            _fail('Invalid scientific resource pin.')
        paths.add(row['path']); _sha(row['sha256'])
    if not any(r['path'] == record.source_path and r['sha256'] == record.source_sha256 for r in q['files']):
        _fail('Missing reference identity pin.')
    if q['scope'] == 'session':
        if q['review'] is not None or record.session_id != q['session_id']: _fail('Invalid private scope.')
    else:
        if record.session_id is not None: _fail('Invalid deployment scope.')
        validate_review(q['review'], q['files'], legacy=False)


def check_record(resources, record):
    from agent.tools.data.authority_context import VerificationContext
    validate_record(record)
    if resources.load(record.resource_id) != record: _fail('Resource registration changed.')
    q = _serialize(record.reference_qualification)
    files = redistribution_files(q['files'])
    if VerificationContext().files(r['path'] for r in files) != files:
        _fail('Qualified resource bytes changed; admit a new immutable version.')
    return q['inputs']


def _species(value):
    from agent.tools.data.scatac_reference import species_identity
    return species_identity(value) if value in ('human', 'mouse') else value


def _reference_records(input_sets, entries, records):
    for choice in input_sets:
        yield choice.input_set_id, choice.label, choice.execution_inputs, choice.fastq_whitelist
    for entry in entries:
        kind, resource = entry['kind'], entry['resource']
        if kind == 'genome':
            values = dict(genome=resource)
        elif kind in ('regions', 'gene_annotation'):
            port = 'peaks' if kind == 'regions' else 'gene_anno'
            values = dict(species=resource['species'], assembly=resource['assembly'],
                          **{port + '_path': resource['file']['path'], port + '_sha256': resource['file']['sha256']})
        elif kind == 'qc':
            values = resource
        else:
            continue
        yield entry['id'], entry['label'], values, None
    for record in records:
        q = record.reference_qualification
        if record.input_type == 'genome_reference':
            values = dict(genome=dict(**q['requirement'], genome=q['genome']))
        elif record.input_type == 'scientific_reference' and q['scope'] == 'session':
            values = q['inputs']
        else:
            continue
        yield 'source.' + record.resource_id, record.label, values, None


def resource_evidence(input_sets=(), entries=(), records=()):
    '''One component inventory for discovery, questions and invocation in this request.'''
    from dataclasses import asdict
    from agent.tools.data._fragment_reference import load
    from agent.tools.data.scatac_qc_reference import load_scatac_qc_reference_bundle
    result = {}
    for identity, label, values, whitelist in _reference_records(input_sets, entries, records):
        components = {}
        species = assembly = None
        parent = None
        try:
            if 'genome' in values:
                raw = values['genome']
                species, assembly = raw['species'], raw['assembly']
                components['reference'] = dict(raw['genome']['fasta'])
                components['chrom_sizes'] = dict(raw['genome']['fai'], ordered_sizes=raw['genome']['ordered_contig_sha256'], fasta_sha256=raw['genome']['fasta']['sha256'],
                    contig_count=raw['genome']['contig_count'])
            if values.get('qc_reference_manifest_path'):
                _, qc, _ = load_scatac_qc_reference_bundle(values['qc_reference_manifest_path'],
                    expected_sha256=values['qc_reference_manifest_sha256'])
                parent = _qc_parent(qc)
                if values.get('reference_bundle_sha256', qc.parent_manifest.sha256) != qc.parent_manifest.sha256:
                    raise ValueError('Reference grouping differs from its exact QC parent')
                components['gene_anno'] = asdict(qc.annotation.resource)
                path, sha = qc.parent_manifest.path, qc.parent_manifest.sha256
            else:
                path, sha = values.get('reference_bundle_path'), values.get('reference_bundle_sha256')
            if path:
                ref = parent if parent is not None else load(path, sha)
                species, assembly = ref.species, ref.target_assembly
                components.update(reference=asdict(ref.genome.fasta), chrom_sizes=dict(asdict(ref.genome.fai), ordered_sizes=ref.genome.ordered_contig_sha256, fasta_sha256=ref.genome.fasta.sha256,
                    contig_count=ref.genome.contig_count), peaks=asdict(ref.ccre.bed))
            if whitelist is not None:
                components['whitelist'] = dict(whitelist['resource'])
            for port in ('reference', 'index', 'chrom_sizes', 'gene_anno', 'peaks', 'whitelist'):
                if values.get(port + '_path') and values.get(port + '_sha256'):
                    species, assembly = values.get('species', species), values.get('assembly', assembly)
                    components[port] = dict(path=values[port + '_path'], sha256=values[port + '_sha256'])
            if components:
                result[identity] = dict(species=_species(species), assembly=assembly,
                    components={k:{name:v[name] for name in ('path','sha256','ordered_sizes','contig_count','fasta_sha256') if name in v} for k,v in components.items()},
                    component_identity_version=2, label=label)
        except (ValueError, OSError, TypeError, KeyError):
            # Do not hide independently available references. Explicit selection
            # of this invalid entry remains a visible missing-resource question.
            result[identity] = None
    return result


class ScientificResourceLibrary:
    """Shared scientific resources. Installation requires explicit authority."""

    def __init__(self, root):
        self.root = Path(root).expanduser().absolute()
        if self.root != self.root.resolve() or self.root.is_symlink():
            _fail('Resource library must be a canonical directory.')
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / 'index.json'

    def entries(self):
        import json
        if not self.path.exists(): return ()
        if self.path.is_symlink():
            _fail('Invalid scientific resource index.')
        def _json_object_pairs(pairs):
            result = {}
            for key, value in pairs:
                if key in result: _fail('Duplicate scientific index key.')
                result[key] = value
            return result
        def _reject_constant(value): _fail('Nonfinite scientific index value.')
        value = json.loads(self.path.read_text(), object_pairs_hook=_json_object_pairs, parse_constant=_reject_constant)
        if (not isinstance(value, dict) or set(value) != {'version', 'resources'}
                or type(value['version']) is not int or value['version'] != 1 or not isinstance(value['resources'], list)):
            _fail('Unsupported scientific resource index.')
        identities = set()
        for row in value['resources']:
            self.validate_descriptor(row)
            if row['id'] in identities:
                _fail('Scientific resource identity is corrupt.')
            identities.add(row['id'])
        return tuple(value['resources'])

    @staticmethod
    def validate_descriptor(row):
        if (not isinstance(row, dict) or set(row) != {'id', 'kind', 'label', 'version', 'provenance', 'usage', 'resource', 'files'}
                or row['kind'] not in ('object', 'annotation', 'genome', 'qc', 'regions', 'gene_annotation', 'gene_relationship', 'representation_model', 'seam', 'liftover_chain', 'sequence_predictor', 'sequence_generator', 'motif_collection', 'gwas_catalog', 'msbio', 'cosmic_gene_census', 'cellmarker', 'identity_reference', 'unified_marker_reference', 'approved_hgnc', *go_resources.KINDS)
                or row['id'] != digest({k: v for k, v in row.items() if k != 'id'})[:56]):
            _fail('Scientific resource identity is corrupt.')

    def get(self, identity):
        matches = [r for r in self.entries() if r['id'] == identity]
        if len(matches) != 1: _fail('Scientific resource is unavailable.')
        return matches[0]

    def overview(self, entries=None, *, components=None):
        """Factual selection fields only. Keep locations and verification pins private."""
        from agent.orchestration.scientific_inputs import _unsafe_fact_value
        entries = self.entries() if entries is None else entries
        if components is None:
            components = resource_evidence(entries=entries)
        rows = []
        for entry in entries:
            resource = entry['resource']
            row = {key: entry[key] for key in ('id', 'label', 'kind')}
            if entry['id'] in components:
                details = components[entry['id']]
                if not details:
                    continue
                row.update(components=sorted(details['components']), species=details['species'],
                           assembly=details['assembly'])
            if entry['kind'] == 'object':
                row['id'] = resource['object_id']
            if entry['kind'] != 'object' and len(entry['version']) != 64:
                row['version'] = entry['version']
            for name in ('species', 'assembly', 'family', 'method', 'tissue_scope', 'conditions',
                         'purpose', 'input_type', 'semantic_type', 'matrix_semantics', 'model_resource_id', 'batch_label'):
                if name in resource and not _unsafe_fact_value(resource[name]):
                    row[name] = resource[name]
            if entry['kind'] == 'representation_model':
                row['argument'] = 'model_resource_id'
                row['components'] = sorted(resource['files'])
            if resource.get('companions'):
                row['inputs'] = ['weights', *resource['companions']]
                row['input_port'] = 'weights'
            if entry['kind'] == 'sequence_predictor' and resource.get('family') == 'EpiZooSeq':
                from agent.tools.models.epizoo_sequence import bundle_metadata
                metadata = bundle_metadata(resource['bundle']['path'])
                row.update(conditions=metadata['groups'], measurement=metadata['measurement'],
                           cell_context_species=metadata['cell_context_species'])
            rows.append(row)
        return rows

    def register_object(self, identity, label, path, sha, input_type, *, purpose, provenance, properties, companions=None):
        """Store portable bytes once. Preserve the original locator in its owning Session."""
        category = 'models' if input_type == 'model' else 'references'
        destination = self.root.parent / category / 'objects' / (digest(provenance) if companions else sha)
        owned = self._copy_file(path, sha, destination)
        resource = dict(object_id=identity, input_type=input_type, purpose=purpose,
                        file=dict(path=owned, sha256=sha), **properties)
        if companions:
            resource['companions'] = {
                role: dict(path=self._copy_file(pin['path'], pin['sha256'], destination), sha256=pin['sha256'])
                for role, pin in companions.items()
            }
        files = [resource['file'], *resource.get('companions', {}).values()]
        entry = dict(kind='object', label=label, version=sha, resource=resource,
                     provenance=provenance, usage='Shared laboratory computation',
                     files=sorted((dict(pin, size_bytes=Path(pin['path']).stat().st_size) for pin in files),
                                  key=lambda pin: pin['path']))
        return self._insert(entry)

    def check(self, entry):
        from agent.tools.data.authority_context import VerificationContext, current
        if self.get(entry['id']) != entry: _fail('Scientific resource index changed.')
        if entry['kind'] in ('unified_marker_reference', 'approved_hgnc'):
            from agent.tools.analysis.unified_annotation import pinned_files
            pinned_files(entry)
        if (current() or VerificationContext()).files(r['path'] for r in entry['files']) != entry['files']:
            _fail('Scientific resource bytes changed; install a new immutable version.')
        return entry['resource']

    def install(self, kind, resource, *, label, version, provenance, usage, own_files=False):
        """Explicit operator/shared-use installation, with one owner qualification.

        Index existing files in place. Exact repeated installation checks integrity
        and returns the same entry without repeating scientific qualification.
        """
        import fcntl, os, tempfile
        from agent.tools.data.authority_context import VerificationContext
        from .input_sets import _label
        resource = _serialize(resource)
        for text in (label, version, provenance, usage): _label(text)
        if own_files:
            resource = self._own_files(kind, resource, version)
        qualifier = None
        if kind in ('unified_marker_reference', 'approved_hgnc'):
            from agent.tools.analysis import unified_annotation as owner
            pins = owner.resource_files(resource, kind=kind)
            qualifier = lambda: owner.qualify(resource, kind=kind)
        elif kind == 'motif_collection':
            from agent.tools.analysis import chromvar
            pins = {resource[k]['path']:resource[k]['sha256'] for k in ('pfm','metadata')}
            qualifier = lambda: chromvar.qualify_resource(resource)
        elif kind == 'msbio':
            from agent.tools.analysis import msbio
            pins = msbio.resource_files(resource)
            qualifier = lambda: msbio.qualify(resource)
        elif kind == 'gwas_catalog':
            from agent.tools.analysis import gwas_catalog as owner
            pins = owner.file_pins(resource)
            qualifier = lambda: owner.qualify(resource)
        elif kind == 'sequence_generator':
            from agent.tools.analysis import sequence_generation
            pins = {resource[k]['path']:resource[k]['sha256'] for k in ('checkpoint','config','metadata')}
            qualifier = lambda: sequence_generation.qualify_resource(resource)
        elif kind == 'sequence_predictor':
            from agent.tools.analysis import epizoo_sequence, sequence_prediction, sequence_optimization
            if resource.get('schema') == epizoo_sequence.RESOURCE:
                pins = {resource['bundle']['path']: resource['bundle']['sha256']}
                qualifier = lambda: epizoo_sequence.qualify_resource(resource)
            else:
                owner = sequence_optimization if resource.get('schema') == sequence_optimization.RESOURCE else sequence_prediction
                pins = {r['path']: r['sha256'] for r in [*resource['checkpoints'], resource['metadata']]}
                qualifier = lambda: owner.qualify_resource(resource)
        elif kind in go_resources.KINDS:
            from agent.tools.data.scatac_reference import _sha
            if set(resource['file']) != {'path', 'sha256'}:
                _fail('An exact GO reference file is required.')
            _sha(resource['file']['sha256'])
            pins = {resource['file']['path']: resource['file']['sha256']}
            qualifier = lambda: go_resources.qualify(kind, resource)
        elif kind == 'gene_relationship':
            from agent.tools.data import gene_relationships
            from agent.tools.data.scatac_reference import _sha
            if set(resource) != {'file', *gene_relationships.FIELDS} or set(resource['file']) != {'path', 'sha256'}:
                _fail('Exact two-species gene relationship metadata and file required.')
            _sha(resource['file']['sha256'])
            pins = {resource['file']['path']: resource['file']['sha256']}
            qualifier = lambda: gene_relationships.qualify(resource)
        elif kind == 'cosmic_gene_census':
            from agent.tools.data.scatac_reference import _sha
            from epizoo.inference.variant_prioritization import read_cgc_tier1
            if set(resource) != {'species', 'assembly', 'file'} or set(resource['file']) != {'path', 'sha256'}:
                _fail('Exact Cancer Gene Census TSV, species and assembly required.')
            for key in ('species', 'assembly'):
                _label(resource[key])
            _sha(resource['file']['sha256'])
            pins = {resource['file']['path']: resource['file']['sha256']}
            qualifier = lambda: read_cgc_tier1(resource['file']['path'])
        elif kind in ('regions', 'gene_annotation'):
            # Exact operator-declared components. Native packages parse their
            # scientific content; installation does not qualify a whole bundle.
            from agent.tools.data.scatac_reference import _sha
            keys = {'species', 'assembly', 'file'} | ({'coordinate_system'} if kind == 'regions' else set())
            if (set(resource) != keys or set(resource['file']) != {'path','sha256'}
                    or kind == 'regions' and resource['coordinate_system'] != 'zero_based_half_open'):
                _fail('Exact declared native reference component required.')
            for key in ('species','assembly'): _label(resource[key])
            _sha(resource['file']['sha256'])
            pins = {resource['file']['path']:resource['file']['sha256']}
            qualifier = lambda: None
        elif kind == 'genome':
            from agent.tools.data import scatac_reference as r, regulatory_feature_reference as owner
            from agent.tools.data.chromap_reference_index import verify_fasta_fai
            from types import SimpleNamespace
            if set(resource) != {'species', 'assembly', 'genome'}: _fail('Genome species, assembly and exact FASTA/FAI required.')
            owner.validate_species(resource['species']); r._text(resource['assembly'])
            g = dict(resource['genome'])
            for key in ('fasta', 'fai'):
                r._resource(g[key]); g[key] = r.ResourceIdentity(g[key]['path'], g[key]['sha256'], r.SourceProvenance(**g[key]['provenance']))
            genome = r.GenomeReference(**g)
            pins = {v.path: v.sha256 for v in (genome.fasta, genome.fai)}
            qualifier = lambda: verify_fasta_fai(SimpleNamespace(genome=genome))
        elif kind == 'qc':
            if set(resource) != {'qc_reference_manifest_path', 'qc_reference_manifest_sha256'}: _fail('Exact QC reference required.')
            from agent.tools.data import scatac_qc_reference as owner
            # Existing QC owner supplies its content closure and scientific identity.
            bundle, pins = _qc_closure(resource['qc_reference_manifest_path'], resource['qc_reference_manifest_sha256'])
            qualifier = lambda: owner.reinspect_scatac_qc_reference_bundle_sources(bundle)
        elif kind == 'liftover_chain':
            from agent.tools.data.liftover_chain import qualify
            pins={resource[k]['path']:resource[k]['sha256'] for k in ('chain','input_fai','destination_fai')}
            qualifier=lambda: qualify(resource)
        elif kind == 'seam':
            pins = {resource['checkpoint']['path']:resource['checkpoint']['sha256']}
            def qualifier():
                if set(resource) != {'checkpoint'}:
                    _fail('Select the pretrained SEAM checkpoint.')
        elif kind == 'representation_model':
            def qualifier():
                method = resource['method']
                roles = {'frequency', 'vocabulary', 'checkpoint'}
                if resource.get('task') == 'cell_type_classification':
                    roles.add('classes')
                if 'official_classifier' in resource:
                    expected = EPIAGENT_CLASSIFIER_SCOPES
                    if (method != 'epiagent' or resource.get('official_classifier') not in expected
                            or resource.get('tissue_scope') != expected[resource['official_classifier']]):
                        _fail('Official classifier family or tissue scope differs.')
                    roles.add('classes')
                if method == 'epizoo':
                    roles.add('filter')
                if (set(resource['files']) != roles or method not in ('epizoo', 'epiagent')
                        or resource['species'] not in (('human',) if method == 'epiagent' else ('human','mouse'))):
                    _fail('Model resource roles or species differ from the native method.')
            pins = {v['path']:v['sha256'] for v in resource['files'].values()}
        else:
            _fail('Only explicit common scientific reference roles can enter the library.')
        files = VerificationContext().files(pins)
        if any(f['sha256'] != pins[f['path']] for f in files): _fail('Resource checksum differs from its declared identity.')
        entry = dict(kind=kind, label=label, version=version, provenance=provenance, usage=usage, resource=resource, files=files)
        return self._insert(entry, qualifier)

    def _insert(self, entry, qualifier=None):
        import fcntl, os, tempfile
        from agent.tools.data.authority_context import VerificationContext
        kind, resource = entry['kind'], entry['resource']
        entry = dict(id=digest(entry)[:56], **entry)
        with (self.root / '.index.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            rows = self.entries()
            def same_resource(row):
                if row['kind'] != kind:
                    return False
                if kind == 'object':
                    return row['resource']['object_id'] == resource['object_id'] and row['provenance'] == entry['provenance']
                if kind != 'genome':
                    return row['resource'] == resource
                # Future duplicate installations reuse exact genome bytes and
                # declarations. Historical aliases stay intact. Size-equivalent
                # FAI inputs with different FASTAs are only native-port aliases,
                # never the same mapping/sequence reference.
                old = row['resource']
                return (all(old[k] == resource[k] for k in ('species','assembly'))
                    and all(old['genome'][k] == resource['genome'][k] for k in ('contig_count','ordered_contig_sha256'))
                    and all(old['genome'][k]['sha256'] == resource['genome'][k]['sha256'] for k in ('fasta','fai')))
            existing = sorted((r for r in rows if same_resource(r)), key=lambda r:r['id'])
            if existing:
                if len(existing) != 1 and kind != 'genome': _fail('Duplicate scientific resources in the library.')
                self.check(existing[0])
                return existing[0]
            if qualifier is not None:
                qualifier()
                if VerificationContext().files(row['path'] for row in entry['files']) != entry['files']:
                    _fail('Resource changed during scientific validation.')
            content = canonical(dict(version=1, resources=[*rows, entry]))
            fd, name = tempfile.mkstemp(dir=self.root, prefix='.index-')
            try:
                with os.fdopen(fd, 'wb') as stream:
                    stream.write(content); stream.flush(); os.fsync(stream.fileno())
                os.replace(name, self.path)
                fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
                try: os.fsync(fd)
                finally: os.close(fd)
            finally:
                Path(name).unlink(missing_ok=True)
        return entry

    @staticmethod
    def _publish(path, content):
        """Atomically publish an immutable scientific specification."""
        import os, tempfile
        fd, name = tempfile.mkstemp(dir=path.parent, prefix='.reference-')
        try:
            with os.fdopen(fd, 'wb') as stream:
                stream.write(content); stream.flush(); os.fsync(stream.fileno())
            try: os.link(name, path)
            except FileExistsError:
                if path.is_symlink() or path.read_bytes() != content: _fail('Installed reference specification changed.')
            fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try: os.fsync(fd)
            finally: os.close(fd)
        finally:
            Path(name).unlink(missing_ok=True)

    def _copy_file(self, path, sha, directory):
        """Own exact bytes independently of the upload inode and its lifetime."""
        import hashlib, os, shutil, tempfile
        from agent.tools.data.scatac_reference import _sha
        _sha(sha)
        source = Path(path)
        if directory.resolve() != directory: _fail('Library file directory changed.')
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / source.name
        size = source.stat().st_size
        if target.exists() or target.is_symlink():
            if target.is_symlink() or target.stat().st_size != size:
                _fail('Installed scientific file changed.')
            with target.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != sha:
                    _fail('Installed scientific file changed.')
            return str(target)
        if shutil.disk_usage(directory).free < size:
            _fail('Insufficient library space for the shared reference.')
        fd, temporary = tempfile.mkstemp(dir=directory, prefix='.copy-')
        try:
            checksum = hashlib.sha256(); copied = 0
            with os.fdopen(fd, 'wb') as writer, source.open('rb') as reader:
                while block := reader.read(1024 * 1024):
                    copied += len(block)
                    if copied > size: _fail('Scientific source changed during copying.')
                    writer.write(block); checksum.update(block)
                writer.flush(); os.fsync(writer.fileno())
            if copied != size or checksum.hexdigest() != sha:
                _fail('Scientific source changed during copying.')
            try: os.link(temporary, target)
            except FileExistsError:
                # Another importer may have published this exact content.
                return self._copy_file(path, sha, directory)
            fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try: os.fsync(fd)
            finally: os.close(fd)
            fd = os.open(directory.parent, os.O_RDONLY | os.O_DIRECTORY)
            try: os.fsync(fd)
            finally: os.close(fd)
            return str(target)
        finally:
            Path(temporary).unlink(missing_ok=True)

    def _own_files(self, kind, resource, version):
        """Relocate only each supported owner's explicit reference closure."""
        from dataclasses import asdict, replace
        import re
        from agent.tools.data import scatac_reference as parent, scatac_qc_reference as qc
        storage = self.root.parent
        installed = [f for entry in self.entries() for f in entry['files']]

        def copy(row, category, release=None):
            directory = storage / category
            name = Path(row['path']).name
            existing = next((Path(f['path']) for f in installed if f['sha256'] == row['sha256']
                             and Path(f['path']).name == name and Path(f['path']).is_relative_to(directory)), None)
            if existing is not None:
                destination = existing.parent
            else:
                if release is not None:
                    directory = directory / release
                destination = directory / row['sha256']
            return dict(row, path=self._copy_file(row['path'], row['sha256'], destination))

        def manifest(raw, category):
            import hashlib
            sha = hashlib.sha256(raw).hexdigest()
            path = storage / 'references' / category / (sha + '.json')
            if path.parent.resolve() != path.parent: _fail('Library manifest directory changed.')
            path.parent.mkdir(parents=True, exist_ok=True)
            self._publish(path, raw)
            return dict(path=str(path), sha256=sha, size_bytes=len(raw))
        categories = {'regions':'references/regulatory-elements', 'gene_annotation':'references/gene-annotations',
                      'gene_relationship':'references/gene-relationships', 'cosmic_gene_census':'databases/cosmic',
                      **dict.fromkeys(go_resources.KINDS, 'references/ontologies/go')}
        if kind in categories:
            return dict(resource, file=copy(resource['file'], categories[kind]))
        if kind in ('unified_marker_reference', 'approved_hgnc'):
            resource = dict(resource, approved_hgnc=copy(resource['approved_hgnc'], 'references/gene-annotations/hgnc'))
            if kind == 'approved_hgnc':
                return resource
            release = version if re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}', version) else digest(version)
            return dict(resource, database=copy(resource['database'], 'databases/marker-reference', release))
        if kind == 'genome':
            genome = dict(resource['genome'])
            return dict(resource, genome=dict(genome, fasta=copy(genome['fasta'], 'references/genomes'),
                                              fai=copy(genome['fai'], 'references/genomes')))
        if kind == 'liftover_chain':
            return dict(resource, chain=copy(resource['chain'], 'references/liftover'),
                        input_fai=copy(resource['input_fai'], 'references/genomes'),
                        destination_fai=copy(resource['destination_fai'], 'references/genomes'))
        if kind == 'qc':
            bundle, _ = _qc_closure(resource['qc_reference_manifest_path'], resource['qc_reference_manifest_sha256'])
            _, original, _ = parent.load_scatac_reference_bundle(bundle.parent_manifest.path,
                expected_sha256=bundle.parent_manifest.sha256)
            values = original.to_dict()
            for key in ('fasta', 'fai'): values['genome'][key] = copy(values['genome'][key], 'references/genomes')
            values['ccre']['bed'] = copy(values['ccre']['bed'], 'references/regulatory-elements')
            if values['annotation'] is not None:
                values['annotation']['resource'] = copy(values['annotation']['resource'], 'references/gene-annotations')
            relocated = parent.validate_scatac_reference_bundle(values)
            parent_file = manifest(parent.canonical_reference_bundle_bytes(relocated), 'regulatory-elements')
            result = replace(bundle, parent_manifest=qc.QCResource(**parent_file),
                annotation=replace(bundle.annotation, resource=qc.QCResource(**copy(asdict(bundle.annotation.resource), 'references/gene-annotations'))),
                tss=qc.QCResource(**copy(asdict(bundle.tss), 'references/qc')), lineage=qc.QCResource(**copy(asdict(bundle.lineage), 'references/qc')))
            result = replace(result, resource_identity_sha256=qc._identity(result))
            output = manifest(qc.canonical_qc_reference_bundle_bytes(result), 'qc')
            return dict(qc_reference_manifest_path=output['path'], qc_reference_manifest_sha256=output['sha256'])
        _fail('This resource kind does not support library-owned copying.')

    def install_chain(self, chain_path, input_genome, destination_genome, **metadata):
        from agent.tools._file_identity import file_closure
        def selected(entry):
            if entry['kind'] != 'genome' or self.get(entry['id']) != entry:
                _fail('Select an installed genome for each end of the chain.')
            return self.check(entry)
        source, destination = map(selected, (input_genome, destination_genome))
        chain, = file_closure([Path(chain_path).resolve()])
        def fai(genome):
            return file_closure([genome['genome']['fai']['path']])[0]
        resource = dict(chain=chain, input_species=source['species'], input_assembly=source['assembly'],
            destination_species=destination['species'], destination_assembly=destination['assembly'],
            input_fai=fai(source), destination_fai=fai(destination), source=metadata['provenance'], usage=metadata['usage'])
        return self.install('liftover_chain', resource, **metadata)

    def install_epizoo_sequence_model(self, bundle, **metadata):
        from agent.tools.analysis.epizoo_sequence import RESOURCE
        from agent.tools._file_identity import file_closure

        pin, = file_closure([Path(bundle).resolve()])
        return self.install('sequence_predictor', dict(schema=RESOURCE, family='EpiZooSeq', bundle=pin), **metadata)

    def install_seam(self, checkpoint, **metadata):
        from agent.tools._file_identity import file_closure
        pin, = file_closure([Path(checkpoint).resolve()])
        return self.install('seam', {'checkpoint':pin}, **metadata)

    def install_genome(self, fasta_path, fai_path, *, species, assembly, label, version, provenance, usage, own_files=False):
        """Install external FASTA/FAI directly, without an experimental dataset or Run."""
        from dataclasses import asdict
        from agent.tools.data import scatac_reference as r
        fasta, fai = (r._source_path(p) for p in (fasta_path, fai_path))
        fasta_sha = r._file_hash(fasta, fasta=True)
        contigs, fai_sha, ordered = r._inspect_fai(fai, fasta.stat().st_size)
        source = r.SourceProvenance(basis='caller_supplied', source=provenance)
        genome = r.GenomeReference(r.ResourceIdentity(str(fasta), fasta_sha, source),
            r.ResourceIdentity(str(fai), fai_sha, source), len(contigs), ordered)
        return self.install('genome', dict(species=species, assembly=assembly, genome=asdict(genome)),
            label=label, version=version, provenance=provenance, usage=usage, own_files=own_files)

def install_private(resources, session_id, resource_id, *, shared_use):
    """Explicit shared-future-use action over a Session-owned scientific reference.

    Ordinary uploads never call this action. Required reference components become
    library-owned copies; genomes share only FASTA/FAI, never task feature axes.
    """
    if shared_use is not True or resources.library is None:
        _fail('Explicit shared use and a configured scientific library are required.')
    record = resources.load(resource_id)
    if record.input_type not in ('scientific_reference', 'genome_reference', 'regulatory_reference'):
        _fail('Experimental uploads cannot be installed as common references.')
    if (record.session_id or record.reference_qualification.get('session_id')) != session_id:
        _fail('Only this Session\'s private reference may be installed for shared use.')
    from . import reference_supplementation as refs
    value = refs.check_record(resources, record)
    if record.input_type == 'scientific_reference':
        if 'annotation_spec_path' in value:
            _fail('Retired annotation references remain historical records; install native gene annotation and unified marker support separately.')
        kind, resource = 'qc', value
    elif record.input_type in ('regulatory_reference', 'genome_reference'):
        from dataclasses import asdict
        kind = 'genome'
        if record.input_type == 'regulatory_reference':
            resource = dict(species=asdict(value.species), assembly=value.target_assembly, genome=asdict(value.genome))
        else:
            resource = dict(**_serialize(record.reference_qualification['requirement']), genome=value)
    else:
        _fail('Experimental uploads cannot be installed as common references.')
    return resources.library.install(kind, resource, label=record.label, version=record.source_sha256,
        provenance=record.attribution, usage='Explicit user designation for shared future laboratory computation; reference bytes are not offered for download.',
        own_files=True)


def object_member(entry):
    """Resolve the same atomic file operand as an upload."""
    obj = entry['resource']
    return dict(resource_id=entry['id'], object_id=obj['object_id'], record_sha256=digest(entry), label=entry['label'],
                source_path=obj['file']['path'], source_sha256=obj['file']['sha256'],
                input_type=obj['input_type'], shared=True, companions=obj.get('companions', {}),
                semantic_type=obj.get('semantic_type'))


def registrations(library, session_id):
    return {entry['resource']['object_id']: entry['id'] for entry in library.entries()
            if entry['kind'] == 'object' and entry['provenance']['session'] == digest(session_id)}


def sharing_view(state, library):
    if library is None:
        return ()
    recommendations = {key: row['reuse'] for key, row in state.objects.items() if row.get('reuse')}
    if not recommendations:
        return ()
    registered = registrations(library, state.session_id)
    return tuple(dict(row, object_id=key, **({'status': 'registered', 'resource_id': registered[key]}
                 if key in registered else {})) for key, row in recommendations.items())


def result_files(sessions, state, identities):
    """Resolve only file products of the named verified result groups."""
    from .turn_context import result_groups, result_steps
    from agent.orchestration.prior_outputs import bindings_for_outputs, source_port
    app = sessions._application
    selected = set(identities)
    if not selected:
        return
    groups = result_groups({'dialogue': {'direct': True}}, state)
    outputs = {out: g['handle'] for g in groups if g['handle'] in selected for out in g['outputs']}
    accepted = result_steps(sessions, outputs)
    seen = set()
    for out, views in bindings_for_outputs(outputs, app.run_store, app.registry, accepted=accepted):
        step = accepted[out.run_id, out.step_id][0]
        for binding in views:
            port = source_port(app.registry, step.tool_name, binding.source_port, result=step.result)
            handle = outputs[out]
            if handle in seen:
                continue
            seen.add(handle)
            field = port.members[0].field_name
            if field == 'manifest_path' and port.name == 'model':
                from agent.tools.analysis.cell_representation import portable_model
                exported = portable_model(step.tool_name, step.result)
                if exported:
                    yield handle, dict(label=step.step_id + ' · model', input_type='model', semantic_type=binding.semantic_type,
                                       producer=step.tool_name, binding=binding, **exported)
                continue
            if not field.endswith('_path') or field == 'manifest_path':
                continue
            path = step.result[field]
            sha = step.result.get(port.accepted_file_sha256_field or field.removesuffix('_path') + '_sha256')
            if not sha:
                continue
            yield handle, dict(label=step.step_id + ' · ' + port.name if len(views) > 1 else out.name, input_type='h5ad' if path.endswith('.h5ad') else 'attachment',
                               semantic_type=binding.semantic_type, producer=step.tool_name,
                               path=path, sha=sha, binding=binding)


def involved_objects(sessions, state, interaction, targets):
    """This response's operands and products, with decisions from their owners."""
    resources = getattr(sessions, '_reference_resources', None)
    if not resources or not resources.library:
        return []
    prior = next(i for i in state.interactions if i.turn_id == interaction.turn_id)
    admission = prior.admitted or {}
    objects = {}
    for arguments in admission.get('file_inputs', {}).values():
        for pins in arguments.values():
            for pin in pins:
                if not pin.get('shared'):
                    objects['source.' + pin['resource_id']] = dict(label=pin['label'], origin='upload')
    selected = set(admission.get('input_results', ()))
    from .turn_context import result_groups
    named = {(t['revision_id'], t['output_name']) for t in targets if t}
    if admission.get('kind') == 'execute' or (interaction.admitted or {}).get('completion_run_id'):
        selected.update(o.identity for r in state.results if r.run_id == (interaction.admitted or {}).get('completion_run_id')
                        for o in r.outputs if o.run_id == r.run_id)
    if named:
        for group in result_groups({'dialogue': {'direct': True}}, state):
            if any((m['revision_id'], m['output_name']) in named for m in group['members']):
                selected.add(group['handle'])
    for key, item in result_files(sessions, state, selected):
        objects[key] = {k: item[k] for k in ('label', 'producer', 'semantic_type')}
    registered = registrations(resources.library, state.session_id)
    return [dict(object_id=key, **row,
                 status='registered' if key in registered else state.objects.get(key, {}).get('reuse', {}).get('status', 'none'))
            for key, row in objects.items()]


def recommend(sessions, session_id, turn_id, offered, recommendations):
    from dataclasses import replace
    from agent.orchestration.scientific_inputs import _unsafe_fact_value
    choices = {row['object_id']: row['label'] for row in offered if row['status'] == 'none'}
    if not choices or not isinstance(recommendations, list) or not recommendations:
        return

    def update(state):
        objects = dict(state.objects)
        for row in recommendations:
            if not isinstance(row, dict):
                continue
            key, reason = row.get('object_id'), row.get('reason')
            if (not isinstance(key, str) or key not in choices or objects.get(key, {}).get('reuse')
                    or not isinstance(reason, str) or not reason.strip() or _unsafe_fact_value(reason)):
                continue
            objects[key] = dict(objects.get(key, {}), reuse=dict(turn_id=turn_id, status='pending',
                                label=choices[key], reason=reason))
        return replace(state, objects=objects)

    sessions._store._update(session_id, update)


def decide(sessions, resources, session_id, identity, action):
    """Only an explicit share action releases bytes to the laboratory."""
    from dataclasses import replace
    library = resources.library
    if not library:
        _fail('A shared library is not configured.')
    state = sessions.load(session_id)
    registered = registrations(library, session_id)
    if identity in registered:
        return dict(status='registered', resource_id=registered[identity])
    obj = state.objects.get(identity, {})
    decision = obj.get('reuse')
    if action in ('decline', 'reconsider'):
        if not decision or decision['status'] != ('pending' if action == 'decline' else 'declined'):
            _fail('This recommendation has changed.')
        decision = dict(decision, status='pending' if action == 'reconsider' else 'declined')
    elif action != 'share':
        _fail('Choose a resource action.')
    else:
        provenance = dict(session=digest(session_id))
        properties = dict(obj.get('facts', {}))
        companions = {}
        if identity.startswith('source.'):
            record = resources.load(identity.removeprefix('source.'))
            if record.session_id != session_id:
                _fail('Only the owning Session may share this file.')
            if record.reference_qualification or record.source_index:
                _fail('Share the complete qualified reference with its required companion files.')
            label, path, sha = record.label, record.source_path, record.source_sha256
            kind = record.input_type
            provenance.update(registration=record.record_sha256, attribution=record.attribution)
        else:
            from agent.orchestration.prior_outputs import validate_binding
            item = dict(result_files(sessions, state, [identity])).get(identity)
            if not item:
                _fail('The selected result has no verified portable file.')
            binding = item['binding']
            app = sessions._application
            validate_binding(binding, store=app.run_store, registry=app.registry, integrity=True)
            provenance.update(binding=binding.to_dict())
            properties.update(item.get('properties', {}), semantic_type=item['semantic_type'])
            companions = item.get('companions', {})
            label, path, sha, kind = (item[k] for k in ('label', 'path', 'sha', 'input_type'))
        decision = dict(decision or dict(label=label, reason='', turn_id=None), status='pending', confirmed=True)

    def update(live):
        current = live.objects.get(identity, {})
        if current.get('reuse') != obj.get('reuse'):
            _fail('This recommendation has changed.')
        return replace(live, objects={**live.objects, identity: dict(current, reuse=decision)})

    sessions._store._update(session_id, update)
    if action != 'share':
        return dict(status=decision['status'])
    try:
        entry = library.register_object(identity, label, path, sha, kind,
            purpose=decision['reason'] or label, provenance=provenance,
            properties=properties, companions=companions)
    except OSError as error:
        import os
        _fail(os.strerror(error.errno) if error.errno else 'The resource file could not be stored.')
    # Keep the decision on the object. The catalog remains authoritative for publication.
    obj = dict(obj, reuse=decision)
    decision = dict(decision, status='registered', resource_id=entry['id'])
    sessions._store._update(session_id, update)
    return dict(status='registered', resource_id=entry['id'])
