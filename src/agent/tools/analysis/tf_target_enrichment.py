"""Prepare TF target inputs and publish exact Metascape report imports."""

import csv
import json
from pathlib import Path
import shutil
import tempfile
from time import monotonic

from agent.schemas.orchestration import _serialize
from agent.schemas.verification_authority import digest
from agent.tools._file_identity import checked_file, file_closure, snapshots, unchanged
from agent.tools._native_process import call
from agent.tools.data.authority_context import current
from . import metascape_results as native, msbio, tf_target_figures, tf_target_inputs as inputs
from .native_publication import NativePublication
from .sequence_prediction import write

TOOL = 'enrich_transcription_factor_targets'
KIND = 'tf_target_enrichment'
CONTRACT = KIND + '.v1'
IMPORT_PROFILE = digest([CONTRACT, 'named Metascape input export and report import'])
PROFILE = digest([CONTRACT, 'official MSBio, named Metascape input export and report import'])
VERIFIER = dict(id='agent.' + KIND, compatibility_version='1')
PLOT_PARAMETERS = frozenset({'top_terms'})
PLOT_SOURCE = ('plot_source_path', 'plot_source_sha256')
FIGURES = (('tf-targets.png', 'tf_target_significance'),)
DELIVERY_FILES = {
    'metascape-input.csv': ('Exact Metascape multiple-gene-list input', 'text/csv'),
    'gene-lists.json': ('Prepared lists and exact source identities', 'application/json'),
    'metascape-provenance.json': ('Metascape report, settings and source identities', 'application/json'),
    'native-results.zip': ('Original Metascape report archive', 'application/zip'),
    'original-submission.txt': ('Exact submitted gene-list file accompanying the archive', 'text/plain'),
    'tf-target-statistics.tsv': ('Reported Metascape TF target statistics and list memberships', 'text/tab-separated-values'),
    'tf-targets.png': ('Metascape TF target enrichment significance', 'image/png'),
    'tf-targets.pdf': ('Metascape TF target enrichment significance (PDF)', 'application/pdf'),
}
NATIVE_DELIVERY_FILES = {
    'native-results.zip': ('Native MSBio output files', 'application/zip'),
    'metascape-provenance.json': ('MSBio release, settings and source identities', 'application/json'),
}
FACT_FIELDS = ('status', 'n_lists', 'n_reported', 'summary')
RESULT_FIELDS = dict(status=(str,), n_lists=(int,), n_reported=(int,), summary=(dict,),
                     runtime_seconds=(float,), manifest_path=(str,), manifest_sha256=(str,),
                     table_path=(str,), table_sha256=(str,))
arguments = _serialize


def publication_files(value):
    names = set(value['output_files'])
    expected = {'gene-lists.json', 'metascape-input.csv'}
    if value['result']['status'] in ('imported', 'native_completed'):
        expected.update(('native-results.zip', 'tf-target-statistics.tsv', 'metascape-provenance.json'))
        if value['result']['status'] == 'imported':
            expected.add('original-submission.txt')
        if value['result']['summary']['has_figure']:
            expected.update(('tf-targets.png', 'tf-targets.pdf'))
    if names != expected or len(names) != len(value['output_files']):
        raise ValueError('Invalid TF target publication membership.')
    return names


def delivery_files(value):
    files = {name: DELIVERY_FILES[name] for name in publication_files(value)}
    return files | NATIVE_DELIVERY_FILES if value['result']['status'] == 'native_completed' else files


def delivery_file_definition(name):
    return NATIVE_DELIVERY_FILES.get(name)


publication = NativePublication(tool=TOOL, kind=KIND, contract=CONTRACT, profile=PROFILE, verifier=VERIFIER,
    files=publication_files, arguments=arguments, historical_profiles=(IMPORT_PROFILE,),
    outputs=lambda value: {'table': 'metascape-input.csv'})
load, result, verify_result = publication.load, publication.result, publication.verify_result


def enrich_transcription_factor_targets(output_dir, *, action=None, mode=None, genes=None, gene_sets=None,
        species=None, identifier_namespace=None, study_format=None, gene_column=None, group_column=None,
        model_scope=None, population_scope=None, mutation_cancer_scope=None, model_results=None, populations=None,
        mutation_cancers=None, metascape_details=None, msbio_resource=None, msbio_resource_id=None,
        msbio_parameters=None,
        submission_format=None, top_terms=20, gene_table_schema=None, candidate_bindings=None,
        study_path=None, study_sha256=None, archive_path=None, archive_sha256=None,
        submitted_path=None, submitted_sha256=None, candidates_path=None, comparison_candidates_path=None,
        prepared_path=None, prepared_sha256=None, plot_source_path=None, plot_source_sha256=None):
    return execute({key: value for key, value in locals().items() if value is not None})


def execute(values, execution_identity=None):
    args = _serialize(values)
    return call('tf_target_enrichment', dict(values=args, execution_identity=execution_identity),
                lambda: _execute(args, execution_identity))


def _write_statistics(path, rows):
    fields = ('list_name', 'resource', 'category', 'category_id', 'term_id', 'description', 'status', 'membership',
              *native.STATISTICS, 'target_gene_ids', 'target_gene_symbols')
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fields, delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)


def _ordered_lists(prepared):
    return {name: prepared['lists'][name] for name in prepared['list_order']}


def _publication_sources(path, sha, names):
    previous, _ = load(path, sha)
    files = {Path(pin['path']).name: pin for pin in previous['files']}
    pins = {path: sha}
    for name in names:
        pin = files[name]
        pins[pin['path']] = pin['sha256']
    return previous, pins


def _replot(root, args):
    path, sha = (args[key] for key in PLOT_SOURCE)
    previous, _ = load(path, sha)
    ignore = {'output_dir', *PLOT_PARAMETERS, *PLOT_SOURCE}
    if ({k: v for k, v in args.items() if k not in ignore} !=
            {k: v for k, v in previous['arguments'].items() if k not in ignore}):
        raise ValueError('Figure edits must retain the accepted scientific inputs.')
    if previous['result']['status'] not in ('imported', 'native_completed'):
        raise ValueError('A figure edit requires accepted TF target statistics.')
    names = publication_files(previous) - {'tf-targets.pdf', 'tf-targets.png'}
    _, pins = _publication_sources(path, sha, names)
    before = snapshots(pins)
    for name in names:
        source = Path(path).with_name(name)
        shutil.copyfile(checked_file(source, pins[str(source)]), root/name)
    prepared = json.loads((root/'gene-lists.json').read_text())
    with (root/'tf-target-statistics.tsv').open(encoding='utf-8', newline='') as stream:
        rows = [{**row, 'log10_p': native._stat(row['log10_p'], 'log10_p'),
                 'p_value': native._stat(row['p_value'], 'p_value')}
                for row in csv.DictReader(stream, delimiter='\t')]
    tf_target_figures.render(root, _ordered_lists(prepared), rows, args.get('top_terms', 20))
    result = previous['result']
    result['summary']['has_figure'] = (root/'tf-targets.png').is_file()
    return result, previous['provenance'], pins, before


def _native_parameters(args, lists):
    parameters = dict(args.get('msbio_parameters') or {})
    if parameters.keys() - {*msbio.CLI_OPTIONS, *msbio.SETTINGS}:
        raise ValueError('Select documented MSBio species, ID conversion or enrichment settings.')
    declared_species = {item['species'] for item in lists.values() if item.get('species')}
    tax_ids = {msbio.taxon(species) for species in declared_species}
    if None in tax_ids or len(tax_ids) > 1:
        raise ValueError('One MSBio multiple-list job requires one supported declared source species.')
    if tax_ids:
        tax_id = str(next(iter(tax_ids)))
        if 'source_tax_id' in parameters and str(msbio.taxon(parameters['source_tax_id'])) != tax_id:
            raise ValueError('The MSBio source taxonomy differs from the declared gene lists.')
        parameters.setdefault('source_tax_id', tax_id)
    parameters['one_list'] = len(lists) == 1
    return parameters


def _compute(root, args, lists, entry):
    parameters = _native_parameters(args, lists)
    with tempfile.TemporaryDirectory(prefix='.msbio-', dir=root) as scratch:
        log = root.parent/f'.{root.name}-msbio.log'
        output, options, inventory = msbio.execute(entry, root/'metascape-input.csv', Path(scratch)/'job',
                                                   parameters, log=log)
        msbio.package_results(root/'native-results.zip', output)
    return dict(backend='MSBio', native_execution=True, resource_id=entry['id'],
        tool_version=entry['version'], database_version=inventory['database_version'],
        container_sha256=entry['resource']['files']['image']['sha256'],
        source_species=msbio.taxon(parameters.get('source_tax_id', inventory['default_source_tax_id'])),
        analysis_species=msbio.taxon(parameters.get('target_tax_id', inventory['default_target_tax_id'])),
        background=inventory['background'], parameters=inventory['defaults'] | parameters,
        option=options, category=native.CATEGORY, category_id=native.CATEGORY_ID,
        resource=native.RESOURCE)


def _prepare_or_import(root, args):
    pins = {}
    for role in inputs.FILES:
        if path := args.get(role + '_path'):
            pins[path] = args[role + '_sha256']
    if args.get('prepared_path'):
        if any(args.get(key) is not None for key in (*inputs.STANDALONE, *inputs.FILTERS,
                *inputs.SCOPES, *(port + '_path' for port in inputs.CANDIDATE_PORTS))):
            raise ValueError('Use the accepted prepared lists as the sole gene source.')
        _, prepared_pins = _publication_sources(args['prepared_path'], args['prepared_sha256'], ('gene-lists.json',))
        pins.update(prepared_pins)
    for port, binding in args.get('candidate_bindings', {}).items():
        path = args[port + '_path']
        pins[path] = binding['table_sha256']
        pins[str(Path(path).with_name('manifest.json'))] = binding['manifest_sha256']
    native_entry = None
    if args.get('action') == 'native':
        native_entry = msbio.resolve(args.get('msbio_resource'), bound_id=args.get('msbio_resource_id'))
        pins.update({row['path']: row['sha256'] for row in native_entry['files']})
    before = snapshots(pins)
    for path, sha in pins.items():
        checked_file(path, sha)
    if args.get('prepared_path'):
        prepared = json.loads(Path(args['prepared_path']).with_name('gene-lists.json').read_text())
    else:
        prepared = inputs.gene_lists(args)
        prepared['list_order'] = list(prepared['lists'])
    prepared['lists'] = _ordered_lists(prepared)
    inputs.write_submission(root/'metascape-input.csv', prepared)
    write(root/'gene-lists.json', prepared)
    lists = prepared['lists']
    summary = dict(lists=[dict(name=name, label=item['label'], submitted_ids=len(item['genes']),
                               species=item.get('species'), identifier_namespace=item.get('identifier_namespace'))
                          for name, item in lists.items()],
                   unavailable=[dict(name=item['name'], label=item['label'], status=item['status'])
                                for item in prepared['unavailable']],
                   category=native.CATEGORY, category_id=native.CATEGORY_ID, resource=native.RESOURCE,
                   has_figure=False)
    provenance = dict(requested_background='Metascape default', native_execution=False)
    rows = []
    status = 'prepared'
    if native_entry is not None:
        provenance.update(_compute(root, args, lists, native_entry))
        rows = native.read_archive(root/'native-results.zip', lists, completed_native=True)
        status = 'native_completed'
        summary['input_correspondence'] = 'Exact prepared input executed by the selected MSBio installation.'
    elif args.get('archive_path'):
        submitted = args['submitted_path']
        inputs.check_submission(submitted, prepared, delimiter='\t' if args.get('submission_format') == 'tsv' else ',')
        rows = native.read_archive(args['archive_path'], lists)
        shutil.copyfile(args['archive_path'], root/'native-results.zip')
        shutil.copyfile(submitted, root/'original-submission.txt')
        status = 'imported'
        summary['input_correspondence'] = (
            'Exact submitted list comparison and native list labels; archive-to-submission link supplied by the researcher.')
        declared = native.provenance(args.get('metascape_details'))
        provenance.update(backend='Metascape', researcher_declared=declared, resource=native.RESOURCE,
                          category=native.CATEGORY, category_id=native.CATEGORY_ID,
                          archive_sha256=args['archive_sha256'], submitted_sha256=args['submitted_sha256'])
    if status != 'prepared':
        evidence = provenance.get('researcher_declared', provenance)
        summary.update(backend=provenance['backend'], effective_background=evidence.get('background'),
                       tool_version=evidence.get('tool_version'), database_version=evidence.get('database_version'),
                       absence='Unreported term/list cells have no inferred P-value or evaluation status.')
        provenance['input_correspondence'] = summary['input_correspondence']
        _write_statistics(root/'tf-target-statistics.tsv', rows)
        tf_target_figures.render(root, lists, rows, args.get('top_terms', 20))
        summary['has_figure'] = (root/'tf-targets.png').is_file()
        write(root/'metascape-provenance.json', provenance)
        counts = {name: 0 for name in lists}
        for row in rows:
            counts[row['list_name']] += row['status'] == 'reported'
        for item in summary['lists']:
            item['n_reported'] = counts[item['name']]
        summary['reported_examples'] = [
            {k: row.get(k) for k in ('list_name', 'term_id', 'description', 'log10_p', 'log10_q')}
            for row in sorted((r for r in rows if r['status'] == 'reported'),
                              key=lambda r: (r.get('log10_p') or 0, r['term_id'], r['list_name']))[:10]]
    return dict(status=status, n_lists=len(lists),
                n_reported=sum(row['status'] == 'reported' for row in rows), summary=summary), provenance, pins, before


def _execute(args, identity):
    start = monotonic()
    root = Path(args['output_dir']).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError('TF target publication requires an empty result directory.')
    action = args.get('action')
    top = args.get('top_terms', 20)
    if type(top) is not int or top < 1:
        raise ValueError('Select a positive number of displayed terms.')
    if args.get('plot_source_path'):
        data, provenance, pins, before = _replot(root, args)
    else:
        if bool(args.get('archive_path')) != bool(args.get('submitted_path')) or action == 'import' and not args.get('archive_path'):
            raise ValueError('Import requires the original Metascape ZIP and its exact submitted gene-list file.')
        if action in ('prepare', 'native') and args.get('archive_path'):
            raise ValueError('Select import to use the supplied Metascape ZIP and submission.')
        data, provenance, pins, before = _prepare_or_import(root, args)
    sources = file_closure(pins)
    unchanged(before)
    if any(pin['sha256'] != pins[pin['path']] for pin in sources):
        raise ValueError('TF target source identity changed.')
    names = sorted(path.name for path in root.iterdir())
    path = root/'manifest.json'
    sha = write(path, dict(arguments=args, execution_identity=identity, contract=CONTRACT, profile=PROFILE,
        native_completion='succeeded', sources=sources, output_files=names,
        files=file_closure(root/name for name in names), provenance=provenance,
        result=dict(data, runtime_seconds=monotonic() - start)))
    if current() is not None:
        current().register_execution(KIND, root, identity)
    return publication.verify_publication(path, expected_sha256=sha)
