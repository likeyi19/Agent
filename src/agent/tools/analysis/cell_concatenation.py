"""Observation-axis concatenation with native AnnData semantics."""
from importlib.metadata import version
from inspect import signature
from pathlib import Path

from agent.schemas.verification_authority import digest
from agent.tools._file_identity import pins, snapshots, unchanged
from agent.tools.data.authority_context import current
from .native_publication import NativePublication
from .sequence_prediction import arguments, write

TOOL = 'concat_cells'
KIND = 'cell_concatenation'
CONTRACT = 'cell-concatenation.v1'
POLICY = 'cell-concatenation-v1'
VERIFIER = dict(id='agent.cell_concatenation', compatibility_version='1')
DELIVERY_FILES = {
    'combined.h5ad': ('Concatenated cells (H5AD)', 'application/octet-stream'),
    'metadata.json': ('Concatenation options and ordered source identities', 'application/json'),
}
RESULT_FIELDS = dict(status=(str,), contract_version=(str,), manifest_path=(str,), manifest_sha256=(str,),
    matrix_path=(str,), matrix_sha256=(str,), function_name=(str,), n_cells=(int,), n_features=(int,),
    parameters=(dict,), source_identity=(dict,), software_versions=(dict,), limitations=(str,))
FACT_FIELDS = ('function_name', 'n_cells', 'n_features', 'parameters', 'source_identity',
               'software_versions', 'limitations')
publication = NativePublication(tool=TOOL, kind=KIND, contract=CONTRACT,
    profile=digest(dict(contract=CONTRACT, function='anndata.concat', axis='obs')),
    verifier=VERIFIER, files=tuple(DELIVERY_FILES), arguments=arguments, outputs={'matrix': 'combined.h5ad'})
load, result = publication.load, publication.result


def execute(values, execution_identity=None):
    from agent.tools._native_process import call
    return call(TOOL, dict(values=arguments(values), execution_identity=execution_identity),
                lambda: _execute(values, execution_identity))


def concat_cells(input_paths, output_dir, *, join='inner', merge=None, uns_merge=None, label=None,
                 source_label=None, keys=None, index_unique=None, fill_value=None, pairwise=False):
    values = {key: value for key, value in locals().items() if value is not None}
    values['input_paths'] = [str(path) for path in input_paths]
    return execute(values)


def _execute(values, execution_identity):
    import anndata as ad
    import h5py
    from . import peak_h5ad
    from agent.tools.data.scatac_matrix_contract import absolute_path

    args = arguments(dict(values, input_paths=[str(p) for p in values['input_paths']]))
    for path in args['input_paths']:
        absolute_path(path)
    root = Path(args['output_dir'])
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError('Concatenation destination must be empty.')
    paths = args['input_paths']
    if len(paths) < 2:
        raise ValueError('Select at least two H5AD inputs.')
    options = {k: v for k, v in args.items() if k not in ('output_dir', 'input_paths')}
    before = snapshots(paths)
    inputs = []
    for path in paths:
        with h5py.File(path, 'r') as handle:
            peak_h5ad.inspect(handle, require_matrix=False, storage_only=True, max_logical_bytes=None)
            # AnnData's file reader handles legacy roots without a declared codec.
            inputs.append(ad.io.read_elem(handle) if handle.attrs.get('encoding-type') == 'anndata'
                          else ad.read_h5ad(path))
    counts = [x.shape for x in inputs]
    if suggested := options.pop('source_label', None):
        if 'label' not in options and any(suggested in x.obs for x in inputs):
            raise ValueError('Choose a new source label to preserve existing annotations.')
        options.setdefault('label', suggested)
    combined = ad.concat(inputs, axis='obs', **options)
    parameters = {name: param.default for name, param in signature(ad.concat).parameters.items()
                  if param.default is not param.empty}
    parameters.update(axis='obs', **options)
    del inputs
    with ad.settings.override(allow_write_nullable_strings=True):
        combined.write_h5ad(root / 'combined.h5ad')
    source_files = pins(paths)
    unchanged(before)
    identities = {row['path']: row['sha256'] for row in source_files}
    summary = dict(status='success', contract_version=CONTRACT, function_name='anndata.concat',
        n_cells=combined.n_obs, n_features=combined.n_vars, parameters=parameters,
        source_identity=dict(inputs=[dict(sha256=identities[path], n_cells=n, n_features=m)
                                     for path, (n, m) in zip(paths, counts)]),
        software_versions=dict(anndata=version('anndata')),
        limitations='Features are aligned by name. Biological equivalence and batch correction are not established.')
    write(root / 'metadata.json', summary)
    manifest = root / 'manifest.json'
    value = dict(contract=CONTRACT, profile=publication.profile, arguments=args,
        execution_identity=execution_identity, native_completion='succeeded', result=summary,
        sources=source_files, files=pins(root / name for name in DELIVERY_FILES))
    sha = write(manifest, value)
    if current() is not None:
        current().register_execution(KIND, root, execution_identity)
        return publication.verify_publication(manifest, expected_sha256=sha)
    return publication.result(value, manifest, sha)
