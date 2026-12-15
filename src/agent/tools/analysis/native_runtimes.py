"""Operator-selected native environments and matrix deployment preflight."""
import os
from pathlib import Path

R_RUNTIMES = {
    'Signac': ('AGENT_SIGNAC_RSCRIPT', 'signac-1'),
    'chromVAR': ('AGENT_CHROMVAR_RSCRIPT', 'chromvar'),
    'motifmatchr': ('AGENT_CHROMVAR_RSCRIPT', 'chromvar'),
    'cicero': ('AGENT_CICERO_RSCRIPT', 'cicero-1'),
    'ArchR': ('AGENT_ARCHR_RSCRIPT', 'archr-1'),
    'monaLisa': ('AGENT_MONALISA_RSCRIPT', 'archr-1'),
}


def rscript(package):
    from .sequence_prediction import library
    variable, runtime = R_RUNTIMES[package]
    return Path(os.environ[variable]) if os.environ.get(variable) else library().root.parent / 'runtimes' / runtime / 'env/bin/Rscript'


def macs3():
    from .sequence_prediction import library
    return Path(os.environ['AGENT_MACS3_EXECUTABLE']) if os.environ.get('AGENT_MACS3_EXECUTABLE') else library().root.parent / 'runtimes/macs3/env/bin/macs3'


def matrix_preflight():
    import subprocess
    import tempfile

    import anndata as ad
    import numpy as np
    from .native_matrix import EPISCANPY, SCANPY, SNAPATAC2

    worker = Path(__file__).with_name('native_matrix_worker.py')
    for owner, functions in (
        (EPISCANPY, ('pp.neighbors', 'tl.umap', 'tl.rank_features')),
        (SCANPY, ('pp.neighbors', 'tl.leiden', 'tl.umap')),
        (SNAPATAC2, ('pp.import_fragments', 'pp.select_features', 'tl.spectral')),
    ):
        executable = owner.python_executable()
        subprocess.run([str(executable), '-I', str(worker), '--runtime-check',
                        owner.package, owner.version, *functions], check=True, timeout=120)
    with tempfile.TemporaryDirectory(prefix='agent-native-matrix-preflight-') as directory:
        root = Path(directory)
        source = root / 'probe.h5ad'
        matrix = ad.AnnData(X=np.arange(32, dtype=np.float32).reshape(8, 4))
        matrix.write_h5ad(source)
        result = EPISCANPY.invoke(str(source), str(root / 'neighbors'), 'pp.neighbors',
                                  kwargs={'n_neighbors': 3}, use_rep='X')
        output = ad.read_h5ad(result['matrix_path'])
        if (not output.obs_names.equals(matrix.obs_names)
                or output.obsp['connectivities'].shape != (8, 8)
                or output.obsp['connectivities'].nnz == 0):
            raise RuntimeError('Native matrix preflight did not produce a graph on the probe cells.')
        print('epiScanpy pp.neighbors · 8 cells · graph verified')


if __name__ == '__main__':
    matrix_preflight()
