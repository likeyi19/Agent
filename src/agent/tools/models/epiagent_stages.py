"""Private, independently completed EpiAgent inputs to a fresh training attempt."""
import gzip
import hashlib
from importlib import metadata, util
import json
from pathlib import Path
import shutil

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
import torch

from agent.schemas.verification_authority import digest
from agent.tools import training_progress as progress
from agent.tools._file_identity import pins, file_sha256, snapshots, unchanged
from agent.tools.analysis.native_publication import NativePublication
from agent.tools.analysis.sequence_prediction import write
from . import epiagent


def _ordered(index):
    sha = hashlib.sha256()
    for name in index:
        sha.update(name.encode() + b'\0')
    return sha.hexdigest()


def _native_sources(*modules):
    # Managed source revisions can share a distribution version.
    return {name: file_sha256(util.find_spec('epiagent.' + name).origin) for name in modules}


def _publication(stage, files):
    contract = f'epiagent-{stage}.v1'
    return NativePublication(tool='epiagent', kind=contract, contract=contract,
        profile=digest(dict(contract=contract, files=files)), verifier='native',
        files=files, arguments=dict, outputs={})


class TrainingInputs:
    """Resolve only RunStore-pinned files. Neither stage grants model authority."""

    def __init__(self, root, prior, provenance, sources):
        self.root = root
        self.prior = prior or ()
        self.provenance = provenance
        self.sources = dict(sources)
        self.groups = []

    def _record(self, stage, sha, origin, reused):
        pin = dict(sha256=sha, origin=origin, reused=reused)
        self.provenance[stage + '_artifact'] = pin
        progress.stage_completed(stage, pin)

    def _load(self, stage, files, identity):
        owner = _publication(stage, files)
        for ref in self.prior:
            if ref['stage'] != stage:
                continue
            folder = Path(ref['root']) / stage
            try:
                saved, sha = owner.load(folder/'manifest.json', ref['sha256'])
                origin = {key: ref[key] for key in ('run', 'step', 'attempt')}
                if saved['identity'] != identity or saved['execution_identity'] != origin:
                    continue
                before = snapshots(folder/name for name in files)
                if pins(before) != saved['files']:
                    continue
            except (OSError, ValueError, KeyError):
                continue
            return folder, saved, sha, before
        return None

    def _complete(self, stage, files, identity, **details):
        folder = self.root/stage
        owner = _publication(stage, files)
        attempt = progress.current() or {}
        origin = {k: attempt.get(k) for k in ('run', 'step', 'attempt')}
        value = dict(contract=owner.contract, profile=owner.profile, native_completion='succeeded',
                     execution_identity=origin, arguments=dict(output_dir=str(folder)),
                     identity=identity, files=pins(folder/name for name in files), **details)
        unchanged(self.sources)
        sha = write(folder/'manifest.json', value)
        self._record(stage, sha, origin, False)

    def prepare(self, data, frequency, options, bindings, model_class, build_model, **configuration):
        from .epiagent_osp import _signals
        source = self.provenance
        device = options['device']
        encoding = dict(device=device, batch_size=options['batch_size'],
                        max_length=options['max_length'], is_random=True)
        identity = dict(source={k: v for k, v in source.items() if k not in ('ot_max_iterations','training_start','checkpoint_parent')},
                        native_sources=_native_sources('preprocessing', 'tokenization', 'model', 'dataset', 'inference'),
                        architecture=options.get('backbone_config'), model_class=model_class,
                        configuration=configuration, encoding=encoding, representation='unconditioned CLS',
                        cells=_ordered(data.obs_names), features=_ordered(data.var_names),
                        shape=list(data.shape), resources={k: v['sha256'] for k, v in bindings.items()},
                        versions={k: metadata.version(k) for k in
                                  ('epiagent', 'numpy', 'torch', 'scipy', 'anndata', 'pandas')})
        if torch.device(device).type == 'cuda':
            identity.update(cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device))
            try:
                identity['versions']['flash-attn'] = metadata.version('flash-attn')
            except metadata.PackageNotFoundError:
                identity['versions']['flash-attn'] = None
        external = source['preparation'] == 'ordered_native_tfidf'
        files = ['cells.jsonl.gz', 'cls.npy'] + ([] if external else ['tfidf.npz'])
        previous = self._load('preparation', files, identity)
        if previous:
            folder, saved, sha, before = previous
            matrix = sparse.csr_matrix(data.X) if external else sparse.load_npz(folder/'tfidf.npz')
            tfidf = ad.AnnData(matrix, obs=data.obs.copy(), var=data.var[[]].copy())
            with gzip.open(folder/'cells.jsonl.gz', 'rt', encoding='utf-8') as stream:
                sentences = []
                for cell, line in zip(data.obs_names, stream, strict=True):
                    name, sentence = json.loads(line)
                    if cell != name:
                        raise ValueError('Prepared cell order differs from the measured population')
                    sentences.append(sentence)
            tfidf.obs['cell_sentences'] = sentences
            source.update(saved['signals'])
        else:
            tfidf, sentences = _signals(data, frequency, source, bindings)
            tfidf.obs = data.obs.assign(cell_sentences=sentences)
        # A verified representation already accounts for initialization and
        # stochastic draws. A continuation can restore the training model directly.
        state = options.get('_checkpoint')
        restoring = bool(previous and state and state.parent)
        model = build_model(tfidf, state.parameters() if restoring else None)
        if encoding['max_length'] > model.config.max_position_embeddings:
            raise ValueError('Sequence length exceeds the model rank capacity.')
        # Even ordered DataLoader iteration consumes a CPU base seed. Restore only
        # that boundary and only from the exact same post-initialization state.
        initial = hashlib.sha256(torch.get_rng_state().numpy()).hexdigest()
        if previous and (restoring or initial == saved['rng_before']):
            zero = np.load(folder/'cls.npy', allow_pickle=False)
            unchanged(before)
            model.eval()
            torch.set_rng_state(torch.tensor(saved['rng_after'], dtype=torch.uint8))
            self._record('preparation', sha, saved['execution_identity'], True)
        else:
            zero = epiagent.embed(model, sentences, **encoding)
            if zero.shape != (len(sentences), model.config.hidden_size) or (
                    not np.isfinite(zero).all() or (~np.any(zero != 0, axis=1)).any()):
                raise ValueError('Cosine OT requires finite nonzero zero-shot embeddings')
            folder = self.root/'preparation'
            folder.mkdir()
            if not external:
                sparse.save_npz(folder/'tfidf.npz', tfidf.X)
            with gzip.open(folder/'cells.jsonl.gz', 'wt', encoding='utf-8') as stream:
                for pair in zip(data.obs_names, sentences, strict=True):
                    stream.write(json.dumps(pair, ensure_ascii=False) + '\n')
            np.save(folder/'cls.npy', zero, allow_pickle=False)
            self._complete('preparation', files, identity, rng_before=initial,
                           rng_after=torch.get_rng_state().tolist(),
                           signals={k: v for k, v in source.items() if k not in identity['source'] and k not in ('ot_max_iterations','training_start','checkpoint_parent')})
        # Only fresh embedding preparation consumes NumPy draws for overlength cells.
        # Start training from the same seed before any checkpoint restores its RNG state.
        np.random.seed(options['seed'])
        return model, tfidf, sentences, zero

    def matching(self, budget, **contrast):
        self.identity = dict(preparation_sha256=self.provenance['preparation_artifact']['sha256'],
            solver='ot.emd', metric='cosine', marginals='uniform', selection='max_mass_per_source',
            numItermax=budget, POT=metadata.version('POT'), native_sources=_native_sources('utils'),
            contrast=contrast)
        previous = self._load('matching', ['ot_matches.tsv.gz'], self.identity)
        if previous:
            folder, saved, sha, before = previous
            groups = saved['groups']
            if not self._complete_groups(groups):
                raise ValueError('Matching lacks successful exact OT completion')
            path = self.root/'ot_matches.tsv.gz'
            shutil.copyfile(folder/path.name, path)
            unchanged(before)
            table = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)
            self._record('matching', sha, saved['execution_identity'], True)
            return table
        progress.phase('preparing_ot')
        return None

    def observe(self, row, total):
        progress.observe_ot(row, total)
        if row['status'] != 'running':
            self.groups.append(dict(row, total=total))

    def _complete_groups(self, groups):
        return groups and all(g['success'] and g['total'] == len(groups)
                              and g['numItermax'] == self.identity['numItermax'] for g in groups)

    def publish_matches(self, table, **kwargs):
        if not self._complete_groups(self.groups):
            raise ValueError('Incomplete exact OT matching')
        folder = self.root/'matching'
        folder.mkdir()
        path = folder/'ot_matches.tsv.gz'
        table.to_csv(path, sep='\t', **kwargs)
        self._complete('matching', [path.name], self.identity, groups=self.groups)
        shutil.copyfile(path, self.root/path.name)
