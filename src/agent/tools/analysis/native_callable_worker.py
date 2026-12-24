"""Installed Python API discovery and data-only invocation in an isolated runtime.

This module is also a script: it imports no Agent application or provider code.
Object adapters are shared across public functions, never scientific pipelines.
"""
from collections.abc import Mapping, Sequence
import hashlib
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import sys
from types import UnionType
sys.dont_write_bytecode = True
import traceback

DISTRIBUTIONS = {'faiss': 'faiss-cpu'}


PUBLIC_NAMESPACES = ('', 'pp', 'tl', 'pl', 'metrics', 'get', 'utils', 'logging')


def functions(package):
    scientific = {
        'scipy': {'stats': ('fisher_exact',)},
        'numpy': {'random': ('hypergeometric',)},
        'faiss': {'': ('knn', 'normalize_L2')},
        'epiagent': {'preprocessing': ('global_TFIDF',), 'tokenization': ('tokenization',),
                     'model': ('EpiAgent_OSP','EpiAgent_BC','classifier'), 'utils': ('pt_response_metrics','generate_adata_for_OSP','generate_adata_for_RDI', 'label_transfer_for_QDM'),
                     'dataset': ('CellDatasetForOSP','TestCellDatasetForOSP','collate_fn_for_OSP','collate_fn_for_OSP_test',
                                 'CellDatasetForRDI','TestCellDatasetForRDI','collate_fn_for_RDI','collate_fn_for_RDI_test'),
                     'inference': ('infer_cell_embeddings_for_RDI','infer_cell_embeddings','infer_cell_types','filter_rare_cell_types','infer_reconstructed_signals'), 'train': ('fine_tune_epiagent_for_OSP','fine_tune_epiagent_for_RDI','fine_tune_epiagent_for_UFE','fine_tune_epiagent_for_SCA')},
        'epizoo': {'data.ccre': ('extract_dna_sequences','build_ccre_map','build_joint_ccre_maps','get_joint_ccre_count'),
                   'data.datasets': ('CellDatasetJoint','InferenceCellDatasetJoint','SEAMDataset',
                                     'CellDatasetCancer','InferenceCellDatasetCancer','encode_cancer_labels',
                                     'collate_fn_cancer','inference_collate_fn_cancer'),
                   'models.epizoo_x': ('EpiZooXConfig','EpiZooX'),
                   'models.epizoo_seq': ('EpiZooSeqConfig','EpiZooSeq'),
                   'models.epizoo_cancer': ('EpiZooCancerConfig','EpiZooCancer'),
                   'train.loss': ('CosineMSELogLoss',),
                   'inference.seq': ('predict_seq_accessibility', 'run_seq_attribution',
                                     'compute_base_attributions', 'extract_top_motifs_for_meme'),
                   'inference.track': ('predict_genomic_track', 'compare_genomic_track'),
                   'visualization.attribution': ('plot_attribution_logo',),
                   'models.transfer': ('transfer_epizoox_state_dict','transfer_epizoox_state_dict_with_map','transfer_epizoox_joint_state_dict'),
                   'data.processing': ('compute_document_frequency','compute_tfidf', 'filter_cCREs', 'generate_cell_sentences'),
                   'inference.annotation': ('predict_cell_types',),
                   'inference.signals': ('predict_signals',),
                   'data.variants': ('read_variants', 'prepare_variants'),
                   'inference.variant_prioritization': ('select_high_impact', 'nearest_genes',
                                                         'read_cgc_tier1', 'driver_gene_enrichment',
                                                         'compare_candidate_hits', 'aggregate_driver_hit_loa'),
                   'inference.mutations': ('compute_seq_delta_embedding', 'predict_mutation_signals',
                                           'score_mutation_loa', 'score_mutations_loa'),
                   'metrics.loa': ('compute_mutation_metrics', 'summarize_mutation_effect'),
                   'metrics.classification': ('compute_classification_metrics',),
                   'metrics.correlations': ('compute_imputation_correlations','rowwise_pearson','pearson_corr_log','compute_seq_correlations'),
                   'inference.embeddings': ('extract_seq_embeddings','extract_cell_embeddings','compute_cell_type_embeddings')},
    }
    if package == 'goatools':
        from goatools.goea.go_enrichment_ns import GOEnrichmentStudyNS
        return {'goea.go_enrichment_ns.GOEnrichmentStudyNS.run_study': GOEnrichmentStudyNS.run_study}
    if package in scientific:
        selected = {'.'.join(filter(None, (namespace, name))):
            getattr(importlib.import_module('.'.join(filter(None, (package, namespace)))), name)
                for namespace, names in scientific[package].items() for name in names}
        if package == 'epizoo':
            from epizoo.train.seq import EpiZooSeqTrainer
            selected['train.EpiZooSeqTrainer.train'] = EpiZooSeqTrainer.train
            from epizoo.train.posttrain import EpiZooXPostTrainer
            from epizoo.models.epizoo_x import EpiZooX
            selected['train.EpiZooXPostTrainer.train'] = EpiZooXPostTrainer.train
            selected['models.EpiZooX.load_state_dict'] = EpiZooX.load_state_dict
            from epizoo.train.finetune import EpiZooFinetuneTrainer
            from epizoo.train.annotation import EpiZooAnnotationTrainer
            from epizoo.train.cancer import EpiZooCancerTrainer
            selected['train.EpiZooCancerTrainer.train'] = EpiZooCancerTrainer.train
            selected['train.EpiZooAnnotationTrainer.train'] = EpiZooAnnotationTrainer.train
            selected['train.EpiZooFinetuneTrainer.train'] = EpiZooFinetuneTrainer.train
        return selected
    module = importlib.import_module(package)
    found = {}
    for namespace in PUBLIC_NAMESPACES:
        owner = getattr(module, namespace, None) if namespace else module
        if owner is None:
            continue
        for name in dir(owner):
            if name.startswith('_'):
                continue
            value = getattr(owner, name)
            if inspect.isroutine(value) and getattr(value, '__module__', '').split('.')[0] in (package, 'scanpy' if package == 'episcanpy' else package):
                found[(namespace + '.' if namespace else '') + name] = value
    return found


def public_signature(function):
    signature = inspect.signature(function)
    if getattr(function, '__module__', None) == 'epiagent.utils':
        signature = signature.replace(parameters=[
            p for p in signature.parameters.values() if p.name not in ('_pairs', '_observe')])
    return signature


def signature_metadata(fn, signature=None):
    """Describe declared types independently of the value used on omission."""
    import typing
    try:
        annotations = typing.get_type_hints(fn.__init__ if inspect.isclass(fn) else fn)
    except (NameError, TypeError, AttributeError, SyntaxError):
        # A missing optional import need not hide the other annotations.
        annotations = {}
    metadata = {}
    for key, p in (signature or public_signature(fn)).parameters.items():
        variadic = p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
        item = dict(required=p.default is p.empty and not variadic)
        hint = annotations.get(key, p.annotation)
        if hint is not p.empty:
            item['annotation'] = hint if isinstance(hint, str) else inspect.formatannotation(hint)
            origin = typing.get_origin(hint)
            options = typing.get_args(hint) if origin in (typing.Union, UnionType) else (hint,)
            choices = []
            types = []
            for option in options:
                if typing.get_origin(option) is typing.Literal:
                    literals = typing.get_args(option)
                    if all(v is Ellipsis or type(v) in (int, float, str, bool, type(None)) for v in literals):
                        types.extend(type(v).__name__ for v in literals if v is not Ellipsis)
                        if Ellipsis not in literals:
                            choices.extend(literals)
                elif option is type(None):
                    item['nullable'] = True
                elif isinstance(option, str):
                    types.append(option)
                else:
                    types.append(inspect.formatannotation(option))
            if types:
                item['types'] = list(dict.fromkeys(types))
            if choices and all(typing.get_origin(o) is typing.Literal or o is type(None) for o in options):
                item['choices'] = choices
            # Editor formats are hints only, never an admission check.
            formats = {bool:'bool', int:'int', float:'float', str:'str',
                       list:'list', tuple:'list', Sequence:'list', dict:'dict', Mapping:'dict'}
            editors = [formats.get(typing.get_origin(o) or o) for o in options]
            if any(editors):
                item['editor_types'] = list(dict.fromkeys(t for t in editors if t))
        if p.default is not p.empty:
            try:
                item['default_when_omitted'] = json.loads(json.dumps(dict(p.default) if isinstance(p.default, Mapping) else p.default, allow_nan=False))
                if p.default is None:
                    item['nullable'] = True
            except (TypeError, ValueError):
                if isinstance(p.default, float):
                    item['default_label'] = str(p.default)
                elif isinstance(p.default, type):
                    item['default_label'] = inspect.formatannotation(p.default)
                else:
                    item['default_label'] = type(p.default).__name__
        metadata[key] = item
    return metadata


def configuration_type(function, key):
    """Resolve constructors only from the installed callable's own annotations."""
    import typing
    from dataclasses import is_dataclass
    if not getattr(function, '__module__', '').startswith('epizoo.'):
        return None
    try:
        hint = typing.get_type_hints(function.__init__ if inspect.isclass(function) else function).get(key)
    except (NameError, TypeError, AttributeError):
        return None
    for cls in typing.get_args(hint) or (hint,):
        if inspect.isclass(cls) and is_dataclass(cls) and cls.__name__.endswith('Config'):
            return cls


def metadata(name, function):
    try:
        signature = public_signature(function)
    except (TypeError, ValueError):
        return dict(name=name, signature=None, parameters=[], limitation='Installed callable has no inspectable signature.')
    parameters = []
    import re
    docs = inspect.getdoc(function) or ''
    shared = signature_metadata(function, signature)
    if getattr(function, '__module__', '').startswith('episcanpy.') and name in ('pp.neighbors', 'tl.tsne'):
        # The wrapper supplies its own defaults but delegates the untyped keywords.
        namespace, method = name.split('.')
        delegated = signature_metadata(getattr(getattr(importlib.import_module('scanpy'), namespace), method))
        for key, row in shared.items():
            for k in ('types', 'annotation', 'editor_types', 'choices', 'nullable'):
                if k in delegated.get(key, {}):
                    row.setdefault(k, delegated[key][k])
    for p in signature.parameters.values():
        hints = shared[p.name]
        known = 'default_when_omitted' in hints
        default = hints.get('default_when_omitted')
        annotation = hints.get('annotation', '')
        if not annotation:
            documented = re.search(r'(?m)^' + re.escape(p.name) + r'[ \t]*:[ \t]*([^\n]+)', docs)
            if documented:
                annotation = documented[1].strip()
        types = hints.get('editor_types') or hints.get('types', [])
        hint = types[0] if len(types) == 1 else type(default).__name__
        kind = {'int':'integer', 'float':'number', 'bool':'boolean', 'str':'string',
                'list':'list', 'dict':'dict'}.get(hint, 'value')
        item = dict(name=p.name, kind=kind, annotation=annotation, required=hints['required'],
                    choices=hints.get('choices', []),
                    parameter_kind=p.kind.name, default_known=known, default=default,
                    default_label='Required' if hints['required'] else str(p.default) if known else hints.get('default_label', 'Native default'))
        item.update({k:hints[k] for k in ('types', 'editor_types', 'nullable') if k in hints})
        if not known and 'default_label' in hints:
            item['native_default'] = hints['default_label']
        help_text = re.search(r'(?m)^' + re.escape(p.name) + r'(?=\s|:|$)[^\n]*\n((?:[ \t]+[^\n]+\n?)+)', docs)
        if help_text:
            item['help'] = inspect.cleandoc(help_text[1])
        if 'Config' in annotation and (cls := configuration_type(function, p.name)):
            item.update(input_kind='configuration', configuration=cls.__name__)
        elif p.name in ('save_dir', 'output_dir', 'outdir'):
            item['input_kind'] = 'output_directory'
        elif p.name in ('file','path','filename') or p.name.endswith(('_bed','_file','_path','_dir')):
            help_text = item.get('help', '')
            directory = p.name.endswith('_dir') or re.search(r'(?i)\b(directory|folder)\b', help_text)
            if re.search(r'(?i)\b(output (file|directory)|used to save|to write to)\b', help_text):
                item['input_kind'] = 'output_directory' if directory else 'output'
            else:
                item['input_kind'] = 'directory' if directory else 'file'
        parameters.append(item)
    if name == 'data.ccre.build_ccre_map':
        parameters = [p for p in parameters if p['name'] not in ('liftover_bin','bedtools_bin','tmp_dir','cancel_check','evidence_callback')]
    if name == 'goea.go_enrichment_ns.GOEnrichmentStudyNS.run_study':
        parameters[0]['input_kind'] = 'goea_study'
        parameters[1]['kind'] = 'list'
    if name == 'inference.track.predict_genomic_track':
        next(p for p in parameters if p['name'] == 'reference')['input_kind'] = 'genome_reference'
    if name in ('inference.seq.run_seq_attribution', 'inference.seq.compute_base_attributions'):
        next(p for p in parameters if p['name'] == 'tokenizer')['input_kind'] = 'seam_tokenizer'
        next(p for p in parameters if p['name'] == 'model')['input_kind'] = 'epizoo_seq_model'
    if name.startswith('inference.mutations.'):
        for parameter in parameters:
            if parameter['name'] in ('cfg_path', 'seam_model'):
                parameter['input_kind'] = {'cfg_path': 'seam_config', 'seam_model': 'seam_model'}[parameter['name']]
    if name in ('data.datasets.SEAMDataset', 'models.epizoo_seq.EpiZooSeqConfig'):
        next(p for p in parameters if p['name'] == 'cfg_path')['input_kind'] = 'seam_config'
    if name in ('train.EpiZooFinetuneTrainer.train', 'train.EpiZooCancerTrainer.train'):
        parameters[0].update(model_objects().training_dataset_dimensions())
    result = dict(name=name, signature=str(signature), parameters=parameters,
                  description=docs, limitation=None)
    if name == 'tl.umap' and getattr(function, '__module__', '').startswith('snapatac2.'):
        # SnapATAC2 passes **kwargs to this installed constructor. Its own
        # n_comps and random_state already supply these two arguments.
        from umap import UMAP
        result['forwarded_parameters'] = {k:v for k,v in signature_metadata(UMAP).items()
                                          if k not in ('n_components', 'random_state')}
    return result


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


class RepresentationError(TypeError):
    pass


def matplotlib_figure(value):
    if 'matplotlib' not in sys.modules:
        return None
    from matplotlib.figure import Figure
    from matplotlib.axes import Axes
    return value if isinstance(value, Figure) else value.figure if isinstance(value, Axes) else None


def open_figures():
    # Inspect only genuine pyplot-managed figures in this isolated invocation.
    # A closed/unregistered figure cannot be recovered from a None return.
    helpers = sys.modules.get('matplotlib._pylab_helpers')
    return [] if helpers is None else [m.canvas.figure for m in helpers.Gcf.get_all_fig_managers()]


def table_preview(value):
    frame = value.ndim == 2
    small = value.iloc[:8, :8] if frame else value.head(8)
    clip = lambda x: x[:500] if isinstance(x, str) else x
    small = small.applymap(clip) if frame else small.map(clip)
    small.index = small.index.map(clip)
    if frame: small.columns = small.columns.map(clip)
    return small.to_json(orient='split')


def preserve(value, root, name, figures=None, errors=None):
    # Isolate writer errors per value, including members of mixed native results.
    try:
        descriptor = _preserve(value, root, name, figures if figures is not None else {}, errors)
        if errors is not None and descriptor['encoding'] == 'summary':
            errors[name] = 'No portable export for ' + descriptor['type']
        return descriptor
    except Exception as exc:
        if errors is None:
            raise
        for path in root.glob(name + '[.-]*'):
            path.unlink()
        errors[name] = type(exc).__name__ + ': ' + str(exc)
        return dict(type=type(value).__module__ + '.' + type(value).__qualname__, encoding='summary')


def _preserve(value, root, name, figures, errors):
    """Full typed data or qualified visual artifacts; previews are bounded."""
    import numpy as np
    from scipy import sparse
    import pandas as pd
    import anndata as ad
    typename = type(value).__module__ + '.' + type(value).__qualname__
    result = dict(type=typename)
    if isinstance(value, Path):
        return dict(result, encoding='json', value=str(value))
    if typename == 'epizoo.models.epizoo_seq.EpiZooSeq':
        import torch

        checkpoint = root / (name + '.pth')
        embeddings = root / (name + '-group-embeddings.npy')
        torch.save(value.state_dict(), checkpoint)
        np.save(embeddings, value.cell_type_emb.detach().cpu().numpy(), allow_pickle=False)
        from dataclasses import asdict
        config = asdict(value.cfg)
        config.pop('cfg_path')
        return dict(result, encoding='epizoo_seq_model', file=checkpoint.name,
                    embeddings=embeddings.name, config=config, training=value.training)
    if typename.startswith('epizoo.') and typename.endswith('Config'):
        from dataclasses import asdict

        config = asdict(value)
        config.pop('cfg_path', None)
        return dict(result, encoding='json', value=config)
    if typename == 'epizoo.data.datasets.SEAMDataset':
        payload = root / (name + '-sequences.json')
        payload.write_text(json.dumps(dict(sequences=value.sequences, max_length=value.max_length,
                                           return_index=value.return_index)))
        signals = preserve(value.signals, root, name + '-signals', figures)
        return dict(result, encoding='seam_dataset', file=payload.name, signals=signals,
                    length=len(value))
    if typename == 'epizoo.train.loss.CosineMSELogLoss':
        return dict(result, encoding='json',
                    value=dict(max_weight=value.max_weight, multiplier=value.multiplier, reduction=value.reduction))
    if 'torch' in sys.modules and isinstance(value, sys.modules['torch'].nn.Module):
        return model_objects().descriptor(value,root/(name+'.pth'))
    if typename.startswith(('epiagent.dataset.', 'epizoo.data.datasets.')) and hasattr(value, 'cell_sentences'):
        # Export the actual dataset columns and associated signals, never the runtime loader.
        columns = ('cell_sentences', 'max_length', 'is_random', 'random_sample', 'species',
                   'condition', 'perturbation_labels', 'num_cCRE', 'predicted_cell_sentences',
                   'label_for_classification', 'alpha_for_CCA', 'cca_alpha', 'human_num_ccres',
                   'mouse_num_ccres', 'cancer_type', 'batch_ids')
        options = {key: getattr(value, key) for key in columns if hasattr(value, key)}
        for key in ('cancer_type', 'batch_ids'):
            if key in options and options[key] is not None:
                options[key] = [i.item() if isinstance(i, np.generic) else i for i in options[key]]
        if hasattr(value, 'adata'):
            result['adata'] = preserve(value.adata, root, name + '-signals')
        if hasattr(value, 'ref_to_joint'):
            result['maps'] = {k:preserve(getattr(value,k), root, name+'-'+k) for k in ('ref_to_joint','new_to_joint')}
        mapping = getattr(value, '_agent_cancer_label_mapping', None)
        if mapping is not None:
            result['cancer_label_mapping'] = mapping
        path = root / (name + '-dataset.json')
        path.write_text(json.dumps(options, allow_nan=False))
        return dict(result, encoding='dataset', file=path.name)
    if isinstance(value, dict) and len(value) > 1024 and all(type(k) is int and type(v) is int for k,v in value.items()):
        path = root/(name+'-indices.npy')
        np.save(path, np.asarray(list(value.items()), dtype=np.int64))
        return dict(result, encoding='index_map', file=path.name, length=len(value))
    if isinstance(value, dict) and value and all(type(k) is str and type(v).__module__ == 'torch' for k,v in value.items()):
        import torch
        path = root/(name+'.pth')
        torch.save(value,path)
        return dict(result, encoding='state_dict',file=path.name)
    if typename == 'torch.Tensor':
        import torch
        path = root/(name+'.pth')
        torch.save(value.detach().cpu(), path)
        return dict(type=typename,encoding='tensor',file=path.name,shape=list(value.shape),dtype=str(value.dtype))
    if value is None or type(value) in (str, bool, int, float):
        if type(value) is float and not math.isfinite(value):
            result.update(encoding='float', value=repr(value))
        else:
            result.update(encoding='json', value=value)
    elif isinstance(value, (np.ndarray, np.generic)):
        result.update(shape=list(value.shape), dtype=str(value.dtype))
        if value.dtype.hasobject:
            return dict(result, encoding='summary')
        path = root / (name + '.npy')
        np.save(path, value, allow_pickle=False)
        sample = np.asarray(value).flat[:24].tolist()
        result.update(encoding='numpy', file=path.name,
                      preview=repr([v[:500] if isinstance(v, (str, bytes)) else v for v in sample]))
    elif isinstance(value, ad.AnnData):
        path = root / (name + '.h5ad')
        # The high-level writer categorizes strings in place in some runtimes.
        # Use AnnData's element writer directly, sharing sparse buffers.
        import h5py
        from anndata._io.specs import write_elem
        sequences = [k for k in value.obs if len(value.obs) and
                     all(isinstance(v, list) and all(type(i) is int for i in v) for v in value.obs[k])]
        if sequences:
            from copy import copy
            value = copy(value)
            value.obs = value.obs.copy()
            for k in sequences:
                value.obs[k] = [json.dumps(v, separators=(',', ':')) for v in value.obs[k]]
            result['json_list_columns'] = sequences
        with h5py.File(path, 'w') as handle:
            write_elem(handle, '/', value)
        result.update(encoding='anndata', file=path.name, shape=list(value.shape))
    elif sparse.issparse(value):
        path = root / (name + '.npz')
        sparse.save_npz(path, value)
        result.update(encoding='sparse', file=path.name, shape=list(value.shape), dtype=str(value.dtype), format=value.format,
            preview=repr((value if value.format in ('csr', 'csc') else value.tocsr())[:8, :8].toarray().tolist()))
    elif isinstance(value, (pd.DataFrame, pd.Series)):
        # AnnData's typed element encoding retains indexes, categorical values,
        # nullable columns and column order. Fail honestly on unsupported encodings.
        import h5py
        from anndata._io.specs import write_elem
        path = root / (name + '.h5')
        frame = value.to_frame(name='value') if isinstance(value, pd.Series) else value
        with h5py.File(path, 'w') as handle:
            write_elem(handle, 'value', frame)
        result.update(encoding='series' if isinstance(value, pd.Series) else 'dataframe', file=path.name,
            shape=list(value.shape), columns=[str(c) for c in frame.columns],
            index_name=preserve(value.index.name, root, name + '-index-name'),
            columns_name=preserve(frame.columns.name, root, name + '-columns-name'))
        if isinstance(value.index, pd.RangeIndex):
            result['range_index'] = [value.index.start, value.index.stop, value.index.step]
        if isinstance(value, pd.Series):
            result['series_name'] = preserve(value.name, root, name + '-series-name')
        result['preview'] = table_preview(value)
    elif typename == 'polars.dataframe.frame.DataFrame':
        path = root / (name + '.arrow')
        value.write_ipc(path)
        rows = value.select(value.columns[:8]).head(8).to_dicts()
        def cell(v):
            if v is None or type(v) in (int, bool) or type(v) is float and math.isfinite(v):
                return v
            return str(v)[:500]
        result.update(encoding='polars', file=path.name, shape=list(value.shape),
                      preview=[{k[:500]: cell(v) for k,v in row.items()} for row in rows])
    elif (figure := matplotlib_figure(value)) is not None:
        if figure not in figures:
            images = {}
            for extension in ('png', 'svg'):
                path = root / (name + '.' + extension)
                figure.savefig(path, format=extension, bbox_inches='tight')
                images[extension] = path.name
            figures[figure] = images
        result.update(encoding='matplotlib', file=figures[figure]['png'], images=figures[figure],
            representation='rendered_figure', restorable=False,
            limitation='Rendered images preserve the visual output, not a restorable Python Figure or Axes.')
    elif type(value) is list and value and type(value[0]).__name__ == 'GOEnrichmentRecord':
        return preserve_goea(value, root, name)
    elif type(value) in (tuple, list) or (isinstance(value, tuple) and hasattr(value, '_fields')):
        if hasattr(value, '_fields'):
            result['fields'] = list(value._fields)
        result.update(encoding='list' if type(value) is list else 'tuple',
            items=[preserve(v, root, name + '-' + str(i), figures, errors) for i, v in enumerate(value)])
    elif type(value) is dict:
        result.update(encoding='dict', items=[dict(key=preserve(k, root, name + '-key-' + str(i), figures, errors),
            value=preserve(v, root, name + '-value-' + str(i), figures, errors)) for i, (k, v) in enumerate(value.items())])
    else:
        return dict(result, encoding='summary')
    return result


def _repository_imports():
    # The isolated worker imports only repository-owned construction code.
    root = str(Path(__file__).resolve().parents[3])
    if root not in sys.path:
        sys.path.insert(0, root)


def model_objects():
    _repository_imports()
    from agent.tools.analysis import native_model_objects
    return native_model_objects


def construct(binding, work):
    import numpy as np
    import pandas as pd
    import anndata as ad
    from scipy import sparse
    from scipy.io import mmread
    adapter = binding['adapter']
    if adapter in ('value', 'array', 'tuple', 'mapping'):
        value = json.loads(binding['json']) if 'json' in binding else binding['value']
        if adapter == 'array':
            return np.asarray(value, dtype=binding.get('dtype'))
        if adapter == 'tuple':
            return tuple(value)
        if adapter == 'mapping':
            return dict(value)
        return value
    if adapter == 'classifier':
        from epiagent.model import classifier
        return classifier(**binding['config'])
    if adapter == 'library_genome':
        return tuple(pin['path'] for pin in binding['reference'])
    if adapter == 'seam_tokenizer':
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(binding['directory'], trust_remote_code=True)
    if adapter == 'goea_study':
        from tempfile import TemporaryDirectory
        _repository_imports()
        from agent.tools.analysis import go_enrichment
        from goatools.goea.go_enrichment_ns import GOEnrichmentStudyNS
        with TemporaryDirectory(dir=work) as directory:
            dag = go_enrichment.ontology(binding['ontology'], Path(directory))
            assoc, _ = go_enrichment.annotations(binding['annotation'], dag, Path(directory))
        if binding['annotation']['namespace'] == 'ncbi_gene':
            assoc = {ns: {int(key): terms for key, terms in rows.items()} for ns, rows in assoc.items()}
        options = dict(binding['options'])
        namespaces = options.pop('namespaces', list(go_enrichment.NAMESPACES))
        return GOEnrichmentStudyNS(binding['population'], {ns: assoc[ns] for ns in namespaces},
                                   dag, **options)
    if adapter in ('seam_config','sequence_loader','sequence_trainer'):
        _repository_imports()
        from agent.tools.models import epizoo_sequence
        from epizoo.train.seq import EpiZooSeqTrainConfig, EpiZooSeqTrainer

        if adapter == 'seam_config':
            return str(epizoo_sequence.config_directory())
        if adapter == 'sequence_loader':
            return epizoo_sequence.loader(binding['sequences'], **binding['options'])
        config = EpiZooSeqTrainConfig(**binding['config'])
        from epizoo.train.loss import CosineMSELogLoss
        criterion = CosineMSELogLoss(**binding['criterion']) if binding.get('criterion') is not None else None
        return EpiZooSeqTrainer(construct(binding['model'], work), construct(binding['loader'], work),
                               config, criterion=criterion)
    if adapter == 'trainer':
        return model_objects().build_trainer(construct(binding['model'],work),construct(binding['loader'],work),
                                             binding['config'],binding['lora'],work,binding.get('optimizer_options'),
                posttraining=binding.get('posttraining',False), annotation=binding.get('annotation',False),
                cancer=binding.get('cancer',False), val_loader=construct(binding['val_loader'],work) if binding.get('val_loader') else None)
    path = Path(binding['path'])
    if adapter == 'state_dict':
        _repository_imports()
        from agent.tools.models.weights import state_dict
        return state_dict(path)
    if adapter == 'model':
        if binding.get('architecture') == 'EpiZooSeq':
            _repository_imports()
            from agent.tools.models import epizoo_sequence

            if binding['source'] == 'bundle':
                model = epizoo_sequence.load_bundle(path, epizoo_sequence.bundle_metadata(path))
            else:
                embeddings = binding['group_embeddings']
                if isinstance(embeddings, dict):
                    embeddings = construct(embeddings, work)
                model = epizoo_sequence.build_model(embeddings, binding['config'], **{binding['source']: path})
            return model.to(binding.get('device', 'cpu'))
        return model_objects().build_model(binding['package'], path, device=binding.get('device','cpu'),
            architecture=binding.get('architecture'), config=binding.get('config'), classes=binding.get('classes'),
            lora=binding.get('lora'), verified_sha256=binding.get('sha256'),
            from_backbone=binding.get('from_backbone',True), cancer_labels=binding.get('cancer_labels'))
    if adapter == 'cell_loader':
        import h5py
        from anndata.io import read_elem
        native = model_objects()
        if binding['options'].get('dataset') in native.SIGNAL_DATASETS:
            data = ad.read_h5ad(path)
        else:
            with h5py.File(path, 'r') as handle:
                data = ad.AnnData(obs=read_elem(handle['obs']))
        return native.build_loader(data, package=binding['package'], **binding['options'])
    if adapter == 'anndata': return ad.read_h5ad(path)
    if adapter in ('dataframe', 'column', 'matrix'):
        frame = pd.read_csv(path, sep=binding.get('separator', ','), **binding.get('options', {}))
        if adapter == 'column': return frame[binding['column']].tolist()
        if adapter == 'matrix': return frame.to_numpy()
        return frame
    if adapter == 'sparse': return sparse.load_npz(path) if binding.get('format') == 'npz' else mmread(path)
    if adapter == 'numpy': return np.load(path, allow_pickle=False)
    raise RepresentationError('Unsupported input object adapter: ' + adapter)


def preview(descriptor, root, depth=0):
    result = {k: v for k, v in descriptor.items() if k not in ('value', 'items', 'index_name', 'columns_name', 'series_name')}
    if descriptor['encoding'] == 'json':
        value = descriptor['value']
        result['value'] = value[:500] if isinstance(value, str) else value
        if isinstance(value, str): result['length'] = len(value)
    elif descriptor['encoding'] == 'float':
        result['preview'] = descriptor['value']
    elif 'items' in descriptor:
        result['length'] = len(descriptor['items'])
        if depth < 4:
            result['items'] = [dict(key=preview(v['key'], root, depth+1), value=preview(v['value'], root, depth+1))
                if descriptor['encoding'] == 'dict' else preview(v, root, depth+1) for v in descriptor['items'][:12]]
    if 'columns' in result:
        result['columns'] = [c[:500] for c in result['columns'][:8]]
    return result



def preserve_goea(records, output, name):
    """Persist the native result's statistics, ontology IDs and exact item sets."""
    import gzip
    path = output / (name + '.jsonl.gz')
    examples = []
    with gzip.open(path, 'wt', encoding='utf-8') as stream:
        for record in records:
            row = dict(go_id=record.GO, namespace=record.NS, name=record.name,
                direction=record.enrichment, study_ratio=record.ratio_in_study,
                population_ratio=record.ratio_in_pop, fold_enrichment=record.fold_enrichment,
                raw_p_value=record.p_uncorrected, depth=record.depth,
                level=record.goterm.level, parents=sorted(term.id for term in record.goterm.parents),
                p_adjusted={method.fieldname: getattr(record, "p_" + method.fieldname)
                            for method in record.method_flds})
            row.update(study_genes=sorted(record.study_items), population_genes=sorted(record.pop_items))
            stream.write(json.dumps(row, allow_nan=False) + '\n')
            if len(examples) < 8:
                examples.append({k: v for k, v in row.items() if not k.endswith('_genes')})
    return dict(type='builtins.list', encoding='goea_records', file=path.name, length=len(records),
                preview=examples, restorable=False)

def check_training_labels(previous, bindings, inputs):
    """Match the prior label order against the objects already built for this warm start."""
    model = previous['model']
    classes = getattr(inputs['model'], '_agent_classes', None)
    saved_classes = model.get('classes')
    if model.get('adapter') != 'model':
        raise ValueError('Checkpoint lacks an independent model binding')
    loader = previous['train_dataloader']
    current = bindings['train_dataloader']
    old_labels = loader['options'].get('classes', saved_classes)
    new_labels = current['options'].get('classes', classes)
    if saved_classes != classes or old_labels != new_labels:
        raise ValueError('Checkpoint ordered classifier labels differ')

    labels = getattr(inputs['train_dataloader'].dataset, 'perturbation_labels', None)
    if labels is None or loader == current:
        return
    from epiagent.dataset import CellDatasetForOSP
    default = inspect.signature(CellDatasetForOSP).parameters['perturbation_labels'].default
    old = (loader['options'].get('dataset_kwargs') or {}).get('perturbation_labels', default)
    if old != labels:
        raise ValueError('Checkpoint ordered perturbation labels differ')


def call_arguments(signature, supplied):
    """Expand variadic rows without shifting an argument into an omitted slot."""
    positional = []
    keywords = dict(supplied)
    parameters = list(signature.parameters.values())
    varargs = next((keywords.pop(p.name) for p in parameters
                    if p.kind == p.VAR_POSITIONAL and p.name in keywords), ())
    if not isinstance(varargs, (tuple, list)):
        raise TypeError('Supply positional arguments as a list or tuple')
    gap = None
    for p in parameters:
        # Single-dispatch wrappers require the leading argument positionally.
        if p.kind == p.POSITIONAL_ONLY or (p.kind == p.POSITIONAL_OR_KEYWORD and (varargs or gap is None)):
            if p.name not in keywords:
                gap = p.name
            elif gap is not None:
                raise TypeError('Supply the preceding positional argument ' + gap)
            else:
                positional.append(keywords.pop(p.name))
        elif p.kind == p.VAR_KEYWORD and p.name in keywords:
            extra = keywords.pop(p.name)
            if not isinstance(extra, dict):
                raise TypeError('Supply keyword arguments as a mapping')
            if keywords.keys() & extra.keys():
                raise TypeError('Duplicate keyword argument')
            keywords.update(extra)
    if varargs and gap is not None:
        raise TypeError('Supply the preceding positional argument ' + gap)
    positional.extend(varargs)
    return positional, keywords


def invoke(request):
    package, name = request['package'], request['function']
    function = functions(package)[name]
    if package == 'epizoo' and name == 'data.ccre.build_ccre_map':
        public = {p['name'] for p in metadata(name,function)['parameters']}
        if (request['parameters'].keys() | request['inputs'].keys() | request['outputs'].keys()) - public:
            raise ValueError('Select native scientific mapping arguments and managed files.')
    root = Path(request['stage']); work = root / 'work'; work.mkdir(exist_ok=True)
    output = root / 'objects'; output.mkdir()
    parameters = dict(request['parameters'])
    if package == 'epiagent' and name == 'train.fine_tune_epiagent_for_OSP' and parameters.get('seed') is not None:
        # Seed the fresh PER embedding before constructing the selected model.
        from epiagent.train import _seed_osp
        _seed_osp(parameters['seed'])
    attempt=request.get('training_attempt')
    if attempt is not None:
        model_objects()
        from agent.tools import training_progress
        with training_progress.scope(attempt):
            training_progress.phase('loading_model')
    state = None
    if 'checkpoint_parent' in request:
        from agent.tools.models.training_checkpoint import TrainingState
        parent = request['checkpoint_parent']
        if not parent:
            parameters.pop('warm_start', None)
        state = TrainingState(attempt, name, parent, warm_start=parameters.get('warm_start',False),
                              extra_steps=parameters.get('extra_steps'), split=False)
        if parent:
            request['inputs'].update(parent['models'])
        state.models = {key:{k:v for k,v in binding.items() if k not in ('path','resource_id','filename')}
                        for key,binding in request['inputs'].items() if key in ('model','classifier_model')}
    inputs = {}
    for key, binding in request['inputs'].items():
        if state and state.parent and key in ('model', 'classifier_model'):
            auxiliary = key == 'classifier_model'
            inputs[key] = model_objects().build_model(package, state.parameters('classifier' if auxiliary else 'model'),
                device=binding.get('device','cpu'), architecture='classifier' if auxiliary else binding.get('architecture'),
                config=binding.get('config') if auxiliary else {**(binding.get('config') or {}), **state.record.get('encoder', {})},
                classes=binding.get('classes'), from_backbone=False)
            continue
        if binding['adapter'] == 'configuration':
            cls = configuration_type(function, key)
            options = binding['config']
            if 'cfg_path' in inspect.signature(cls).parameters:
                _repository_imports()
                from agent.tools.models.epizoo_sequence import config_directory
                inputs[key] = cls(str(config_directory()), **options)
            else:
                inputs[key] = cls(**options)
        else:
            inputs[key] = construct(binding, work)
    if parameters.keys() & inputs.keys(): raise ValueError('An argument cannot be both a parameter and an input')
    signature = public_signature(function)
    supplied = {**parameters, **inputs}
    positional, keywords = call_arguments(signature, supplied)
    import importlib.metadata
    module = importlib.import_module(function.__module__)
    source = inspect.getsourcefile(function) if inspect.isfunction(function) else getattr(module, '__file__', None)
    implementation = [] if source is None else [dict(path=str(Path(source).resolve()), sha256=sha(source), size_bytes=Path(source).stat().st_size)]
    before_figures = set(open_figures())
    os.chdir(work)
    ot_call = attempt is not None and training_progress.native_ot(package, name)
    training = attempt is not None and not ot_call
    if training:
        with training_progress.scope(attempt):
            owner = inputs['self'] if package == 'epizoo' else inputs['model']
            measurements = training_progress.observe_trainer(owner, record=parameters.get('is_logging', True))
            if state:
                if parent and 'inputs' in parent:
                    check_training_labels(parent['inputs'], request['inputs'], inputs)
                inputs['model']._agent_resume = state
    if package == 'epizoo' and name.startswith('inference.') and {'model', 'dataloader'} <= inputs.keys():
        model_objects().check_cancer_loader(inputs['model'], inputs['dataloader'])
    if name.startswith('pl.') and package in ('scanpy', 'episcanpy'):
        # Standalone Scanpy runtimes do not need the Agent model stack.
        import runpy
        fonts = runpy.run_path(str(Path(__file__).with_name('figure_fonts.py')))
        with fonts['matplotlib_fonts']():
            result = function(*positional, **keywords)
    elif ot_call:
        with training_progress.scope(attempt):
            result = function(*positional, **keywords, _observe=training_progress.observe_ot)
    else:
        result = function(*positional, **keywords)
    if training:
        with training_progress.scope(attempt):
            training_progress.phase('saving_checkpoint')
    trainer = inputs.get('self')
    receipt = dict(native_execution='succeeded', package=package, function=name,
        native_signature=str(signature), supplied_parameters=parameters,
        versions={package: importlib.metadata.version(DISTRIBUTIONS.get(package, package))}, implementation=implementation,
        native_output_type=type(result).__module__ + '.' + type(result).__qualname__)
    if 'ot_max_iterations' in signature.parameters:
        receipt['ot_max_iterations'] = supplied.get('ot_max_iterations',
            signature.parameters['ot_max_iterations'].default)
    (root / 'execution.json').write_text(json.dumps(receipt))
    # Successful execution remains recorded even when representation fails.
    figures = {}
    errors = {}

    returned = preserve(result, output, 'return', figures, errors)
    if trainer is not None and result is getattr(trainer, 'model', None) and hasattr(trainer, 'optimizer_updates'):
        from agent.tools.training_progress import trainer_observations
        returned['training_observations'] = trainer_observations(trainer)
    if training:
        if trainer is None:
            returned['training_observations'] = result.training_observations
        returned['training_observations']['requested_iterations'] = measurements.requested_iterations
    saved = {}
    for index, key in enumerate(request.get('save_inputs', [])):
        value = supplied[key]
        if key == 'self' and hasattr(value, 'model'):
            key, value = key + '.model', trainer.model
        label = 'input-' + str(index)
        saved[key] = returned if value is result else preserve(value, output, label, figures, errors)
        if label in errors:
            errors[key] = errors.pop(label)
    produced = []
    for index, figure in enumerate(open_figures()):
        if figure in before_figures or figure in figures:
            continue
        captured = preserve(figure, output, 'figure-' + str(index), figures, errors)
        for extension, file in captured.get('images', {}).items():
            produced.append(dict(name='Captured Matplotlib figure ' + str(index + 1) + '.' + extension,
                file=file, representation='rendered_figure', restorable=False))
    summary = None
    if training:
        from agent.tools.training_history import FILES, publish
        with training_progress.scope(attempt):
            summary = publish(output, returned['training_observations'])
        produced.extend(dict(name=file, file=file) for file in FILES if (output / file).exists())
    def display(value, label):
        try:
            return preview(value, output)
        except Exception as exc:
            errors[label] = type(exc).__name__ + ': ' + str(exc)
            return dict(type=value['type'], encoding='summary')

    view = dict(return_value=display(returned, 'return'),
                modified_inputs={k: display(v, k) for k, v in saved.items()}, produced_files=produced)
    data = dict(return_value=returned, modified_inputs=saved, produced_files=produced)
    if summary is not None:
        view['training_summary'] = summary
    if errors:
        view['export_errors'] = data['export_errors'] = errors
    (root / 'result.json').write_text(json.dumps(data, allow_nan=False))
    (root / 'preview.json').write_text(json.dumps(view, allow_nan=False))
    receipt['result_representation'] = 'partial' if errors else 'succeeded'
    (root / 'execution.json').write_text(json.dumps(receipt))


def main():
    if sys.argv[1] == '--discover':
        package = sys.argv[2]
        selected = (sys.argv[3] or None) if len(sys.argv) > 3 else None
        import importlib.metadata
        values = functions(package)
        encoded = json.dumps(dict(package=package, version=importlib.metadata.version(DISTRIBUTIONS.get(package, package)),
            functions=[metadata(k, v) if selected else dict(name=k) for k, v in values.items() if selected in (None, '*') or k == selected]))
        if len(sys.argv) > 4: Path(sys.argv[4]).write_text(encoded)
        else: print(encoded)
        return
    request = json.loads(Path(sys.argv[1]).read_text())
    try:
        invoke(request)
    except Exception as exc:
        root = Path(request['stage'])
        success = (root / 'execution.json').is_file()
        (root / 'error.json').write_text(json.dumps(dict(message=str(exc), type=type(exc).__name__, native_execution='succeeded' if success else 'failed', result_representation='failed' if success else 'not_started')))
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__': main()
