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
import shutil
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


def json_default(value):
    try:
        json.dumps(value, allow_nan=False)
        return True
    except (TypeError, ValueError):
        return False


def public_signature(function):
    signature = inspect.signature(function)
    if getattr(function, '__module__', None) == 'epiagent.utils':
        signature = signature.replace(parameters=[
            p for p in signature.parameters.values() if p.name not in ('_pairs', '_observe')])
    return signature


def signature_metadata(fn):
    metadata = {}
    import typing
    try:
        annotations = typing.get_type_hints(fn)
    except (NameError, TypeError, AttributeError):
        annotations = {}
    for key, parameter in public_signature(fn).parameters.items():
        item = dict(required=parameter.default is inspect.Parameter.empty and parameter.kind not in (parameter.VAR_POSITIONAL,parameter.VAR_KEYWORD))
        annotation = annotations.get(key, parameter.annotation)
        if isinstance(annotation, str):
            if annotation in ('bool', 'int', 'float', 'str'):
                item['types'] = [annotation]
            # Native forward annotations may be Literal strings. Resolve only
            # the installed package's own type annotations, never user code.
        else:
            origin = typing.get_origin(annotation)
            if origin is typing.Literal:
                values = typing.get_args(annotation)
                if Ellipsis not in values:
                    item['choices'] = list(values)
                elif all(isinstance(value, str) or value is Ellipsis for value in values):
                    item['types'] = ['str']
            if annotation in (bool, int, float, str):
                item['types'] = [annotation.__name__]
            options = typing.get_args(annotation) if origin in (typing.Union, UnionType) else (annotation,)
            if type(None) in options:
                item['nullable'] = True
            # Tuple and sequence operands cross the existing data-only boundary
            # as JSON arrays. Arbitrary Python objects have no editor type.
            json_types = {bool: 'bool', int: 'int', float: 'float', str: 'str',
                          list: 'list', tuple: 'list', Sequence: 'list', dict: 'dict', Mapping: 'dict'}
            editor_types = [json_types.get(typing.get_origin(option) or option) for option in options]
            if any(editor_types):
                item['editor_types'] = list(dict.fromkeys(kind for kind in editor_types if kind))
            literal = [option for option in options if typing.get_origin(option) is typing.Literal]
            if literal and all(option in literal or option is type(None) for option in options):
                choices = [value for option in literal for value in typing.get_args(option)]
                if Ellipsis not in choices:
                    item['editor_choices'] = choices
                elif all(isinstance(value, str) or value is Ellipsis for value in choices):
                    item['editor_types'] = ['str']
        default = parameter.default
        if default is not inspect.Parameter.empty:
            try:
                serialized = json.loads(json.dumps(default, allow_nan=False))
            except (TypeError, ValueError):
                pass
            else:
                item['default_when_omitted'] = serialized
                if default is None:
                    item['nullable'] = True
                if 'types' not in item and type(default) in (bool, int, float, str):
                    item['types'] = [type(default).__name__]
        metadata[key] = item
    return metadata


def metadata(name, function):
    try:
        signature = public_signature(function)
    except (TypeError, ValueError):
        return dict(name=name, signature=None, parameters=[], limitation='Installed callable has no inspectable signature.')
    parameters = []
    shared = signature_metadata(function)
    for p in signature.parameters.values():
        default = p.default
        annotation = str(p.annotation) if p.annotation is not inspect.Parameter.empty else ''
        kind = ('boolean' if type(default) is bool else 'integer' if type(default) is int else
                'number' if type(default) is float else 'string' if type(default) is str else
                'list' if type(default) in (list, tuple) else 'value')
        if kind == 'value':
            for hint, candidate in (('bool', 'boolean'), ('int', 'integer'), ('float', 'number'), ('str', 'string')):
                if annotation in (hint, "<class '" + hint + "'>"):
                    kind = candidate
        parameters.append(dict(name=p.name, kind=kind, annotation=annotation, choices=shared.get(p.name, {}).get('choices', []),
            required=default is inspect.Parameter.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD),
            parameter_kind=p.kind.name, default_known=default is not inspect.Parameter.empty and json_default(default),
            default=default if default is not inspect.Parameter.empty and json_default(default) else None,
            default_label=str(default) if default is not inspect.Parameter.empty and json_default(default) else 'Native default'))
    if name == 'data.ccre.build_ccre_map':
        parameters = [p for p in parameters if p['name'] not in ('liftover_bin','bedtools_bin','tmp_dir','cancel_check','evidence_callback')]
    for parameter in parameters:
        if name.startswith('data.ccre.') and parameter['name'] in ('new_bed','ref_bed','chain_file','fasta_path'):
            parameter['input_kind'] = 'file'
        if name == 'random.hypergeometric' and parameter['name'] in ('ngood', 'nbad', 'nsample', 'size'):
            parameter['kind'] = 'integer'
    if name == 'goea.go_enrichment_ns.GOEnrichmentStudyNS.run_study':
        parameters[0]['input_kind'] = 'goea_study'
        parameters[1]['kind'] = 'list'
    if name == 'inference.track.predict_genomic_track':
        next(p for p in parameters if p['name'] == 'reference')['input_kind'] = 'genome_reference'
    if name in ('inference.seq.run_seq_attribution', 'inference.seq.compute_base_attributions'):
        next(p for p in parameters if p['name'] == 'tokenizer')['input_kind'] = 'seam_tokenizer'
        next(p for p in parameters if p['name'] == 'model')['input_kind'] = 'epizoo_seq_model'
    if name == 'visualization.attribution.plot_attribution_logo':
        parameters = [p for p in parameters if p['name'] != 'ax']
        next(p for p in parameters if p['name'] == 'save_path')['input_kind'] = 'file'
    if name in ('data.variants.read_variants', 'data.variants.prepare_variants'):
        for parameter in parameters:
            if parameter['name'] in ('path', 'fasta_path', 'fai_path'):
                parameter['input_kind'] = 'file'
    if name.startswith('inference.variant_prioritization.'):
        for parameter in parameters:
            if parameter['name'] in ('path', 'annotation_path'):
                parameter['input_kind'] = 'file'
    if name.startswith('inference.mutations.'):
        for parameter in parameters:
            if parameter['name'] in ('cfg_path', 'seam_model'):
                parameter['input_kind'] = {'cfg_path': 'seam_config', 'seam_model': 'seam_model'}[parameter['name']]
    if name in ('data.datasets.SEAMDataset', 'models.epizoo_seq.EpiZooSeqConfig'):
        next(p for p in parameters if p['name'] == 'cfg_path')['input_kind'] = 'seam_config'
    if name == 'models.epizoo_seq.EpiZooSeq':
        next(p for p in parameters if p['name'] == 'cfg')['input_kind'] = 'epizoo_seq_config'
    if name in ('train.EpiZooFinetuneTrainer.train', 'train.EpiZooCancerTrainer.train'):
        parameters[0].update(model_objects().training_dataset_dimensions())
    return dict(name=name, signature=str(signature), parameters=parameters,
        description=(inspect.getdoc(function) or '').split('\n\n')[0], limitation=None)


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


def preserve(value, root, name, figures=None):
    """Full typed data or qualified visual artifacts; previews are bounded."""
    import numpy as np
    from scipy import sparse
    import pandas as pd
    import anndata as ad
    typename = type(value).__module__ + '.' + type(value).__qualname__
    result = dict(type=typename)
    if figures is None:
        figures = {}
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
    if typename == 'epizoo.models.epizoo_seq.EpiZooSeqConfig':
        from dataclasses import asdict

        config = asdict(value)
        config.pop('cfg_path')
        return dict(result, encoding='epizoo_seq_config', value=config)
    if typename == 'epizoo.data.datasets.SEAMDataset':
        payload = root / (name + '-sequences.json')
        payload.write_text(json.dumps(dict(sequences=value.sequences, max_length=value.max_length,
                                           return_index=value.return_index)))
        signals = preserve(value.signals, root, name + '-signals', figures)
        return dict(result, encoding='seam_dataset', file=payload.name, signals=signals,
                    length=len(value))
    if typename == 'epizoo.train.loss.CosineMSELogLoss':
        return dict(result, encoding='epizoo_seq_loss',
                    value=dict(max_weight=value.max_weight, multiplier=value.multiplier, reduction=value.reduction))
    if typename in ('epiagent.model.EpiAgent_OSP','epiagent.model.EpiAgent_BC','epiagent.model.classifier','epiagent.model.EpiAgent', 'epizoo.models.epizoo.EpiZoo','epiagent.model.EpiAgent_supervised',
                    'epizoo.models.epizoo_anno.EpiZooAnno','epizoo.models.epizoo_di.EpiZooDI','epizoo.models.epizoo_x.EpiZooX',
                    'epizoo.models.epizoo_cancer.EpiZooCancer','epizoo.models.seam.SEAM'):
        return model_objects().descriptor(value,root/(name+'.pth'))
    if typename in ('epiagent.dataset.CellDatasetForOSP', 'epiagent.dataset.TestCellDatasetForOSP'):
        fields = ('cell_sentences', 'condition', 'perturbation_labels', 'max_length', 'num_cCRE', 'is_random')
        if hasattr(value, 'adata'):
            fields += ('predicted_cell_sentences', 'label_for_classification', 'alpha_for_CCA')
            result['adata'] = preserve(value.adata, root, name+'-signals')
        path = root / (name+'-dataset.json')
        path.write_text(json.dumps({k:getattr(value, k) for k in fields}))
        return dict(result, encoding='osp_dataset', file=path.name)
    if typename in ('epiagent.dataset.CellDatasetForRDI', 'epiagent.dataset.TestCellDatasetForRDI'):
        fields = ('cell_sentences','batch_ids','max_length','is_random')
        if hasattr(value, 'adata'):
            fields += ('predicted_cell_sentences','alpha_for_CCA','num_cCRE')
            result['adata'] = preserve(value.adata, root, name+'-signals')
        options = {k:getattr(value, k) for k in fields}
        options['batch_ids'] = [int(i) for i in options['batch_ids']]
        path = root / (name+'-dataset.json')
        path.write_text(json.dumps(options))
        return dict(result, encoding='rdi_dataset', file=path.name)
    if typename in ('epizoo.data.datasets.CellDatasetJoint','epizoo.data.datasets.InferenceCellDatasetJoint'):
        options = {k:getattr(value,k) for k in ('cell_sentences','species','max_length','random_sample')}
        if hasattr(value,'cca_alpha'):
            options['cca_alpha'] = value.cca_alpha
        path = root/(name+'-sentences.json')
        path.write_text(json.dumps(options))
        maps = {k:preserve(getattr(value,k),root,name+'-'+k) for k in ('ref_to_joint','new_to_joint')}
        return dict(result,encoding='joint_dataset',file=path.name,maps=maps)
    if typename in ('epizoo.data.datasets.CellDatasetCancer','epizoo.data.datasets.InferenceCellDatasetCancer'):
        fields = ['cell_sentences', 'species', 'max_length', 'random_sample']
        if hasattr(value, 'cca_alpha'):
            fields.extend(('cca_alpha', 'human_num_ccres', 'mouse_num_ccres'))
        path = root / (name + '-sentences.json')
        options = {key: getattr(value, key) for key in fields}
        options['cancer_type'] = [int(index) if isinstance(index, np.integer) else index
                                  for index in value.cancer_type]
        path.write_text(json.dumps(options))
        mapping = getattr(value, '_agent_cancer_label_mapping', None)
        if mapping is not None:
            result['cancer_label_mapping'] = mapping
        return dict(result, encoding='cancer_dataset', file=path.name)
    if typename == 'epizoo.models.epizoo_x.EpiZooXConfig':
        from dataclasses import asdict
        return dict(result, encoding='epizoox_config', value=asdict(value))
    if typename == 'epizoo.models.epizoo_cancer.EpiZooCancerConfig':
        from dataclasses import asdict
        return dict(result, encoding='epizoo_cancer_config', value=asdict(value))
    if typename == 'scipy.stats._stats_py.SignificanceResult':
        return dict(result, encoding='scipy_significance',
                    statistic=preserve(value.statistic, root, name + '-statistic', figures),
                    pvalue=preserve(value.pvalue, root, name + '-pvalue', figures))
    if typename == 'torch.nn.modules.module._IncompatibleKeys':
        return dict(result, encoding='state_load_result', missing_keys=list(value.missing_keys),
                    unexpected_keys=list(value.unexpected_keys))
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
    elif isinstance(value, np.generic):
        path = root / (name + '.npy')
        np.save(path, value, allow_pickle=False)
        result.update(encoding='numpy', file=path.name, shape=[], dtype=str(value.dtype))
    elif isinstance(value, ad.AnnData):
        path = root / (name + '.h5ad')
        # Native EpiZoo stores variable-length lists of token IDs per observation.
        # AnnData has no HDF5 dataframe encoding for these. Store exact lists
        # alongside the otherwise unchanged H5AD and restore on consumption.
        sequences = {k:value.obs[k].tolist() for k in value.obs if len(value.obs) and
                     all(isinstance(v,list) and all(type(i) is int for i in v) for v in value.obs[k])}
        if sequences:
            copy = value.copy()
            for k,rows in sequences.items():
                copy.obs[k] = [json.dumps(v,separators=(',',':')) for v in rows]
            copy.write_h5ad(path)
            result['json_list_columns'] = list(sequences)
        else:
            value.write_h5ad(path)
        result.update(encoding='anndata', file=path.name, shape=list(value.shape))
    elif sparse.issparse(value):
        path = root / (name + '.npz')
        sparse.save_npz(path, value)
        result.update(encoding='sparse', file=path.name, shape=list(value.shape), dtype=str(value.dtype), format=value.format,
            preview=repr((value if value.format in ('csr', 'csc') else value.tocsr())[:8, :8].toarray().tolist()))
    elif isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise RepresentationError(f'{typename} with object dtype has no safe lossless array representation')
        path = root / (name + '.npy')
        np.save(path, value, allow_pickle=False)
        result.update(encoding='numpy', file=path.name, shape=list(value.shape), dtype=str(value.dtype))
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
        # Refuse encodings which would silently change a pandas dtype or axis.
        restored = restore(result, root)
        try:
            if isinstance(value, pd.Series): pd.testing.assert_series_equal(value, restored)
            else: pd.testing.assert_frame_equal(value, restored)
        except AssertionError as exc:
            raise RepresentationError('The native table has no lossless supported encoding: ' + str(exc)) from exc
        result['preview'] = table_preview(value)
    elif typename == 'polars.dataframe.frame.DataFrame':
        path = root / (name + '.arrow')
        value.write_ipc(path)
        result.update(encoding='polars', file=path.name, shape=list(value.shape))
    elif (figure := matplotlib_figure(value)) is not None:
        if figure not in figures:
            _repository_imports()
            from agent.tools.analysis.figure_fonts import save_figure

            images = {}
            for extension in ('png', 'svg'):
                path = root / (name + '.' + extension)
                save_figure(figure, path, format=extension, bbox_inches='tight')
                images[extension] = path.name
            figures[figure] = images
        result.update(encoding='matplotlib', file=figures[figure]['png'], images=figures[figure],
            representation='rendered_figure', restorable=False,
            limitation='Rendered images preserve the visual output, not a restorable Python Figure or Axes.')
    elif type(value) in (tuple, list):
        result.update(encoding='tuple' if type(value) is tuple else 'list',
            items=[preserve(v, root, name + '-' + str(i), figures) for i, v in enumerate(value)])
    elif type(value) is dict:
        result.update(encoding='dict', items=[dict(key=preserve(k, root, name + '-key-' + str(i), figures),
            value=preserve(v, root, name + '-value-' + str(i), figures)) for i, (k, v) in enumerate(value.items())])
    else:
        raise RepresentationError(f'Native execution returned {typename}; a faithful result adapter is unavailable')
    if 'items' in result:
        members = ([v for entry in result['items'] for v in (entry['key'], entry['value'])]
            if result['encoding'] == 'dict' else result['items'])
        if any(v.get('restorable') is False for v in members):
            result['restorable'] = False
    return result


def restore(descriptor, root):
    import numpy as np
    from scipy import sparse
    import pandas as pd
    import anndata as ad
    encoding = descriptor['encoding']
    if descriptor.get('restorable') is False:
        raise RepresentationError('The selected visual representation cannot restore the original native object: ' + descriptor['type'])
    path = root / descriptor['file'] if 'file' in descriptor else None
    if encoding == 'json': return descriptor['value']
    if encoding == 'float': return float(descriptor['value'])
    if encoding == 'anndata':
        data = ad.read_h5ad(path)
        for column in descriptor.get('json_list_columns',()):
            data.obs[column] = [json.loads(v) for v in data.obs[column]]
        return data
    if encoding == 'joint_dataset':
        from epizoo.data.datasets import CellDatasetJoint, InferenceCellDatasetJoint
        kind = CellDatasetJoint if descriptor['type'].endswith('.CellDatasetJoint') else InferenceCellDatasetJoint
        maps = {k:restore(v,root) for k,v in descriptor['maps'].items()}
        return kind(**json.loads(path.read_text()),**maps)
    if encoding == 'cancer_dataset':
        from epizoo.data.datasets import CellDatasetCancer, InferenceCellDatasetCancer
        kind = CellDatasetCancer if descriptor['type'].endswith('.CellDatasetCancer') else InferenceCellDatasetCancer
        dataset = kind(**json.loads(path.read_text()))
        if 'cancer_label_mapping' in descriptor:
            dataset._agent_cancer_label_mapping = descriptor['cancer_label_mapping']
        return dataset
    if encoding == 'epizoo_cancer_config':
        from epizoo.models.epizoo_cancer import EpiZooCancerConfig
        return EpiZooCancerConfig(**descriptor['value'])
    if encoding == 'osp_dataset':
        from epiagent.dataset import CellDatasetForOSP, TestCellDatasetForOSP
        options = json.loads(path.read_text())
        if 'adata' in descriptor:
            return CellDatasetForOSP(restore(descriptor['adata'], root), **options)
        return TestCellDatasetForOSP(**options)
    if encoding == 'rdi_dataset':
        from epiagent.dataset import CellDatasetForRDI, TestCellDatasetForRDI
        options = json.loads(path.read_text())
        if 'adata' in descriptor:
            return CellDatasetForRDI(restore(descriptor['adata'], root), **options)
        return TestCellDatasetForRDI(**options)
    if encoding == 'scipy_significance':
        from scipy.stats._stats_py import SignificanceResult
        return SignificanceResult(restore(descriptor['statistic'], root), restore(descriptor['pvalue'], root))
    if encoding == 'state_load_result':
        from torch.nn.modules.module import _IncompatibleKeys
        return _IncompatibleKeys(descriptor['missing_keys'], descriptor['unexpected_keys'])
    if encoding in ('epizoo_seq_model', 'epizoo_seq_config', 'seam_dataset', 'epizoo_seq_loss'):
        _repository_imports()
        from agent.tools.models import epizoo_sequence
        from epizoo.data.datasets import SEAMDataset
        from epizoo.models.epizoo_seq import EpiZooSeqConfig
        from epizoo.train.loss import CosineMSELogLoss

        if encoding == 'epizoo_seq_model':
            embeddings = np.load(root / descriptor['embeddings'], allow_pickle=False)
            model = epizoo_sequence.build_model(embeddings, descriptor['config'], checkpoint=path)
            return model.train(descriptor['training'])
        if encoding == 'epizoo_seq_config':
            return EpiZooSeqConfig(str(epizoo_sequence.config_directory()), **descriptor['value'])
        if encoding == 'epizoo_seq_loss':
            return CosineMSELogLoss(**descriptor['value'])
        return SEAMDataset(cfg_path=str(epizoo_sequence.config_directory()),
                           signals=restore(descriptor['signals'], root), **json.loads(path.read_text()))
    if encoding == 'epizoox_config':
        from epizoo.models.epizoo_x import EpiZooXConfig
        return EpiZooXConfig(**descriptor['value'])
    if encoding == 'state_dict':
        import torch
        return torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    if encoding == 'model_state':
        model = model_objects().build_model(descriptor['package'],path,config=descriptor['config'],lora=descriptor['lora'],
            architecture=descriptor.get('architecture'), classes=descriptor.get('classes'), from_backbone=False)
        model.training_observations = descriptor.get('training_observations')
        if 'training_config' in descriptor:
            model._agent_training_config = descriptor['training_config']
        model._agent_native_lora = descriptor['lora']
        if descriptor.get('architecture') == 'EpiZooCancer':
            model._agent_cancer_label_mapping = descriptor.get('cancer_label_mapping')
        return model.train(descriptor['training'])
    if encoding == 'index_map':
        return dict(np.load(path,allow_pickle=False).tolist())
    if encoding == 'tensor':
        import torch
        return torch.load(path,map_location='cpu',weights_only=True)
    if encoding == 'numpy':
        value = np.load(path, allow_pickle=False)
        return value[()] if descriptor['shape'] == [] and descriptor['type'] != 'numpy.ndarray' else value
    if encoding == 'sparse': return sparse.load_npz(path)
    if encoding in ('dataframe', 'series'):
        import h5py
        from anndata._io.specs import read_elem
        with h5py.File(path, 'r') as handle: value = read_elem(handle['value'])
        if 'range_index' in descriptor: value.index = pd.RangeIndex(*descriptor['range_index'])
        if 'index_name' in descriptor: value.index.name = restore(descriptor['index_name'], root)
        if 'columns_name' in descriptor: value.columns.name = restore(descriptor['columns_name'], root)
        if encoding == 'series':
            value = value.iloc[:, 0]
            if 'series_name' in descriptor: value.name = restore(descriptor['series_name'], root)
        return value
    if encoding == 'polars':
        import polars as pl
        return pl.read_ipc(path)
    if encoding in ('list', 'tuple'):
        values = [restore(v, root) for v in descriptor['items']]
        return tuple(values) if encoding == 'tuple' else values
    if encoding == 'dict': return {restore(v['key'], root): restore(v['value'], root) for v in descriptor['items']}
    raise RepresentationError('The selected result representation has no input adapter: ' + encoding)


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
    if adapter == 'value': return binding['value']
    if adapter == 'array': return np.asarray(binding['value'])
    if adapter == 'library_genome':
        return tuple(pin['path'] for pin in binding['reference'])
    if adapter == 'seam_tokenizer':
        from transformers import AutoTokenizer

        for pin in binding['files']:
            if sha(Path(pin['path'])) != pin['sha256']:
                raise ValueError('Bound SEAM tokenizer bytes changed.')
        return AutoTokenizer.from_pretrained(binding['directory'], trust_remote_code=True)
    if adapter == 'goea_study':
        from tempfile import TemporaryDirectory
        _repository_imports()
        from agent.tools.analysis import go_enrichment
        from goatools.goea.go_enrichment_ns import GOEnrichmentStudyNS
        for pin in binding['files']:
            if sha(Path(pin['path'])) != pin['sha256']:
                raise ValueError('Bound GO reference bytes changed')
        with TemporaryDirectory(dir=work) as directory:
            dag = go_enrichment.ontology(binding['ontology'], Path(directory))
            assoc, _ = go_enrichment.annotations(binding['annotation'], dag, Path(directory))
        if binding['annotation']['namespace'] == 'ncbi_gene':
            assoc = {ns: {int(key): terms for key, terms in rows.items()} for ns, rows in assoc.items()}
        options = dict(binding['options'])
        namespaces = options.pop('namespaces', list(go_enrichment.NAMESPACES))
        if not namespaces or set(namespaces) - go_enrichment.NAMESPACES.keys():
            raise ValueError('Select native BP, MF or CC.')
        return GOEnrichmentStudyNS(binding['population'], {ns: assoc[ns] for ns in namespaces if assoc[ns]},
                                   dag, **options)
    if adapter in ('seam_config','epizoo_seq_config','sequence_loader','sequence_trainer'):
        _repository_imports()
        from agent.tools.models import epizoo_sequence
        from epizoo.models.epizoo_seq import EpiZooSeqConfig
        from epizoo.train.seq import EpiZooSeqTrainConfig, EpiZooSeqTrainer

        if adapter == 'seam_config':
            return str(epizoo_sequence.config_directory())
        if adapter == 'epizoo_seq_config':
            return EpiZooSeqConfig(str(epizoo_sequence.config_directory()), **binding['config'])
        if adapter == 'sequence_loader':
            return epizoo_sequence.loader(binding['sequences'], **binding['options'])
        config = EpiZooSeqTrainConfig(output_dir=str(work / 'sequence-checkpoints'), **binding['config'])
        criterion = construct(binding['criterion'], work) if binding.get('criterion') else None
        return EpiZooSeqTrainer(construct(binding['model'], work), construct(binding['loader'], work),
                               config, criterion=criterion)
    if adapter == 'trainer':
        return model_objects().build_trainer(construct(binding['model'],work),construct(binding['loader'],work),
                                             binding['config'],binding['lora'],work,binding.get('optimizer_options'),
                posttraining=binding.get('posttraining',False), annotation=binding.get('annotation',False),
                cancer=binding.get('cancer',False), val_loader=construct(binding['val_loader'],work) if binding.get('val_loader') else None)
    if adapter == 'accepted':
        descriptor = selected_descriptor(binding)
        if descriptor['encoding'] == 'file':
            path = Path(binding['root']) / descriptor['file']
            target = work / descriptor['file']; shutil.copyfile(path, target)
            return str(target)
        return restore(descriptor, Path(binding['root']))
    if adapter == 'cell_loader' and 'source' in binding:
        return model_objects().build_loader(construct(binding['source'],work),package=binding['package'],**binding['options'])
    path = Path(binding['path'])
    if sha(path) != binding['sha256']: raise ValueError('Bound input bytes changed')
    if adapter == 'state_dict':
        import torch
        return torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    if adapter == 'model':
        if binding.get('architecture') == 'EpiZooSeq':
            _repository_imports()
            from agent.tools.models import epizoo_sequence

            if binding.get('bundle'):
                scratch = work / ('epizoo-seq-' + str(len(list(work.iterdir()))))
                scratch.mkdir()
                model = epizoo_sequence.load_bundle(path, scratch, epizoo_sequence.bundle_metadata(path))
                scratch.rmdir()
            else:
                model = epizoo_sequence.build_model(binding['embeddings'], binding['config'], seam=path)
            return model.to(binding.get('device', 'cpu'))
        return model_objects().build_model(binding['package'], path, device=binding.get('device','cpu'),
            architecture=binding.get('architecture'), config=binding.get('config'), classes=binding.get('classes'),
            from_backbone=binding.get('from_backbone',True), cancer_labels=binding.get('cancer_labels'))
    if adapter == 'cell_loader':
        return model_objects().build_loader(ad.read_h5ad(path), package=binding['package'], **binding['options'])
    if adapter == 'anndata': return ad.read_h5ad(path)
    if adapter in ('dataframe', 'column', 'matrix'):
        frame = pd.read_csv(path, sep=binding.get('separator', ','), **binding.get('options', {}))
        if adapter == 'column': return frame[binding['column']].tolist()
        if adapter == 'matrix': return frame.to_numpy()
        return frame
    if adapter == 'sparse': return sparse.load_npz(path) if binding.get('format') == 'npz' else mmread(path)
    if adapter == 'numpy': return np.load(path, allow_pickle=False)
    if adapter == 'file':
        # Native readers/writers can only see a task-local copy via this port.
        destination = work / ('input-' + str(len(list(work.iterdir()))) + path.suffix)
        if path.suffix == '.attachment':
            with path.open('rb') as stream:
                if stream.read(2) == b'\x1f\x8b':
                    destination = destination.with_suffix('.gz')
        shutil.copyfile(path, destination)
        return str(destination)
    raise RepresentationError('Unsupported input object adapter: ' + adapter)


def read_result(path, expected, size):
    path = Path(path)
    with path.open('rb') as stream:
        raw = stream.read(size + 1)
    if len(raw) != size or expected is not None and hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('Accepted result representation changed')
    return json.loads(raw)


def selected_descriptor(binding, data=None):
    if data is None:
        path = binding['result_path']
        pin = next(p for p in binding['files'] if p['path'] == path)
        data = read_result(path, binding['result_sha256'], pin['size_bytes'])
    segments = binding['selection'].split('/')
    head = segments.pop(0)
    if head == 'return': value = data['return_value']
    elif head.startswith('modified:'): value = data['modified_inputs'][head.removeprefix('modified:')]
    elif head.startswith('file:'):
        value = dict(type='native_file', encoding='file', file=data['produced_files'][int(head.removeprefix('file:'))]['file'])
    else: raise ValueError('Unknown accepted result selection')
    for segment in segments:
        item = value['items'][int(segment)]
        value = item['value'] if value['encoding'] == 'dict' else item
    return value


def fingerprint(value, root, name):
    typename = type(value).__module__ + '.' + type(value).__qualname__
    if typename == 'transformers.tokenization_utils_fast.PreTrainedTokenizerFast':
        return value.get_vocab(), value.special_tokens_map
    if isinstance(value, dict) and value and all(type(v).__module__ == 'torch' for v in value.values()):
        return tuple((key, v._version, str(v.device)) for key,v in value.items())
    if typename == 'goatools.goea.go_enrichment_ns.GOEnrichmentStudyNS':
        data = [[ns, sorted(study.pop), [[gene, sorted(terms)] for gene, terms in sorted(study.assoc.items())]]
                for ns, study in sorted(value.ns2objgoea.items())]
        return hashlib.sha256(json.dumps(data).encode()).hexdigest()
    if typename == 'torch.utils.data.dataloader.DataLoader':
        return id(value.dataset)
    if typename in ('epizoo.train.seq.EpiZooSeqTrainer','epizoo.train.finetune.EpiZooFinetuneTrainer','epizoo.train.annotation.EpiZooAnnotationTrainer',
                    'epizoo.train.posttrain.EpiZooXPostTrainer','epizoo.train.cancer.EpiZooCancerTrainer'):
        return value.global_step
    if typename in ('epiagent.model.EpiAgent_OSP','epiagent.model.EpiAgent_BC','epiagent.model.classifier','epiagent.model.EpiAgent', 'epizoo.models.epizoo.EpiZoo','epiagent.model.EpiAgent_supervised',
                    'epizoo.models.epizoo_anno.EpiZooAnno','epizoo.models.epizoo_di.EpiZooDI','epizoo.models.epizoo_x.EpiZooX',
                    'epizoo.models.seam.SEAM','epizoo.models.epizoo_seq.EpiZooSeq','epizoo.models.epizoo_cancer.EpiZooCancer'):
        return tuple((p._version, str(p.device)) for p in value.parameters()), value.training
    directory = root / name
    directory.mkdir()
    try:
        descriptor = preserve(value, directory, 'object')
        # HDF5 allocation metadata can differ between writes. Compare logical
        # encoded datasets and attributes, including complete arrays, instead.
        digest = hashlib.sha256(json.dumps(descriptor, sort_keys=True).encode())
        import h5py
        for path in sorted(directory.iterdir()):
            if path.suffix in ('.h5', '.h5ad'):
                with h5py.File(path, 'r') as handle:
                    def visit(key, item):
                        digest.update(key.encode())
                        digest.update(repr(sorted(item.attrs.items())).encode())
                        if isinstance(item, h5py.Dataset):
                            array = item[()]
                            digest.update(str(item.dtype).encode())
                            digest.update(repr(array.tolist()).encode() if getattr(array, 'dtype', None) is not None and array.dtype.hasobject else array.tobytes() if hasattr(array, 'tobytes') else repr(array).encode())
                    handle.visititems(visit)
            else: digest.update(sha(path).encode())
        return digest.hexdigest()
    finally:
        shutil.rmtree(directory)


def preview(descriptor, root, depth=0):
    result = {k: v for k, v in descriptor.items() if k not in ('value', 'items', 'index_name', 'columns_name', 'series_name')}
    if descriptor['encoding'] == 'scipy_significance':
        for member in ('statistic', 'pvalue'):
            result[member] = preview(descriptor[member], root, depth + 1)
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
    elif descriptor['encoding'] in ('numpy', 'polars'):
        if descriptor['encoding'] == 'numpy':
            import numpy as np
            value = np.load(root / descriptor['file'], allow_pickle=False, mmap_mode='r')
        elif descriptor['encoding'] == 'polars':
            import polars as pl
            value = pl.read_ipc(root / descriptor['file'], n_rows=8,
                columns=list(range(min(descriptor['shape'][1], 8))))
        if descriptor['encoding'] == 'polars':
            result['preview'] = [{str(k)[:500]: v[:500] if isinstance(v, str) else v
                for k, v in row.items()} for row in value.select(value.columns[:8]).head(8).to_dicts()]
        else:
            import numpy as np
            values = np.asarray(value).flat[:24].tolist()
            result['preview'] = repr([v[:500] if isinstance(v, str) else v for v in values])
    if 'columns' in result:
        result['columns'] = [c[:500] for c in result['columns'][:8]]
    return result



def preserve_goea(records, output):
    """Persist the native result's statistics, ontology IDs and exact item sets."""
    import gzip
    path = output / 'goea-records.jsonl.gz'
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
    if model == bindings['model']:
        saved_classes = classes
    else:
        saved_classes = (selected_descriptor(model) if model['adapter'] == 'accepted' else model).get('classes')
    loader = previous['train_dataloader']
    current = bindings['train_dataloader']
    old_labels = loader['options'].get('classes', saved_classes)
    new_labels = current['options'].get('classes', classes)
    if saved_classes != classes or old_labels != new_labels:
        raise ValueError('Checkpoint ordered classifier labels differ')

    labels = getattr(inputs['train_dataloader'].dataset, 'perturbation_labels', None)
    if labels is None or loader == current:
        return
    source = loader.get('source', {})
    if source.get('descriptor', {}).get('encoding') == 'osp_dataset':
        if source == current.get('source'):
            return
        path = str(Path(source['root']) / selected_descriptor(source)['file'])
        pin = next(row for row in source['files'] if row['path'] == path)
        old = read_result(path, pin['sha256'], pin['size_bytes'])['perturbation_labels']
    else:
        from epiagent.dataset import CellDatasetForOSP
        default = inspect.signature(CellDatasetForOSP).parameters['perturbation_labels'].default
        old = (loader['options'].get('dataset_kwargs') or {}).get('perturbation_labels', default)
    if old != labels:
        raise ValueError('Checkpoint ordered perturbation labels differ')


def invoke(request):
    package, name = request['package'], request['function']
    function = functions(package)[name]
    if package == 'epizoo' and name == 'data.ccre.build_ccre_map':
        public = {p['name'] for p in metadata(name,function)['parameters']}
        if (request['parameters'].keys() | request['inputs'].keys() | request['outputs'].keys()) - public:
            raise ValueError('Select native scientific mapping arguments and managed files.')
    root = Path(request['stage']); work = root / 'work'; work.mkdir()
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
    inputs = {key: construct(binding, work) for key, binding in request['inputs'].items()}
    if parameters.keys() & inputs.keys(): raise ValueError('An argument cannot be both a parameter and an input')
    signature = public_signature(function)
    supplied = {**parameters, **inputs}
    # File outputs use explicit managed destinations, never arbitrary host paths.
    for key, relative in request.get('outputs', {}).items():
        target = work / relative
        if not relative or Path(relative).is_absolute() or '..' in Path(relative).parts:
            raise ValueError('Output paths must be relative to the managed execution directory')
        target.parent.mkdir(parents=True, exist_ok=True)
        supplied[key] = str(target)
    if package == 'epizoo' and name in ('data.ccre.build_joint_ccre_maps','data.ccre.get_joint_ccre_count','models.transfer.transfer_epizoox_joint_state_dict'):
        for key in ('ccre_map','ref_to_joint','new_to_joint'):
            if key in supplied:
                supplied[key] = {int(i):v for i,v in supplied[key].items()}
    positional = []
    for parameter in signature.parameters.values():
        if parameter.kind is inspect.Parameter.POSITIONAL_ONLY:
            if parameter.name in supplied:
                positional.append(supplied.pop(parameter.name))
            elif parameter.default is not inspect.Parameter.empty:
                # A later supplied positional-only argument needs earlier slots.
                later = list(signature.parameters).index(parameter.name)
                if any(p.name in supplied and p.kind is inspect.Parameter.POSITIONAL_ONLY
                       for p in list(signature.parameters.values())[later + 1:]):
                    positional.append(parameter.default)
    if package == 'epiagent' and name.startswith('train.fine_tune_epiagent_for_') and 'save_dir' not in supplied:
        supplied['save_dir'] = str(work/'model/fine_tune'/name.rsplit('_',1)[1]/'demo_dataset')
    bound = signature.bind(*positional, **supplied)
    import importlib.metadata
    module = importlib.import_module(function.__module__)
    source = inspect.getsourcefile(function) if inspect.isfunction(function) else getattr(module, '__file__', None)
    implementation = [] if source is None else [dict(path=str(Path(source).resolve()), sha256=sha(source), size_bytes=Path(source).stat().st_size)]
    before_files = {p: sha(p) for p in work.rglob('*') if p.is_file()}
    if package == 'goatools' and request['inputs']['self']['annotation']['namespace'] == 'ncbi_gene':
        genes = request['inputs']['self']['population']
        study_ids = bound.arguments['study_ids']
        if not isinstance(study_ids, (list, tuple)) or any(type(gene) is not int for gene in (*genes, *study_ids)):
            raise ValueError('Use integer NCBI GeneIDs in the native study and population.')
    if package == 'faiss' and name == 'normalize_L2' and 'x' in inputs:
        import numpy as np
        bound.arguments['x'] = inputs['x'] = np.ascontiguousarray(inputs['x'], dtype=np.float32)
    before = {key: fingerprint(value, root, 'before-' + key) for key, value in inputs.items()}
    before_figures = set(open_figures())
    os.chdir(work)
    ot_call = attempt is not None and training_progress.native_ot(package, name)
    training = attempt is not None and not ot_call
    if training:
        with training_progress.scope(attempt):
            training_progress.observe_trainer(inputs['self'] if package == 'epizoo' else inputs['model'],
                                              record=parameters.get('is_logging', True))
            if 'checkpoint_parent' in request:
                from agent.tools.models.training_checkpoint import TrainingState
                parent = request['checkpoint_parent']
                if parent and 'inputs' in parent:
                    check_training_labels(parent['inputs'], request['inputs'], inputs)
                inputs['model']._agent_resume = TrainingState(attempt, name, parent,
                    warm_start=parameters.get('warm_start',False), extra_steps=parameters.get('extra_steps'), split=False)
    if package == 'epizoo' and name.startswith('inference.') and {'model', 'dataloader'} <= inputs.keys():
        model_objects().check_cancer_loader(inputs['model'], inputs['dataloader'])
    if name.startswith('pl.') and package in ('scanpy', 'episcanpy'):
        _repository_imports()
        from agent.tools.analysis.figure_fonts import matplotlib_fonts

        with matplotlib_fonts():
            result = function(*bound.args, **bound.kwargs)
    elif ot_call:
        with training_progress.scope(attempt):
            result = function(*bound.args, **bound.kwargs, _observe=training_progress.observe_ot)
    else:
        result = function(*bound.args, **bound.kwargs)
    if training:
        with training_progress.scope(attempt):
            training_progress.phase('saving_checkpoint')
    if package == 'epiagent' and name == 'model.EpiAgent_OSP':
        result._agent_osp_config = {k:v for k,v in bound.arguments.items() if not k.startswith('pos_weight')}
    if package == 'epiagent' and name == 'model.EpiAgent_BC':
        result._agent_rdi_config = {k:v for k,v in bound.arguments.items() if not k.startswith('pos_weight')}
    trainer = inputs.get('self')
    if package == 'epizoo' and name in ('train.EpiZooFinetuneTrainer.train','train.EpiZooAnnotationTrainer.train',
                                      'train.EpiZooXPostTrainer.train','train.EpiZooCancerTrainer.train'):
        result.training_observations = dict(executed_iterations=trainer.global_step,
            optimizer_updates=trainer.optimizer_updates, amp_skipped_updates=trainer.global_step-trainer.optimizer_updates)
    receipt = dict(native_execution='succeeded', package=package, function=name,
        native_signature=str(signature), supplied_parameters=parameters,
        versions={package: importlib.metadata.version(DISTRIBUTIONS.get(package, package))}, implementation=implementation,
        native_output_type=type(result).__module__ + '.' + type(result).__qualname__)
    if 'ot_max_iterations' in signature.parameters:
        receipt['ot_max_iterations'] = bound.arguments.get('ot_max_iterations',
            signature.parameters['ot_max_iterations'].default)
    (root / 'execution.json').write_text(json.dumps(receipt))
    # Successful execution remains recorded even when representation fails.
    representation_errors = []
    figures = {}
    try:
        if package == 'goatools':
            returned = preserve_goea(result, output)
        else:
            returned = preserve(result, output, 'return', figures)
    except Exception as exc:
        returned = None
        representation_errors.append(str(exc))
    mutations = {}
    for key, value in inputs.items():
        try:
            if fingerprint(value, root, 'after-' + key) != before[key]:
                if result is not None and value is result:
                    mutations[key] = returned
                elif value is trainer and getattr(trainer, 'model', None) is result:
                    mutations[key + '.model'] = returned
                else:
                    mutations[key] = preserve(value, output, 'modified-' + key, figures)
        except Exception as exc:
            representation_errors.append(key + ': ' + str(exc))
    produced = []
    for figure in open_figures():
        if figure in before_figures or figure in figures:
            continue
        try:
            captured = preserve(figure, output, 'figure-' + str(len(figures)), figures)
            for extension, file in captured['images'].items():
                produced.append(dict(name='Captured Matplotlib figure ' + str(len(figures)) + '.' + extension,
                    file=file, representation='rendered_figure', restorable=False))
        except Exception as exc:
            representation_errors.append('Generated figure: ' + str(exc))
    for path in sorted(work.rglob('*')):
        if path.is_symlink(): raise RepresentationError('Native-produced symbolic links are not portable scientific outputs')
        if path.is_file() and (path not in before_files or before_files[path] != sha(path)):
            target = output / ('file-' + str(len(produced)) + path.suffix)
            shutil.copyfile(path, target)
            produced.append(dict(name=str(path.relative_to(work)), file=target.name))
    summary = None
    if training:
        from agent.tools.training_history import FILES, publish
        with training_progress.scope(attempt):
            observations = getattr(result, 'training_observations', None) or {}
            if trainer is not None:
                observations = dict(observations, executed_iterations=trainer.global_step)
            summary = publish(output, observations)
        produced.extend(dict(name=file, file=file) for file in FILES if (output / file).exists())
    data = dict(return_value=returned, modified_inputs=mutations, produced_files=produced)
    if representation_errors:
        (root / 'unpublished.json').write_text(json.dumps(data, allow_nan=False))
        raise RepresentationError('; '.join(representation_errors))
    (root / 'result.json').write_text(json.dumps(data, allow_nan=False))
    view = dict(return_value=preview(returned, output), modified_inputs={k: preview(v, output) for k, v in mutations.items()}, produced_files=produced)
    if summary is not None:
        view['training_summary'] = summary
    (root / 'preview.json').write_text(json.dumps(view, allow_nan=False))
    receipt['result_representation'] = 'succeeded'
    (root / 'execution.json').write_text(json.dumps(receipt))


def main():
    if sys.argv[1] == '--discover':
        package = sys.argv[2]
        selected = (sys.argv[3] or None) if len(sys.argv) > 3 else None
        import importlib.metadata
        values = functions(package)
        encoded = json.dumps(dict(package=package, version=importlib.metadata.version(DISTRIBUTIONS.get(package, package)),
            functions=[metadata(k, v) if selected else dict(name=k) for k, v in values.items() if selected is None or k == selected]))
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
