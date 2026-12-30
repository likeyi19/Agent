"""Installed Python API discovery and data-only invocation in an isolated runtime.

This module is also a script: it imports no Agent application or provider code.
Object adapters are shared across public functions, never scientific pipelines.
"""

import importlib
import inspect
import json
import math
import os
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import traceback
project = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project))
importlib.import_module("science")  # Register vendored model packages.
sys.path.insert(0, str(project / "third_party" / "episcanpy"))

from catalog import tools as index
from science.formats.readers import read_data
from science.formats.portable import as_pandas, matplotlib_figure, saved_plot, write_portable
from runtime.functions import (public_signature, signature_metadata, arguments,
                               native_functions as functions, interface)


def configuration_type(function, key):
    """Resolve constructors only from the installed callable's own annotations."""
    import typing
    from dataclasses import is_dataclass
    if not (getattr(function, '__module__', '') or '').startswith('epizoo.'):
        return None
    try:
        hint = typing.get_type_hints(function.__init__ if inspect.isclass(function) else function).get(key)
    except (NameError, TypeError, AttributeError):
        return None
    for cls in typing.get_args(hint) or (hint,):
        if inspect.isclass(cls) and is_dataclass(cls) and cls.__name__.endswith('Config'):
            return cls


def metadata(name, function, package=None):
    """在公共接口上补充只适用于 Native 的模型构建和特殊表单。"""
    full_name = f"{package}.{name}" if package else name
    result = interface(full_name, function)
    result["name"] = name
    outputs = index().get(full_name, {}).get("outputs", {})
    paths = {f.get("path_parameter") for f in outputs.get("file", {}).values()}
    if result["limitation"]:
        return result
    parameters = result["parameters"]
    import re
    for item in parameters:
        annotation = item["annotation"]
        key = item["name"]
        if key in outputs.get("inplace", {}):
            item["save_when"] = outputs["inplace"][key].get("when", {})
        if key in paths:
            item["input_kind"] = "output"
        elif key == "self" and name.startswith(("Index.", "Series.", "DataFrame.")):
            item["input_kind"] = "dataframe"
        elif 'Config' in annotation and (cls := configuration_type(function, key)):
            item.update(input_kind='configuration', configuration=cls.__name__)
        elif key in ('save_dir', 'output_dir', 'outdir'):
            item['input_kind'] = 'output_directory'
        elif item["type"] == "path":
            item["input_kind"] = "file"
        elif key in ('file','path','filename') or key.endswith(('_bed','_file','_path','_dir')):
            help_text = item.get('help', '')
            directory = key.endswith('_dir') or re.search(r'(?i)\b(directory|folder)\b', help_text)
            if re.search(r'(?i)\b(output (file|directory)|used to save|to write to)\b', help_text):
                item['input_kind'] = 'output_directory' if directory else 'output'
            else:
                item['input_kind'] = 'directory' if directory else 'file'
    if name.startswith("train.fine_tune_epiagent_"):
        for parameter in parameters:
            if parameter["name"] == "resume_checkpoint":
                parameter["input_kind"] = "file"
    if name == 'data.ccre.build_ccre_map':
        parameters = [p for p in parameters if p['name'] not in ('liftover_bin','bedtools_bin','tmp_dir')]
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
    result["parameters"] = parameters
    if name == 'tl.umap' and (getattr(function, '__module__', '') or '').startswith('snapatac2.'):
        # SnapATAC2 passes **kwargs to this installed constructor. Its own
        # n_comps and random_state already supply these two arguments.
        from umap import UMAP
        result['forwarded_parameters'] = {k:v for k,v in signature_metadata(UMAP).items()
                                          if k not in ('n_components', 'random_state')}
    return result


class RepresentationError(TypeError):
    pass


PLOT_FORMATS = ("png", "svg")


def open_figures():
    # Inspect only genuine pyplot-managed figures in this isolated invocation.
    # A closed/unregistered figure cannot be recovered from a None return.
    helpers = sys.modules.get('matplotlib._pylab_helpers')
    return [] if helpers is None else [m.canvas.figure for m in helpers.Gcf.get_all_fig_managers()]


def table_preview(value):
    frame = value.ndim == 2
    small = value.iloc[:8, :8] if frame else value.head(8)
    clip = lambda x: x[:500] if isinstance(x, str) else x
    small = small.map(clip)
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


def model_descriptor(value, root, name, filename):
    typename = type(value).__module__ + "." + type(value).__qualname__
    result = dict(type=typename, encoding="state_dict", file=filename)
    if typename == "epizoo.models.epizoo_seq.EpiZooSeq":
        from dataclasses import asdict
        import numpy as np
        embeddings = root / (name + "-group-embeddings.npy")
        np.save(embeddings, value.cell_type_emb.detach().cpu().numpy(), allow_pickle=False)
        config = asdict(value.cfg)
        config.pop("cfg_path", None)
        result.update(encoding="epizoo_seq_model", embeddings=embeddings.name,
                      config=config, training=value.training)
    return result


def _preserve(value, root, name, figures, errors):
    """Full typed data or qualified visual artifacts; previews are bounded."""
    import numpy as np
    import pandas as pd
    typename = type(value).__module__ + '.' + type(value).__qualname__
    result = dict(type=typename)
    if isinstance(value, Path):
        return dict(result, encoding='json', value=str(value))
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
        path = root / (name + '.pth')
        sys.modules['torch'].save(value.state_dict(), path)
        return model_descriptor(value, root, name, path.name)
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
    elif (saved := write_portable(value, root / name, native=result)) is not None:
        path, kind, fmt = saved
        result.update(object_type=kind, file=path.name, shape=list(value.shape))
        if fmt == "npy":
            sample = np.asarray(value).flat[:24].tolist()
            result.update(encoding="numpy", dtype=str(value.dtype),
                          preview=repr([v[:500] if isinstance(v, (str, bytes)) else v for v in sample]))
        elif fmt == "npz":
            matrix = value if value.format in ("csr", "csc") else value.tocsr()
            result.update(encoding="sparse", dtype=str(value.dtype), format=value.format,
                          preview=repr(matrix[:8, :8].toarray().tolist()))
        elif fmt == "h5ad":
            result.update(encoding="anndata")
        elif kind == "Index":
            from science.formats.tables import csv_schema
            result.update(encoding="dataframe", dtype=str(value.dtype),
                          csv_schema=csv_schema(pd.DataFrame(index=value)),
                          preview=table_preview(pd.DataFrame(value[:8].tolist(), columns=value.names)))
        elif fmt == "h5":
            series = isinstance(value, pd.Series)
            result.update(encoding="series" if series else "dataframe",
                          columns=["value"] if series else list(map(str, value.columns)),
                          index_name=preserve(value.index.name, root, name + "-index-name"),
                          columns_name=preserve(None if series else value.columns.name, root, name + "-columns-name"),
                          preview=table_preview(value))
            if isinstance(value.index, pd.RangeIndex):
                result["range_index"] = [value.index.start, value.index.stop, value.index.step]
            if series:
                result["series_name"] = preserve(value.name, root, name + "-series-name")
        elif fmt == "arrow":
            frame = value.to_frame() if kind == "vector" else value
            rows = frame.select(frame.columns[:8]).head(8).to_dicts()
            def cell(v):
                if v is None or type(v) in (int, bool) or type(v) is float and math.isfinite(v):
                    return v
                return str(v)[:500]
            result.update(encoding="polars", preview=[{k[:500]: cell(v) for k,v in row.items()} for row in rows])
    elif (figure := matplotlib_figure(value)) is not None:
        images = figures.setdefault(figure, {})
        for extension in PLOT_FORMATS:
            if extension not in images:
                path = root / (name + '.' + extension)
                figure.savefig(path, format=extension, bbox_inches='tight')
                images[extension] = path.name
        result.update(encoding='matplotlib', file=images['png'], images=images,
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


def construct(binding, work):
    import numpy as np
    import pandas as pd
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
        paths = tuple(pin['path'] for pin in binding['reference'])
        return paths if len(paths)>1 else paths[0]
    if adapter in ('seam_config','seam_tokenizer','sequence_loader','sequence_trainer'):
        from science.models.sequences import CONFIG, _loader
        if adapter == 'seam_config':
            return CONFIG
        if adapter == 'seam_tokenizer':
            from transformers import AutoTokenizer
            return AutoTokenizer.from_pretrained(CONFIG, local_files_only=True, trust_remote_code=True)
        if adapter == 'sequence_loader':
            options = {'max_tokens':512, 'batch_size':1, **binding.get('options', {})}
            if 'max_length' in options:
                options['max_tokens'] = options.pop('max_length')
            if 'signals' in options:
                options['targets'] = options.pop('signals')
            return _loader(binding['sequences'], **options)
        from epizoo.train.seq import EpiZooSeqTrainConfig, EpiZooSeqTrainer
        from web.native_models import trainer_paths
        config = EpiZooSeqTrainConfig(**binding['config'])
        trainer_paths(config, work)
        from epizoo.train.loss import CosineMSELogLoss
        criterion = CosineMSELogLoss(**binding['criterion']) if binding.get('criterion') is not None else None
        return EpiZooSeqTrainer(construct(binding['model'], work), construct(binding['loader'], work),
                               config, criterion=criterion)
    if adapter == 'goea_study':
        from science.atac.enrichment import go_associations
        from goatools.goea.go_enrichment_ns import GOEnrichmentStudyNS
        dag, assoc = go_associations(binding['annotation'], binding['ontology'])
        options = dict(binding.get('options', {}))
        namespaces = options.pop('namespaces', list(assoc))
        return GOEnrichmentStudyNS(binding['population'], {k:assoc[k] for k in namespaces}, dag, **options)
    if adapter in ('trainer', 'cell_loader', 'model'):
        from web import native_models as native
    if adapter == 'trainer':
        return native.build_trainer(construct(binding['model'],work),construct(binding['loader'],work),
                                             binding['config'],binding.get('lora'),work,binding.get('optimizer_options'),
                posttraining=binding.get('posttraining',False), annotation=binding.get('annotation',False),
                cancer=binding.get('cancer',False), val_loader=construct(binding['val_loader'],work) if binding.get('val_loader') else None)
    path = Path(binding['path'])
    if adapter == 'state_dict':
        from science.models.weights import model_state
        return model_state(path)
    if adapter == 'model':
        return native.build_model(binding)
    if adapter == 'cell_loader':
        import anndata as ad
        import h5py
        from anndata.io import read_elem
        if binding['options'].get('dataset') in native.SIGNAL_DATASETS:
            data = ad.read_h5ad(path)
        else:
            with h5py.File(path, 'r') as handle:
                data = ad.AnnData(obs=read_elem(handle['obs']))
        return native.build_loader(data, package=binding['package'], **binding['options'])
    if adapter == 'saved':
        return read_data(path, binding['format'], binding['data_type'], csv_schema=binding.get('csv_schema'))
    if adapter == 'anndata': return read_data(path, 'h5ad')
    if adapter in ('dataframe', 'column', 'matrix'):
        if binding.get("csv_schema"):
            frame = read_data(path, "csv", binding["data_type"], csv_schema=binding["csv_schema"])
        elif path.suffix == ".h5":
            frame = read_data(path, "h5", "table")
        elif path.suffix == ".parquet":
            frame = pd.read_parquet(path)
        elif path.suffix == ".arrow":
            frame = as_pandas(read_data(path, "arrow", "table"))
        else:
            frame = pd.read_csv(path, sep=binding.get('separator', ','), **binding.get('options', {}))
        if adapter == 'column': return frame[binding['column']].tolist()
        if adapter == 'matrix': return frame.to_numpy()
        return frame
    if adapter == 'sparse': return read_data(path, 'npz') if binding.get('format') == 'npz' else mmread(path)
    if adapter == 'numpy': return read_data(path, 'npy')
    raise RepresentationError('Unsupported input object adapter: ' + adapter)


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

def invoke(request):
    package, name = request['package'], request['function']
    function = functions(package)[name]
    root = Path(request['stage'])
    output = root / 'objects'
    work = root / 'work'
    os.chdir(work)
    supplied = dict(request['parameters'])
    for key, binding in request['inputs'].items():
        if binding['adapter'] == 'configuration':
            supplied[key] = configuration_type(function, key)(**binding['config'])
        else:
            value = construct(binding, work)
            supplied[key] = as_pandas(value) if package == "pandas" else value
    if package == "pandas" and "self" in supplied:
        import pandas as pd
        receiver = getattr(pd, name.split(".")[0])
        value = supplied["self"]
        if not isinstance(value, receiver):
            if isinstance(value, pd.DataFrame) and receiver in (pd.Series, pd.Index):
                if value.shape[1] != 1:
                    raise ValueError("Select a single column for " + receiver.__name__)
                value = value.iloc[:, 0]
            supplied["self"] = receiver(value)
    positional, keywords = arguments(function, supplied, public_signature(function))
    if package in ('scanpy', 'episcanpy'):
        import scanpy
        scanpy.settings.figdir = work
    artifacts = {}
    if ((package == "epiagent" and name.startswith("train.fine_tune_epiagent_"))
            or (package == "epizoo" and name.endswith("Trainer.train"))):
        from science.models.history import directory
        completed = directory(root)
        if package == "epiagent":
            from science.models.training import train_bound
            bound = public_signature(function).bind(*positional, **keywords)
            bound.arguments.setdefault("save_dir", str(work))
            result = train_bound(function, bound, completed, {"function": name})
            if "classifier_model" in supplied:
                artifacts[id(supplied["classifier_model"])] = "classifier.pth"
        else:
            from dataclasses import asdict
            from science.models.epizoo import train_and_save
            trainer = supplied["self"]
            cfg = trainer.cfg
            steps = cfg.max_steps if hasattr(cfg, "max_steps") else cfg.epochs * len(trainer.train_loader)
            train_and_save(trainer, completed, dict(function=name, steps=steps, training=asdict(cfg)))
            result = trainer.model
        artifacts[id(result)] = "model.pth"
    else:
        result = function(*positional, **keywords)
    figures, errors, saved = {}, {}, {}
    if package in ("scanpy", "episcanpy") and name.startswith("pl."):
        plot = saved_plot(result, work, supplied.get("save"), PLOT_FORMATS)
        if plot:
            figure, path = plot
            figures[figure] = {path.suffix[1:].lower(): path.relative_to(root).as_posix()}

    def export(value, label):
        filename = artifacts.get(id(value))
        if not filename:
            return preserve(value, output, label, figures, errors)
        if not (completed / filename).is_file():
            raise FileNotFoundError(filename)
        return model_descriptor(value, output, label, "completed/" + filename)

    returned = export(result, "return")
    for index, key in enumerate(request.get('save_inputs', [])):
        value = supplied[key]
        if key == 'self' and hasattr(value, 'model'):
            value = value.model
        saved[key] = returned if value is result else export(value, 'input-' + str(index))
    for index, figure in enumerate(open_figures()):
        if figure not in figures:
            preserve(figure, output, 'figure-' + str(index), figures, errors)
    data = dict(return_value=returned, modified_inputs=saved)
    if errors:
        data['export_errors'] = errors
    (root / 'result.json').write_text(json.dumps(data, allow_nan=False))


def main():
    if sys.argv[1] == '--discover':
        package = sys.argv[2]
        selected = (sys.argv[3] or None) if len(sys.argv) > 3 else None
        values = functions(package)
        encoded = json.dumps(dict(package=package, version=getattr(importlib.import_module(package), '__version__', None),
            functions=[metadata(k, v, package) if selected else dict(name=k) for k, v in values.items() if selected in (None, '*') or k == selected]))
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
