"""Evaluate fixed cell predictions against an explicitly selected reference."""
from pathlib import Path

from agent.schemas.orchestration import _serialize
from agent.schemas.verification_authority import digest
from agent.tools._file_identity import file_closure, snapshots, unchanged
from agent.tools._native_process import call
from agent.tools.data.authority_context import current
from .native_publication import NativePublication
from .sequence_prediction import write

TOOL = 'evaluate_cell_predictions'
KIND = 'cell_prediction_evaluation'
CONTRACT = KIND+'.v1'
VERIFIER = dict(id='agent.'+KIND, compatibility_version='1')
DELIVERY_FILES = {'metrics.json': ('Evaluation metrics and coverage','application/json')}
FIGURES = (('confusion.png','classification_confusion'),('correlations.png','imputation_correlations'))
DELIVERY_FILES.update({'confusion.png':('Classification confusion matrix','image/png'),
                       'correlations.png':('Pearson correlation distributions','image/png')})
def evaluation_files(value):
    if value['profile']==digest([KIND,1]):
        return ('metrics.json',)
    return ('metrics.json','confusion.png' if value['result']['evaluation']=='classification' else 'correlations.png')

FACT_FIELDS = ('evaluation','n_cells')
RESULT_FIELDS = dict(status=(str,), evaluation=(str,), n_cells=(int,), manifest_path=(str,), manifest_sha256=(str,),
                     metrics_path=(str,), metrics_sha256=(str,))
publication = NativePublication(tool=TOOL,kind=KIND,contract=CONTRACT,profile=digest([KIND,2]), historical_profiles=(digest([KIND,1]),),
    verifier=VERIFIER, files=evaluation_files, arguments=_serialize,outputs={'metrics':'metrics.json'})
arguments, load, result, verify_result = _serialize, publication.load, publication.result, publication.verify_result


def evaluate_cell_predictions(input_path, reference_path, output_dir, evaluation, *, reference_label=None,
                              prediction_label=None, reference_model_resource_id=None):
    return execute(locals())


def execute(values, execution_identity=None):
    args = _serialize(values)
    return call('cell_prediction_evaluation',dict(values=args,execution_identity=execution_identity),
                lambda: _execute(args,execution_identity))


def evaluate(predicted, reference, args, *, figure_dir=None):
    import numpy as np
    from epizoo.metrics.classification import compute_classification_metrics
    from epizoo.metrics.correlations import compute_imputation_correlations, get_matrix, rowwise_pearson
    from agent.tools.analysis.categorical import require_same_cells

    def positions(selected, available):
        if not selected.is_unique or not available.is_unique or not all(selected) or not all(available):
            raise ValueError('Evaluation requires distinct nonempty axis identities')
        indices = available.get_indexer(selected)
        if (indices < 0).any():
            raise ValueError('Reference lacks selected prediction identities')
        return indices
    rows = positions(predicted.obs_names, reference.obs_names)
    require_same_cells(tuple(predicted.obs_names), tuple(reference.obs_names[rows]))
    label = args.get('reference_label')
    coverage = dict(n_cells=predicted.n_obs, reference_cells=reference.n_obs)
    if args['evaluation'] == 'classification':
        if not label or not args.get('prediction_label'):
            raise ValueError('Select the prediction and reference label columns')
        truth = reference.obs[label].iloc[rows].tolist()
        predictions = predicted.obs[args['prediction_label']].tolist()
        if not all(isinstance(v,str) and v.strip() for v in (*truth,*predictions)):
            raise ValueError('Evaluation requires original cell type names for each cell')
        if figure_dir is not None:
            from agent.tools.models.scientific_figures import confusion
            confusion(truth,predictions,figure_dir)
        scores = compute_classification_metrics(truth,predictions)
        return dict(coverage, **{k:float(v) if np.isfinite(v) else None for k,v in scores.items()})
    if args['evaluation'] != 'imputation':
        raise ValueError('Choose classification or imputation evaluation')
    provenance = predicted.uns.get('imputation',{})
    if predicted.uns.get('matrix_semantics') != 'imputed_tfidf' or not provenance.get('model_resource'):
        raise ValueError('Select a reconstructed TF-IDF result with model provenance')
    # A reference-specific declaration can identify the exact preprocessing resource.
    # Any contradictory recorded declaration prevails over a supplied claim.
    recorded = reference.uns.get('model_resource')
    explicit = args.get('reference_model_resource_id')
    if (recorded and explicit and recorded != explicit or
            (recorded or explicit) != provenance['model_resource'] or
            reference.uns.get('matrix_semantics') != 'native_tfidf' or
            reference.uns.get('assembly',provenance['assembly']) != provenance['assembly']):
        raise ValueError('Select reference native TF-IDF with matching model preprocessing and assembly')
    coverage_features = reference.n_vars
    cols = positions(predicted.var_names, reference.var_names)
    reference = reference[rows,cols]
    if label:
        if not all(isinstance(v,str) and v.strip() for v in reference.obs[label]):
            raise ValueError('Cell type profiles require complete cell type labels')
        metrics = compute_imputation_correlations(reference,predicted,cell_type_key=label,return_summary=False)
    else:
        actual, estimated = get_matrix(reference), get_matrix(predicted)
        metrics = dict(cell_corr=rowwise_pearson(actual,estimated),feature_corr=rowwise_pearson(actual.T,estimated.T))
    if figure_dir is not None:
        from agent.tools.models.scientific_figures import correlations
        correlations(metrics,figure_dir)
    def summary(values):
        defined = values[np.isfinite(values)]
        return dict(evaluated=int(values.size), defined=int(defined.size), undefined=int(values.size-defined.size),
                    mean=float(defined.mean()) if defined.size else None, median=float(np.median(defined)) if defined.size else None)
    return dict(coverage,n_features=predicted.n_vars,reference_features=coverage_features,
                **{key:summary(values) for key,values in metrics.items()})


def _execute(args, execution_identity):
    import anndata as ad
    root = Path(args['output_dir'])
    root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):
        raise ValueError('Evaluation requires an empty result directory')
    paths = {args['input_path'],args['reference_path']}
    before = snapshots(paths)
    sources = file_closure(paths)
    predicted = ad.read_h5ad(args['input_path'])
    reference = ad.read_h5ad(args['reference_path'])
    scores = evaluate(predicted,reference,args,figure_dir=root)
    write(root/'metrics.json',scores)
    output = dict(status='success',evaluation=args['evaluation'],n_cells=predicted.n_obs)
    manifest = dict(arguments=args,result=output,sources=sources,files=file_closure(root.iterdir()),
        contract=CONTRACT,profile=publication.profile,execution_identity=execution_identity,native_completion='succeeded')
    unchanged(before)
    path = root/'manifest.json'
    checksum = write(path,manifest)
    if current() is not None:
        current().register_execution(KIND,root,execution_identity)
    return publication.verify_publication(path,expected_sha256=checksum)
