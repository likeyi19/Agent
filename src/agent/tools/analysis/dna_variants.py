"""Prepare reference populations and publish native EpiZoo variant effects."""
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from time import monotonic
from collections import Counter
import csv
import gzip
import re

from agent.schemas import StepOutputRef
from agent.schemas.orchestration import _serialize
from agent.schemas.verification_authority import digest
from agent.tools._file_identity import pins as file_pins, snapshots, unchanged
from agent.tools._native_process import call
from agent.tools.data.authority_context import current
from . import cancer_context as cancer, categorical, cell_representation as representation, model_inputs, species_model
from .native_publication import NativePublication
from .sequence_prediction import library, write

TOOL = 'score_dna_variants'
KIND = 'dna_variant_effects'
CONTRACT = KIND + '.v1'
VERIFIER = dict(id='agent.' + KIND, compatibility_version='1')
D1_PROFILE = digest([CONTRACT, 'native EpiZoo mutation scoring'])
PROFILE = digest([CONTRACT, 'native EpiZoo directional ranking and encoding evidence'])
RANKING_METRIC = 'directional_loa'
MAF_FIELDS = ('source_record', 'source_format', 'source_assembly', 'maf_end', 'cancer_type', 'sample',
              'variant_classification')
PLOT_PARAMETERS = frozenset({'figure_match', 'figure_limit'})
PLOT_SOURCE = ('plot_source_path', 'plot_source_sha256')
FIGURES = tuple((name + '.png', name) for name in ('sequence', 'ranking', 'populations', 'genomic', 'cells'))
DELIVERY_FILES = {
    'variant-effects.tsv.gz': ('Ranked variant–cCRE effects by population', 'application/gzip'),
    'variant-evidence.json': ('Variant and sequence evidence, including unscored records', 'application/json'),
    'cell-effects.h5': ('Cell metrics, sensitive-cell indices and sequence deltas', 'application/x-hdf5'),
    'predictions.h5': ('Reference and alternative predicted accessibility', 'application/x-hdf5'),
    'sequence.png': ('Reference and alternative sequence comparison', 'image/png'),
    'ranking.png': ('Variant effect distribution and ranking', 'image/png'),
    'populations.png': ('Signed effects across populations', 'image/png'),
    'genomic.png': ('Directional effects by genomic position', 'image/png'),
    'cells.png': ('Local mutation effects in individual cells', 'image/png'),
}
REQUIRED = {'variant-effects.tsv.gz', 'variant-evidence.json', 'cell-effects.h5'}
FACT_FIELDS = ('status', 'n_variants', 'n_matches', 'n_unscored', 'n_cells', 'summary')
RESULT_FIELDS = dict(status=(str,), n_variants=(int,), n_matches=(int,), n_unscored=(int,), n_cells=(int,),
                     summary=(dict,), runtime_seconds=(float,), manifest_path=(str,), manifest_sha256=(str,),
                     table_path=(str,), table_sha256=(str,))
TABLE_FIELDS = ('match', 'input_index', 'id', 'chrom', 'pos', 'assembly', 'ref', 'alt', 'ccre', 'mut_idx',
                'population', 'model_sha256', 'score', 'signed_mean_local_log2_fold_change',
                'directional_loa', 'direction', 'n_cells', 'n_sensitive', 'rank', 'resolved_chrom',
                'reference_ccre', 'encoding_status', 'effective_inputs_identical')


def publication_files(value):
    names = set(value['output_files'])
    if not REQUIRED <= names <= DELIVERY_FILES.keys() or len(names) != len(value['output_files']):
        raise ValueError('Invalid variant result membership.')
    return names


def delivery_files(value):
    return {name: DELIVERY_FILES[name] for name in publication_files(value)}


publication = NativePublication(tool=TOOL, kind=KIND, contract=CONTRACT, profile=PROFILE, verifier=VERIFIER,
    files=publication_files, arguments=_serialize, outputs={'table': 'variant-effects.tsv.gz'},
    historical_profiles=(D1_PROFILE,))
arguments, load, result, verify_result = _serialize, publication.load, publication.result, publication.verify_result


def scientific_contract(args):
    from agent.orchestration.scientific_inputs import ScientificContract
    return ScientificContract(inputs={'dataset': {'format': 'h5ad'}},
        outputs={'effects': {'measurement': 'native_epizoo_mutation_effect'}},
        selection={'preparation_parameters': ('population_scope', 'group_column', 'groups', *cancer.CONTEXT_PARAMETERS,
                                              'model_resource_id', 'genome_resource_id', 'seam_resource_id')})


def _select(args, key, candidates, question, *, default_single=False):
    from agent.orchestration.scientific_inputs import ScientificDiagnostic, ScientificInputRequired, ScientificInputRequirement

    selected = args.get(key)
    if selected is None and default_single and len(candidates) == 1:
        selected, = candidates
    if selected in candidates:
        args[key] = selected
        return selected
    if selected is not None or not candidates:
        raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', question + ' No compatible selection was bound.')
    raise ScientificInputRequired(ScientificInputRequirement(key, key, 'scalar', choices=tuple(candidates),
        messages=(question,)), bindings=args)


def _resource(args, catalog, key, entries, message):
    offers = {entry['id']: entry for entry in entries}
    if args.get(key) is not None and args[key] not in offers:
        requested = str(args[key]).casefold()
        labels = [entry['id'] for entry in entries if entry['label'].casefold() == requested]
        if not labels and key == 'model_resource_id':
            # The words identifying the installed pretrained species branch
            # retain their meaning when reordered in ordinary language.
            words = sorted(word for word in requested.split() if word != 'official')
            labels = [entry['id'] for entry in entries if sorted(entry['label'].casefold().split()) == words]
        if len(labels) == 1:
            args[key] = labels[0]
    if args.get(key) is None and len(offers) > 1:
        from agent.orchestration.scientific_inputs import ScientificInputRequired, ScientificInputRequirement
        options = tuple(dict(handle=entry['id'], label=entry['label'], parameter_change={key: entry['id']})
                        for entry in entries)
        raise ScientificInputRequired(ScientificInputRequirement(key, key, 'resource', offers=options,
                                      messages=(message,)), bindings=args)
    identity = _select(args, key, offers, message, default_single=True)
    if key == 'model_resource_id' and (args.get('weights_path') or args.get('trained_model_path')):
        return offers[identity]['resource']
    return catalog.check(offers[identity])


def _model_record(path, sha, *, verify=False):
    from agent.orchestration.scientific_inputs import ScientificDiagnostic

    owner = species_model.parent_operation(path, sha) or representation.OWNERS[representation.TRAIN]
    value, _ = owner.publication.selected(path, sha) if verify else owner.load(path, sha)
    record = value['training']
    if (record.get('method') != 'epizoo' or record.get('vocabulary_kind') == 'joint'
            or owner.TOOL not in (representation.TRAIN, species_model.POSTTRAIN)
            or owner.TOOL == species_model.POSTTRAIN and record.get('model_state') != 'posttrained'):
        raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED',
            'Select a trained EpiZoo, EpiZooCancer or post-trained single-species EpiZooX model with one genomic decoder axis.')
    adapted = owner.TOOL == species_model.POSTTRAIN
    required = {'model.pth', 'vocabulary.bed', 'df.npy'} if adapted else {'model.pth'}
    return record, adapted, [row for row in value['files'] if Path(row['path']).name in required]


def _variants(args):
    from epizoo.data.variants import read_variants

    if args.get('variant_path'):
        if args.get('variants'):
            raise ValueError('Choose one variant table or inline variant records.')
        return read_variants(args['variant_path'], maf_cancer_type=args.get('maf_cancer_type'))
    value = args.get('variants')
    if isinstance(value, Mapping):
        value = value.get('variants', [value])
    if not isinstance(value, (list, tuple)) or not value or any(not isinstance(row, Mapping) for row in value):
        raise ValueError('Supply a variant table or one or more explicit variant records.')
    return list(value)


def _needs_reference(variants):
    return any(not {'ccre', 'ref_sequence', 'alt_sequence'}.intersection(row) for row in variants)


def _choices(values):
    return tuple(sorted({str(v) for v in values.dropna() if str(v)}))


def _group_selection(value, choices):
    if value is None and len(choices) == 1:
        return choices
    if value == 'all' and value not in choices:
        return choices
    if isinstance(value, str):
        value = (value,) if value in choices else tuple(v.strip() for v in value.split(','))
    if not value or len(set(value)) != len(value) or set(value) - set(choices):
        raise ValueError('Select distinct observed values from the reference grouping field.')
    return tuple(value)


def _variant_assembly_observations(path, entries):
    from epizoo.data.variants import variant_reference_metadata

    installed = {entry['resource']['assembly'] for entry in entries if entry['kind'] == 'genome'}
    rows = []
    for origin, value in variant_reference_metadata(path):
        value = value.strip().strip('"')
        label = value
        if origin == 'maf.ncbi_build' and label.casefold() == 'grch38' and 'hg38' in installed:
            # The GDC build field declares the primary coordinate system.
            # The indexed FASTA choice and REF check still bind exact bytes.
            label = 'hg38'
        if origin == 'reference':
            # A known assembly component in a reference locator is evidence.
            # Do not dereference the locator or use generic reference filenames.
            label = re.split(r'[/\\]', value.partition('?')[0].partition('#')[0])[-1]
            label = re.sub(r'\.(?:fa|fasta|fna)(?:\.gz)?$', '', label, flags=re.IGNORECASE)
            if label not in installed and not re.fullmatch(
                    r'(?:GRCh|GRCm|hg|mm|danRer|macFas)\d+(?:\.p\d+)?|GC[AF]_\d+\.\d+', label):
                continue
        if (label.casefold() not in {'unknown', 'unspecified', 'none', 'na'}
                and re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}', label)):
            rows.append(dict(origin=origin if origin.startswith('maf.') else 'vcf.' + origin,
                             values=[label], complete=True))
    return rows


def _reconcile_assembly(args, entries, source, variant_observations):
    from .sequence_reference import assembly_observations, reconcile_assembly

    declared = args.get('assembly')
    observed = assembly_observations(*source) if source else {'observations': []}
    source_assembly = reconcile_assembly(observed, declared, entries=entries)
    assembly = reconcile_assembly({'observations': observed['observations'] + variant_observations},
                                  source_assembly, entries=entries)
    if assembly:
        args['assembly'] = assembly


def _matches_assembly(label, expected, entries):
    from .sequence_reference import assembly_labels_match

    return label is None or assembly_labels_match((label, expected), entries)


def _model_options(args, catalog, entries, training, adapted):
    from .sequence_reference import genome_species_names
    from agent.orchestration.scientific_inputs import ScientificDiagnostic

    if training:
        for key in ('species', 'assembly'):
            if not training.get(key):
                continue
            if key == 'assembly' and _matches_assembly(args.get(key), training[key], entries):
                args[key] = args.get(key) or training[key]
                continue
            if args.get(key) not in (None, training[key]):
                genome_id = training.get('genome_resource')
                compatible_name = (key == 'species' and genome_id and
                    args[key] in genome_species_names(catalog.get(genome_id)['resource']['species']))
                if not compatible_name:
                    raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED',
                                               'Selected model and declared reference ' + key + ' differ.')
            args[key] = training[key]
    resource = None
    if not adapted:
        choices = [entry for entry in entries if entry['kind'] == 'representation_model'
                   and entry['resource']['method'] == 'epizoo'
                   and 'classes' not in entry['resource']['files']
                   and args.get('species') in (None, entry['resource']['species'])
                   and _matches_assembly(args.get('assembly'), entry['resource']['assembly'], entries)
                   and (not training or model_inputs.matching_preprocessing_files(training, entry['resource']['files']))]
        if training and not args.get('weights_path'):
            inherited = training['model_resource']
            if not model_inputs.pinned_preprocessing(training):
                if args.get('model_resource_id') not in (None, inherited):
                    raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED',
                                               'The selected trained model binds its preprocessing resource.')
                args['model_resource_id'] = inherited
            elif not args.get('model_resource_id') and any(e['id'] == inherited for e in choices):
                args['model_resource_id'] = inherited
        if args.get('model_resource_id') is None and len(choices) > 1:
            labels = tuple(dict.fromkeys(entry['resource']['species'] for entry in choices))
            if len(labels) > 1:
                species = _select(args, 'species', labels, 'Select the reference dataset species.')
                choices = [entry for entry in choices if entry['resource']['species'] == species]
        resource = _resource(args, catalog, 'model_resource_id', choices, 'Select the compatible EpiZoo model.')
        args.update(species=resource['species'], assembly=args.get('assembly') or resource['assembly'])
    if adapted and not args.get('weights_path'):
        for key, recorded in (('seam_resource_id', 'seam_resource'), ('genome_resource_id', 'genome_resource')):
            if training.get(recorded) and (key != 'genome_resource_id' or args.get(key) is not None):
                if args.get(key) not in (None, training[recorded]):
                    raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED',
                                               'Selected resource differs from the accepted model resource.')
                args[key] = training[recorded]
    if args.get('seam_weights_path'):
        if args.get('seam_resource_id'):
            raise ValueError('Select one SEAM checkpoint')
        return resource, dict(checkpoint=dict(path=args['seam_weights_path'],sha256=args['seam_weights_sha256']))
    seam = _resource(args, catalog, 'seam_resource_id', [e for e in entries if e['kind'] == 'seam'],
                     'Select the compatible SEAM checkpoint.')
    return resource, seam


def _genome(args, catalog, entries, training, observations=()):
    from .sequence_reference import assembly_labels_match, genome_species_names

    if training and training.get('genome_resource') and not args.get('genome_resource_id'):
        args['genome_resource_id'] = training['genome_resource']
    by_identity = {}
    for entry in entries:
        if entry['kind'] != 'genome' or args['species'] not in genome_species_names(entry['resource']['species']):
            continue
        genome = entry['resource']['genome']
        identity = tuple(genome[key]['sha256'] for key in ('fasta', 'fai'))
        by_identity.setdefault(identity, []).append(entry)
    labels = {args['assembly'], *(value for row in observations for value in row['values'])}
    choices = []
    for equivalents in by_identity.values():
        applicable = [entry for entry in equivalents if assembly_labels_match(
            labels | {entry['resource']['assembly']}, equivalents)]
        if args.get('genome_resource_id') is None and applicable:
            # Different names of the exact same FASTA/FAI are a single choice.
            applicable = [next((entry for entry in applicable
                                if entry['resource']['assembly'] == args['assembly']), applicable[0])]
        choices.extend(applicable)
    return _resource(args, catalog, 'genome_resource_id', choices, 'Select the indexed reference genome for the SNVs.')


def prepare_operation(arguments, context):
    from agent.orchestration.scientific_inputs import (
        ScientificDiagnostic, ScientificInputRequired, parameter_requirements,
    )

    args = dict(arguments)
    for key in ('model_resource_id', 'genome_resource_id', 'seam_resource_id', 'matrix_semantics'):
        accepted = context.answers.get(key, {}).get('parameter_change', {})
        if key in accepted:
            args[key] = accepted[key]
    if args.get('plot_source_path'):
        return args
    if not args.get('input_path'):
        return args
    catalog = library()
    entries = catalog.entries()
    source = context.existing(args['input_path'])
    variant_source = context.existing(args['variant_path']) if args.get('variant_path') else None
    observations = _variant_assembly_observations(variant_source.path, entries) if variant_source else []
    _reconcile_assembly(args, entries, (source.path, source.sha256) if source else None, observations)
    training = representation._external(representation.EMBED,args)
    adapted = species_model.is_species_model(args, training)
    if adapted:
        if training.get('model_state') == 'initialized':
            raise ValueError('Variant scoring requires a trained signal decoder.')
        if training.get('vocabulary_kind') == 'joint':
            raise ValueError('Variant scoring uses a single-species decoder.')
        species_model.require_axes(args,training,context)
        for key in ('species','assembly'):
            if not (args.get(key) or training.get(key)):
                raise ScientificInputRequired(*parameter_requirements(context.tool,(key,)),bindings=args)
    if args.get('trained_model_path'):
        model = context.existing(args['trained_model_path'])
        if model:
            training, adapted, _ = _model_record(model.path, model.sha256)
        elif isinstance(args['trained_model_path'], StepOutputRef):
            producer = context.selected.get(args['trained_model_path'].step_id)
            if producer and producer[0] == species_model.POSTTRAIN:
                # Its published result will bind the decoder, frequency and SEAM.
                adapted = True
    if not args.get('variants') and not args.get('variant_path'):
        raise ScientificInputRequired(*parameter_requirements(context.tool, ('variant_path',)), bindings=args)
    if adapted and training is None:
        return _prepare_population(representation._prepare_measurement(args, context, args), context, source)
    _model_options(args, catalog, entries, training, adapted)
    visible = dict(args, variant_path=variant_source.path) if variant_source else args
    try:
        if args.get('variants') or variant_source:
            if _needs_reference(_variants(visible)):
                _genome(args, catalog, entries, training if adapted else None, observations)
    except (ValueError, OSError) as exc:
        if isinstance(exc, (ScientificInputRequired, ScientificDiagnostic)):
            raise
        raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', str(exc)) from exc
    args = _prepare_population(representation._prepare_measurement(args, context, args), context, source)
    if source and cancer.is_cancer(training):
        positions = None
        scope = _population_scope(args)
        if scope != 'all':
            column = args['group_column']
            _, values = categorical.observations(source.path, source.sha256, column)
            positions, _ = _populations(values.to_frame(name=column), scope, column, args.get('groups'))
        cancer.prepare_inference(args, source, training, positions=positions)
    elif training or not args.get('trained_model_path'):
        _require_cancer_model(args)
    return args


def _population_scope(args):
    return args.get('population_scope') or ('groups' if args.get('group_column') or args.get('groups') else None)


def _prepare_population(args, context, source):
    from agent.orchestration.scientific_inputs import ScientificInputRequired, parameter_requirements

    scope = _population_scope(args)
    if scope is None:
        scope = _select(args, 'population_scope', ('all', 'groups', 'combined'),
                        'Select all reference cells, separate groups, or one combined group.')
    if scope != 'all' and source:
        fields = source.fields('obs')
        field = _select(args, 'group_column', fields if args.get('group_column') else fields[:64],
                        'Select the reference observation field for grouping.')
        _, values = categorical.observations(source.path, source.sha256, field)
        choices = _choices(values)
        if args.get('groups') is None and len(choices) > 1:
            requirement, = parameter_requirements(context.tool, ('groups',))
            raise ScientificInputRequired(replace(requirement,
                applicability={**requirement.applicability,
                    'multiple_selection': tuple(dict(value=value, label=value) for value in choices),
                    'select_all': False},
                messages=('Select the observed reference groups to evaluate.',)), bindings=args)
        _group_selection(args.get('groups'), choices)
    return args


def _require_cancer_model(args):
    if any(args.get(key) is not None for key in cancer.CONTEXT_PARAMETERS):
        from agent.orchestration.scientific_inputs import ScientificDiagnostic
        raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED',
                                   'Cancer context requires a trained EpiZooCancer model.')


def score_dna_variants(input_path, output_dir, *, variants=None, variant_path=None, variant_sha256=None,
        weights_path=None, weights_sha256=None, model_config_path=None, model_config_sha256=None, model_labels=None,
        seam_weights_path=None, seam_weights_sha256=None, model_vocabulary_path=None, model_vocabulary_sha256=None,
        document_frequency_path=None, document_frequency_sha256=None, df_corpus_cells=None,
        trained_model_path=None, trained_model_sha256=None, species=None, assembly=None, model_resource_id=None,
        genome_resource_id=None, seam_resource_id=None, matrix_semantics=None, population_scope=None,
        group_column=None, groups=None, cancer_column=None, cancer_label=None,
        maf_cancer_type=None, maf_deduplication=None, device=None, batch_size=8, cell_max_length=8192, max_length=512,
        top_k=200, eps=1e-6, window_size=10, seed=0, use_amp=True, return_predictions=False,
        figure_limit=30, figure_match=1, plot_source_path=None, plot_source_sha256=None):
    return execute({key: value for key, value in locals().items() if value is not None})


def execute(values, execution_identity=None):
    args = arguments(values)
    return call('dna_variants', dict(values=args, execution_identity=execution_identity),
                lambda: _execute(args, execution_identity))


def _populations(obs, scope, column, groups):
    import numpy as np

    if not len(obs) or not obs.index.is_unique:
        raise ValueError('The reference needs nonempty, unique ordered cell identities.')
    if scope == 'all':
        if column or groups:
            raise ValueError('Grouped selections require separate or combined population scope.')
        return np.arange(len(obs)), {'All cells': np.arange(len(obs))}
    if scope not in ('groups', 'combined') or column not in obs:
        raise ValueError('Select an observed reference grouping field.')
    labels = obs[column].map(str).where(obs[column].notna())
    groups = _group_selection(groups, _choices(obs[column]))
    indices = np.flatnonzero(labels.isin(groups))
    if scope == 'combined':
        return indices, {'Combined groups': np.arange(len(indices))}
    selected = labels.iloc[indices].to_numpy()
    return indices, {group: np.flatnonzero(selected == group) for group in groups}


def _score(args, options, records, pins, genome, seam, resource, training, adapted, saved):
    import numpy as np
    import torch
    from epizoo.data.datasets import InferenceCellDatasetX, inference_collate_fn_x
    from epizoo.data.variants import prepare_variants
    from epizoo.inference.mutations import score_mutations_loa
    from epizoo.inference.utils import get_device
    from agent.tools.data.model_ccre_matrix import _vocabulary, measured_input
    from agent.tools.models import epizoo, epizoo_sequence, epizoox

    source = args['input_path']
    assembly, species = options['assembly'], options['species']
    bindings = resource['files'] if resource else saved
    vocabulary = bindings['vocabulary.bed' if adapted else 'vocabulary']
    vocabulary_identity = {'vocabulary_sha256': vocabulary['sha256'],
                           'vocabulary_filter_sha256': bindings['filter']['sha256'] if not adapted else None}
    _, full_axis = _vocabulary(vocabulary['path'])
    species_cfg = None if adapted else epizoo._normalize_species(species)
    if adapted:
        decoder_axis = full_axis
    else:
        retained = epizoo._load_resources(species_cfg, bindings)
        decoder_axis = full_axis.take(retained.filter_indices)
        if not np.array_equal(decoder_axis, retained.retained_names):
            raise ValueError('Ordered model vocabulary differs from the retained decoder axis.')
    prepared = prepare_variants(records, decoder_axis,
        fasta_path=genome['genome']['fasta']['path'] if genome else None,
        fai_path=genome['genome']['fai']['path'] if genome else None,
        maf_deduplication=options['maf_deduplication'])
    matches = prepared['scored_candidates']
    if not matches:
        return prepared, [], [], {}, None, dict(decoder_features=len(decoder_axis), **vocabulary_identity), None

    data, route, origin, origin_sha = measured_input(source, pins[source], vocabulary,
        context=current(), assembly=assembly, reference_assembly=assembly,
        declared_measurement=options['matrix_semantics'])
    indices, populations = _populations(data.obs, options['population_scope'], options['group_column'], options['groups'])
    cancer_details, cancer_ids = {}, None
    if cancer.is_cancer(training):
        cancer_ids, cancer_details = cancer.inference_cells(data.obs.iloc[indices], options, training)
    device = get_device(options['device'])
    np.random.seed(options['seed'])
    torch.manual_seed(options['seed'])
    if adapted:
        model = epizoox.reload(saved['model.pth']['path'], training['architecture'])
        sentences, _, _ = epizoox.sentences(data, np.load(saved['df.npy']['path'], allow_pickle=False) if 'df.npy' in saved else None,
                                           options.get('df_corpus_cells') or training.get('df_corpus_cells'))
        dataset = InferenceCellDatasetX([sentences[i] for i in indices], max_length=options['cell_max_length'])
        collate = inference_collate_fn_x
        decoder_size = model.signal_decoder.out_features
    else:
        weights = saved['model.pth'] if training else bindings['checkpoint']
        model = epizoo.load_model(weights['path'], device=device, verified_sha256=weights['sha256'],
            architecture='EpiZooCancer' if cancer.is_cancer(training) else None,
            num_cancer_types=len(training['cancer_label_mapping']) if cancer.is_cancer(training) else None,
            config=(training or resource).get('architecture'), lora=(training or resource).get('lora'),
            dtype=None if training else torch.float32)
        epizoo.check_vocabulary(model, species)
        sentences, _ = epizoo.prepare_sentences(data, species_cfg, retained)
        dataset, collate = epizoo.inference_dataset([sentences[i] for i in indices], species_cfg,
                                                    options['cell_max_length'],
                                                    cancer_type_ids=cancer_ids)
        decoder_size = model.signal_decoder.vocab_sizes[species]
    if decoder_size != len(decoder_axis):
        raise ValueError('The bound cCRE axis differs from the actual signal decoder.')
    loader = torch.utils.data.DataLoader(dataset, batch_size=options['batch_size'], shuffle=False, collate_fn=collate)
    config = epizoo_sequence.config_directory()
    seam_model = epizoo_sequence.load_seam(seam['checkpoint']['path'])
    scores = score_mutations_loa(model, seam_model, loader, matches, str(config), device=device,
        **{key: options[key] for key in ('max_length', 'window_size', 'top_k', 'eps', 'use_amp', 'return_predictions')},
        show_progress=False, populations=populations, return_encoding=True)
    # Peak-to-vocabulary projection can drop obsm. Read the selected source's
    # existing coordinates, whose ordered observations measured_input preserves.
    import h5py
    from anndata.io import read_elem
    from .peak_h5ad import metadata_item

    umap = None
    with h5py.File(source, 'r') as handle:
        item = metadata_item(handle, 'obsm/X_umap')
        if isinstance(item, h5py.Dataset) and item.shape == (data.n_obs, 2) and item.dtype.kind in 'fi':
            coordinates = read_elem(item)[indices]
            if np.isfinite(coordinates).all():
                umap = coordinates
    return (prepared, scores, data.obs_names[indices].tolist(), populations, umap,
            dict(preparation=route, measured_source_sha256=origin_sha, decoder_features=len(decoder_axis),
                 **vocabulary_identity,
                 device=str(device), seam_config=epizoo_sequence.config_identity(config),
                 **cancer_details, cancer_type_ids=cancer_ids), (origin, origin_sha))


def _encoding_status(encoding):
    if not encoding:
        return 'not_recorded'
    if encoding['effective_inputs_identical']:
        return 'identical_effective_inputs'
    statuses = {encoding[allele]['alteration_status'] for allele in ('reference', 'alternative')}
    if len(statuses) == 1:
        return next(iter(statuses))
    return 'mixed_coverage'


def _rank_rows(rows):
    ranks = Counter()
    ordered = sorted(rows, key=lambda row: (row['population'], -float(row[RANKING_METRIC]), int(row['match'])))
    for row in ordered:
        ranks[row['population']] += 1
        row['rank'] = ranks[row['population']]
    return ordered


def _write_effects(path, rows, fields=TABLE_FIELDS):
    with gzip.open(path, 'wt', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter='\t', extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def _leading_effects(rows):
    fields = TABLE_FIELDS
    leading = sorted(rows, key=lambda row: (row['rank'], row['population']))[:20]
    return [{key: row[key] for key in fields if key in row} for row in leading]


def _store(root, prepared, scores, cells, populations, umap, provenance, predictions, cancer_ids=None):
    import h5py
    import numpy as np

    matches = prepared['scored_candidates']
    rows = []
    string = h5py.string_dtype('utf-8')
    with h5py.File(root/'cell-effects.h5', 'w') as output:
        output.create_dataset('cell_id', data=cells, dtype=string, compression='gzip')
        if cancer_ids is not None:
            output.create_dataset('cancer_type_id', data=cancer_ids, compression='gzip')
        if umap is not None:
            output.create_dataset('X_umap', data=umap, compression='gzip')
        for index, (label, positions) in enumerate(populations.items()):
            group = output.create_group(f'populations/{index}')
            group.attrs['label'] = label
            group.create_dataset('cell_indices', data=positions, compression='gzip')
        for match_id, (mutation, score) in enumerate(zip(matches, scores), 1):
            encoding = score['encoding_evidence']
            mutation['encoding_evidence'] = encoding
            mutation['encoding_status'] = _encoding_status(encoding)
            mutation['effective_inputs_identical'] = encoding['effective_inputs_identical']
            group = output.create_group(f'matches/{match_id}')
            group.create_dataset('delta_embedding', data=score['delta_embedding'], compression='gzip')
            for metric, values in score['metrics'].items():
                if not np.isfinite(values).all():
                    raise ValueError('Native mutation scoring produced nonfinite cell metrics.')
                group.create_dataset(metric, data=values, compression='gzip')
            for index, (label, positions) in enumerate(populations.items()):
                summary = dict(score['populations'][label])
                sensitive = summary.pop('sensitive_indices')
                group.create_dataset(f'sensitive/{index}', data=sensitive, compression='gzip')
                rows.append(dict(mutation, **summary, match=match_id, population=label,
                    n_cells=len(positions), n_sensitive=len(sensitive), assembly=provenance['assembly'],
                    model_sha256=provenance['checkpoint_sha256']))
    rows = _rank_rows(rows)
    _write_effects(root/'variant-effects.tsv.gz', rows,
                   TABLE_FIELDS + MAF_FIELDS if any(r.get('source_format') == 'maf' for r in rows) else TABLE_FIELDS)
    write(root/'variant-evidence.json', prepared)
    if predictions and scores:
        with h5py.File(root/'predictions.h5', 'w') as output:
            output.create_dataset('reference', data=scores[0]['ref_pred'], compression='gzip')
            for index, score in enumerate(scores, 1):
                output.create_dataset(f'alternative/{index}', data=score['alt_pred'], compression='gzip')
    return rows


def _execute(args, identity):
    import inspect
    from agent.tools.models import epizoo_sequence
    from . import dna_variant_figures

    start = monotonic()
    bound = inspect.signature(score_dna_variants).bind(**args)
    bound.apply_defaults()
    options = bound.arguments
    root = Path(options['output_dir'])
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError('Variant scoring requires an empty result directory.')
    if options['plot_source_path']:
        return _replot(root, args, options, identity, start)
    catalog = library()
    entries = catalog.entries()
    training = representation._external(representation.EMBED,options)
    adapted = species_model.is_species_model(options,training)
    saved = species_model.model_files(options, training)
    model_files = saved.values()
    saved_path = options['trained_model_path']
    if saved_path:
        training, adapted, model_files = _model_record(saved_path, options['trained_model_sha256'], verify=True)
    cancer_model = cancer.is_cancer(training)
    if not cancer_model:
        _require_cancer_model(options)
    variant_pin = None
    observations = []
    if options['variant_path']:
        variant_pin, = file_pins([options['variant_path']])
        if options['variant_sha256'] not in (None, variant_pin['sha256']):
            raise ValueError('The selected variant table changed.')
        observations = _variant_assembly_observations(options['variant_path'], entries)
    if observations:
        source = str(options['input_path'])
        source_pin, = file_pins([source])
        _reconcile_assembly(options, entries, (source, source_pin['sha256']), observations)
    resource, seam = _model_options(options, catalog, entries, training, adapted)
    records = _variants(options)
    genome = _genome(options, catalog, entries, training if adapted else None, observations) if _needs_reference(records) else None
    options['population_scope'] = _population_scope(options) or 'all'
    selected = {options['input_path']: source_pin['sha256'] if observations else None}
    if options['variant_path']:
        selected[options['variant_path']] = variant_pin['sha256']
    if saved_path:
        selected[saved_path] = options['trained_model_sha256']
    for key in ('model_resource_id', 'genome_resource_id', 'seam_resource_id'):
        if options[key] and (key != 'genome_resource_id' or genome):
            selected.update((row['path'], row['sha256']) for row in catalog.get(options[key])['files']
                            if not (training and key=='model_resource_id' and row['path']==resource['files']['checkpoint']['path']))
    if options.get('seam_weights_path'):
        selected[options['seam_weights_path']] = options['seam_weights_sha256']
    selected.update((row['path'], row['sha256']) for row in model_files)
    config = epizoo_sequence.config_directory()
    selected.update((str(config/name), None) for name in epizoo_sequence.CONFIG_FILES)
    before = snapshots(selected)
    sources = file_pins(selected)
    pins = {row['path']: row['sha256'] for row in sources}
    if any(sha and pins[path] != sha for path, sha in selected.items()):
        raise ValueError('A bound variant, model or reference resource changed.')
    if saved_path:
        saved = {Path(row['path']).name: row for row in model_files}
    checkpoint = saved['model.pth'] if training else resource['files']['checkpoint']
    provenance = dict(assembly=options['assembly'], species=options['species'], checkpoint_sha256=checkpoint['sha256'],
        model='EpiZooCancer' if cancer_model else 'EpiZooX' if adapted else 'EpiZoo',
        model_state=training.get('model_state','unknown') if options.get('weights_path') else 'posttrained' if adapted else 'fine_tuned' if training else 'pretrained',
        seam_resource=options['seam_resource_id'], model_resource=options['model_resource_id'],
        genome_resource=options['genome_resource_id'] if genome else None,
        population_scope=options['population_scope'], group_column=options['group_column'], groups=options['groups'],
        reference_cells_sha256=pins[options['input_path']],
        **{key: options[key] for key in ('batch_size', 'cell_max_length', 'max_length', 'top_k', 'window_size', 'eps',
                                         'seed', 'use_amp', 'return_predictions', *sorted(PLOT_PARAMETERS))})
    if options.get('weights_path'):
        provenance['model_source'] = 'external'
    if cancer_model:
        provenance.update(model_publication_sha256=options['trained_model_sha256'],
                          cancer_label_mapping=training['cancer_label_mapping'],
                          **{key: options[key] for key in cancer.CONTEXT_PARAMETERS if options[key] is not None})
    prepared, scores, cells, populations, umap, details, origin = _score(
        args, options, records, pins, genome, seam, resource, training, adapted, saved)
    if origin and origin[0] not in pins:
        pin, = file_pins([origin[0]])
        if pin['sha256'] != origin[1]:
            raise ValueError('Measured source differs from the accepted reference ancestry.')
        sources.append(pin)
    cancer_ids = details.pop('cancer_type_ids', None)
    provenance.update(details, ranking_metric=RANKING_METRIC,
                      vcf_assembly_observations=[row for row in observations if row['origin'].startswith('vcf.')])
    if any(row.get('source_format') == 'maf' for row in records):
        provenance.update(maf_assembly_observations=[r for r in observations if r['origin'].startswith('maf.')],
                          maf_deduplication=bool(options['maf_deduplication']),
                          maf_cancer_type=options['maf_cancer_type'])
    rows = _store(root, prepared, scores, cells, populations, umap, provenance, options['return_predictions'], cancer_ids)
    matches = prepared['scored_candidates']
    if matches:
        displayed = dna_variant_figures.figure_match(options, matches)
        dna_variant_figures.render(root, options, matches, rows, scores[displayed-1]['metrics']['point'], umap)
    matched_inputs = {match['input_index'] for match in matches}
    fields = dict(status='success' if scores else 'no_scored_variants', n_variants=len(records),
        n_matches=len(scores), n_unscored=len(records) - len(matched_inputs), n_cells=len(cells),
        summary=dict(populations={label: len(value) for label, value in populations.items()},
                     ranking_metric=RANKING_METRIC,
                     encoding_status_counts=dict(Counter(match['encoding_status']
                                                         for match in prepared['scored_candidates'])),
                     leading_effects=_leading_effects(rows),
                     unscored_reasons=sorted({row['reason'] for row in prepared['unscored']})))
    if cancer_model:
        fields['summary'].update(model=provenance['model'], cancer_context={key: provenance[key] for key in
            ('cancer_column', 'cancer_label', 'cancer_label_mapping', 'cancer_label_counts') if key in provenance})
    unchanged(before)
    return _publish(root, args, identity, start, provenance, sources, fields)


def _publish(root, args, identity, start, provenance, sources, fields):
    names = sorted(path.name for path in root.iterdir() if path.name in DELIVERY_FILES)
    value = dict(arguments=args, execution_identity=identity, native_completion='succeeded', contract=CONTRACT,
                 profile=PROFILE, output_files=names, files=file_pins(root/name for name in names),
                 sources=sorted(sources, key=lambda row: row['path']), provenance=provenance,
                 result=dict(fields, runtime_seconds=monotonic()-start))
    path = root/'manifest.json'
    sha = write(path, value)
    if current() is not None:
        current().register_execution(KIND, root, identity)
    return publication.verify_publication(path, expected_sha256=sha)


def _replot(root, args, options, identity, start):
    from . import dna_variant_figures
    import shutil

    path, sha = options['plot_source_path'], options['plot_source_sha256']
    previous, _ = load(path, sha)
    changed = set(args) - {'output_dir', *PLOT_SOURCE, *PLOT_PARAMETERS}
    if any(args[key] != previous['arguments'].get(key) for key in changed):
        raise ValueError('A figure-only edit must retain the accepted scientific arguments.')
    names = REQUIRED | ({'predictions.h5'} & set(previous['output_files']))
    files = {Path(row['path']).name: row for row in previous['files'] if Path(row['path']).name in names}
    before = snapshots([path, *(row['path'] for row in files.values())])
    sources = file_pins(before)
    expected = {row['path']: row['sha256'] for row in files.values()} | {path: sha}
    if any(expected[row['path']] != row['sha256'] for row in sources):
        raise ValueError('An accepted mutation evidence artifact changed.')
    fields = previous['result']
    for name, row in files.items():
        if name == 'variant-effects.tsv.gz' and previous['profile'] == D1_PROFILE:
            with gzip.open(row['path'], 'rt', encoding='utf-8', newline='') as stream:
                reader = csv.DictReader(stream, delimiter='\t')
                columns, rows = reader.fieldnames, _rank_rows(list(reader))
            _write_effects(root/name, rows, fields=columns)
            ints = {'match', 'input_index', 'pos', 'mut_idx', 'n_cells', 'n_sensitive', 'rank'}
            floats = {'score', 'signed_mean_local_log2_fold_change', RANKING_METRIC}
            leading = [{key: int(value) if key in ints else float(value) if key in floats else value
                        for key, value in row.items() if value != ''} for row in _leading_effects(rows)]
            fields = dict(fields, summary=dict(fields['summary'], ranking_metric=RANKING_METRIC,
                                                leading_effects=leading,
                                                encoding_status_counts={'not_recorded': fields['n_matches']}))
        else:
            shutil.copyfile(row['path'], root/name)
    figure = {key: args.get(key, previous['provenance'].get(key, options[key])) for key in PLOT_PARAMETERS}
    import h5py
    import json
    import pandas as pd
    matches = json.loads((root/'variant-evidence.json').read_text(encoding='utf-8'))['scored_candidates']
    if matches:
        rows = pd.read_csv(root/'variant-effects.tsv.gz', sep='\t', dtype={'population': str}, keep_default_na=False)
        displayed = dna_variant_figures.figure_match(figure, matches)
        with h5py.File(root/'cell-effects.h5') as data:
            point = data[f'matches/{displayed}/point'][:]
            umap = data['X_umap'][:] if 'X_umap' in data else None
        dna_variant_figures.render(root, figure, matches, rows, point, umap)
    unchanged(before)
    return _publish(root, args, identity, start,
                    dict(previous['provenance'], **figure, figure_source_sha256=sha, ranking_metric=RANKING_METRIC),
                    sources, fields)
