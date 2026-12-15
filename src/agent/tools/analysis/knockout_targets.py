"""Resolve measured cCRE targets on the managed human model vocabulary."""

from pathlib import Path

from .perturbation_panel import hgnc_resource, identities, vocabulary
from .sequence_prediction import library
from agent.tools._file_identity import checked_file


def annotation_files(catalog):
    refs = {
        ref['sha256']: ref
        for entry in catalog.entries()
        if entry['kind'] == 'annotation'
        for ref in (entry['resource']['gene_resource'],)
        if ref['assembly'] == 'hg38'
    }
    if len(refs) != 1:
        raise ValueError('Select a managed human hg38 transcript annotation')
    (ref,) = refs.values()
    checked_file(ref['path'], ref['sha256'])
    return hgnc_resource(catalog), ref


def candidates(genes, window, model_bed, hgnc, annotation):
    import pandas as pd
    from agent.tools.data.model_ccre_matrix import _vocabulary
    from .cell_representation import selected_genes

    if type(window) is not int or window < 0:
        raise ValueError('The upstream window must be a nonnegative base-pair count')
    vocab = vocabulary(hgnc['path'])
    resolved, _ = identities(selected_genes(genes), vocab)
    regions, names = _vocabulary(model_bed)
    transcripts = pd.read_csv(
        annotation['path'], sep='\t', usecols=['name', 'name2', 'chrom', 'strand', 'txStart', 'txEnd']
    )
    records = []
    for supplied, hgnc_id in resolved.items():
        symbol = vocab.names[hgnc_id]
        gene_transcripts = transcripts[transcripts.name2 == symbol]
        # Bound interval comparisons to the union of this gene's transcript neighborhoods.
        local = {
            chrom: regions[
                (regions.chrom == chrom)
                & (regions.start < group.txEnd.max() + window + 1)
                & (regions.end > group.txStart.min() - window)
            ]
            for chrom, group in gene_transcripts.groupby('chrom')
        }
        for tx in gene_transcripts.itertuples(index=False):
            # UCSC refGene transcript bounds are zero-based, half-open.
            tss = tx.txStart if tx.strand == '+' else tx.txEnd - 1
            start, end = (max(0, tss - window), tss + 1) if tx.strand == '+' else (tss, tss + window + 1)
            nearby = local[tx.chrom]
            overlapping = nearby.index[(nearby.start < end) & (nearby.end > start)]
            for pos in overlapping:
                left, right = regions.at[pos, 'start'], regions.at[pos, 'end']
                distance = max(left - tss, tss - right + 1, 0)
                records.append(
                    dict(
                        target=names[pos],
                        gene_input=supplied,
                        hgnc_id=hgnc_id,
                        symbol=symbol,
                        transcript=tx.name,
                        strand=tx.strand,
                        tss=int(tss),
                        window_start=start,
                        window_end=end,
                        upstream_distance=int(distance),
                        token_id=int(pos) + 4,
                    )
                )
    return records


def region_candidates(regions, model_bed):
    """Map zero-based, half-open researcher intervals to positively overlapping cCREs."""
    import pandas as pd
    from agent.tools.data.model_ccre_matrix import _vocabulary
    from agent.tools.models.ccre_knockout import target_list
    from .sequence_reference import coordinates

    values = target_list(regions)
    loci, _ = coordinates(
        pd.DataFrame(index=values),
        dict(coordinate_source='feature_names', coordinate_system='zero_based_half_open'),
    )
    bed, names = _vocabulary(model_bed)
    result = []
    for value, (chrom, start, end) in zip(values, loci):
        hits = bed.index[(bed.chrom == chrom) & (bed.start < end) & (bed.end > start)]
        if hits.empty:
            raise ValueError('No canonical cCRE overlaps ' + value)
        result.extend(
            dict(
                target=names[i],
                token_id=int(i) + 4,
                region_input=value,
                overlap_bp=int(min(end, bed.end[i]) - max(start, bed.start[i])),
            )
            for i in hits
        )
    return result


def prepare(arguments, context, resource_id, reference=None):
    from agent.orchestration.scientific_inputs import (
        ScientificInputRequired,
        ScientificInputRequirement,
        ScientificDiagnostic,
    )
    from agent.tools.models.ccre_knockout import target_list

    def ask(field, prompt, **kwargs):
        raise ScientificInputRequired(
            ScientificInputRequirement(field, field, 'scalar', messages=(prompt,), **kwargs),
            bindings=arguments,
        )

    mode = arguments.get('target_mode') or (
        'gene'
        if arguments.get('genes')
        else 'direct'
        if arguments.get('targets') or arguments.get('regions')
        else None
    )
    if not mode:
        ask('target_mode', 'How would you like to identify target cCREs?', choices=('direct', 'gene'))
    if mode == 'direct' and not arguments.get('regions'):
        if not arguments.get('targets'):
            ask('targets', 'Enter the canonical cCRE coordinates (comma-separated or JSON array).')
    if mode not in ('direct', 'gene'):
        ask('target_mode', 'Select the target identification method.', choices=('direct', 'gene'))
    if mode == 'gene' and not arguments.get('genes'):
        ask('genes', 'Enter gene symbols, HGNC identities or aliases.')
    catalog = library()
    if resource_id:
        bed = catalog.get(resource_id)['resource']['files']['vocabulary']
    else:
        # A preceding training or reference step can own a model that is not published yet.
        # Candidate coordinates are decidable when every applicable resource has the same vocabulary.
        beds = {
            files['vocabulary']['sha256']: files['vocabulary']
            for entry in catalog.entries()
            if entry['kind'] == 'representation_model'
            and entry['resource']['method'] == 'epiagent'
            and entry['resource']['species'] == 'human'
            and entry['resource']['assembly'] == 'hg38'
            for files in (entry['resource']['files'],)
            if 'classes' not in files
        }
        if len(beds) != 1:
            raise ScientificDiagnostic(
                'SCIENTIFIC_INPUT_PROPERTY_REQUIRED',
                'Resolve the model vocabulary from the selected training or reference publication.',
            )
        (bed,) = beds.values()
    checked_file(bed['path'], bed['sha256'])
    try:
        if mode == 'direct' and not arguments.get('regions'):
            from agent.tools.data.model_ccre_matrix import _vocabulary

            _, names = _vocabulary(bed['path'])
            absent = set(target_list(arguments['targets'])).difference(names)
            if absent:
                ask(
                    'targets',
                    'Enter canonical coordinates for unresolved targets: ' + ', '.join(sorted(absent)),
                )
            return
        rows = (
            candidates(
                arguments['genes'],
                arguments.get('upstream_window', 5000),
                bed['path'],
                *annotation_files(catalog),
            )
            if mode == 'gene'
            else region_candidates(arguments['regions'], bed['path'])
        )
        if not rows:
            raise ValueError('No canonical cCRE overlaps the selected upstream windows')
        offered = {}
        for r in rows:
            offered.setdefault(r['target'], []).append(r)
        if arguments.get('targets'):
            if not set(target_list(arguments['targets'])) <= offered.keys():
                raise ValueError('Select targets from the resolved gene-associated candidates')
            return
        availability = {}
        grouped = {}
        selected = context.existing(arguments['input_path']) if arguments.get('input_path') else None
        data = None
        population_label = 'accessible'
        if selected and Path(selected.path).is_file() and arguments.get('matrix_semantics'):
            from agent.tools.data.model_ccre_matrix import measured_input
            from agent.tools.data.authority_context import current
            from .knockout_study import _select

            data, *_ = measured_input(
                selected.path,
                selected.sha256,
                bed,
                context=current(),
                assembly='hg38',
                reference_assembly='hg38',
                declared_measurement=arguments['matrix_semantics'],
                in_memory_counts=True,
            )
            data = _select(data, arguments.get('population_column'), arguments.get('population_value'))
        elif reference and arguments.get('query_kind') == 'synthetic':
            import anndata as ad

            population = next(r for r in reference['files'] if Path(r['path']).name == 'population.h5ad')
            checked_file(population['path'], population['sha256'])
            data = ad.read_h5ad(population['path'])
            population_label = 'accessible in original reference states'
        if data is not None:
            import numpy as np

            for target, relations in offered.items():
                col = data.X[:, relations[0]['token_id'] - 4]
                group = arguments.get('group_column')
                if group:
                    if group not in data.obs:
                        raise ValueError('Select an existing accessibility grouping column')
                    grouped[target] = ' · ' + ', '.join(
                        f'{label}: {(col[positions] > 0).mean():.1%} accessible, mean {col[positions].mean():.4g}'
                        for label, positions in data.obs.groupby(group, observed=True).indices.items()
                    )
                availability[target] = (
                    f' · {population_label} {np.count_nonzero(col.toarray() if hasattr(col, "toarray") else col) / data.n_obs:.1%}, mean {col.mean():.4g}'
                )
        choices = [
            dict(
                value=target,
                label=target
                + ' · '
                + ', '.join(
                    dict.fromkeys(
                        (
                            r['symbol'] + ' ' + str(r['upstream_distance']) + ' bp'
                            if mode == 'gene'
                            else r['region_input'] + ' overlap ' + str(r['overlap_bp']) + ' bp'
                        )
                        for r in records
                    )
                )
                + availability.get(target, '')
                + grouped.get(target, ''),
            )
            for target, records in offered.items()
        ]
    except (ScientificInputRequired, ScientificDiagnostic):
        raise
    except ValueError as exc:
        raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', str(exc)) from exc
    ask(
        'targets',
        'Select canonical cCREs from the genomic candidates.',
        applicability=dict(multiple_selection=choices, select_all=False),
    )
