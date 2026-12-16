"""Apply exact same-species UCSC chain resources to trait loci."""
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

from agent.schemas.verification_authority import digest
from agent.tools._file_identity import pins as file_pins
from agent.tools._native_process import run, r_environment
from agent.tools.data.liftover_chain import native_chain_path
from .gwas_inputs import chrom_name, scope_id
from .gwas_statistics import write_bed
from .sequence_prediction import library


def chains(identities):
    if isinstance(identities, str):
        identities = (identities,)
    lib = library() if identities else None
    result = {}
    for identity in identities or ():
        entry = lib.get(identity)
        if entry['kind'] != 'liftover_chain':
            raise ValueError('Select a qualified assembly chain resource.')
        exact = lib.check(entry)
        source = scope_id(exact['input_species']['scientific_name'], exact['input_assembly'])
        destination = scope_id(exact['destination_species']['scientific_name'], exact['destination_assembly'])
        if source[0] != destination[0] or source == destination or (source, destination) in result:
            raise ValueError('Select one same-species liftOver chain per distinct directed assembly pair.')
        result[source, destination] = entry
    return result


def _convert(trait, destination, entry):
    executable = shutil.which('liftOver')
    if executable is None:
        raise ValueError('Native UCSC liftOver is not installed on the configured PATH.')
    software, = file_pins([Path(executable).resolve()])
    resource = entry['resource']
    sizes = {}
    with open(resource['input_fai']['path'], encoding='utf-8') as stream:
        for line in stream:
            chrom, length, *_ = line.split('\t')
            key = chrom_name(chrom, trait['scope'])
            if key in sizes:
                raise ValueError('Chain source contig aliases are ambiguous.')
            sizes[key] = chrom, int(length)
    source_loci = sorted(trait['loci'])
    pending = [(sizes[chrom][0], start, end, index) for index, (chrom, start, end) in enumerate(source_loci)
               if chrom in sizes and end <= sizes[chrom][1]]
    observed = defaultdict(set)
    with TemporaryDirectory() as work:
        root = Path(work)
        original, mapped, unmapped = (root / name for name in ('source.bed', 'mapped.bed', 'unmapped.bed'))
        write_bed(original, pending)
        command = [executable, '-minMatch=1.0', '-multiple', '-noSerial', '-bedPlus=4', str(original),
                   native_chain_path(resource['chain']['path'], work), str(mapped), str(unmapped)]
        if run(command, root / 'liftover.log', environment=r_environment()):
            raise ValueError('Native liftOver failed: ' + (root / 'liftover.log').read_text()[-1000:])
        with mapped.open(encoding='utf-8') as stream:
            for line in stream:
                chrom, start, end, index, *_ = line.strip().split('\t')
                observed[int(index)].add((chrom_name(chrom, destination), int(start), int(end)))
    identity = digest(['gwas-lifted-trait-v1', trait['id'], destination, entry['id']])
    evidence, qualified = [], set()
    for index, locus in enumerate(source_loci):
        locations = sorted(observed[index])
        if not locations:
            status = 'unmapped'
        elif len(locations) > 1:
            status = 'ambiguous_liftover'
        elif locations[0][2] - locations[0][1] != 1:
            status = 'non_single_base_liftover'
        else:
            status = 'lifted'
            qualified.add(locations[0])
        evidence.append((identity, index + 1, status, *locus, trait['id'], dict(source_scope=trait['scope'],
                         destination_scope=destination, mapped_candidates=locations, chain_id=entry['id'])))
    projected = dict(trait, id=identity, scope=destination, original_trait_id=trait['id'], loci=qualified,
        label=trait['label'] + f' · {destination[1]}', chain=dict(id=entry['id'], resource=resource, executable=software))
    return projected, evidence, [*entry['files'], software]


def project(populations, traits, identities):
    available = chains(identities)
    effective, evidence, sources = [], [], []
    destinations = {population['scope'] for population in populations}
    for trait in traits:
        origin = trait['scope']
        selected = [(target, available[origin, target]) for target in sorted(destinations) if (origin, target) in available]
        if origin in destinations or not selected:
            effective.append(trait)
        for target, entry in selected:
            converted, records, pins = _convert(trait, target, entry)
            effective.append(converted)
            evidence.extend(records)
            sources.extend(pins)
    return effective, evidence, sources
