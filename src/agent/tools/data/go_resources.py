"""Immutable GO reference roles and gene-level identifier resolution."""
import csv
import gzip
from collections import defaultdict
from pathlib import Path

from agent.tools._file_identity import file_closure
from .scatac_reference import canonical_species, standardized_scope_mappings

ONTOLOGY = 'go_ontology'
ANNOTATION = 'go_annotation'
MAPPING = 'go_gene_mapping'
KINDS = (ONTOLOGY, ANNOTATION, MAPPING)
NAMESPACES = ('ensembl_gene', 'ncbi_gene', 'gene_symbol')
FORMATS = {ONTOLOGY: ('obo',), ANNOTATION: ('gene2go', 'gene_go_tsv'),
           MAPPING: ('gene_info', 'gene_mapping_tsv')}
GENE2GO_HEADER = '#tax_id\tGeneID\tGO_ID\tEvidence\tQualifier\tGO_term\tPubMed\tCategory'


def open_text(path):
    with open(path, 'rb') as stream:
        compressed = stream.read(2) == b'\x1f\x8b'
    return (gzip.open if compressed else open)(path, 'rt', encoding='utf-8-sig', newline='')


def taxonomy(value):
    digits = str(value).strip().lower().removeprefix('ncbitaxon:')
    identity = canonical_species(value)
    if digits.isascii() and digits.isdecimal():
        return int(digits) or None
    if identity:
        return int(identity.rsplit(':', 1)[1])
    if isinstance(value, str):
        from agent.tools.analysis.sequence_reference import genome_species_names
        names = standardized_scope_mappings()['species']
        matching = []
        for taxon_id, name in names.items():
            taxon = int(taxon_id.rsplit(':', 1)[1])
            labels = genome_species_names(dict(scientific_name=name, taxonomy_id=taxon))
            if digits in {label.casefold() for label in labels}:
                matching.append(taxon)
        if len(matching) == 1:
            return matching[0]
    return None


def species_name(taxon):
    return standardized_scope_mappings()['species'].get(f'NCBITaxon:{taxon}', f'NCBITaxon:{taxon}')


def ontology_version(path):
    with open_text(path) as stream:
        for line in stream:
            if line.startswith('data-version:'):
                return line.partition(':')[2].strip()
            if line.startswith('['):
                break
    return None


def descriptor(kind, path, *, format=None, taxonomy_id=None, namespace=None,
               source_namespace=None, source_url, release, retrieved):
    file, = file_closure([Path(path).resolve()])
    resource = dict(file={key: file[key] for key in ('path', 'sha256')},
                    format=format or FORMATS[kind][0], source_url=source_url,
                    release=release, retrieved=retrieved)
    if kind != ONTOLOGY:
        resource.update(taxonomy_id=taxonomy_id, namespace=namespace or 'ncbi_gene')
    if kind == MAPPING and resource['format'] == 'gene_mapping_tsv':
        resource['source_namespace'] = source_namespace
    return resource


def qualify(kind, resource):
    fmt = resource['format']
    if fmt not in FORMATS[kind]:
        raise ValueError('Unsupported format for this GO reference role.')
    for key in ('source_url', 'release', 'retrieved'):
        if not isinstance(resource.get(key), str) or not resource[key].strip():
            raise ValueError('Record the reference source, release and retrieval date.')
    if kind != ONTOLOGY:
        if type(resource['taxonomy_id']) is not int or resource['taxonomy_id'] < 1:
            raise ValueError('A positive NCBI taxonomy ID is required.')
        if resource['namespace'] not in NAMESPACES:
            raise ValueError('Declare the gene-level identifier namespace.')
    if fmt in ('gene2go', 'gene_info') and resource['namespace'] != 'ncbi_gene':
        raise ValueError('NCBI gene2go and gene_info use NCBI GeneIDs.')
    if fmt == 'gene_mapping_tsv' and resource['source_namespace'] not in NAMESPACES:
        raise ValueError('Declare the mapping source identifier namespace.')
    with open_text(resource['file']['path']) as stream:
        header = stream.readline().rstrip('\r\n')
        valid = {
            'obo': header.startswith('format-version:'),
            'gene2go': header == GENE2GO_HEADER,
            'gene_info': header.startswith('#tax_id\tGeneID\tSymbol\t') and 'dbXrefs' in header.split('\t'),
            'gene_go_tsv': header == 'gene_id\tgo_id',
            'gene_mapping_tsv': header == 'source_id\ttarget_id',
        }[fmt]
        if not valid:
            raise ValueError(f'Invalid {fmt} reference header.')
        if fmt in ('gene2go', 'gene_info'):
            prefix = str(resource['taxonomy_id']) + '\t'
            if not any(line.startswith(prefix) for line in stream):
                raise ValueError(f'The {fmt} file contains no records for the declared taxonomy ID.')


def normalize(gene, namespace):
    gene = gene.strip()
    if namespace == 'ncbi_gene':
        return str(int(gene)) if gene.isascii() and gene.isdecimal() and int(gene) else None
    if namespace == 'ensembl_gene':
        base, dot, suffix = gene.rpartition('.')
        return base if dot and suffix.isdecimal() and base else gene or None
    return gene or None


def mapping(resource, namespace):
    """Keep ambiguity explicit and include NCBI genes with zero GO associations."""
    index = defaultdict(set)
    target = resource['namespace']
    with open_text(resource['file']['path']) as stream:
        rows = csv.DictReader(stream, delimiter='\t')
        for row in rows:
            if resource['format'] == 'gene_info':
                if row['#tax_id'] != str(resource['taxonomy_id']):
                    continue
                resolved = normalize(row['GeneID'], target)
                if namespace == 'ensembl_gene':
                    values = [v.partition(':')[2] for v in row['dbXrefs'].split('|') if v.startswith('Ensembl:')]
                elif namespace == 'gene_symbol':
                    values = [row['Symbol'], *row['Synonyms'].split('|')]
                else:
                    values = [row['GeneID']]
            else:
                resolved = normalize(row['target_id'], target)
                values = [row['source_id']]
            for value in values:
                key = normalize(value, namespace)
                if key and value != '-' and resolved:
                    index[key].add(resolved)
    return dict(index)


def supports_mapping(resource, source, target):
    if resource['namespace'] != target:
        return False
    if resource['format'] == 'gene_info':
        return source in NAMESPACES
    return resource['source_namespace'] == source
