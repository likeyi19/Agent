"""Reusable two-species relationship tables with explicit identifier namespaces."""
import csv
from pathlib import Path

from agent.tools._file_identity import file_closure, identifier
from agent.tools.analysis.ccre_annotations import open_text

KIND = 'gene_relationship'
FIELDS = ('species_a', 'namespace_a', 'species_b', 'namespace_b', 'version', 'source')
NAMESPACES = ('ensembl_gene', 'ncbi_gene', 'annotation_gene')


def read(path):
    """Parse directed columns; the biological relationship itself is unordered."""
    with open_text(path) as stream:
        metadata = {}
        for line in stream:
            if not line.startswith('#'):
                break
            key, separator, value = line[1:].strip().partition('=')
            if separator and key in FIELDS:
                if key in metadata:
                    raise ValueError('Duplicate gene relationship metadata: ' + key)
                metadata[key] = identifier(value.strip())
        else:
            raise ValueError('Expected a two-species gene relationships TSV.')
        if (set(metadata) != set(FIELDS) or metadata['species_a'] == metadata['species_b']
                or any(metadata[key] not in NAMESPACES for key in ('namespace_a', 'namespace_b'))):
            raise ValueError('Declare both species, gene ID namespaces, version and source in the relationship TSV.')
        if line.rstrip('\r\n') != 'gene_a\tgene_b' and line.rstrip('\r\n') != 'gene_a\tgene_b\trecord_type':
            raise ValueError('Expected gene_a and gene_b TSV columns, with optional record_type.')
        width = len(line.rstrip('\r\n').split('\t'))
        pairs, mappings = set(), {'a': {}, 'b': {}}
        for row in csv.reader(stream, delimiter='\t'):
            if not row:
                continue
            if len(row) != width:
                raise ValueError('Malformed gene relationship row.')
            left, right = map(identifier, row[:2])
            kind = row[2] if width == 3 else 'relationship'
            if kind == 'relationship':
                pairs.add((left, right))
            elif kind in ('map_a', 'map_b'):
                mappings[kind[-1]].setdefault(left, set()).add(right)
            else:
                raise ValueError('Unknown gene relationship record type: ' + kind)
    return metadata, pairs, mappings


def descriptor(path):
    path = Path(path).resolve()
    metadata, _, _ = read(path)
    file, = file_closure([path])
    return dict(metadata, file={key: file[key] for key in ('path', 'sha256')})


def qualify(resource):
    expected, _, _ = read(resource['file']['path'])
    if expected != {key: resource[key] for key in FIELDS}:
        raise ValueError('Gene relationship file metadata differs from its registration.')
