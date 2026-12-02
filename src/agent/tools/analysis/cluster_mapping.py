"""Apply explicit mappings to categorical scientific groups."""


def validate(labels, mapping):
    if not isinstance(mapping, dict) or set(mapping) != set(labels):
        raise ValueError('Provide exactly one final group for each original group.')
    if any(not isinstance(name, str) or not name.strip() or name != name.strip()
           or len(name) > 80 or any(ord(char) < 32 for char in name) for name in mapping.values()):
        raise ValueError('Final group names must be nonempty, trimmed labels of at most 80 characters.')
    return mapping


def regroup(column, mapping):
    import pandas as pd

    if column.isna().any():
        raise ValueError('Every entity must belong to an original group.')
    names = column.astype(str)
    validate(names.unique(), mapping)
    return pd.Categorical(names.map(mapping))


def identity(mapping):
    return all(source == target for source, target in mapping.items())
