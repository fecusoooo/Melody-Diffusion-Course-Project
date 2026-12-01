"""Load POP909 melody windows without mixing datasets or song partitions."""

import hashlib
import json
from pathlib import Path

from tools.melody_format import sample_tokens

DEFAULT_DATA = Path('data/pop909/samples.jsonl')
SPLITS = ('train', 'validation', 'test')


def file_sha256(path):
    """Identify the exact JSONL bytes used for a run, without buffering the file."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_splits(path, splits):
    """Validate the whole file for leakage, but return only the named partitions."""
    if isinstance(splits, str):
        splits = (splits,)
    partitions = {name: [] for name in splits}
    if not partitions or any(name not in SPLITS for name in partitions):
        raise ValueError(f'request one or more splits from {SPLITS}')

    sample_ids = set()
    group_splits = {}
    with Path(path).open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError('expected a JSON object')
                if row.get('source_dataset') != 'POP909' or row.get('style') != 'pop':
                    raise ValueError("expected source_dataset='POP909' and style='pop'")
                split = row.get('split')
                if split not in SPLITS:
                    raise ValueError(f'unknown split: {split!r}')
                for key in ('sample_id', 'group_id'):
                    if not isinstance(row.get(key), str) or not row[key].strip():
                        raise ValueError(f'{key} must be a nonempty string')
                sid, gid = row['sample_id'], row['group_id']
                if sid in sample_ids:
                    raise ValueError(f'duplicate sample_id: {sid!r}')
                if group_splits.setdefault(gid, split) != split:
                    raise ValueError(f'group_id {gid!r} crosses splits {group_splits[gid]!r} and {split!r}')
                sample_ids.add(sid)
                # The shared validator also infers valid_steps for rows that omit it.
                _, row['valid_steps'] = sample_tokens(row)
                if split in partitions:
                    partitions[split].append(row)
            except (TypeError, ValueError) as exc:
                raise ValueError(f'{path}:{number}: {exc}') from exc

    for name, rows in partitions.items():
        if not rows:
            raise ValueError(f'{path}: no POP909 samples in requested split {name!r}')
    return partitions
