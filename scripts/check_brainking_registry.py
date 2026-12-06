#!/usr/bin/env python3
"""Compare the BrainKing family handoff with a sealed, read-only NPZ registry."""

import argparse
from collections import Counter
from contextlib import closing
import csv
import hashlib
import json
from pathlib import Path
import re
import sqlite3


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical_digest(value):
    return digest(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())


def check(folder, registry):
    query_raw = (folder / 'query.json').read_bytes()
    query = json.loads(query_raw)
    table = (folder / 'family-components.csv').read_bytes()
    if query['schema'] != 'jungle-brainking-registry-query-v1' or digest(table) != query['family_table_sha256']:
        raise ValueError('invalid registry query or changed family table')

    matches = []
    counts = Counter()
    groups = set()
    blocked = set()
    previous = ''
    with closing(sqlite3.connect(registry.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('PRAGMA query_only=ON')
        db.execute('BEGIN')
        row = db.execute("SELECT value FROM meta WHERE key='sealed'").fetchone()
        seal = json.loads(row[0]) if row else None
        if (not seal or seal['schema'] != 'jungle-npz-recovery-seal-v1' or
                seal['sha256'] != query['expected_registry_seal_sha256'] or
                canonical_digest({k: v for k, v in seal.items() if k != 'sha256'}) != seal['sha256']):
            raise ValueError('source registry is unsealed or has a different frozen identity')
        reader = csv.DictReader(table.decode('ascii').splitlines())
        if reader.fieldnames != ['board_family', 'local_component']:
            raise ValueError('unexpected family query columns')
        for item in reader:
            family = item['board_family']
            local = item['local_component']
            if (not re.fullmatch(r'[0-9a-f]{64}', family) or family <= previous or
                    not re.fullmatch(r'[0-9]+', local) or set(item) != set(reader.fieldnames)):
                raise ValueError('family table is malformed or contains duplicate keys')
            previous = family
            groups.add(local)
            key = bytes.fromhex(family)
            match = db.execute('SELECT f.owner, f.protected, g.canonical, g.protected '
                               'FROM families f LEFT JOIN games g ON g.id=f.owner WHERE f.key=?', (key,)).fetchone()
            if match is None:
                public = db.execute('SELECT 1 FROM public WHERE key=?', (key,)).fetchone()
                if public:
                    counts['public'] += 1
                    matches.append({'family': family, 'local_component': local, 'kind': 'public', 'old_component': None})
                else:
                    counts['no_match'] += 1
                continue
            owner, family_protected, component, owner_protected = match
            if owner is not None and (not isinstance(component, bytes) or len(component) != 16):
                raise ValueError('registry family has a missing or invalid sealed owner')
            kind = 'protected' if family_protected or owner_protected else 'unprotected'
            counts[kind] += 1
            if kind == 'protected':
                blocked.add(local)
            matches.append({'family': family, 'local_component': local, 'kind': kind,
                            'old_component': component.hex() if component is not None else None})
    if sum(counts.values()) != query['family_count'] or len(groups) != query['local_component_count']:
        raise ValueError('family or component inventory differs from query')
    return {'schema': 'jungle-brainking-registry-receipt-v1', 'query_sha256': digest(query_raw),
            'registry_seal_sha256': seal['sha256'], 'candidate_index_sha256': query['candidate_index_sha256'],
            'family_table_sha256': query['family_table_sha256'], 'counts': counts,
            'directly_blocked_local_components': sorted(blocked, key=int), 'matches': matches}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--query-dir', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    result = check(args.query_dir, args.registry)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, separators=(',', ':'))
        stream.write('\n')
    print(json.dumps(result['counts'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
