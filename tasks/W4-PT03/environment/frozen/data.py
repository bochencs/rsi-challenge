"""Immutable content-token dataset reader. No network or tokenizer cache."""
import hashlib
from pathlib import Path
import numpy as np
from .policy import read_json, require, sha256_file

DOMAINS = ('technical', 'general')
TOKENIZER_SHA256 = 'c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624'


class Dataset:
    def __init__(self, root, expected_sha256=None, tick=None):
        self.root = Path(root)
        if tick is None:
            tick = lambda stage: None
        self.manifest_sha256 = sha256_file(self.root / 'manifest.json', tick)
        if expected_sha256 is not None:
            require(self.manifest_sha256 == expected_sha256, 'dataset manifest checksum')
        self.manifest = read_json(self.root / 'manifest.json')
        m = self.manifest
        require(m['schema_version'] == 1 and type(m['schema_version']) is int,
                'dataset schema version')
        require(m['tokenizer_sha256'] == TOKENIZER_SHA256, 'wrong tokenizer')
        require(set(m['files']) == {'documents.jsonl', 'tokens.u32', 'offsets.u64'},
                'dataset file set')
        for name, pin in m['files'].items():
            path = self.root / name
            require(path.stat().st_size == pin['bytes'], 'dataset byte count: ' + name)
            require(sha256_file(path, tick) == pin['sha256'], 'dataset checksum: ' + name)
        self.rows = []
        ids_hash = hashlib.sha256()
        with open(self.root / 'documents.jsonl', encoding='utf-8') as stream:
            from .policy import _pairs, _constant
            import json
            for line in stream:
                row = json.loads(line, object_pairs_hook=_pairs, parse_constant=_constant)
                require(type(row) is dict, 'document object')
                require(type(row['id']) is str and '\n' not in row['id'], 'document ID')
                require(row['domain'] in DOMAINS, 'document domain')
                require(type(row['text']) is str and type(row['group_id']) is str,
                        'text and component ID')
                require(type(row['usable_target_count']) is int and
                        row['usable_target_count'] > 0, 'empty document')
                require(type(row['token_offset']) is int and row['token_offset'] >= 0,
                        'token offset')
                require('source_id' in row and 'source_row_id' in row, 'source identity')
                if self.rows:
                    require(self.rows[-1]['id'] < row['id'], 'ID ordering/uniqueness')
                ids_hash.update((row['id'] + '\n').encode('utf-8'))
                self.rows.append(row)
                tick('document_index')
        require(len(self.rows) == m['documents_count'] and len(self.rows) > 0,
                'document count')
        require(ids_hash.hexdigest() == m['id_order_sha256'], 'ID order digest')
        require((self.root / 'tokens.u32').stat().st_size % 4 == 0, 'uint32 alignment')
        require((self.root / 'offsets.u64').stat().st_size == 8 * (len(self.rows) + 1),
                'offset array length')
        self.tokens = np.memmap(self.root / 'tokens.u32', dtype='<u4', mode='r')
        self.offsets = np.memmap(self.root / 'offsets.u64', dtype='<u8', mode='r')
        require(int(self.offsets[0]) == 0 and int(self.offsets[-1]) == len(self.tokens),
                'offset endpoints')
        counts = {d: 0 for d in DOMAINS}
        targets = {d: 0 for d in DOMAINS}
        for i, row in enumerate(self.rows):
            begin, end = int(self.offsets[i]), int(self.offsets[i + 1])
            require(begin == row['token_offset'] and end - begin == row['usable_target_count'],
                    'offset/count disagreement')
            counts[row['domain']] += 1
            targets[row['domain']] += end - begin
        for begin in range(0, len(self.tokens), 1048576):
            require(bool(np.all(self.tokens[begin:begin + 1048576] < 50304)), 'token vocabulary')
            tick('token_audit')
        require(counts == m['domain_counts'] and targets == m['target_counts'],
                'domain denominators')
        require(all(targets[d] > 0 for d in DOMAINS), 'dataset requires both domains')

    def document(self, index):
        return self.tokens[int(self.offsets[index]):int(self.offsets[index + 1])]

    def close(self):
        for name in ('tokens', 'offsets'):
            array = getattr(self, name, None)
            if array is not None:
                array._mmap.close()
                setattr(self, name, None)
