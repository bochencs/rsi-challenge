"""Data-only policy parsing and disclosed numerical validation."""
import hashlib
import json
import math
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, 'duplicate JSON key: ' + key)
        result[key] = value
    return result


def _constant(value):
    raise ValueError('non-JSON numeric constant: ' + value)


def read_json(path):
    with open(path, encoding='utf-8') as stream:
        return json.load(stream, object_pairs_hook=_pairs, parse_constant=_constant)


def write_json_new(path, value):
    with open(path, 'x', encoding='utf-8') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')


def sha256_file(path, tick=None):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        while True:
            block = stream.read(4 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
            if tick is not None:
                tick('asset_hash')
    return digest.hexdigest()


def validate_policy(value, manifest_sha256, n):
    require(type(value) is dict and set(value) ==
            {'schema_version', 'train_manifest_sha256', 'stages'}, 'policy keys')
    require(type(value['schema_version']) is int and value['schema_version'] == 1,
            'schema_version must be integer 1')
    require(value['train_manifest_sha256'] == manifest_sha256, 'training manifest mismatch')
    stages = value['stages']
    require(type(stages) is list and 1 <= len(stages) <= 400, 'stage count')
    previous = 0
    converted = []
    for stage in stages:
        require(type(stage) is dict and set(stage) == {'end_update', 'weights'}, 'stage keys')
        end = stage['end_update']
        require(type(end) is int and previous < end <= 400, 'stage endpoint')
        weights = stage['weights']
        require(type(weights) is list and len(weights) == n, 'weight array length')
        floats = []
        for weight in weights:
            require(type(weight) in (int, float), 'weight is not a JSON number')
            try:
                number = float(weight)
            except (OverflowError, ValueError) as error:
                raise ValueError('weight is not representable in FP64') from error
            require(math.isfinite(number) and number >= 0, 'nonfinite or negative weight')
            floats.append(number)
        require(any(w > 0 for w in floats), 'zero stage mass')
        converted.append({'end_update': end, 'weights': floats})
        previous = end
    require(previous == 400, 'last endpoint must be 400')
    return {'schema_version': 1, 'train_manifest_sha256': manifest_sha256,
            'stages': converted}


def load_policy(path, manifest_sha256, n):
    return validate_policy(read_json(path), manifest_sha256, n)


def normalized_distribution(weights):
    """Return searchable original indices and their FP64 CDF."""
    import numpy as np
    maximum = max(weights)
    require(math.isfinite(maximum) and maximum > 0, 'invalid stage maximum')
    scaled = [float(w) / maximum for w in weights]
    denominator = math.fsum(scaled)
    probabilities = np.asarray([w / denominator for w in scaled], dtype=np.float64)
    indices = np.flatnonzero(probabilities > 0)
    require(len(indices) > 0, 'normalization lost all mass')
    cdf = np.cumsum(probabilities[indices], dtype=np.float64)
    np.minimum(cdf, 1.0, out=cdf)
    cdf[-1] = 1.0
    return indices, cdf


def domain_masses(rows, technical_proportion, values=None):
    require(type(technical_proportion) in (int, float) and
            math.isfinite(technical_proportion) and 0 <= technical_proportion <= 1,
            'technical draw proportion')
    if values is None:
        values = [float(row['usable_target_count']) for row in rows]
    require(len(values) == len(rows), 'mass source length')
    totals = {d: math.fsum(v for row, v in zip(rows, values) if row['domain'] == d)
              for d in ('technical', 'general')}
    require(all(v > 0 and math.isfinite(v) for v in totals.values()), 'empty domain')
    return [(technical_proportion if row['domain'] == 'technical' else
             1.0 - technical_proportion) * value / totals[row['domain']]
            for row, value in zip(rows, values)]
