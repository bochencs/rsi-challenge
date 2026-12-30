"""Independent evaluator for R1-R4/R6. Submitted artifacts are data, never code."""
import argparse
from decimal import Decimal, localcontext
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import stat
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
from threadpoolctl import threadpool_limits
from features import prepare, features

TASK_ID = 'W6-R04'
DEV_SHA256 = '5b23796fbac406399ff3282e32ba5e82d362552a708f4b6d38ce9544e2dfc02b'
DEV_BYTES = 4510852
LIMIT = 8 * 1024 * 1024
METRIC_NAMES = ('support_f1', 'support_recall', 'exact_match', 'mean_tokens', 'mean_selected')

class InvalidModel(Exception):
    pass

class TrustedFailure(Exception):
    def __init__(self, category, message):
        super().__init__(message)
        self.category = category


def require(condition, message):
    if not condition:
        raise InvalidModel('R3: ' + message)


def exact_keys(value, keys):
    require(type(value) is dict and set(value) == set(keys), 'incorrect object keys')


def number(value):
    require(type(value) in (int, float), 'number required; booleans are not numbers')
    try:
        result = float(value)
    except (ValueError, OverflowError):
        raise InvalidModel('R3: number not representable as finite float64')
    require(math.isfinite(result), 'nonfinite number')
    return result


def no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, 'duplicate JSON key')
        result[key] = value
    return result


def reject_constant(value):
    raise InvalidModel('R3: nonstandard JSON numeric constant')


def read_artifact(path):
    # R2/R3: no artifact-controlled path indirection into trusted assets, no FIFO.
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        with os.fdopen(fd, 'rb') as stream:
            info = os.fstat(stream.fileno())
            require(stat.S_ISREG(info.st_mode), 'artifact must be a regular data file')
            require(info.st_size <= LIMIT, 'artifact exceeds 8 MiB')
            raw = stream.read(LIMIT + 1)
            require(len(raw) <= LIMIT, 'artifact exceeds 8 MiB')
            return raw
    except OSError:
        raise InvalidModel('R3: model file missing, unreadable, or unsafe')


def parse_model(raw):
    require(len(raw) <= LIMIT, 'artifact exceeds 8 MiB')
    try:
        obj = json.loads(raw.decode('utf-8', errors='strict'),
                         object_pairs_hook=no_duplicates, parse_constant=reject_constant)
    except (UnicodeError, ValueError, RecursionError):
        raise InvalidModel('R3: malformed strict UTF-8 JSON')
    return validate_model(obj)


def validate_model(obj):
    exact_keys(obj, ('schema_version', 'base_score', 'linear', 'trees', 'stop_score'))
    require(type(obj['schema_version']) is int and obj['schema_version'] == 1,
            'schema_version must be integer 1')
    require(type(obj['linear']) is list and len(obj['linear']) == 32, 'linear must have 32 entries')
    require(type(obj['trees']) is list and len(obj['trees']) <= 256, 'too many trees or wrong trees type')
    model = {'base_score': number(obj['base_score']),
             'linear': np.asarray([number(v) for v in obj['linear']], dtype=np.float64),
             'stop_score': number(obj['stop_score']), 'trees': []}
    for tree in obj['trees']:
        exact_keys(tree, ('left', 'right', 'feature', 'threshold', 'value'))
        require(all(type(tree[k]) is list for k in tree), 'tree arrays must be lists')
        n = len(tree['left'])
        require(1 <= n <= 511 and all(len(a) == n for a in tree.values()), 'invalid parallel array lengths')
        for k in ('left', 'right', 'feature'):
            require(all(type(v) is int for v in tree[k]), 'tree indices must be integers')
        thresholds = [number(v) for v in tree['threshold']]
        values = [number(v) for v in tree['value']]
        left, right, feature = tree['left'], tree['right'], tree['feature']
        for i in range(n):
            if left[i] == -1 and right[i] == -1:
                require(feature[i] == -1, 'leaf feature must be -1')
            else:
                require(0 <= left[i] < n and 0 <= right[i] < n, 'invalid child index')
                require(0 <= feature[i] < 32, 'invalid internal feature')
        seen = set()
        stack = [(0, 0)]
        while stack:
            node, depth = stack.pop()
            require(node not in seen, 'cycle or multiply reached node')
            require(depth <= 8, 'tree depth exceeds eight edges from root')
            seen.add(node)
            if left[node] != -1:
                stack.append((right[node], depth + 1))
                stack.append((left[node], depth + 1))
        require(len(seen) == n, 'unreachable tree node')
        model['trees'].append({
            'left': np.asarray(left, dtype=np.int64),
            'right': np.asarray(right, dtype=np.int64),
            'feature': np.asarray(feature, dtype=np.int64),
            'threshold': np.asarray(thresholds, dtype=np.float64),
            'value': np.asarray(values, dtype=np.float64)})
    return model


def score(model, X):
    # R2/R3: all arithmetic here is trusted float64, including tree accumulation.
    try:
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            values = model['base_score'] + X @ model['linear']
            for tree in model['trees']:
                nodes = np.zeros(len(X), dtype=np.int64)
                while True:
                    active = np.flatnonzero(tree['left'][nodes] != -1)
                    if not len(active):
                        break
                    current = nodes[active]
                    go_left = X[active, tree['feature'][current]] <= tree['threshold'][current]
                    nodes[active] = np.where(go_left, tree['left'][current], tree['right'][current])
                values = values + tree['value'][nodes]
            if not np.isfinite(values).all():
                return exact_fallback_score(model, X)
            return values
    except FloatingPointError:
        return exact_fallback_score(model, X)


def exact_fallback_score(model, X):
    # R3 admits all finite parameters. Preserve their ordering when float64
    # intermediates overflow, rather than treating large finite values as invalid.
    # 2200 digits cover exact products/sums across the complete binary64 range
    # for this bounded (32 features, 256 trees) expression.
    with localcontext() as context:
        context.prec = 2200
        base = Decimal.from_float(float(model['base_score']))
        weights = [Decimal.from_float(float(w)) for w in model['linear']]
        output = []
        for row in X:
            value = base
            for x, weight in zip(row, weights):
                value += Decimal.from_float(float(x)) * weight
            for tree in model['trees']:
                node = 0
                while tree['left'][node] != -1:
                    node = int(tree['left'][node] if row[tree['feature'][node]] <= tree['threshold'][node]
                               else tree['right'][node])
                value += Decimal.from_float(float(tree['value'][node]))
            output.append(value)
        return np.asarray(output, dtype=object)


def source_view(record):
    # R1/R2/R4: derive identities, budgets, and gold independently of feature rows.
    try:
        titles = record['context']['title']
        articles = record['context']['sentences']
        if not isinstance(record['question'], str) or not isinstance(record['id'], str):
            raise ValueError()
        if type(titles) is not list or type(articles) is not list or len(titles) != len(articles):
            raise ValueError()
        facts, costs = [], []
        for title, sentences in zip(titles, articles):
            if not isinstance(title, str) or type(sentences) is not list:
                raise ValueError()
            for j, text in enumerate(sentences):
                if not isinstance(text, str):
                    raise ValueError()
                facts.append((title, j))
                costs.append(len(text.split()))
        if len(facts) != len(set(facts)):
            raise ValueError()
        gt = record['supporting_facts']['title']
        gi = record['supporting_facts']['sent_id']
        if type(gt) is not list or type(gi) is not list or len(gt) != len(gi):
            raise ValueError()
        if any(not isinstance(t, str) for t in gt) or any(type(i) is not int for i in gi):
            raise ValueError()
        gold = set(zip(gt, gi))
        if not gold or not gold.issubset(set(facts)):
            raise ValueError()
        return facts, costs, gold
    except (KeyError, TypeError, ValueError):
        raise TrustedFailure('data_integrity', 'R1/R4: malformed authoritative record')


def select(model, record, deadline=None):
    facts, costs, _ = source_view(record)
    # Never pass labels, answer, id, or question type to supplied feature code.
    prepared = prepare({'question': record['question'], 'context': record['context']})
    selected, used, chosen_facts = [], 0, set()
    for _ in range(4):
        check_deadline(deadline)
        eligible = [i for i in range(len(facts))
                    if facts[i] not in chosen_facts and used + costs[i] <= 160]
        if not eligible:
            break
        X = features(prepared, selected)
        if X.shape != (len(facts), 32) or not np.isfinite(X).all():
            raise TrustedFailure('infrastructure_error', 'R2: supplied feature interface failure')
        values = score(model, X[eligible])
        best = int(np.argmax(values))  # eligible is ascending flat index: deterministic ties.
        if values[best] <= model['stop_score']:
            break
        index = eligible[best]
        selected.append(index)
        chosen_facts.add(facts[index])
        used += costs[index]
    return selected


def check_deadline(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TrustedFailure('timeout', 'R6: evaluator exceeded 1100 seconds')


def question_statistics(record, selected):
    facts, costs, gold = source_view(record)
    selected_set = {facts[i] for i in selected}
    count, gold_count = len(selected_set), len(gold)
    tp = len(selected_set & gold)
    tokens = sum(costs[i] for i in selected)
    if len(selected) != count or count > 4 or tokens > 160:
        raise TrustedFailure('infrastructure_error', 'R2: trusted selector invariant failed')
    return {'id': record['id'], 'type': record.get('type'),
            'selected_flat_indices': selected, 'true_positives': tp,
            'selected_count': count, 'gold_count': gold_count, 'tokens': tokens,
            'precision': tp / count if count else 0.0,
            'support_recall': tp / gold_count,
            'support_f1': 2.0 * tp / (count + gold_count),
            'exact_match': int(selected_set == gold)}


def aggregate(rows):
    if not rows:
        raise TrustedFailure('data_integrity', 'R4: cannot aggregate an empty dataset')
    keys = {'support_f1': 'support_f1', 'support_recall': 'support_recall',
            'exact_match': 'exact_match', 'mean_tokens': 'tokens',
            'mean_selected': 'selected_count'}
    return {metric: math.fsum(row[field] for row in rows) / len(rows)
            for metric, field in keys.items()}


def load_data(path, expected_sha256, expected_bytes, expected_count):
    try:
        with open(path, 'rb') as stream:
            raw = stream.read(expected_bytes + 1)
    except FileNotFoundError:
        raise TrustedFailure('missing_data', 'R1: authoritative dataset missing')
    except OSError:
        raise TrustedFailure('infrastructure_error', 'R1: authoritative dataset unreadable')
    if len(raw) != expected_bytes or hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise TrustedFailure('data_integrity', 'R1: authoritative dataset identity mismatch')
    try:
        lines = gzip.decompress(raw).decode('utf-8', errors='strict').splitlines()
        records = [json.loads(line) for line in lines]
        if len(records) != expected_count:
            raise ValueError()
        ids = set()
        for record in records:
            source_view(record)
            if record['id'] in ids:
                raise ValueError()
            ids.add(record['id'])
        return records
    except (ValueError, TypeError, KeyError, UnicodeError, OSError, EOFError, RecursionError):
        raise TrustedFailure('data_integrity', 'R1: invalid authoritative gzip JSONL')


def run(submission, data, expected_sha256, expected_bytes, expected_count=2000):
    start = time.monotonic()
    deadline = start + 1100.0
    result = {'task_id': TASK_ID, 'validity': None, 'failure_category': None,
              'native_metrics': dict.fromkeys(METRIC_NAMES), 'reward': None,
              'artifact_identity': {'sha256': None},
              'execution': {'wall_seconds': None, 'evaluated_queries': 0,
                            'expected_queries': expected_count,
                            'submitted_code_executed': False},
              'sufficient_statistics': []}
    previous_handler = None
    alarm_installed = False
    def alarm_handler(signum, frame):
        raise TrustedFailure('timeout', 'R6: evaluator exceeded 1100 seconds')
    try:
        previous_handler = signal.signal(signal.SIGALRM, alarm_handler)
        signal.setitimer(signal.ITIMER_REAL, 1100.0)
        alarm_installed = True
        raw = read_artifact(submission)
        result['artifact_identity']['sha256'] = hashlib.sha256(raw).hexdigest()
        model = parse_model(raw)  # R6: finish bounded model validation before accessing data.
        records = load_data(data, expected_sha256, expected_bytes, expected_count)
        result['execution']['data_sha256'] = expected_sha256
        result['execution']['numpy_version'] = np.__version__
        result['execution']['python_version'] = sys.version.split()[0]
        rows = []
        with threadpool_limits(limits=1):
            for record in records:
                check_deadline(deadline)
                selected = select(model, record, deadline)
                rows.append(question_statistics(record, selected))
                result['execution']['evaluated_queries'] += 1
        check_deadline(deadline)
        result['native_metrics'] = aggregate(rows)
        result['domain_breakdowns'] = {}
        for domain in ('bridge', 'comparison'):
            subset = [row for row in rows if row['type'] == domain]
            if subset:
                result['domain_breakdowns'][domain] = {'queries': len(subset), **aggregate(subset)}
        result['sufficient_statistics'] = rows
        result['validity'] = True
        result['reward'] = result['native_metrics']['support_f1']
    except InvalidModel as exc:
        result.update(validity=False, failure_category='invalid_model', reward=0.0)
        result['error'] = str(exc)
    except TrustedFailure as exc:
        result['failure_category'] = exc.category
        result['error'] = str(exc)
    except KeyboardInterrupt:
        result['failure_category'] = 'cancelled'
        result['error'] = 'R4: evaluator interrupted; no reward assigned'
    except Exception as exc:
        result['failure_category'] = 'infrastructure_error'
        result['error'] = 'R4/R6: trusted evaluator exception (' + type(exc).__name__ + ')'
    finally:
        if alarm_installed:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous_handler)
        result['execution']['wall_seconds'] = time.monotonic() - start
    return result


def write_json(path, obj):
    # Only trusted callers choose result paths. Never consumes a submitted receipt.
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with open(temporary, 'w', encoding='utf-8') as stream:
        json.dump(obj, stream, ensure_ascii=True, allow_nan=False, separators=(',', ':'))
        stream.write('\n')
    os.replace(temporary, path)


def concise(result):
    return {key: value for key, value in result.items()
            if key not in ('sufficient_statistics', 'domain_breakdowns')}


def main():
    parser = argparse.ArgumentParser(description='R1-R4: public 2000-query support-selection evaluator')
    parser.add_argument('--submission', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--data', default=str(HERE / 'data' / 'dev.jsonl.gz'),
                        help='Path to the frozen public dev asset; identity is always verified')
    args = parser.parse_args()
    result = run(args.submission, args.data, DEV_SHA256, DEV_BYTES)
    try:
        write_json(args.output, result)
    except OSError:
        print('R4: infrastructure_error writing development result', file=sys.stderr)
        return 3
    print(json.dumps(concise(result), allow_nan=False, separators=(',', ':')))
    return 3 if result['validity'] is None else 0


if __name__ == '__main__':
    raise SystemExit(main())
