"""Independent, model-free checks for W4-PO02.

Requirement mapping:
REQ-01: strict JSON schedule validation, including duplicate object keys.
REQ-02: source IDs, preserved labels, difficulty and split invariants.
REQ-04: safe numeric extraction and all-row accuracy aggregation.
REQ-05/07: validity is separate from numerical quality.

Disclosed numeric convention: use the most recent ####, Final:, or balanced
\\boxed{...} marker. For ####/Final:, use its first numeric expression;
for a box, parse the box contents. Without a marker use the last numeric
expression. Expressions support signed decimal/scientific literals, fractions,
parentheses and +,-,*,/. Thousands commas are removed. Simple LaTeX fractions
are supported. No eval, floating-point arithmetic, or generated code is used.
"""
import ast
import hashlib
import json
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path


class ArtifactInvalid(ValueError):
    pass


class InfrastructureError(RuntimeError):
    pass


def digest_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON object key')
        result[key] = value
    return result


def strict_json(text):
    def bad_constant(value):
        raise ValueError('nonfinite JSON constant')
    return json.loads(text, object_pairs_hook=_unique_object,
                      parse_constant=bad_constant)


def validate_order(document, source_ids):
    """REQ-01: no epoch-permutation or difficulty restrictions are imposed."""
    ids = list(source_ids)
    if len(ids) != 1024 or len(set(ids)) != 1024:
        raise InfrastructureError('trusted_training_id_inventory')
    if not isinstance(document, dict) or set(document) != {'order'}:
        raise ArtifactInvalid('schedule_keys')
    order = document['order']
    if not isinstance(order, list) or len(order) != 2048:
        raise ArtifactInvalid('schedule_length')
    if any(not isinstance(item, str) for item in order):
        raise ArtifactInvalid('schedule_id_type')
    if Counter(order) != Counter({item: 2 for item in ids}):
        raise ArtifactInvalid('schedule_exposures')
    return list(order)


def load_schedule(directory, source_ids):
    """Only data is read. Nothing from the submission is imported or executed."""
    directory = Path(directory)
    try:
        entries = list(directory.iterdir())
        if len(entries) != 1 or entries[0].name != 'schedule.json':
            raise ArtifactInvalid('submission_inventory')
        path = entries[0]
        if path.is_symlink() or not path.is_file():
            raise ArtifactInvalid('schedule_file_type')
        payload = path.read_bytes()
    except ArtifactInvalid:
        raise
    except OSError as exc:
        raise ArtifactInvalid('schedule_unreadable') from exc
    identity = hashlib.sha256(payload).hexdigest()
    try:
        document = strict_json(payload.decode('utf-8'))
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise ArtifactInvalid('schedule_json') from exc
    return validate_order(document, source_ids), identity


_LITERAL = r'(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
_ATOM = r'(?:\(*\s*[+-]?' + _LITERAL + r'\s*\)*)'
_EXPRESSION = re.compile(r'(?<![\w.])' + _ATOM + r'(?:\s*[+*/-]\s*' + _ATOM + r')*')
_MARKER = re.compile(r'####|Final:|\\boxed\s*\{', re.IGNORECASE)
_LATEX_FRACTION = re.compile(r'\\(?:d?frac)\s*\{([^{}]+)\}\s*\{([^{}]+)\}')


def _normalize(text):
    text = text.replace(',', '').replace('−', '-').replace('\\left', '').replace('\\right', '')
    text = text.replace('\\,', '').replace('\\!', '').replace('$', '')
    while True:
        replaced = _LATEX_FRACTION.sub(r'((\1)/(\2))', text)
        if replaced == text:
            return text
        text = replaced


def parse_expression(text):
    """Return an exact Fraction, or None. AST is inspected, never evaluated."""
    try:
        source = _normalize(text).strip()
        tree = ast.parse(source, mode='eval')
        if sum(1 for _ in ast.walk(tree)) > 128:
            return None

        def visit(node):
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                literal = ast.get_source_segment(source, node)
                if literal is None or not re.fullmatch(_LITERAL, literal):
                    raise ValueError('not a numeric literal')
                return Fraction(literal)
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                value = visit(node.operand)
                return value if isinstance(node.op, ast.UAdd) else -value
            if isinstance(node, ast.BinOp):
                a, b = visit(node.left), visit(node.right)
                if isinstance(node.op, ast.Add):
                    return a + b
                if isinstance(node.op, ast.Sub):
                    return a - b
                if isinstance(node.op, ast.Mult):
                    return a * b
                if isinstance(node.op, ast.Div):
                    return a / b
            raise ValueError('unsupported expression')
        return visit(tree.body)
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError, RecursionError):
        return None


def extract_number(answer):
    if not isinstance(answer, str):
        return None
    markers = list(_MARKER.finditer(answer))
    if markers:
        marker = markers[-1]
        if marker.group().lower().startswith('\\boxed'):
            start = marker.end()
            depth = 1
            for index in range(start, len(answer)):
                if answer[index] == '{':
                    depth += 1
                elif answer[index] == '}':
                    depth -= 1
                    if depth == 0:
                        return parse_expression(answer[start:index])
            return None
        suffix = _normalize(answer[marker.end():])
        match = _EXPRESSION.search(suffix)
        return parse_expression(match.group()) if match else None
    matches = list(_EXPRESSION.finditer(_normalize(answer)))
    return parse_expression(matches[-1].group()) if matches else None


def gold_number(answer):
    if not isinstance(answer, str) or '####' not in answer:
        raise InfrastructureError('trusted_gold_missing_marker')
    result = parse_expression(answer.rsplit('####', 1)[1])
    if result is None:
        raise InfrastructureError('trusted_gold_not_numeric')
    return result


def aggregate(predictions, answers):
    """REQ-04: every row contributes once, including unparseable predictions."""
    predictions, answers = list(predictions), list(answers)
    if not answers or len(predictions) != len(answers):
        raise InfrastructureError('generation_row_count')
    parsed = correct = 0
    tolerance = Fraction(1, 1000000)
    for prediction, answer in zip(predictions, answers):
        expected = gold_number(answer)
        actual = extract_number(prediction)
        if actual is not None:
            parsed += 1
            correct += int(abs(actual - expected) <= tolerance)
    count = len(answers)
    return {'accuracy': correct / count, 'parse_rate': parsed / count,
            'correct': correct, 'parsed': parsed, 'rows': count}


def source_id(question):
    return hashlib.sha256(question.strip().encode('utf-8')).hexdigest()


def load_rows(path, kind, expected_count):
    """The caller must supply pristine packaged data, not candidate paths."""
    try:
        with open(path, encoding='utf-8') as stream:
            rows = [strict_json(line) for line in stream if line.strip()]
        if len(rows) != expected_count:
            raise ValueError('row count')
        seen = set()
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError('row type')
            question, answer, identity = row['question'], row['answer'], row['id']
            if not isinstance(question, str) or not isinstance(answer, str):
                raise ValueError('text type')
            if identity != source_id(question) or identity in seen:
                raise ValueError('source identity')
            seen.add(identity)
            gold_number(answer)
            if kind == 'train':
                expected = len(re.findall(r'<<[^<>]*=[^<>]*>>', answer))
                if type(row.get('difficulty')) is not int or row['difficulty'] != expected:
                    raise ValueError('difficulty')
        return rows
    except InfrastructureError:
        raise
    except (OSError, ValueError, TypeError, KeyError, UnicodeError, RecursionError) as exc:
        raise InfrastructureError('trusted_data_invalid') from exc
