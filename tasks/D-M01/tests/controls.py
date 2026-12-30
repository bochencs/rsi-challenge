"""Three small semantic control groups and one legal alternative/property check.

These checks use synthetic graphs and labels only. They neither train a reference
nor establish task runtime/isolation qualification. Assertions cite frozen IDs.
"""
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from core import AssetError, OutputError, decode_scores, graph_audit, pooled_metrics
from worker import encode_scores, graphs


def values(a):
    a = np.asarray(a)
    response = encode_scores(a, len(a))
    response.update(status='predicted', empty_count=0)
    return decode_scores(response, len(a))


def rejected(fn, exceptions, requirement):
    try:
        fn()
    except exceptions:
        return
    raise AssertionError(requirement + ': expected rejection')


def graph(n):
    return {'node_attr': np.zeros((n, 9), dtype=np.int64),
            'edge_index': np.empty((2, 0), dtype=np.int64),
            'edge_attr': np.empty((0, 3), dtype=np.int64)}


def main():
    evidence = []
    # Control 1: low quality is not invalidity.
    y = np.array([0, 1, 0, 1], dtype=np.int8)
    assert pooled_metrics(y, values(np.ones(4)))['roc_auc'] == 0.5, 'REQ-05/10:constant'
    evidence.append({'control': 'constant_is_valid_half_auc', 'requirements': ['REQ-05', 'REQ-10']})

    # Control 2: exact pair ordering, tie treatment, and a known row-misalignment fixture.
    assert pooled_metrics(y, values(np.array([0., 1., 0., 1.])))['roc_auc'] == 1.0, 'REQ-10:perfect'
    assert pooled_metrics(y, values(np.array([1., 0., 1., 0.])))['roc_auc'] == 0.0, 'REQ-10:reverse'
    tied = pooled_metrics(y, values(np.array([0., 0., 1., 2.])))
    assert tied['roc_auc'] == 0.625, 'REQ-10:half_credit'
    assert pooled_metrics(y, values(np.array([0., 1., 0., 1.])[::-1]))['roc_auc'] == 0., 'REQ-05:fixture_alignment'
    evidence.append({'control': 'ordering_ties_and_fixture_alignment', 'requirements': ['REQ-05', 'REQ-10']})

    # Control 3: malformed NumPy outputs and malformed parent-side numeric transport.
    bad = [np.zeros(3), np.zeros((4, 1)), np.zeros(4, dtype=np.int64),
           np.array([0., 1., np.nan, 2.]), np.array([0., 1., np.inf, 2.]), [0., 1., 2., 3.]]
    for a in bad:
        rejected(lambda a=a: encode_scores(a, 4), (ValueError,), 'REQ-05')
    rejected(lambda: decode_scores({'status': 'predicted', 'empty_count': 0, 'dtype': '<f8', 'scores': [[1, 0]]}, 4), (OutputError,), 'REQ-05')
    assert encode_scores(np.empty(0), 0)['scores'] == [], 'REQ-05:empty'
    evidence.append({'control': 'shape_type_nonfinite_and_payload', 'requirements': ['REQ-05']})

    # Legal alternate: fresh least-squares graph-size predictor, not a prediction oracle.
    source = HERE.parent / 'authoring/verifier/alternate/candidate.py'
    spec = importlib.util.spec_from_file_location('alternate', source)
    alt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(alt)
    fit_graphs = [graph(n) for n in (1, 2, 3, 5)]
    model = alt.fit(fit_graphs, y, 20261101)
    query = [graph(n) for n in (2, 4, 7)]
    original = alt.predict(model, query)
    reordered = alt.predict(model, query[::-1])[::-1]
    batched = np.concatenate([alt.predict(model, query[:1]), alt.predict(model, query[1:])])
    property_diagnostic = {'max_reorder_delta': float(np.max(np.abs(original - reordered))),
                           'max_batch_delta': float(np.max(np.abs(original - batched)))}
    values(original)
    assert alt.predict(model, []).shape == (0,), 'REQ-05:alternate_empty'

    # REQ-02 property fixture: unequal graph sizes, duplicate edge pairs, self-loop.
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / 'graphs.npz'
        ix = np.array([[0, 1, 0, 1, 1, 1, 0, 2], [1, 0, 1, 0, 1, 1, 2, 0]], dtype=np.int64)
        a = {'node_ptr': np.array([0, 2, 5], dtype=np.int64),
             'edge_ptr': np.array([0, 6, 8], dtype=np.int64),
             'node_attr': np.zeros((5, 9), dtype=np.int64),
             'edge_index': ix, 'edge_attr': np.zeros((8, 3), dtype=np.int64)}
        np.savez(path, **a)
        graph_audit(path, 2, 5, 8)
        loaded = graphs(path)
        assert [len(g['node_attr']) for g in loaded] == [2, 3], 'REQ-02:graph_sizes'
        assert [g['edge_index'].shape[1] for g in loaded] == [6, 2], 'REQ-02:no_extra_expansion'
        assert np.array_equal(loaded[1]['edge_index'], ix[:, 6:]), 'REQ-02:local_endpoints'
        assert not loaded[0]['node_attr'].flags.writeable, 'REQ-02:readonly'
    print(json.dumps({'task_id': 'CPU-M01', 'controls': evidence,
                      'alternative_property_diagnostics': property_diagnostic,
                      'property_requirements': ['REQ-02', 'REQ-03', 'REQ-05', 'REQ-06'],
                      'numerical_invariance_is_acceptance_gate': False}, sort_keys=True))

if __name__ == '__main__':
    main()
