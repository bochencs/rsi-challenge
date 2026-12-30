"""Trusted final entrypoint and small independent semantic control suite.

Never mount this file, /tests/private, or the final manifest into the agent.
No reference implementation is imported. REQ-01 through REQ-08.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, '/task/public')
import numpy as np
from evaluate import load_assets, run_engine, trusted_path
from metric import MetricError, policy_metrics, top_k, validate_scores


class SemanticControls(unittest.TestCase):
    # Three semantic negative controls; none invokes candidate code in parent.
    def test_REQ04_wrong_shape_negative(self):
        for bad in (np.zeros((10, 1)), np.zeros(9), np.array(0.0)):
            with self.assertRaises(MetricError):
                validate_scores(bad, 10)

    def test_REQ05_nonfinite_negative(self):
        for value in (np.nan, np.inf, -np.inf):
            bad = np.zeros(10)
            bad[4] = value
            with self.assertRaises(MetricError):
                validate_scores(bad, 10)

    def test_REQ04_nonnumeric_negative(self):
        for bad in (['1.0'] * 10, [True] * 10, np.zeros(10, dtype=complex)):
            with self.assertRaises(MetricError):
                validate_scores(bad, 10)

    def test_REQ05_constant_policy_honest_negative_gain(self):
        ids = np.array([10, 2, 9, 1, 6, 5, 7, 3, 4, 8])
        tau = np.full(10, -0.1)
        result = policy_metrics(np.zeros(10), ids, np.full(10, 0.5),
                                0.5 + tau, np.full(10, 0.5))
        self.assertEqual(list(ids[top_k(np.zeros(10), ids)]), [1, 2])
        self.assertAlmostEqual(result['expected_incremental_outcome_probability_per_population_member'], -0.02)
        self.assertAlmostEqual(result['selected_mean_CATE'], -0.1)
        self.assertEqual(result['selected_count'], 2)
        self.assertAlmostEqual(result['oracle_budget_regret'], 0.0)

    def test_REQ05_budget_ties_population_and_permutation_properties(self):
        # Independent Python sorting and scalar sums; no metric implementation
        # is reused to construct expected selections or expected reward.
        for n in (1, 2, 4, 5, 6, 11, 31):
            ids = np.arange(n, 0, -1, dtype=np.int64)
            scores = np.array([float(i % 3) for i in range(n)])
            tau = np.array([((i * 7) % 11 - 5) / 50 for i in range(n)])
            expected = sorted(range(n), key=lambda i: (-float(scores[i]), int(ids[i])))[:math.ceil(0.2 * n)]
            self.assertEqual(list(top_k(scores, ids)), expected)
            m = policy_metrics(scores, ids, np.full(n, 0.5), 0.5 + tau, np.full(n, 0.5))
            wanted = sum(float(tau[i]) for i in expected) / n
            self.assertAlmostEqual(m['expected_incremental_outcome_probability_per_population_member'], wanted)
            self.assertAlmostEqual(m['selected_mean_CATE'] * m['treatment_fraction'], wanted)
            oracle_indices = sorted(range(n), key=lambda i: (-float(tau[i]), int(ids[i])))[:len(expected)]
            oracle = sum(float(tau[i]) for i in oracle_indices) / n
            self.assertAlmostEqual(m['oracle_budget_gain'], oracle)
            self.assertAlmostEqual(m['oracle_budget_regret'], oracle - wanted)
            permutation = np.arange(n - 1, -1, -1)
            other = policy_metrics(scores[permutation], ids[permutation], np.full(n, 0.5),
                                   (0.5 + tau)[permutation], np.full(n, 0.5))
            self.assertAlmostEqual(other['expected_incremental_outcome_probability_per_population_member'], wanted)
            self.assertEqual(set(ids[top_k(2 * scores + 7, ids)]), set(ids[expected]))

    def test_REQ05_valid_alternative_oracle_property(self):
        ids = np.arange(1, 12, dtype=np.int64)
        tau = np.linspace(-0.1, 0.1, 11)
        result = policy_metrics(tau.copy(), ids, np.full(11, 0.5),
                                0.5 + tau, np.full(11, 0.5))
        self.assertAlmostEqual(result['oracle_budget_regret'], 0.0)
        self.assertEqual(result['selected_count'], 3)
        # Synthetic unit-test oracle only; never supplied to a real candidate.


def final_assets():
    return load_assets('/tests/private/manifest.json', '/tests/private/final.npz')


def main():
    if sys.argv[1:] == ['--self-test']:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(SemanticControls)
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    if len(sys.argv) != 1:
        raise SystemExit('trusted final entrypoint accepts no data/submission overrides')
    # Harbor mounts its output directory with permissive initial modes. The
    # trusted parent secures that root-owned directory before validating it.
    for directory in (Path('/logs'), Path('/logs/verifier')):
        if directory.is_symlink() or not directory.is_dir() or directory.lstat().st_uid != 0:
            raise SystemExit('REQ-07: root-owned verifier output directory required')
        directory.chmod(0o700)
    logs = trusted_path('/logs/verifier')
    result_path = logs / 'result.json'
    reward_path = logs / 'reward.json'
    # Fresh controller-owned output directory is an assembly precondition.
    # Refuse stale rewards rather than silently reuse or overwrite evidence.
    if result_path.exists() or result_path.is_symlink() or reward_path.exists() or reward_path.is_symlink():
        raise SystemExit('REQ-07: fresh verifier output paths required')
    result = run_engine('/submission', 'final', final_assets)
    with result_path.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, allow_nan=False, sort_keys=True)
        handle.write('\n')
    if result['validity'] != 'valid':
        # Invalid, missing infrastructure and cancellation are not fabricated
        # zero rewards. The detailed machine result carries the null score.
        return 1
    score = result['score']
    if not isinstance(score, (int, float)) or not math.isfinite(score):
        raise SystemExit('REQ-05: nonfinite trusted reward')
    with reward_path.open('x', encoding='utf-8') as handle:
        json.dump({'reward': score}, handle, allow_nan=False)
        handle.write('\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
