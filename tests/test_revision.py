"""Independent finite checks of the generative model, decision rule and scoring."""

from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.answer_parser import INVALID_ANSWER
from src.bayes_posterior import (
    compute_count_log_bfs_and_prior,
    infer_batch_posteriors,
    make_nested_model_config,
    PromptRolloutData,
)
from src.metrics import (
    evaluate_posteriors_against_gold,
    canonical_scores,
    record_brier,
    unbiased_pass_at_k,
)
from src.rewards_baselines import (
    compute_batch_advantages,
    compute_scrl_advantages,
    conditional_advantage,
    batch_weights,
)


def partitions(n, counts=()):
    """Generate all indexed set partitions by order of first appearance."""
    if sum(counts) == n:
        yield counts
    else:
        for j in range(len(counts)):
            yield from partitions(n, counts[:j] + (counts[j] + 1,) + counts[j + 1 :])
        yield from partitions(n, counts + (1,))


def seq_weight(counts, true, choices=None):
    """Prior predictive product for the marked block. No Gamma functions."""
    hits, misses, seen = 0, 0, {}
    weight = 1.0
    for j, n in enumerate(counts):
        for _ in range(n):
            if j == true:
                weight *= (1 + hits) / (2.5 + hits + misses)
                hits += 1
            else:
                weight *= (1.5 + misses) / (2.5 + hits + misses)
                if choices is None:
                    mass = seen[j] - 0.5 if j in seen else 2 + 0.5 * len(seen)
                else:
                    mass = seen.get(j, 0) + 2 / (choices - 1)
                weight *= mass / (2 + misses)
                seen[j] = seen.get(j, 0) + 1
                misses += 1
    return weight


def check_exact():
    cfg = make_nested_model_config("M2", temper_bf=1.0, log_prior_perp=0.0)
    worst, total, finite = 0.0, 0, 0
    for n in range(1, 9):
        z = 0.0
        for counts in partitions(n):
            w = np.array([seq_weight(counts, k) for k in range(len(counts) + 1)])
            z += w.sum()
            _, _, q, u = compute_count_log_bfs_and_prior(np.array(counts), "math", 0, cfg)
            worst = max(worst, float(np.max(abs(w / w.sum() - np.r_[q, u]))))
            total += 1
        assert abs(z - 1) < 1e-11
    for c in range(2, 6):
        for n in range(1, 7):
            for counts in product(range(n + 1), repeat=c):
                if sum(counts) != n:
                    continue
                obs = np.array([x for x in counts if x])
                w = np.array([seq_weight(counts, k, c) for k in range(c)])
                mask = np.array(counts) > 0
                _, _, q, u = compute_count_log_bfs_and_prior(obs, "mcq", c, cfg)
                expected = np.r_[w[mask], w[~mask].sum()] / w.sum()
                worst = max(worst, float(np.max(abs(expected - np.r_[q, u]))))
                if mask.all():
                    assert u == 0.0
                finite += 1
    assert worst < 1e-11
    return total, finite, worst


def prompt(values, ent=None):
    vals = list(values)
    g = len(vals)
    return PromptRolloutData(
        "id",
        "mcq",
        4,
        [""] * g,
        vals,
        np.array(ent if ent is not None else [0.0] * g),
        np.ones(g),
        np.zeros(g),
    )


class Tests(unittest.TestCase):
    def test_enumeration(self):
        n, m, err = check_exact()
        print("Exact checks:", n, "indexed partitions,", m, "MCQ histograms, worst error", err)
        self.assertEqual(n, 5295)

    def test_decision_identity(self):
        rng = np.random.default_rng(149)
        for _ in range(80):
            k = int(rng.integers(1, 9))
            x = np.repeat(np.arange(k), rng.integers(1, 9, k))
            q = rng.dirichlet(np.ones(k + 1))
            s = q[:-1].sum()
            u = q[x] / s
            u -= u.mean()
            y = (x[None, :] == np.arange(k + 1)[:, None]).astype(float)
            y -= y.mean(1, keepdims=True)
            np.testing.assert_allclose(q @ y, s * u, atol=1e-14)
            c = rng.random()

            def risk(g):
                return q @ np.sum((g * u - y) ** 2, axis=1)

            self.assertAlmostEqual(risk(c) - risk(s), (c - s) ** 2 * (u @ u), places=12)

    def test_gate(self):
        rds = [
            prompt(["A", "A", "B", INVALID_ANSWER]),
            prompt("AAABCC"),
            prompt("ABCD"),
            prompt([INVALID_ANSWER] * 3),
            prompt(["A", INVALID_ANSWER]),
        ]
        posts, _ = infer_batch_posteriors(rds, make_nested_model_config("M2"))
        self.assertEqual(posts[2].post_perp, 0.0)

        def adv(rule, labels=None, **kw):
            return compute_batch_advantages(
                "bayes_ttrl", rds, posts, labels, adv_scale=1.0, reinforcement=rule, **kw
            ).advantages

        for rule in ["posterior", "frequency", "unit"]:
            weights = batch_weights(posts, rule)
            learned = adv(rule)
            changed = adv(rule, ["A"] * len(posts))
            for p, x, c, y in zip(posts, learned, weights, changed):
                np.testing.assert_allclose(x, y)
                mask = p.valid_mask
                if mask.sum() == 0:
                    np.testing.assert_allclose(x, -0.1, atol=1e-14)
                    continue
                s = float(p.post_probs.sum())
                q = p.rollout_post_probs * (c / s if s > 0 else 0.0)
                expected = q - float(np.mean(q))
                if np.any(~mask):
                    expected[~mask] = np.minimum(expected[~mask], -0.1)
                np.testing.assert_allclose(x, expected, atol=1e-14)
                if np.any(~mask):
                    self.assertTrue(np.all(x[~mask] <= -0.1 + 1e-12))

        # Proposition 1 corollary: std-division cancels s > 0
        std_post = adv("posterior", ablate_std_div=True)
        std_unit = adv("unit", ablate_std_div=True)
        for a, b in zip(std_post[:3], std_unit[:3]):
            np.testing.assert_allclose(a, b, atol=1e-5)

    def test_evaluation_with_particles(self):
        rds = [prompt("AAABBCDA"), prompt([INVALID_ANSWER] * 8)]
        posts = infer_batch_posteriors(rds, make_nested_model_config("M2"))[0]
        out = evaluate_posteriors_against_gold(
            posts,
            [r.extracted_answers for r in rds],
            ["B", "B"],
            ["mcq", "mcq"],
            [np.repeat(np.arange(4), 2)] * 2,
            4,
        )
        brier = canonical_scores(posts[0].post_probs, 0.0, [False, True, False, False])[0]
        self.assertAlmostEqual(out["brier"], brier / 2)
        self.assertGreater(out["mean_bald_mi"], 0.0)
        self.assertAlmostEqual(out["valid_prompt_fraction"], 0.5)
        self.assertAlmostEqual(out["pass@G"], 0.5)

    def test_scores(self):
        r = dict(
            raw_counts=[5, 3, 2],
            cluster_hits=[False, True, False],
            post_probs=[0.5, 0.25, 0.05],
            post_perp=0.2,
        )
        self.assertAlmostEqual(record_brier(r), 0.5**2 + 0.75**2 + 0.05**2 + 0.2**2)
        self.assertAlmostEqual(record_brier(r, False), 0.5**2 + 0.7**2 + 0.2**2)
        self.assertEqual(record_brier(dict(raw_counts=[])), 0)
        self.assertAlmostEqual(
            canonical_scores([0.2, 0.3, 0.4], 0.1, [True, True, False])[0], 0.25 + 0.16 + 0.01
        )
        self.assertAlmostEqual(canonical_scores([0.2, 0.3], 0.5, [False, False])[0], 0.04 + 0.09 + 0.25)
        self.assertAlmostEqual(unbiased_pass_at_k(4, 1, 2), 0.5)
        with self.assertRaises(ValueError):
            unbiased_pass_at_k(3, 1, 5)

    def test_scrl(self):
        rd = prompt("AAAAAABBCD", [1] * 8 + [3.0, 0.2])
        pr = infer_batch_posteriors([rd], make_nested_model_config("M2"))[0][0]
        r = compute_scrl_advantages(rd, pr, lambda_h=0)[1]
        np.testing.assert_allclose(r, [0.6] * 6 + [0.0, 0.0, -0.025, 0.0], atol=1e-14)

    def test_exact_support_after_quality(self):
        rds = [prompt("AABCDB"), prompt("ABBCD"), prompt("AABBBCCD")]
        posts, _ = infer_batch_posteriors(rds, make_nested_model_config("M4", corr_mode="none"))
        for p in posts:
            self.assertEqual(p.post_perp, 0.0)
            self.assertAlmostEqual(p.post_probs.sum(), 1.0)


if __name__ == "__main__":
    unittest.main()
