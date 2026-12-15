"""Unit tests for stratified LLM evaluation utilities and statistical estimators."""

import unittest

import numpy as np

from evaluation.llm_cluster_eval import (
    approx_f1,
    clean_for_llm,
    post_stratified_estimate,
    wilson_ci,
)


class LlmClusterEvalTests(unittest.TestCase):
    def test_clean_for_llm_strips_duplicate_banners(self):
        html = (
            '<div class="duplicate-banner"><p>Possible Duplicate: '
            '<a href="/questions/123">How to join tables?</a></p></div>'
            '<blockquote><p>This question already has an answer here: Foo (2 answers)</p></blockquote>'
            '<p>I want to run <code>SELECT * FROM users</code> without duplicates.</p>'
        )
        cleaned = clean_for_llm(html)
        self.assertNotIn("Possible Duplicate", cleaned)
        self.assertNotIn("already has an answer here", cleaned)
        self.assertIn("SELECT * FROM users", cleaned)

    def test_clean_for_llm_truncates_head_and_tail(self):
        html = "<p>" + ("A" * 2800) + ("Z" * 1000) + "</p>"
        cleaned = clean_for_llm(html, max_chars=500)
        self.assertLessEqual(len(cleaned), 500)
        self.assertIn(" ... ", cleaned)
        self.assertTrue(cleaned.startswith("AAAA"))
        self.assertTrue(cleaned.endswith("ZZZZ"))

    def test_wilson_ci_bounds(self):
        lo, hi = wilson_ci(24, 30)
        self.assertAlmostEqual(lo, 0.626943, places=5)
        self.assertAlmostEqual(hi, 0.904949, places=5)
        self.assertEqual(wilson_ci(0, 0), (0.0, 0.0))

    def test_post_stratified_estimate_and_se(self):
        counts = {
            "size_2_5": (45, 50),
            "size_6_20": (40, 50),
            "size_21_99": (30, 50),
            "size_100_plus": (10, 50),
        }
        weights = {
            "size_2_5": 100.0,
            "size_6_20": 200.0,
            "size_21_99": 200.0,
            "size_100_plus": 500.0,
        }
        res = post_stratified_estimate(counts, weights)
        expected = 0.1 * 0.9 + 0.2 * 0.8 + 0.2 * 0.6 + 0.5 * 0.2
        self.assertAlmostEqual(res["estimate"], expected, places=9)
        expected_var = (
            (0.1 ** 2) * (0.9 * 0.1 / 49)
            + (0.2 ** 2) * (0.8 * 0.2 / 49)
            + (0.2 ** 2) * (0.6 * 0.4 / 49)
            + (0.5 ** 2) * (0.2 * 0.8 / 49)
        )
        self.assertAlmostEqual(res["se"], expected_var ** 0.5, places=9)
        self.assertAlmostEqual(approx_f1(0.8, 0.16849364791288565), 0.2783599, places=5)

    def test_post_stratified_estimate_with_three_active_strata(self):
        counts = {
            "size_2_5": (60, 67),
            "size_6_20": (50, 67),
            "size_21_99": (40, 66),
        }
        weights = {
            "size_2_5": 200.0,
            "size_6_20": 500.0,
            "size_21_99": 300.0,
        }
        res = post_stratified_estimate(counts, weights)
        expected = 0.2 * (60 / 67) + 0.5 * (50 / 67) + 0.3 * (40 / 66)
        self.assertAlmostEqual(res["estimate"], expected, places=9)
        self.assertEqual(set(res["weights"].keys()), {"size_2_5", "size_6_20", "size_21_99"})

    def test_weighted_cluster_pair_sampling_uniformity(self):
        # 2 clusters: cluster A has size 2 (1 pair), cluster B has size 4 (6 pairs).
        # Sampling a cluster proportional to s*(s-1)/2 then 1 pair inside it uniformly
        # must assign 1/7 probability to each of the 7 unordered pairs.
        clusters = [(1, [10, 11]), (2, [20, 21, 22, 23])]
        weights = np.array([len(m) * (len(m) - 1) / 2.0 for _, m in clusters])
        probs = weights / weights.sum()
        rng = np.random.default_rng(42)
        pair_counts = {}
        trials = 14000
        chosen_clusters = rng.choice(len(clusters), size=trials, replace=True, p=probs)
        for idx in chosen_clusters:
            members = clusters[int(idx)][1]
            i, j = rng.choice(len(members), size=2, replace=False)
            pair = tuple(sorted((members[int(i)], members[int(j)])))
            pair_counts[pair] = pair_counts.get(pair, 0) + 1
        self.assertEqual(len(pair_counts), 7)
        for cnt in pair_counts.values():
            self.assertGreater(cnt, 1750)
            self.assertLess(cnt, 2250)


if __name__ == "__main__":
    unittest.main()
