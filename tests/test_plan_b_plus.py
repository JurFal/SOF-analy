"""Unit tests for Plan B+ complete-link splitting, rescue merging, and canonicalization."""

import unittest

import numpy as np

from so_dedup.plan_b_plus import (
    canonicalize_cluster_ids,
    compute_boosted_similarity,
    rescue_merge_complete_link,
    split_cluster_complete_link,
)


class PlanBPlusTests(unittest.TestCase):
    def test_split_cluster_enforces_complete_link_and_max_size(self):
        # Two cliques of size 3 (0,1,2) and (3,4,5) linked by one bridge (2,3)=0.70,
        # while cross pairs like (0,3)=0.10 violate threshold 0.60.
        sim = np.eye(6, dtype=np.float32)
        for i, j in [(0, 1), (0, 2), (1, 2)]:
            sim[i, j] = sim[j, i] = 0.85
        for i, j in [(3, 4), (3, 5), (4, 5)]:
            sim[i, j] = sim[j, i] = 0.80
        sim[2, 3] = sim[3, 2] = 0.70

        labels = split_cluster_complete_link(sim, threshold=0.60, max_size=4)
        self.assertEqual(len({labels[0], labels[1], labels[2]}), 1)
        self.assertEqual(len({labels[3], labels[4], labels[5]}), 1)
        self.assertNotEqual(labels[0], labels[3])

        # With max_size=2 on clique (0,1,2), it must stop at size 2 + singleton.
        labels_capped = split_cluster_complete_link(sim[:3, :3], threshold=0.60, max_size=2)
        _, counts = np.unique(labels_capped, return_counts=True)
        self.assertLessEqual(counts.max(), 2)
        self.assertEqual(sorted(counts.tolist()), [1, 2])

    def test_rescue_merge_complete_link_rejects_chain_and_size_overflow(self):
        # 4 singleton clusters 0,1,2,3
        cids = np.array([10, 20, 30, 40], dtype=np.int64)
        # Edges: (0,1)=0.90, (1,2)=0.85, (2,3)=0.82
        mat = np.array([
            [1.0, 0.90, 0.40, 0.20],
            [0.90, 1.0, 0.85, 0.30],
            [0.40, 0.85, 1.0, 0.82],
            [0.20, 0.30, 0.82, 1.0],
        ], dtype=np.float32)
        edge_l = np.array([0, 1, 2], dtype=np.int64)
        edge_r = np.array([1, 2, 3], dtype=np.int64)
        edge_s = np.array([0.90, 0.85, 0.82], dtype=np.float32)

        def pair_fn(a, b):
            return mat[np.ix_(a, b)]

        out, stats = rescue_merge_complete_link(
            cids, edge_l, edge_r, edge_s, pair_fn, threshold=0.75, max_size=3
        )
        # (0,1) merges -> {0,1}; (1,2) blocked because (0,2)=0.40 < 0.75; (2,3) merges -> {2,3}
        self.assertEqual(out[0], out[1])
        self.assertEqual(out[2], out[3])
        self.assertNotEqual(out[0], out[2])
        self.assertEqual(stats["accepted_merges"], 2)
        self.assertEqual(stats["rejected_complete_link"], 1)

    def test_rescue_merge_exact_title_guard(self):
        cids = np.array([1, 2], dtype=np.int64)
        edge_l = np.array([0], dtype=np.int64)
        edge_r = np.array([1], dtype=np.int64)
        edge_s = np.array([0.55], dtype=np.float32)  # below hybrid threshold 0.75
        exact_mask = np.array([True])

        out, stats = rescue_merge_complete_link(
            cids, edge_l, edge_r, edge_s,
            lambda a, b: np.array([[0.55]], dtype=np.float32),
            threshold=0.75, max_size=5,
            exact_title_mask=exact_mask, exact_title_joint_min=0.78,
            joint_matrix_fn=lambda a, b: np.array([[0.82]], dtype=np.float32),
        )
        self.assertEqual(out[0], out[1])
        self.assertEqual(stats["accepted_exact_title_merges"], 1)

    def test_canonicalize_cluster_ids_uses_min_qid(self):
        qids = np.array([500, 100, 300, 200], dtype=np.int64)
        raw = np.array([9, 9, 4, 4], dtype=np.int64)
        canon = canonicalize_cluster_ids(qids, raw)
        np.testing.assert_array_equal(canon, np.array([100, 100, 200, 200], dtype=np.int64))

    def test_compute_boosted_similarity_clamps_to_one(self):
        joint = np.array([[1.0, 0.90], [0.90, 1.0]], dtype=np.float32)
        title = np.array([[1.0, 0.80], [0.80, 1.0]], dtype=np.float32)
        np.testing.assert_allclose(compute_boosted_similarity(joint, title, 0.0), joint)
        boosted = compute_boosted_similarity(joint, title, 0.15)
        np.testing.assert_allclose(boosted, np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float32), atol=1e-6)

    def test_split_cluster_random_matrix_invariants(self):
        rng = np.random.default_rng(42)
        a = rng.uniform(0.5, 0.99, size=(20, 20)).astype(np.float32)
        sim = 0.5 * (a + a.T)
        np.fill_diagonal(sim, 1.0)
        threshold = 0.78
        max_size = 4
        labels = split_cluster_complete_link(sim, threshold=threshold, max_size=max_size)
        for lbl in np.unique(labels):
            idx = np.flatnonzero(labels == lbl)
            self.assertLessEqual(len(idx), max_size)
            if len(idx) >= 2:
                iu, ju = np.triu_indices(len(idx), k=1)
                block = sim[np.ix_(idx, idx)]
                self.assertGreaterEqual(float(block[iu, ju].min()), threshold)

    def test_split_cluster_average_linkage_and_max_size(self):
        # Two dense 3-node cliques with mild cross-similarity -> average-link splits them cleanly,
        # and max_size=2 forces size cap without exceeding threshold invariants.
        sim = np.eye(6, dtype=np.float32)
        for i, j in [(0, 1), (0, 2), (1, 2)]:
            sim[i, j] = sim[j, i] = 0.88
        for i, j in [(3, 4), (3, 5), (4, 5)]:
            sim[i, j] = sim[j, i] = 0.86
        sim[:3, 3:] = 0.65
        sim[3:, :3] = 0.65

        labels = split_cluster_complete_link(sim, threshold=0.80, max_size=4, linkage_method="average")
        self.assertEqual(len({labels[0], labels[1], labels[2]}), 1)
        self.assertEqual(len({labels[3], labels[4], labels[5]}), 1)
        self.assertNotEqual(labels[0], labels[3])

        capped = split_cluster_complete_link(sim[:3, :3], threshold=0.80, max_size=2, linkage_method="average")
        _, counts = np.unique(capped, return_counts=True)
        self.assertLessEqual(counts.max(), 2)
        self.assertEqual(sorted(counts.tolist()), [1, 2])

    def test_rescue_merge_decoupled_cohesion_guards(self):
        # Cluster {0,1} should accept node 2 (edge (1,2)=0.92, (0,2)=0.79 -> mean=0.855 >= 0.84, min=0.79 >= 0.76)
        # while rejecting node 3 (edge (1,3)=0.91, (0,3)=0.70 -> min=0.70 < 0.76).
        cids = np.array([10, 10, 20, 30], dtype=np.int64)
        mat = np.array([
            [1.0, 0.90, 0.79, 0.70],
            [0.90, 1.0, 0.92, 0.91],
            [0.79, 0.92, 1.0, 0.50],
            [0.70, 0.91, 0.50, 1.0],
        ], dtype=np.float32)
        edge_l = np.array([1, 1], dtype=np.int64)
        edge_r = np.array([2, 3], dtype=np.int64)
        edge_s = np.array([0.92, 0.91], dtype=np.float32)

        out, stats = rescue_merge_complete_link(
            cids,
            edge_l,
            edge_r,
            edge_s,
            lambda a, b: mat[np.ix_(a, b)],
            threshold=0.90,
            max_size=10,
            tau_mean=0.84,
            tau_min=0.76,
        )
        self.assertEqual(out[0], out[2])
        self.assertEqual(out[1], out[2])
        self.assertNotEqual(out[0], out[3])
        self.assertEqual(stats["accepted_merges"], 1)
        self.assertEqual(stats["rejected_complete_link"], 1)


if __name__ == "__main__":
    unittest.main()
