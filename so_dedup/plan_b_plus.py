"""Plan B+ hybrid complete-link decomposition and Spark rescue merging."""

import argparse
from collections import defaultdict
import csv
import gzip
import heapq
import json
from pathlib import Path
import time

import numpy as np


def split_cluster_complete_link(
    sim_matrix: np.ndarray,
    threshold: float,
    max_size: int,
    linkage_method: str = "complete",
) -> np.ndarray:
    """Partition one cluster into size-bounded hierarchical sub-clusters ('complete' or 'average')."""
    if linkage_method not in ("complete", "average"):
        raise ValueError(f"Unsupported linkage_method: {linkage_method}")
    n = sim_matrix.shape[0]
    if n <= 1:
        return np.zeros(n, dtype=np.int64)
    if sim_matrix.shape != (n, n):
        raise ValueError("sim_matrix must be square")

    iu, ju = np.triu_indices(n, k=1)
    vals = sim_matrix[iu, ju].astype(np.float64)
    if not np.any(vals >= threshold):
        return np.arange(n, dtype=np.int64)

    try:
        from scipy.cluster.hierarchy import linkage
    except ImportError:
        linkage = None

    if linkage is not None:
        if linkage_method == "complete":
            # Forbidden edges (< threshold) get distance 2.0 so complete-link distance <= 1.0 iff all pairs >= threshold.
            dist = np.where(vals >= threshold, np.clip(1.0 - vals, 0.0, 1.0), 2.0)
            z = linkage(dist, method="complete")
            cut_dist = 1.5
        else:
            dist = np.clip(1.0 - vals, 0.0, 1.0)
            z = linkage(dist, method="average")
            cut_dist = 1.0 - float(threshold) + 1e-9

        raw_groups = np.empty(n, dtype=np.int64)
        gid = 0
        stack = [2 * n - 2]
        while stack:
            node = stack.pop()
            if node < n:
                raw_groups[node] = gid
                gid += 1
                continue
            row = z[node - n]
            if row[2] <= cut_dist and int(row[3]) <= max_size:
                leaf_stack = [int(row[0]), int(row[1])]
                while leaf_stack:
                    cur = leaf_stack.pop()
                    if cur < n:
                        raw_groups[cur] = gid
                    else:
                        crow = z[cur - n]
                        leaf_stack.append(int(crow[0]))
                        leaf_stack.append(int(crow[1]))
                gid += 1
            else:
                stack.append(int(row[1]))
                stack.append(int(row[0]))

        remap = {}
        labels = np.empty(n, dtype=np.int64)
        for i in range(n):
            g = int(raw_groups[i])
            if g not in remap:
                remap[g] = len(remap)
            labels[i] = remap[g]
        return labels

    if linkage_method == "average":
        clusters = [[i] for i in range(n)]
        while len(clusters) > 1:
            best_mean = -1.0
            best_pair = None
            for i in range(len(clusters)):
                ci = clusters[i]
                for j in range(i + 1, len(clusters)):
                    cj = clusters[j]
                    if len(ci) + len(cj) > max_size:
                        continue
                    mean_val = float(sim_matrix[np.ix_(ci, cj)].mean())
                    if mean_val >= threshold and mean_val > best_mean:
                        best_mean = mean_val
                        best_pair = (i, j)
            if best_pair is None:
                break
            bi, bj = best_pair
            clusters[bi].extend(clusters[bj])
            clusters.pop(bj)
        group_id = np.empty(n, dtype=np.int64)
        for gid, cl in enumerate(clusters):
            for node in cl:
                group_id[node] = gid
        remap = {}
        labels = np.empty(n, dtype=np.int64)
        for i in range(n):
            g = int(group_id[i])
            if g not in remap:
                remap[g] = len(remap)
            labels[i] = remap[g]
        return labels

    mask = vals >= threshold
    cand_u = iu[mask]
    cand_v = ju[mask]
    cand_s = vals[mask]
    order = np.lexsort((cand_v, cand_u, -cand_s))

    parents = list(range(n))
    members = [[i] for i in range(n)]
    dead_pairs = set()

    def find(x: int) -> int:
        while parents[x] != x:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x

    heap = [(-float(cand_s[idx]), int(cand_u[idx]), int(cand_v[idx])) for idx in order]
    heapq.heapify(heap)

    while heap:
        _, u, v = heapq.heappop(heap)
        ru, rv = find(u), find(v)
        if ru == rv:
            continue
        if ru > rv:
            ru, rv = rv, ru
        if (ru, rv) in dead_pairs:
            continue
        if len(members[ru]) + len(members[rv]) > max_size:
            dead_pairs.add((ru, rv))
            continue

        sub_min = float(sim_matrix[np.ix_(members[ru], members[rv])].min())
        if sub_min >= threshold:
            members[ru].extend(members[rv])
            members[rv] = []
            parents[rv] = ru
        else:
            dead_pairs.add((ru, rv))

    root_to_label = {}
    labels = np.empty(n, dtype=np.int64)
    for i in range(n):
        r = find(i)
        if r not in root_to_label:
            root_to_label[r] = len(root_to_label)
        labels[i] = root_to_label[r]
    return labels


def compute_boosted_similarity(
    joint_sim: np.ndarray,
    title_sim: np.ndarray,
    alpha_title: float,
) -> np.ndarray:
    """Compute bounded title-boosted similarity min(1.0, joint + alpha_title * title)."""
    j32 = np.asarray(joint_sim, dtype=np.float32)
    if alpha_title == 0.0:
        return j32
    t32 = np.asarray(title_sim, dtype=np.float32)
    return np.minimum(np.float32(1.0), j32 + np.float32(alpha_title) * t32)


def rescue_merge_complete_link(
    cluster_ids: np.ndarray,
    edge_left: np.ndarray,
    edge_right: np.ndarray,
    edge_scores: np.ndarray,
    pair_matrix_fn,
    threshold: float,
    max_size: int,
    *,
    tau_mean: float | None = None,
    tau_min: float | None = None,
    exact_title_mask: np.ndarray | None = None,
    exact_title_joint_min: float = 0.78,
    joint_matrix_fn=None,
) -> tuple[np.ndarray, dict]:
    """Merge cross-cluster rescue edges under size-bounded cohesion guards."""
    eff_mean = threshold if tau_mean is None else tau_mean
    eff_min = threshold if tau_min is None else tau_min
    if exact_title_mask is None:
        exact_title_mask = np.zeros(len(edge_scores), dtype=bool)

    diff = cluster_ids[edge_left] != cluster_ids[edge_right]
    eligible = np.flatnonzero(diff & ((edge_scores >= threshold) | exact_title_mask))
    order = eligible[np.lexsort((edge_right[eligible], edge_left[eligible], -edge_scores[eligible]))]

    stats = {
        "total_edges_input": int(len(edge_scores)),
        "eligible_edges": int(len(order)),
        "accepted_merges": 0,
        "accepted_exact_title_merges": 0,
        "rejected_same_cluster": 0,
        "rejected_max_size": 0,
        "rejected_complete_link": 0,
        "extra_pairs_evaluated": 0,
    }
    if not len(order):
        return cluster_ids.copy(), stats

    _, dense_cids = np.unique(cluster_ids, return_inverse=True)
    touched_nodes = np.unique(np.concatenate([edge_left[order], edge_right[order]]))
    touched_cids = np.unique(dense_cids[touched_nodes])
    cid_to_local = {int(c): i for i, c in enumerate(touched_cids.tolist())}
    members_map = [[] for _ in range(len(touched_cids))]
    touched_mask = np.isin(dense_cids, touched_cids)
    for node_idx in np.flatnonzero(touched_mask).tolist():
        members_map[cid_to_local[int(dense_cids[node_idx])]].append(node_idx)

    parents = list(range(len(touched_cids)))

    def find(x: int) -> int:
        while parents[x] != x:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x

    dead_pairs = set()

    for idx in order.tolist():
        u = int(edge_left[idx])
        v = int(edge_right[idx])
        ru = find(cid_to_local[int(dense_cids[u])])
        rv = find(cid_to_local[int(dense_cids[v])])
        if ru == rv:
            stats["rejected_same_cluster"] += 1
            continue
        if ru > rv:
            ru, rv = rv, ru
        if (ru, rv) in dead_pairs:
            stats["rejected_complete_link"] += 1
            continue

        mem_u = members_map[ru]
        mem_v = members_map[rv]
        if len(mem_u) + len(mem_v) > max_size:
            stats["rejected_max_size"] += 1
            dead_pairs.add((ru, rv))
            continue

        arr_u = np.asarray(mem_u, dtype=np.int64)
        arr_v = np.asarray(mem_v, dtype=np.int64)
        stats["extra_pairs_evaluated"] += len(arr_u) * len(arr_v)

        is_exact = bool(exact_title_mask[idx])
        approved = False
        if float(edge_scores[idx]) >= threshold:
            if len(arr_u) == 1 and len(arr_v) == 1:
                approved = True
            else:
                sub_sim = pair_matrix_fn(arr_u, arr_v)
                if sub_sim is not None and float(sub_sim.mean()) >= eff_mean and float(sub_sim.min()) >= eff_min:
                    approved = True
        if not approved and is_exact and joint_matrix_fn is not None:
            j_sim = joint_matrix_fn(arr_u, arr_v)
            if len(arr_u) == 1 and len(arr_v) == 1:
                if float(j_sim.mean()) >= exact_title_joint_min:
                    approved = True
                    stats["accepted_exact_title_merges"] += 1
            elif float(j_sim.mean()) >= exact_title_joint_min and float(j_sim.min()) >= eff_min:
                approved = True
                stats["accepted_exact_title_merges"] += 1

        if approved:
            members_map[ru].extend(members_map[rv])
            members_map[rv] = []
            parents[rv] = ru
            stats["accepted_merges"] += 1
        else:
            dead_pairs.add((ru, rv))
            stats["rejected_complete_link"] += 1

    out_cids = dense_cids.copy()
    for local_id, root_local in enumerate(parents):
        final_root = find(local_id)
        if final_root != local_id:
            # Map merged clusters to the dense_cid of the winning root
            pass
    root_dense = [int(touched_cids[find(i)]) for i in range(len(touched_cids))]
    for node_idx in np.flatnonzero(touched_mask).tolist():
        out_cids[node_idx] = root_dense[cid_to_local[int(dense_cids[node_idx])]]
    return out_cids, stats


def canonicalize_cluster_ids(qids: np.ndarray, raw_labels: np.ndarray) -> np.ndarray:
    """Map arbitrary cluster labels to the minimum question_id in each cluster."""
    order = np.argsort(qids, kind="mergesort")
    sorted_labels = raw_labels[order]
    sorted_qids = qids[order]
    min_qid = {}
    for qid, lbl in zip(sorted_qids.tolist(), sorted_labels.tolist()):
        if lbl not in min_qid:
            min_qid[lbl] = qid
    return np.asarray([min_qid[int(lbl)] for lbl in raw_labels], dtype=np.int64)


def _normalize_csr(mat):
    import scipy.sparse as sp

    norms = np.sqrt(mat.multiply(mat).sum(axis=1)).A1
    max_dev = float(np.max(np.abs(norms[norms > 0] - 1.0))) if np.any(norms > 0) else 0.0
    if max_dev < 1e-4:
        return mat
    inv = np.zeros_like(norms, dtype=np.float32)
    nz = norms > 0
    inv[nz] = 1.0 / norms[nz]
    return sp.diags(inv, format="csr") @ mat


class HybridCorpusScorer:
    """Memory-safe hybrid scorer backed by precomputed joint, title, and body matrices."""

    def __init__(self, index_dir: Path, load_body: bool = False):
        import scipy.sparse as sp

        self.ids = np.load(index_dir / "ids.npy")
        if len(self.ids) < 2 or np.any(self.ids[:-1] >= self.ids[1:]):
            raise ValueError("ids.npy must be strictly ascending")
        self.joint = np.load(index_dir / "joint" / "joint.npy", mmap_mode="r")
        if self.joint.shape[0] != len(self.ids):
            raise ValueError("joint.npy row count mismatch")
        self.title = _normalize_csr(sp.load_npz(index_dir / "title.npz").tocsr())
        self.body = _normalize_csr(sp.load_npz(index_dir / "body.npz").tocsr()) if load_body else None

    def qids_to_idx(self, qids: np.ndarray) -> np.ndarray:
        pos = np.searchsorted(self.ids, qids)
        if np.any(pos >= len(self.ids)) or not np.array_equal(self.ids[pos], qids):
            raise ValueError("Question ID not found in ids.npy")
        return pos.astype(np.int64)

    def block_joint_title(self, indices: np.ndarray):
        """Return (joint_mat, title_mat) dense symmetric matrices for one cluster."""
        j = np.asarray(self.joint[indices], dtype=np.float32)
        j_sim = np.clip(j @ j.T, 0.0, 1.0)
        t = self.title[indices]
        t_sim = (t @ t.T).toarray().astype(np.float32, copy=False)
        return j_sim, t_sim

    def block_components(self, indices: np.ndarray):
        """Return (joint_mat, title_mat, body_mat) dense symmetric matrices for one cluster."""
        if self.body is None:
            raise ValueError("HybridCorpusScorer initialized with load_body=False")
        j_sim, t_sim = self.block_joint_title(indices)
        b = self.body[indices]
        b_sim = (b @ b.T).toarray()
        return j_sim, t_sim, b_sim

    def cross_block_joint(self, left_idx: np.ndarray, right_idx: np.ndarray) -> np.ndarray:
        jl = np.asarray(self.joint[left_idx], dtype=np.float32)
        jr = np.asarray(self.joint[right_idx], dtype=np.float32)
        return np.clip(jl @ jr.T, 0.0, 1.0)

    def make_touched_joint_fn(self, node_indices: np.ndarray):
        """Preload joint vectors for touched nodes into RAM for fast cross-cluster matrix checks."""
        pos_map = np.full(len(self.ids), -1, dtype=np.int32)
        if len(node_indices):
            uniq = np.unique(node_indices.astype(np.int64, copy=False))
            pos_map[uniq] = np.arange(len(uniq), dtype=np.int32)
            ram_joint = np.asarray(self.joint[uniq], dtype=np.float32)
        else:
            ram_joint = np.zeros((0, self.joint.shape[1]), dtype=np.float32)

        def cross_joint(left_idx: np.ndarray, right_idx: np.ndarray) -> np.ndarray:
            pl = pos_map[left_idx]
            pr = pos_map[right_idx]
            if np.any(pl < 0) or np.any(pr < 0):
                return self.cross_block_joint(left_idx, right_idx)
            return np.clip(ram_joint[pl] @ ram_joint[pr].T, 0.0, 1.0)

        return cross_joint

    def cross_block_boosted(
        self,
        left_idx: np.ndarray,
        right_idx: np.ndarray,
        alpha_title: float,
        threshold: float | None = None,
    ) -> np.ndarray | None:
        """Compute cross-cluster min(1, joint + alpha_title * title) matrix with upper-bound pruning."""
        j_sim = self.cross_block_joint(left_idx, right_idx)
        if threshold is not None and float(np.minimum(1.0, j_sim + alpha_title).min()) < threshold:
            return None
        if alpha_title == 0.0:
            return j_sim
        t_sim = (self.title[left_idx] @ self.title[right_idx].T).toarray().astype(np.float32, copy=False)
        return compute_boosted_similarity(j_sim, t_sim, alpha_title)

    def cross_block_hybrid(
        self,
        left_idx: np.ndarray,
        right_idx: np.ndarray,
        weights: tuple[float, float, float],
        threshold: float | None = None,
    ) -> np.ndarray | None:
        if self.body is None:
            raise ValueError("HybridCorpusScorer initialized with load_body=False")
        wj, wt, wb = weights
        j_sim = self.cross_block_joint(left_idx, right_idx)
        if threshold is not None and float((wj * j_sim + wt + wb).min()) < threshold:
            return None
        t_sim = (self.title[left_idx] @ self.title[right_idx].T).toarray()
        if threshold is not None and float((wj * j_sim + wt * t_sim + wb).min()) < threshold:
            return None
        b_sim = (self.body[left_idx] @ self.body[right_idx].T).toarray()
        return wj * j_sim + wt * t_sim + wb * b_sim

    def pair_components_batched(self, left_idx: np.ndarray, right_idx: np.ndarray, batch_size: int = 50000):
        n = len(left_idx)
        j_scores = np.empty(n, dtype=np.float32)
        t_scores = np.empty(n, dtype=np.float32)
        b_scores = np.zeros(n, dtype=np.float32)
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            li = left_idx[start:end]
            ri = right_idx[start:end]
            jl = np.asarray(self.joint[li], dtype=np.float32)
            jr = np.asarray(self.joint[ri], dtype=np.float32)
            j_scores[start:end] = np.clip(np.einsum("ij,ij->i", jl, jr), 0.0, 1.0)
            t_scores[start:end] = np.asarray(self.title[li].multiply(self.title[ri]).sum(axis=1)).ravel()
            if self.body is not None:
                b_scores[start:end] = np.asarray(self.body[li].multiply(self.body[ri]).sum(axis=1)).ravel()
        return j_scores, t_scores, b_scores


def load_plan_b_clusters(path: Path, expected_ids: np.ndarray) -> np.ndarray:
    qids = []
    cids = []
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            qids.append(int(row["question_id"]))
            cids.append(int(row["cluster_id"]))
    q_arr = np.asarray(qids, dtype=np.int64)
    c_arr = np.asarray(cids, dtype=np.int64)
    if len(q_arr) != len(expected_ids):
        raise ValueError(f"Expected {len(expected_ids)} rows in {path}, got {len(q_arr)}")
    order = np.argsort(q_arr)
    q_arr = q_arr[order]
    c_arr = c_arr[order]
    if not np.array_equal(q_arr, expected_ids):
        raise ValueError("Plan B question IDs do not match ids.npy")
    return c_arr


def load_rescue_edges(scorer: HybridCorpusScorer, index_dir: Path, spark_rescue_path: Path):
    """Combine .214 precomputed candidate_edges.npy with Spark lexical/error-code rescue CSV."""
    cand_edges = np.load(index_dir / "clusters_joint_v4" / "candidate_edges.npy")
    bge_l = cand_edges["a"].astype(np.int64)
    bge_r = cand_edges["b"].astype(np.int64)
    # Ensure canonical u < v
    swap = bge_l > bge_r
    if np.any(swap):
        bge_l_c = np.where(swap, bge_r, bge_l)
        bge_r_c = np.where(swap, bge_l, bge_r)
        bge_l, bge_r = bge_l_c, bge_r_c

    spark_q_l, spark_q_r, exact_flags = [], [], []
    opener = gzip.open if spark_rescue_path.suffix == ".gz" else open
    with opener(spark_rescue_path, "rt", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            a, b = int(row["left_id"]), int(row["right_id"])
            if a > b:
                a, b = b, a
            spark_q_l.append(a)
            spark_q_r.append(b)
            exact_flags.append(int(row["exact_title"]) == 1)
    sp_l = scorer.qids_to_idx(np.asarray(spark_q_l, dtype=np.int64))
    sp_r = scorer.qids_to_idx(np.asarray(spark_q_r, dtype=np.int64))
    sp_exact = np.asarray(exact_flags, dtype=bool)

    n = len(scorer.ids)
    bge_codes = bge_l * n + bge_r
    sp_codes = sp_l * n + sp_r
    all_codes = np.concatenate([bge_codes, sp_codes])
    all_exact = np.concatenate([np.zeros(len(bge_codes), dtype=bool), sp_exact])

    order = np.argsort(all_codes)
    sorted_codes = all_codes[order]
    sorted_exact = all_exact[order]

    # Deduplicate keeping exact=True if any source had exact=True
    unique_codes, first_pos = np.unique(sorted_codes, return_index=True)
    unique_exact = np.maximum.reduceat(sorted_exact.astype(np.int8), first_pos).astype(bool)

    left_idx = (unique_codes // n).astype(np.int64)
    right_idx = (unique_codes % n).astype(np.int64)
    j_s, t_s, b_s = scorer.pair_components_batched(left_idx, right_idx)
    return {
        "left_idx": left_idx,
        "right_idx": right_idx,
        "exact_title": unique_exact,
        "joint_scores": j_s,
        "title_scores": t_s,
        "body_scores": b_s,
        "bge_edges_count": int(len(bge_codes)),
        "spark_edges_count": int(len(sp_codes)),
        "union_edges_count": int(len(unique_codes)),
    }


def precompute_split_blocks(scorer: HybridCorpusScorer, base_cids: np.ndarray, split_min_size: int):
    """Precompute dense joint and title similarity components for every Plan B cluster with size >= split_min_size."""
    _, inv, counts = np.unique(base_cids, return_inverse=True, return_counts=True)
    big_cids = np.flatnonzero(counts >= split_min_size)
    big_mask = np.isin(inv, big_cids)
    # Group indices by cluster
    big_positions = np.flatnonzero(big_mask)
    order = np.argsort(inv[big_positions], kind="mergesort")
    sorted_pos = big_positions[order]
    sorted_inv = inv[sorted_pos]
    _, split_starts = np.unique(sorted_inv, return_index=True)
    blocks = []
    for idx in range(len(split_starts)):
        s = split_starts[idx]
        e = split_starts[idx + 1] if idx + 1 < len(split_starts) else len(sorted_pos)
        members = sorted_pos[s:e]
        j_sim, t_sim = scorer.block_joint_title(members)
        blocks.append((members, j_sim, t_sim))
    return blocks, big_mask


def run_stage1_split(
    base_cids: np.ndarray,
    blocks: list,
    alpha_title: float,
    tau_split: float,
    max_split_size: int,
    linkage_method: str = "average",
) -> tuple[np.ndarray, dict]:
    out = base_cids.copy()
    next_id = int(base_cids.max()) + 1
    subclusters_created = 0
    for members, j_sim, t_sim in blocks:
        sim = compute_boosted_similarity(j_sim, t_sim, alpha_title)
        labels = split_cluster_complete_link(sim, tau_split, max_split_size, linkage_method=linkage_method)
        n_sub = int(labels.max()) + 1
        subclusters_created += n_sub
        out[members] = next_id + labels
        next_id += n_sub
    return out, {
        "split_clusters_input": len(blocks),
        "subclusters_created": subclusters_created,
    }


def cluster_summary(cids: np.ndarray) -> dict:
    _, counts = np.unique(cids, return_counts=True)
    return {
        "total_clusters": int(len(counts)),
        "multi_question_clusters": int((counts >= 2).sum()),
        "largest_cluster": int(counts.max()),
        "clusters_ge_100": int((counts >= 100).sum()),
        "clusters_21_99": int(((counts >= 21) & (counts <= 99)).sum()),
        "within_cluster_pairs": int((counts.astype(np.int64) * (counts.astype(np.int64) - 1) // 2).sum()),
    }


def load_dev_pairs(scorer: HybridCorpusScorer, dev_csv: Path) -> tuple[np.ndarray, np.ndarray]:
    l_qids, r_qids = [], []
    with dev_csv.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            l_qids.append(int(row["left_id"]))
            r_qids.append(int(row["right_id"]))
    return (
        scorer.qids_to_idx(np.asarray(l_qids, dtype=np.int64)),
        scorer.qids_to_idx(np.asarray(r_qids, dtype=np.int64)),
    )


def eval_dev_hits(cids: np.ndarray, dev_l: np.ndarray, dev_r: np.ndarray) -> int:
    return int((cids[dev_l] == cids[dev_r]).sum())


def cmd_sweep(args):
    t0 = time.monotonic()
    scorer = HybridCorpusScorer(args.index_dir)
    base_cids = load_plan_b_clusters(args.plan_b, scorer.ids)
    dev_l, dev_r = load_dev_pairs(scorer, args.dev_csv)
    base_dev_hits = eval_dev_hits(base_cids, dev_l, dev_r)
    print(f"[{time.monotonic() - t0:.1f}s] Baseline dev hits: {base_dev_hits}/{len(dev_l)}", flush=True)

    edges = load_rescue_edges(scorer, args.index_dir, args.spark_rescue)
    print(f"[{time.monotonic() - t0:.1f}s] Loaded {edges['union_edges_count']} union rescue edges "
          f"(bge={edges['bge_edges_count']}, spark={edges['spark_edges_count']})", flush=True)

    blocks, _ = precompute_split_blocks(scorer, base_cids, args.split_min_size)
    print(f"[{time.monotonic() - t0:.1f}s] Precomputed {len(blocks)} oversized cluster blocks (size >= {args.split_min_size})", flush=True)

    linkage_method = "average"
    alpha_title = 0.0
    max_split_sizes = [30, 40]
    split_taus = [0.80, 0.83, 0.86]
    rescue_configs = [
        (0.92, 0.86, 0.78),
        (0.90, 0.86, 0.78),
        (0.90, 0.84, 0.76),
        (0.88, 0.85, 0.78),
    ]

    edge_scores = compute_boosted_similarity(edges["joint_scores"], edges["title_scores"], alpha_title)
    exact_mask_eligible = edges["exact_title"] & (edges["joint_scores"] >= args.exact_title_joint_min)
    min_tr = min(te for te, _, _ in rescue_configs)
    touched_mask = (edge_scores >= min_tr) | exact_mask_eligible
    touched_idx = np.unique(
        np.concatenate([edges["left_idx"][touched_mask], edges["right_idx"][touched_mask]])
    )
    touched_joint_fn = scorer.make_touched_joint_fn(touched_idx)
    print(f"[{time.monotonic() - t0:.1f}s] Cached {len(touched_idx)} touched vectors for rescue sweep", flush=True)

    records = []
    for max_sz in max_split_sizes:
        for tau_s in split_taus:
            s1_cids, s1_stats = run_stage1_split(
                base_cids, blocks, alpha_title, tau_s, max_sz, linkage_method=linkage_method
            )
            s1_summary = cluster_summary(s1_cids)
            s1_dev_hits = eval_dev_hits(s1_cids, dev_l, dev_r)

            for tau_edge, tau_mean, tau_min in rescue_configs:
                final_cids, r_stats = rescue_merge_complete_link(
                    s1_cids,
                    edges["left_idx"],
                    edges["right_idx"],
                    edge_scores,
                    touched_joint_fn,
                    tau_edge,
                    args.max_rescue_size,
                    tau_mean=tau_mean,
                    tau_min=tau_min,
                    exact_title_mask=exact_mask_eligible,
                    exact_title_joint_min=args.exact_title_joint_min,
                    joint_matrix_fn=touched_joint_fn,
                )
                summary = cluster_summary(final_cids)
                dev_hits = eval_dev_hits(final_cids, dev_l, dev_r)
                rescued_hits = dev_hits - s1_dev_hits
                stage2_extra_pairs = summary["within_cluster_pairs"] - s1_summary["within_cluster_pairs"]
                rec = {
                    "linkage_method": linkage_method,
                    "alpha_title": alpha_title,
                    "split_min_size": args.split_min_size,
                    "max_split_size": max_sz,
                    "tau_split": tau_s,
                    "tau_edge": tau_edge,
                    "tau_mean": tau_mean,
                    "tau_min": tau_min,
                    "max_rescue_size": args.max_rescue_size,
                    "exact_title_joint_min": args.exact_title_joint_min,
                    "stage1_dev_hits": s1_dev_hits,
                    "stage2_rescued_dev_hits": rescued_hits,
                    "stage2_extra_pairs": stage2_extra_pairs,
                    "dev_hits": dev_hits,
                    "dev_total": len(dev_l),
                    "dev_recall": dev_hits / len(dev_l),
                    "delta_vs_plan_b_hits": dev_hits - base_dev_hits,
                    "stage1_stats": s1_stats,
                    "stage1_summary": s1_summary,
                    "rescue_stats": r_stats,
                    "final_summary": summary,
                }
                records.append(rec)
                print(
                    f"avg max={max_sz} ts={tau_s:.2f} R(te={tau_edge:.2f},tm={tau_mean:.2f},min={tau_min:.2f}) -> "
                    f"dev={dev_hits}/{len(dev_l)} ({dev_hits/len(dev_l):.2%}, s1={s1_dev_hits}, +{rescued_hits}), "
                    f"max_c={summary['largest_cluster']}, pairs={summary['within_cluster_pairs']:,} (+{stage2_extra_pairs:,})",
                    flush=True,
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "elapsed_seconds": round(time.monotonic() - t0, 3),
                "baseline_dev_hits": base_dev_hits,
                "dev_total": len(dev_l),
                "records": records,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def cmd_build(args):
    t0 = time.monotonic()
    scorer = HybridCorpusScorer(args.index_dir)
    base_cids = load_plan_b_clusters(args.plan_b, scorer.ids)

    blocks, _ = precompute_split_blocks(scorer, base_cids, args.split_min_size)
    s1_cids, s1_stats = run_stage1_split(
        base_cids,
        blocks,
        args.alpha_title,
        args.tau_split,
        args.max_split_size,
        linkage_method=args.linkage,
    )
    s1_summary = cluster_summary(s1_cids)

    edges = load_rescue_edges(scorer, args.index_dir, args.spark_rescue)
    edge_scores = compute_boosted_similarity(edges["joint_scores"], edges["title_scores"], args.alpha_title)
    exact_mask_eligible = edges["exact_title"] & (edges["joint_scores"] >= args.exact_title_joint_min)
    touched_mask = (s1_cids[edges["left_idx"]] != s1_cids[edges["right_idx"]]) & (
        (edge_scores >= args.tau_edge) | exact_mask_eligible
    )
    touched_idx = np.unique(
        np.concatenate([edges["left_idx"][touched_mask], edges["right_idx"][touched_mask]])
    )
    touched_joint_fn = scorer.make_touched_joint_fn(touched_idx)

    if args.alpha_title == 0.0:
        pair_fn = touched_joint_fn
    else:
        pair_fn = lambda a, b: scorer.cross_block_boosted(a, b, args.alpha_title, threshold=args.tau_min)

    final_raw, r_stats = rescue_merge_complete_link(
        s1_cids,
        edges["left_idx"],
        edges["right_idx"],
        edge_scores,
        pair_fn,
        args.tau_edge,
        args.max_rescue_size,
        tau_mean=args.tau_mean,
        tau_min=args.tau_min,
        exact_title_mask=exact_mask_eligible,
        exact_title_joint_min=args.exact_title_joint_min,
        joint_matrix_fn=touched_joint_fn,
    )
    canonical = canonicalize_cluster_ids(scorer.ids, final_raw)
    summary = cluster_summary(canonical)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output_csv, "wt", encoding="utf-8", newline="") as fh:
        fh.write("question_id,cluster_id\n")
        for qid, cid in zip(scorer.ids.tolist(), canonical.tolist()):
            fh.write(f"{qid},{cid}\n")

    build_report = {
        "elapsed_seconds": round(time.monotonic() - t0, 3),
        "linkage": args.linkage,
        "alpha_title": args.alpha_title,
        "split_min_size": args.split_min_size,
        "max_split_size": args.max_split_size,
        "tau_split": args.tau_split,
        "tau_edge": args.tau_edge,
        "tau_mean": args.tau_mean,
        "tau_min": args.tau_min,
        "max_rescue_size": args.max_rescue_size,
        "exact_title_joint_min": args.exact_title_joint_min,
        "stage1_stats": s1_stats,
        "stage1_summary": s1_summary,
        "rescue_stats": r_stats,
        "final_summary": summary,
        "questions": int(len(scorer.ids)),
    }
    args.report.write_text(json.dumps(build_report, indent=2) + "\n", encoding="utf-8")
    print(f"Built {args.output_csv} in {build_report['elapsed_seconds']}s: {summary}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sweep = sub.add_parser("sweep")
    p_sweep.add_argument("--index-dir", type=Path, required=True)
    p_sweep.add_argument("--plan-b", type=Path, required=True)
    p_sweep.add_argument("--spark-rescue", type=Path, required=True)
    p_sweep.add_argument("--dev-csv", type=Path, required=True)
    p_sweep.add_argument("--output", type=Path, required=True)
    p_sweep.add_argument("--split-min-size", type=int, default=41)
    p_sweep.add_argument("--max-rescue-size", type=int, default=25)
    p_sweep.add_argument("--exact-title-joint-min", type=float, default=0.84)
    p_sweep.set_defaults(func=cmd_sweep)

    p_build = sub.add_parser("build")
    p_build.add_argument("--index-dir", type=Path, required=True)
    p_build.add_argument("--plan-b", type=Path, required=True)
    p_build.add_argument("--spark-rescue", type=Path, required=True)
    p_build.add_argument("--output-csv", type=Path, required=True)
    p_build.add_argument("--report", type=Path, required=True)
    p_build.add_argument("--linkage", choices=["complete", "average"], default="average")
    p_build.add_argument("--alpha-title", type=float, default=0.0)
    p_build.add_argument("--split-min-size", type=int, default=41)
    p_build.add_argument("--max-split-size", type=int, required=True)
    p_build.add_argument("--tau-split", type=float, required=True)
    p_build.add_argument("--tau-edge", type=float, required=True)
    p_build.add_argument("--tau-mean", type=float, required=True)
    p_build.add_argument("--tau-min", type=float, required=True)
    p_build.add_argument("--max-rescue-size", type=int, default=25)
    p_build.add_argument("--exact-title-joint-min", type=float, default=0.84)
    p_build.set_defaults(func=cmd_build)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
