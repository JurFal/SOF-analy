"""Distributed Spark evaluation of Plan B 625k clustering, baseline comparisons, and stratified sampling."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import time

import numpy as np
from pyspark.sql import SparkSession, functions as F, types as T

STRATA = (
    ("size_2_5", 2, 5),
    ("size_6_20", 6, 20),
    ("size_21_99", 21, 99),
    ("size_100_plus", 100, None),
)

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "does",
    "for", "from", "get", "how", "i", "if", "in", "into", "is", "it", "its",
    "make", "mysql", "of", "on", "or", "query", "select", "table", "that", "the",
    "their", "there", "this", "to", "use", "using", "values", "want", "way",
    "what", "when", "where", "which", "why", "with", "without", "would",
})
TOKEN_RE = re.compile(r"[a-z0-9_+#]+")


def tokenize_title(text):
    if not text:
        return []
    seen = []
    used = set()
    for tok in TOKEN_RE.findall(text.lower()):
        if len(tok) >= 2 and tok not in STOPWORDS and tok not in used:
            used.add(tok)
            seen.append(tok)
    return seen


def stratum_expr(col_name="cluster_size"):
    c = F.col(col_name)
    return (
        F.when(c == 1, F.lit("singleton"))
        .when((c >= 2) & (c <= 5), F.lit("size_2_5"))
        .when((c >= 6) & (c <= 20), F.lit("size_6_20"))
        .when((c >= 21) & (c <= 99), F.lit("size_21_99"))
        .otherwise(F.lit("size_100_plus"))
    )


def normalize_assignments(question_ids, raw_df):
    joined = question_ids.join(
        raw_df.select(F.col("question_id").cast("long").alias("question_id"),
                      F.col("cluster_id").cast("long").alias("raw_cluster_id")),
        "question_id",
        "left",
    )
    return joined.select(
        "question_id",
        F.coalesce(F.col("raw_cluster_id"), -F.col("question_id")).alias("cluster_id"),
    )


def evaluate_clustering(name, norm_df, comm_pairs_df):
    sizes = norm_df.groupBy("cluster_id").agg(F.count("*").alias("cluster_size")).persist()
    stratum_rows = (
        sizes.withColumn("stratum", stratum_expr("cluster_size"))
        .withColumn("pairs", (F.col("cluster_size") * (F.col("cluster_size") - 1) / F.lit(2)).cast("long"))
        .groupBy("stratum")
        .agg(
            F.count("*").alias("clusters"),
            F.sum("cluster_size").alias("questions"),
            F.sum("pairs").alias("within_cluster_pairs"),
            F.max("cluster_size").alias("max_size"),
        )
        .collect()
    )
    by_stratum = {}
    for row in stratum_rows:
        by_stratum[row["stratum"]] = {
            "clusters": int(row["clusters"]),
            "questions": int(row["questions"]),
            "within_cluster_pairs": int(row["within_cluster_pairs"]),
            "max_size": int(row["max_size"]),
        }
    total_clusters = sum(v["clusters"] for v in by_stratum.values())
    total_questions = sum(v["questions"] for v in by_stratum.values())
    total_pairs = sum(v["within_cluster_pairs"] for v in by_stratum.values())
    singleton_clusters = by_stratum.get("singleton", {}).get("clusters", 0)
    multi_clusters = total_clusters - singleton_clusters
    multi_questions = total_questions - singleton_clusters
    largest_cluster = max((v["max_size"] for v in by_stratum.values()), default=1)

    for s_name, v in by_stratum.items():
        v["cluster_share_of_all"] = v["clusters"] / total_clusters if total_clusters else 0.0
        v["question_share_of_all"] = v["questions"] / total_questions if total_questions else 0.0
        v["pair_share"] = v["within_cluster_pairs"] / total_pairs if total_pairs else 0.0
        if s_name != "singleton":
            v["cluster_share_of_multi"] = v["clusters"] / multi_clusters if multi_clusters else 0.0
            v["question_share_of_multi"] = v["questions"] / multi_questions if multi_questions else 0.0

    # Community evaluation
    paired = (
        comm_pairs_df.alias("p")
        .join(norm_df.alias("l"), F.col("p.left_id") == F.col("l.question_id"), "inner")
        .join(norm_df.alias("r"), F.col("p.right_id") == F.col("r.question_id"), "inner")
        .join(sizes.alias("sz"), F.col("l.cluster_id") == F.col("sz.cluster_id"), "inner")
        .select(
            F.col("p.split").alias("split"),
            F.col("p.is_in_corpus_giant_comp").alias("is_giant"),
            (F.col("l.cluster_id") == F.col("r.cluster_id")).cast("int").alias("same_cluster"),
            F.when(F.col("l.cluster_id") == F.col("r.cluster_id"), stratum_expr("sz.cluster_size"))
            .otherwise(F.lit("separate"))
            .alias("hit_stratum"),
        )
        .persist()
    )

    split_rows = paired.groupBy("split").agg(
        F.count("*").alias("positive_pairs"),
        F.sum("same_cluster").alias("same_cluster"),
    ).collect()
    community = {}
    all_pos = 0
    all_same = 0
    for row in split_rows:
        pos = int(row["positive_pairs"])
        same = int(row["same_cluster"])
        all_pos += pos
        all_same += same
        community[row["split"]] = {
            "positive_pairs": pos,
            "same_cluster": same,
            "recall": same / pos if pos else 0.0,
        }
    community["all_community"] = {
        "positive_pairs": all_pos,
        "same_cluster": all_same,
        "recall": all_same / all_pos if all_pos else 0.0,
    }
    giant_row = paired.where("is_giant = 1").agg(
        F.count("*").alias("positive_pairs"),
        F.sum("same_cluster").alias("same_cluster"),
    ).first()
    if giant_row and giant_row["positive_pairs"]:
        g_pos = int(giant_row["positive_pairs"])
        g_same = int(giant_row["same_cluster"])
        community["in_corpus_giant_comp"] = {
            "positive_pairs": g_pos,
            "same_cluster": g_same,
            "recall": g_same / g_pos,
        }

    hit_rows = paired.where("same_cluster = 1").groupBy("hit_stratum").count().collect()
    hits_by_stratum = {r["hit_stratum"]: int(r["count"]) for r in hit_rows}

    paired.unpersist()
    sizes.unpersist()

    return {
        "name": name,
        "total_questions": total_questions,
        "total_clusters": total_clusters,
        "singleton_clusters": singleton_clusters,
        "multi_question_clusters": multi_clusters,
        "multi_question_clustered_questions": multi_questions,
        "largest_cluster": largest_cluster,
        "within_cluster_pairs": total_pairs,
        "strata": by_stratum,
        "community": community,
        "community_hits_by_stratum": hits_by_stratum,
    }


def evaluate_50k_slice(spark, ids_50k_path, comm_50k_df, yh_dir, plan_b_norm, joint_v4_norm, plan_b_plus_norm=None):
    ids_50k_list = [int(x) for x in Path(ids_50k_path).read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(ids_50k_list) != 50000:
        raise ValueError(f"Expected 50,000 IDs, got {len(ids_50k_list)}")
    ids_50k_df = (
        spark.read.text("hdfs://10.176.62.215:19100/so-dedup/runs/scale-50000-20261204/sample-ids.txt")
        .select(F.trim("value").alias("v"))
        .where("v <> ''")
        .select(F.col("v").cast("long").alias("question_id"))
        .persist()
    )
    if ids_50k_df.count() != 50000:
        raise ValueError("HDFS 50k sample-ids.txt count mismatch")

    runs = {}
    scale_lex = spark.read.parquet("hdfs://10.176.62.215:19100/so-dedup/runs/scale-50000-20261204/lexical/clusters").select("question_id", "cluster_id")
    runs["spark_minhash_lexical_50k"] = normalize_assignments(ids_50k_df, scale_lex)

    supported = spark.read.parquet("hdfs://10.176.62.215:19100/so-dedup/runs/supported-merge-20261204-42ef66f/50000/clusters").select("question_id", "cluster_id")
    runs["spark_supported_merge_50k"] = normalize_assignments(ids_50k_df, supported)

    runs["plan_b_on_50k"] = normalize_assignments(ids_50k_df, plan_b_norm.join(ids_50k_df, "question_id", "inner"))
    if plan_b_plus_norm is not None:
        runs["plan_b_plus_on_50k"] = normalize_assignments(ids_50k_df, plan_b_plus_norm.join(ids_50k_df, "question_id", "inner"))
    runs["joint_v4_on_50k"] = normalize_assignments(ids_50k_df, joint_v4_norm.join(ids_50k_df, "question_id", "inner"))

    results = {}
    for run_name, df in runs.items():
        sizes = df.groupBy("cluster_id").agg(F.count("*").alias("cluster_size"))
        agg = sizes.agg(
            F.count("*").alias("total_clusters"),
            F.sum(F.when(F.col("cluster_size") >= 2, 1).otherwise(0)).alias("multi_clusters"),
            F.max("cluster_size").alias("largest_cluster"),
            F.sum((F.col("cluster_size") * (F.col("cluster_size") - 1) / F.lit(2)).cast("long")).alias("within_pairs"),
        ).first()
        hits = (
            comm_50k_df.alias("p")
            .join(df.alias("l"), F.col("p.left_id") == F.col("l.question_id"), "inner")
            .join(df.alias("r"), F.col("p.right_id") == F.col("r.question_id"), "inner")
            .agg(
                F.count("*").alias("positive_pairs"),
                F.sum((F.col("l.cluster_id") == F.col("r.cluster_id")).cast("int")).alias("same_cluster"),
            )
            .first()
        )
        pos = int(hits["positive_pairs"])
        same = int(hits["same_cluster"])
        results[run_name] = {
            "total_questions": 50000,
            "total_clusters": int(agg["total_clusters"]),
            "multi_question_clusters": int(agg["multi_clusters"]),
            "largest_cluster": int(agg["largest_cluster"]),
            "within_cluster_pairs": int(agg["within_pairs"]),
            "positive_pairs": pos,
            "same_cluster": same,
            "recall": same / pos if pos else 0.0,
        }

    # Evaluate local NumPy 50k yh-relabel partitions directly on Driver (avoids createDataFrame(50k) overhead)
    if yh_dir:
        yh_path = Path(yh_dir)
        comm_pairs = [(int(r["left_id"]), int(r["right_id"])) for r in comm_50k_df.collect()]
        id_to_idx = {qid: i for i, qid in enumerate(ids_50k_list)}
        for variant in ("original", "retuned", "content"):
            npy = yh_path / f"{variant}_reps.npy"
            if npy.is_file():
                reps = np.load(npy)
                if len(reps) != len(ids_50k_list):
                    raise ValueError(f"Mismatched length for {npy}: {len(reps)}")
                _, counts = np.unique(reps, return_counts=True)
                same = sum(1 for a, b in comm_pairs if reps[id_to_idx[a]] == reps[id_to_idx[b]])
                pos = len(comm_pairs)
                results[f"yh_relabel_{variant}_50k"] = {
                    "total_questions": 50000,
                    "total_clusters": int(len(counts)),
                    "multi_question_clusters": int((counts >= 2).sum()),
                    "largest_cluster": int(counts.max()),
                    "within_cluster_pairs": int((counts * (counts - 1) // 2).sum()),
                    "positive_pairs": pos,
                    "same_cluster": same,
                    "recall": same / pos if pos else 0.0,
                }

    ids_50k_df.unpersist()
    return results


def sample_within_clusters(target_norm, target_metrics, seed, total_samples=200):
    rng = np.random.default_rng(seed)
    sizes_rows = (
        target_norm.groupBy("cluster_id")
        .agg(F.count("*").alias("cluster_size"))
        .where("cluster_size >= 2")
        .collect()
    )
    by_stratum = {name: [] for name, _, _ in STRATA}
    for row in sizes_rows:
        cid = int(row["cluster_id"])
        sz = int(row["cluster_size"])
        for name, lo, hi in STRATA:
            if sz >= lo and (hi is None or sz <= hi):
                by_stratum[name].append((cid, sz))
                break

    active_strata = [name for name, _, _ in STRATA if len(by_stratum[name]) > 0]
    base_n, rem = divmod(total_samples, len(active_strata))
    quota = {name: base_n + (1 if i < rem else 0) for i, name in enumerate(active_strata)}

    sampled_specs = []
    needed_clusters = set()
    chosen_by_stratum = {}
    for name in active_strata:
        items = by_stratum[name]
        cids = np.array([x[0] for x in items], dtype=np.int64)
        szs = np.array([x[1] for x in items], dtype=np.int64)
        weights = szs * (szs - 1) / 2.0
        probs = weights / weights.sum()
        draw_count = quota[name] * 3
        drawn_idx = rng.choice(len(cids), size=draw_count, replace=True, p=probs)
        chosen_by_stratum[name] = [(int(cids[i]), int(szs[i])) for i in drawn_idx]
        needed_clusters.update(int(cids[i]) for i in drawn_idx)

    # Fetch members of selected clusters in one Spark query
    member_rows = (
        target_norm.where(F.col("cluster_id").isin(sorted(needed_clusters)))
        .groupBy("cluster_id")
        .agg(F.collect_list("question_id").alias("members"))
        .collect()
    )
    cluster_members = {int(r["cluster_id"]): sorted(int(q) for q in r["members"]) for r in member_rows}

    used_pairs = set()
    for name in active_strata:
        stratum_info = target_metrics["strata"][name]
        target_n = quota[name]
        count = 0
        for cid, sz in chosen_by_stratum[name]:
            if count >= target_n:
                break
            members = cluster_members[cid]
            for _ in range(10):
                i, j = rng.choice(len(members), size=2, replace=False)
                a, b = sorted((members[int(i)], members[int(j)]))
                if (a, b) not in used_pairs:
                    used_pairs.add((a, b))
                    count += 1
                    sampled_specs.append({
                        "sample_id": f"{name}_{count:02d}",
                        "sample_group": "within_cluster",
                        "stratum": name,
                        "left_id": a,
                        "right_id": b,
                        "plan_b_same_cluster": True,
                        "target_same_cluster": True,
                        "plan_b_cluster_id": cid,
                        "plan_b_cluster_size": sz,
                        "stratum_total_clusters": stratum_info["clusters"],
                        "stratum_total_questions": stratum_info["questions"],
                        "stratum_total_pairs": stratum_info["within_cluster_pairs"],
                    })
                    break
        if count != target_n:
            raise RuntimeError(f"Only sampled {count}/{target_n} pairs for {name}")
    return sampled_specs, used_pairs


def sample_cross_cluster_near_misses(questions_df, plan_b_norm, joint_v4_norm, seed, used_pairs, n_joint=25, n_lex=25):
    rng = np.random.default_rng(seed + 1)
    both = (
        plan_b_norm.alias("b")
        .join(joint_v4_norm.alias("j"), "question_id", "inner")
        .select(
            "question_id",
            F.col("b.cluster_id").alias("pb_cluster"),
            F.col("j.cluster_id").alias("jv4_cluster"),
        )
        .persist()
    )

    # Part 1: joint_v4 agreed (2 <= jv4_size <= 50) but split by Plan B
    sub = both.groupBy("jv4_cluster", "pb_cluster").agg(F.count("*").alias("c"))
    jv4_candidates = (
        sub.groupBy("jv4_cluster")
        .agg(
            F.sum("c").alias("sz"),
            F.count("*").alias("n_pb"),
            F.sum(F.col("c") * F.col("c")).alias("sum_c2"),
        )
        .where("sz BETWEEN 2 AND 50 AND n_pb >= 2")
        .select("jv4_cluster", "sz", ((F.col("sz") * F.col("sz") - F.col("sum_c2")) / F.lit(2)).cast("long").alias("cross_pairs"))
        .collect()
    )
    jv4_cids = np.array([int(r["jv4_cluster"]) for r in jv4_candidates], dtype=np.int64)
    jv4_weights = np.array([int(r["cross_pairs"]) for r in jv4_candidates], dtype=np.float64)
    jv4_probs = jv4_weights / jv4_weights.sum()
    drawn_idx = rng.choice(len(jv4_cids), size=n_joint * 4, replace=True, p=jv4_probs)
    needed_jv4 = sorted({int(jv4_cids[i]) for i in drawn_idx})

    jv4_rows = (
        both.where(F.col("jv4_cluster").isin(needed_jv4))
        .select("jv4_cluster", "question_id", "pb_cluster")
        .collect()
    )
    jv4_members = {}
    for r in jv4_rows:
        jv4_members.setdefault(int(r["jv4_cluster"]), []).append((int(r["question_id"]), int(r["pb_cluster"])))

    joint_specs = []
    for idx in drawn_idx:
        if len(joint_specs) >= n_joint:
            break
        jcid = int(jv4_cids[idx])
        items = jv4_members[jcid]
        for _ in range(20):
            i, j = rng.choice(len(items), size=2, replace=False)
            q1, pb1 = items[int(i)]
            q2, pb2 = items[int(j)]
            if pb1 != pb2:
                a, b = sorted((q1, q2))
                if (a, b) not in used_pairs:
                    used_pairs.add((a, b))
                    joint_specs.append({
                        "sample_id": f"near_miss_joint_v4_{len(joint_specs) + 1:02d}",
                        "sample_group": "cross_cluster_near_miss",
                        "stratum": "joint_v4_agreed",
                        "left_id": a,
                        "right_id": b,
                        "plan_b_same_cluster": False,
                        "joint_v4_cluster_id": jcid,
                        "joint_v4_cluster_size": len(items),
                    })
                    break

    # Part 2: high lexical title overlap split by both Plan B and joint_v4
    tok_udf = F.udf(tokenize_title, T.ArrayType(T.StringType(), False))
    q_tok = questions_df.select("question_id", tok_udf("title").alias("tokens")).where(F.size("tokens") >= 3)
    exploded = q_tok.select("question_id", F.explode("tokens").alias("token"))
    df_counts = (
        exploded.groupBy("token")
        .agg(F.count("*").alias("df"))
        .where("df BETWEEN 2 AND 40")
        .where(F.pmod(F.abs(F.xxhash64("token", F.lit(seed))), F.lit(4)) == 0)
    )
    rare_tokens = exploded.join(df_counts, "token", "inner")
    # Pick top 2 rarest tokens per question as blocking keys
    from pyspark.sql import Window
    w = Window.partitionBy("question_id").orderBy(F.asc("df"), F.asc("token"))
    blocked = (
        rare_tokens.withColumn("rn", F.row_number().over(w))
        .where("rn <= 2")
        .select("question_id", "token")
        .join(both, "question_id", "inner")
        .join(q_tok, "question_id", "inner")
        .persist()
    )
    cand = (
        blocked.alias("a")
        .join(blocked.alias("b"), "token", "inner")
        .where(
            (F.col("a.question_id") < F.col("b.question_id"))
            & (F.col("a.pb_cluster") != F.col("b.pb_cluster"))
            & (F.col("a.jv4_cluster") != F.col("b.jv4_cluster"))
        )
        .select(
            F.col("a.question_id").alias("left_id"),
            F.col("b.question_id").alias("right_id"),
            F.col("a.tokens").alias("t1"),
            F.col("b.tokens").alias("t2"),
        )
        .dropDuplicates(["left_id", "right_id"])
    )
    scored = (
        cand.withColumn("shared", F.size(F.array_intersect("t1", "t2")))
        .withColumn("union_sz", F.size(F.array_union("t1", "t2")))
        .withColumn("title_jaccard", F.col("shared") / F.col("union_sz"))
        .where((F.col("shared") >= 3) & (F.col("title_jaccard") >= 0.55))
        .orderBy(F.xxhash64("left_id", "right_id", F.lit(seed)))
        .limit(n_lex * 3)
        .collect()
    )
    lex_specs = []
    for row in scored:
        if len(lex_specs) >= n_lex:
            break
        a, b = int(row["left_id"]), int(row["right_id"])
        if (a, b) not in used_pairs:
            used_pairs.add((a, b))
            lex_specs.append({
                "sample_id": f"near_miss_lexical_{len(lex_specs) + 1:02d}",
                "sample_group": "cross_cluster_near_miss",
                "stratum": "lexical_near_miss",
                "left_id": a,
                "right_id": b,
                "plan_b_same_cluster": False,
                "title_jaccard": round(float(row["title_jaccard"]), 4),
                "shared_title_tokens": int(row["shared"]),
            })

    blocked.unpersist()
    both.unpersist()
    if len(joint_specs) != n_joint or len(lex_specs) != n_lex:
        raise RuntimeError(f"Near-miss sampling incomplete: joint={len(joint_specs)}, lex={len(lex_specs)}")
    return joint_specs + lex_specs


def sample_calibration_pairs(comm_pairs_df, plan_b_norm, seed, used_pairs, n_cal=20):
    rows = (
        comm_pairs_df.where("split = 'test'")
        .alias("p")
        .join(plan_b_norm.alias("l"), F.col("p.left_id") == F.col("l.question_id"), "inner")
        .join(plan_b_norm.alias("r"), F.col("p.right_id") == F.col("r.question_id"), "inner")
        .select(
            F.col("p.left_id").alias("left_id"),
            F.col("p.right_id").alias("right_id"),
            (F.col("l.cluster_id") == F.col("r.cluster_id")).alias("pb_same"),
        )
        .orderBy(F.xxhash64("left_id", "right_id", F.lit(seed)))
        .limit(n_cal * 3)
        .collect()
    )
    cal_specs = []
    for r in rows:
        if len(cal_specs) >= n_cal:
            break
        a, b = sorted((int(r["left_id"]), int(r["right_id"])))
        if (a, b) not in used_pairs:
            used_pairs.add((a, b))
            cal_specs.append({
                "sample_id": f"calibration_test_{len(cal_specs) + 1:02d}",
                "sample_group": "community_calibration",
                "stratum": "community_test_duplicate",
                "left_id": a,
                "right_id": b,
                "plan_b_same_cluster": bool(r["pb_same"]),
            })
    if len(cal_specs) != n_cal:
        raise RuntimeError(f"Only sampled {len(cal_specs)}/{n_cal} calibration pairs")
    return cal_specs


def attach_question_texts(questions_df, specs):
    needed_ids = sorted({s["left_id"] for s in specs} | {s["right_id"] for s in specs})
    rows = (
        questions_df.where(F.col("question_id").isin(needed_ids))
        .select("question_id", "title", "body_html", "tags", "score", "accepted_answer_id", "link")
        .collect()
    )
    qmap = {}
    for r in rows:
        qmap[int(r["question_id"])] = {
            "question_id": int(r["question_id"]),
            "title": r["title"],
            "body_html": r["body_html"],
            "tags": list(r["tags"] or []),
            "score": int(r["score"]) if r["score"] is not None else None,
            "accepted_answer_id": int(r["accepted_answer_id"]) if r["accepted_answer_id"] is not None else None,
            "link": r["link"],
        }
    enriched = []
    for s in specs:
        rec = dict(s)
        rec["left"] = qmap[s["left_id"]]
        rec["right"] = qmap[s["right_id"]]
        enriched.append(rec)
    return enriched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions-hdfs", required=True)
    parser.add_argument("--inputs-hdfs", required=True)
    parser.add_argument("--plan-b-plus-hdfs", default="")
    parser.add_argument("--sample-target", default="plan_b")
    parser.add_argument("--sample-ids-50k", required=True)
    parser.add_argument("--yh-relabel-dir", default="")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261215)
    args = parser.parse_args()

    t0 = time.monotonic()
    spark = SparkSession.builder.appName("plan-b-cluster-eval").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    questions_df = spark.read.parquet(args.questions_hdfs).select(
        "question_id", "title", "body_html", "tags", "score", "accepted_answer_id", "link"
    ).where("question_id > 0")
    question_ids = questions_df.select("question_id").distinct().persist()
    q_count = question_ids.count()
    if q_count != 625526:
        raise ValueError(f"Expected 625,526 questions, got {q_count}")

    inputs = args.inputs_hdfs.rstrip("/")
    comm_625k = spark.read.csv(
        f"{inputs}/community_625k_pairs.csv",
        header=True,
        schema="left_id long, right_id long, split string, is_in_corpus_giant_comp int",
    )
    comm_50k = spark.read.csv(
        f"{inputs}/community_50k_pairs.csv",
        header=True,
        schema="left_id long, right_id long",
    )

    plan_b_raw = spark.read.csv(
        f"{inputs}/plan_b_625k.csv.gz",
        header=True,
        schema="question_id long, cluster_id long",
    )
    joint_v4_raw = spark.read.json(
        f"{inputs}/joint_v4_625k.jsonl.gz",
        schema="question_id long, cluster_id long",
    )
    baseline_v3_raw = spark.read.json(
        f"{inputs}/baseline_v3_625k.jsonl.gz",
        schema="question_id long, cluster_id long",
    )

    plan_b_norm = normalize_assignments(question_ids, plan_b_raw).persist()
    joint_v4_norm = normalize_assignments(question_ids, joint_v4_raw).persist()
    baseline_v3_norm = normalize_assignments(question_ids, baseline_v3_raw).persist()
    plan_b_plus_norm = None
    if args.plan_b_plus_hdfs:
        plan_b_plus_raw = spark.read.csv(
            args.plan_b_plus_hdfs,
            header=True,
            schema="question_id long, cluster_id long",
        )
        plan_b_plus_norm = normalize_assignments(question_ids, plan_b_plus_raw).persist()

    print(f"[{time.monotonic() - t0:.1f}s] Loaded and normalized 625k clusterings", flush=True)
    metrics_625k = {
        "plan_b": evaluate_clustering("plan_b_625k", plan_b_norm, comm_625k),
        "joint_v4": evaluate_clustering("joint_v4_625k", joint_v4_norm, comm_625k),
        "baseline_v3": evaluate_clustering("baseline_v3_625k", baseline_v3_norm, comm_625k),
    }
    if plan_b_plus_norm is not None:
        metrics_625k["plan_b_plus"] = evaluate_clustering("plan_b_plus_625k", plan_b_plus_norm, comm_625k)
    print(f"[{time.monotonic() - t0:.1f}s] Finished 625k metrics", flush=True)

    metrics_50k = evaluate_50k_slice(
        spark, args.sample_ids_50k, comm_50k, args.yh_relabel_dir, plan_b_norm, joint_v4_norm, plan_b_plus_norm
    )
    print(f"[{time.monotonic() - t0:.1f}s] Finished 50k metrics", flush=True)

    if args.sample_target == "plan_b_plus":
        if plan_b_plus_norm is None:
            raise ValueError("--sample-target plan_b_plus requires --plan-b-plus-hdfs")
        sample_norm = plan_b_plus_norm
        sample_metrics = metrics_625k["plan_b_plus"]
    else:
        sample_norm = plan_b_norm
        sample_metrics = metrics_625k["plan_b"]

    within_specs, used_pairs = sample_within_clusters(sample_norm, sample_metrics, args.seed, total_samples=200)
    print(f"[{time.monotonic() - t0:.1f}s] Sampled {len(within_specs)} within-cluster pairs", flush=True)
    near_miss_specs = sample_cross_cluster_near_misses(
        questions_df, sample_norm, joint_v4_norm, args.seed, used_pairs, n_joint=25, n_lex=25
    )
    print(f"[{time.monotonic() - t0:.1f}s] Sampled {len(near_miss_specs)} near-miss pairs", flush=True)
    cal_specs = sample_calibration_pairs(comm_625k, sample_norm, args.seed, used_pairs, n_cal=20)
    print(f"[{time.monotonic() - t0:.1f}s] Sampled {len(cal_specs)} calibration pairs", flush=True)

    all_specs = within_specs + near_miss_specs + cal_specs
    enriched_samples = attach_question_texts(questions_df, all_specs)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "application_id": spark.sparkContext.applicationId,
        "seed": args.seed,
        "elapsed_seconds": round(time.monotonic() - t0, 3),
        "corpus_questions": q_count,
        "metrics_625k": metrics_625k,
        "metrics_50k": metrics_50k,
        "sample_counts": dict(Counter(s["sample_group"] + ":" + s["stratum"] for s in enriched_samples)),
    }
    (args.output_dir / "cluster_metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with (args.output_dir / "llm_eval_samples.jsonl").open("w", encoding="utf-8") as f:
        for rec in enriched_samples:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Completed in {report['elapsed_seconds']}s; app={report['application_id']}", flush=True)


if __name__ == "__main__":
    main()
