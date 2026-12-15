"""Distributed PySpark lexical and SQL error-code cross-cluster rescue candidate generator."""

import argparse
import json
from pathlib import Path
import re
import time

from pyspark.sql import SparkSession, Window, functions as F, types as T

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "does",
    "for", "from", "get", "how", "i", "if", "in", "into", "is", "it", "its",
    "make", "mysql", "of", "on", "or", "query", "select", "table", "that", "the",
    "their", "there", "this", "to", "use", "using", "values", "want", "way",
    "what", "when", "where", "which", "why", "with", "without", "would",
})
TOKEN_RE = re.compile(r"[a-z0-9_+#]+")
ERROR_CODE_RE = re.compile(
    r"\b(?:1005|1045|1048|1054|1062|1064|1093|1146|1215|1292|1366|1452|1698|2002|2006|"
    r"42000|23000|42s22|hy093|hy000)\b|\berrno\s*[:=]?\s*150\b",
    re.I,
)
SQLSTATE_RE = re.compile(r"sqlstate\[([a-z0-9]{5})\]", re.I)


def extract_features(title, body_html):
    tokens = []
    seen_tok = set()
    for tok in TOKEN_RE.findall((title or "").lower()):
        if len(tok) >= 2 and tok not in STOPWORDS and tok not in seen_tok:
            seen_tok.add(tok)
            tokens.append(tok)
    norm_title = " ".join(tokens) if len(tokens) >= 4 else ""

    snippet = f"{title or ''} {(body_html or '')[:600]}"
    codes = set()
    for m in ERROR_CODE_RE.findall(snippet):
        val = m.lower().strip()
        if "150" in val and "errno" in val:
            codes.add("errno150")
        else:
            codes.add(val)
    for m in SQLSTATE_RE.findall(snippet):
        codes.add(m.lower())
    return tokens, norm_title, sorted(codes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions-hdfs", required=True)
    parser.add_argument("--plan-b-hdfs", required=True)
    parser.add_argument("--output-hdfs", required=True)
    parser.add_argument("--summary-out", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.monotonic()
    spark = SparkSession.builder.appName("plan-b-plus-lexical-rescue").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    questions_df = (
        spark.read.parquet(args.questions_hdfs)
        .select("question_id", "title", "body_html")
        .where("question_id > 0")
    )
    plan_b_df = (
        spark.read.csv(args.plan_b_hdfs, header=True, schema="question_id long, cluster_id long")
        .select("question_id", F.col("cluster_id").alias("pb_cluster"))
    )

    schema = T.StructType([
        T.StructField("tokens", T.ArrayType(T.StringType(), False), False),
        T.StructField("norm_title", T.StringType(), False),
        T.StructField("error_codes", T.ArrayType(T.StringType(), False), False),
    ])
    extract_udf = F.udf(extract_features, schema)

    base = (
        questions_df.join(plan_b_df, "question_id", "inner")
        .withColumn("feat", extract_udf("title", "body_html"))
        .select(
            "question_id",
            "pb_cluster",
            F.col("feat.tokens").alias("tokens"),
            F.col("feat.norm_title").alias("norm_title"),
            F.col("feat.error_codes").alias("error_codes"),
        )
        .persist()
    )
    n_questions = base.count()
    print(f"[{time.monotonic() - t0:.1f}s] Extracted features for {n_questions} questions", flush=True)

    # Stream 1: Exact normalized title matches (len >= 4, 2 <= df <= 50, different Plan B cluster)
    title_nonempty = base.where(F.col("norm_title") != "")
    title_df = title_nonempty.groupBy("norm_title").agg(F.count("*").alias("tdf")).where("tdf BETWEEN 2 AND 50")
    title_eligible = title_nonempty.join(title_df.select("norm_title"), "norm_title", "inner").select(
        "question_id", "pb_cluster", "norm_title", "tokens", "error_codes"
    )
    stream1 = (
        title_eligible.alias("a")
        .join(title_eligible.alias("b"), "norm_title", "inner")
        .where(
            (F.col("a.question_id") < F.col("b.question_id"))
            & (F.col("a.pb_cluster") != F.col("b.pb_cluster"))
        )
        .select(
            F.col("a.question_id").alias("left_id"),
            F.col("b.question_id").alias("right_id"),
            F.lit(1).alias("exact_title"),
            F.size(F.col("a.tokens")).alias("shared_tokens"),
            F.lit(1.0).alias("title_jaccard"),
            F.when(F.size(F.array_intersect("a.error_codes", "b.error_codes")) > 0, F.lit(1))
            .otherwise(F.lit(0))
            .alias("shared_error_code"),
        )
    )

    # Stream 2: Rare-token / SQL error-code inverted blocking
    q_tok = base.where(F.size("tokens") >= 3)
    exploded = q_tok.select("question_id", F.explode("tokens").alias("token"))
    tok_df = exploded.groupBy("token").agg(F.count("*").alias("df")).where("df BETWEEN 2 AND 60")
    w = Window.partitionBy("question_id").orderBy(F.asc("df"), F.asc("token"))
    blocked = (
        exploded.join(tok_df, "token", "inner")
        .withColumn("rn", F.row_number().over(w))
        .where("rn <= 3")
        .select("question_id", "token")
        .join(q_tok.select("question_id", "pb_cluster", "tokens", "error_codes"), "question_id", "inner")
        .persist()
    )

    cand = (
        blocked.alias("a")
        .join(blocked.alias("b"), "token", "inner")
        .where(
            (F.col("a.question_id") < F.col("b.question_id"))
            & (F.col("a.pb_cluster") != F.col("b.pb_cluster"))
        )
        .select(
            F.col("a.question_id").alias("left_id"),
            F.col("b.question_id").alias("right_id"),
            F.col("a.tokens").alias("t1"),
            F.col("b.tokens").alias("t2"),
            F.col("a.error_codes").alias("e1"),
            F.col("b.error_codes").alias("e2"),
        )
        .dropDuplicates(["left_id", "right_id"])
    )

    stream2 = (
        cand.withColumn("shared_tokens", F.size(F.array_intersect("t1", "t2")))
        .withColumn("union_sz", F.size(F.array_union("t1", "t2")))
        .withColumn("title_jaccard", F.round(F.col("shared_tokens") / F.col("union_sz"), 4))
        .withColumn(
            "shared_error_code",
            F.when(F.size(F.array_intersect("e1", "e2")) > 0, F.lit(1)).otherwise(F.lit(0)),
        )
        .where(
            ((F.col("shared_tokens") >= 3) & (F.col("title_jaccard") >= 0.45))
            | ((F.col("shared_error_code") == 1) & (F.col("shared_tokens") >= 3) & (F.col("title_jaccard") >= 0.35))
        )
        .select(
            "left_id",
            "right_id",
            F.lit(0).alias("exact_title"),
            "shared_tokens",
            "title_jaccard",
            "shared_error_code",
        )
    )

    combined = (
        stream1.unionByName(stream2)
        .groupBy("left_id", "right_id")
        .agg(
            F.max("exact_title").alias("exact_title"),
            F.max("shared_tokens").alias("shared_tokens"),
            F.max("title_jaccard").alias("title_jaccard"),
            F.max("shared_error_code").alias("shared_error_code"),
        )
        .persist()
    )

    total_candidates = combined.count()
    exact_count = combined.where("exact_title = 1").count()
    err_count = combined.where("shared_error_code = 1").count()
    probe_hit = combined.where("left_id = 36864206 AND right_id = 39675013").count()

    combined.coalesce(1).write.mode("overwrite").option("header", True).option("compression", "gzip").csv(args.output_hdfs)

    elapsed = round(time.monotonic() - t0, 3)
    summary = {
        "application_id": spark.sparkContext.applicationId,
        "elapsed_seconds": elapsed,
        "questions": n_questions,
        "total_rescue_candidates": int(total_candidates),
        "exact_title_candidates": int(exact_count),
        "shared_error_code_candidates": int(err_count),
        "probe_36864206_39675013_captured": bool(probe_hit > 0),
        "output_hdfs": args.output_hdfs,
    }
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)

    combined.unpersist()
    blocked.unpersist()
    base.unpersist()


if __name__ == "__main__":
    main()
