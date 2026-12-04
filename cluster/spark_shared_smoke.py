import argparse
import json
import os
import socket
import sys
from time import sleep

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def identify_executor(items):
    host = os.environ.get("SPARK_LOCAL_IP") or socket.gethostname()
    for _ in items:
        sleep(0.15)
        yield host, sys.version.split()[0]


def verify_round_trip(spark, table_name, primary_key, columns, input_root, output_root):
    source = spark.read.parquet(f"{input_root}/so_{table_name}_mysql.parquet")
    sample = source.select(*columns).where(F.col(primary_key).isNotNull()).limit(1024)
    destination = f"{output_root}/{table_name}"
    sample.repartition(3).write.mode("errorifexists").parquet(destination)
    stored = spark.read.parquet(destination)
    assert stored.schema.simpleString() == sample.schema.simpleString()
    stats = stored.agg(F.count("*").alias("rows"), F.countDistinct(primary_key).alias("ids")).first()
    if (stats.rows, stats.ids) != (1024, 1024):
        raise AssertionError(f"{table_name} incorrectly round-tripped {stats}")
    return {"path": destination, "rows": stats.rows, "distinct_ids": stats.ids}


def main(input_root, output_root, min_hosts):
    spark = SparkSession.builder.appName("so-dedup-shared-storage-smoke").getOrCreate()
    try:
        ctx = spark.sparkContext
        ctx.setLogLevel("WARN")
        print(f"APPLICATION {ctx.applicationId}", flush=True)
        executor_tasks = ctx.parallelize(range(48), 48).mapPartitions(identify_executor)
        executors = [
            {"host": ip, "python": version}
            for ip, version in sorted(set(executor_tasks.collect()))
        ]
        print("EXECUTORS " + json.dumps(executors), flush=True)
        tested_hosts = {executor["host"] for executor in executors}
        if len(tested_hosts) < min_hosts:
            raise AssertionError(f"Unexpected Spark executor locations: {executors}")
        questions = verify_round_trip(
            spark, "questions", "question_id",
            ["question_id", "title", "body_html", "tags"], input_root, output_root,
        )
        answers = verify_round_trip(
            spark, "answers", "answer_id",
            ["answer_id", "question_id", "body_html"], input_root, output_root,
        )
        print("SMOKE_PASS " + json.dumps({
            "application_id": ctx.applicationId,
            "spark_version": spark.version,
            "executor_python": executors,
            "questions": questions,
            "answers": answers,
        }), flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Round-trip small question and answer samples through Spark and HDFS")
    parser.add_argument("--input", required=True, help="Directory containing the two input Parquet files")
    parser.add_argument("--output", required=True, help="New shared directory for the smoke-test outputs")
    parser.add_argument("--min-hosts", type=int, default=2)
    args = parser.parse_args()
    main(args.input.rstrip("/"), args.output.rstrip("/"), args.min_hosts)
