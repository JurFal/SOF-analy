"""Extract the fixed question IDs from a local copy of the input Parquet."""

import argparse
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("ids", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    ids = [int(line) for line in args.ids.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not ids or min(ids) < 1 or len(ids) != len(set(ids)):
        parser.error("The ID file must contain distinct positive integers.")
    if args.output.exists():
        parser.error("Choose a new output Parquet file.")

    source = pq.ParquetFile(args.source)
    fields = ["question_id", "title", "body_html", "tags", "score", "accepted_answer_id", "link"]
    wanted = pa.array(ids, type=source.schema_arrow.field("question_id").type)
    selected = [batch.filter(pc.is_in(batch.column(0), value_set=wanted))
                for batch in source.iter_batches(batch_size=4096, columns=fields)]
    sample = pa.Table.from_batches(selected)
    if sorted(sample["question_id"].to_pylist()) != sorted(ids):
        parser.error("The source must contain exactly one row per requested ID.")
    pq.write_table(sample, args.output, compression="snappy")
    print(f"{sample.num_rows} rows written to {args.output}")


if __name__ == "__main__":
    main()
