#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 4 ]]; then
    echo "Usage: $0 BUILD_JSON NEW_EXPORT_DIR MODEL_DIR MODEL_OUTPUT" >&2
    exit 2
fi
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
python_bin=${PYTHON:-python3}
hdfs_bin=${HDFS:-hdfs}
model_output=$4
table_root=$("$python_bin" -c 'import json,sys; print(json.load(open(sys.argv[1]))["table_root"])' "$1")
if [[ $table_root != hdfs://* ]]; then
    echo "BUILD_JSON must come from a build with HDFS shared output." >&2
    exit 2
fi

mkdir "$2"
cp "$1" "$2/build.json"
start=$("$python_bin" -c 'import time; print(time.monotonic())')
for table in questions candidates clusters; do
    "$hdfs_bin" dfs -get "$table_root/$table" "$2/"
done
mkdir -p "$model_output"
"$python_bin" - "$start" "$model_output/export.json" <<'PY'
import json
import sys
import time
from pathlib import Path

elapsed = round(time.monotonic() - float(sys.argv[1]), 3)
Path(sys.argv[2]).write_text(json.dumps({"seconds": elapsed}) + "\n", encoding="utf-8")
PY

export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
exec "$python_bin" -u -m evaluation.pair_rescue --guarded-only \
    --build "$2" --labels "$root/evaluation/pilot_labels.csv" --model "$3" \
    --lower-bound 0.30 --model-threshold 0.02 --output "$model_output"
