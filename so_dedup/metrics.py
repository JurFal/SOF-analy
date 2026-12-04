"""Label validation, threshold selection and metrics on judged pairs only."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

THRESHOLDS = [value / 100 for value in range(55, 91, 5)]


@dataclass(frozen=True)
class Label:
    left: int
    right: int
    duplicate: bool
    split: str
    kind: str
    note: str

    @property
    def pair(self):
        return self.left, self.right


def load_labels(path):
    labels = []
    seen = set()
    question_splits = {}
    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"left_id", "right_id", "duplicate", "split"}.issubset(reader.fieldnames or []):
            raise ValueError("Labels require left_id,right_id,duplicate,split (optional kind,note).")
        for line, row in enumerate(reader, start=2):
            try:
                left, right = sorted((int(row["left_id"]), int(row["right_id"])))
                duplicate = int(row["duplicate"])
                split = row["split"].strip().lower()
                if left == right or left < 1 or duplicate not in (0, 1) or split not in {"dev", "test"}:
                    raise ValueError("expected distinct positive IDs, duplicate 0/1, and dev/test split")
                if (left, right) in seen:
                    raise ValueError("duplicate pair appearing more than once")
                for question in (left, right):
                    if question_splits.setdefault(question, split) != split:
                        raise ValueError(f"question {question} overlaps dev and test")
                seen.add((left, right))
                labels.append(Label(left, right, bool(duplicate), split, row.get("kind") or "", row.get("note") or ""))
            except (ValueError, AttributeError, TypeError) as exc:
                raise ValueError(f"Invalid label at line {line}: {exc}") from exc
    if not labels:
        raise ValueError("Label CSV contains no judged pairs.")
    return labels


def classification(labels, predict):
    tp = fp = fn = tn = 0
    for label in labels:
        predicted = predict(label.pair)
        tp += label.duplicate and predicted
        fp += not label.duplicate and predicted
        fn += label.duplicate and not predicted
        tn += not label.duplicate and not predicted
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=precision, recall=recall, f1=f1)


def calibrate(labels, scores):
    dev = [label for label in labels if label.split == "dev"]
    if len({label.duplicate for label in dev}) < 2:
        return None, []
    attempts = [
        dict(threshold=t, **classification(dev, lambda pair: scores.get(pair, -1) >= t))
        for t in THRESHOLDS
    ]
    pass_precision = [item for item in attempts if item["precision"] is not None and item["precision"] >= 0.85]
    best = max(pass_precision, key=lambda item: (item["recall"], item["threshold"]), default=None)
    return best["threshold"] if best else None, attempts


def recall_at_k(labels, neighbors, k=10):
    targets = {}
    for label in labels:
        if label.duplicate:
            targets.setdefault(label.left, set()).add(label.right)
            targets.setdefault(label.right, set()).add(label.left)
    rates = [len(answers.intersection(neighbors.get(query, [])[:k])) / len(answers) for query, answers in targets.items()]
    return dict(queries=len(rates), mean_recall=sum(rates) / len(rates) if rates else None)


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
