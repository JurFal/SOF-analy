"""Evaluate a local ONNX cross-encoder on the existing judged candidate pairs."""

import json
import time
from pathlib import Path

from .local import rows
from .metrics import classification, write_json

THRESHOLD_GRID = tuple(mark / 10000 for mark in range(1, 100)) + tuple(mark / 100 for mark in range(1, 100))


class PairCrossEncoder:
    """Use the duplicate classifier in both directions to obtain a symmetric score."""

    def __init__(self, model_dir):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_dir = Path(model_dir)
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        padding_id = self.tokenizer.token_to_id("<pad>")
        if padding_id is None:
            raise ValueError("Expected a RoBERTa tokenizer with a <pad> token.")
        self.tokenizer.enable_padding(pad_id=padding_id, pad_token="<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_dir / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.input_names = {item.name for item in self.session.get_inputs()}

    def predict(self, pairs, max_tokens=192, batch_size=16):
        import numpy as np

        self.tokenizer.enable_truncation(max_length=max_tokens, strategy="longest_first")
        scores = []
        for offset in range(0, len(pairs), batch_size):
            batch = pairs[offset:offset + batch_size]
            both_orders = batch + [(right, left) for left, right in batch]
            encodings = self.tokenizer.encode_batch(both_orders)
            fields = {"input_ids": "ids", "attention_mask": "attention_mask", "token_type_ids": "type_ids"}
            inputs = {
                name: np.asarray([getattr(encoding, fields[name]) for encoding in encodings], dtype=np.int64)
                for name in self.input_names
            }
            logits = self.session.run(None, inputs)[0]
            if logits.shape != (len(both_orders), 1):
                raise ValueError(f"Expected one duplicate logit per pair, got {logits.shape}.")
            probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits[:, 0].astype(np.float64), -80, 80)))
            scores.extend(((probabilities[:len(batch)] + probabilities[len(batch):]) / 2).tolist())
        return scores


def question_input(question, include_body):
    title = question["title"]
    if not include_body:
        return title
    body = question["body"][:1400]
    return f"{title}\n{body}" if body else title


def select_threshold(dev, scores):
    trials = []
    for threshold in THRESHOLD_GRID:
        metrics = classification(dev, lambda pair: scores.get(pair, -1.0) >= threshold)
        trials.append(dict(threshold=threshold, **metrics))
    eligible = [trial for trial in trials if (trial["precision"] or 0.0) >= 0.85]
    best = max(eligible, key=lambda row: (row["recall"], row["precision"], row["threshold"]), default=None)
    return best, trials


def select_rescue_threshold(dev, lexical, model_scores, lexical_threshold, lower_bound):
    """Pick a model gate that adds development true positives without adding false positives."""
    baseline = classification(dev, lambda pair: lexical.get(pair, -1.0) >= lexical_threshold)
    trials = []
    for threshold in THRESHOLD_GRID:

        def predicts(pair):
            value = lexical.get(pair, -1.0)
            return value >= lexical_threshold or (
                lower_bound <= value < lexical_threshold and model_scores.get(pair, -1.0) >= threshold
            )

        trials.append(dict(threshold=threshold, **classification(dev, predicts)))
    eligible = [row for row in trials if row["fp"] <= baseline["fp"] and row["tp"] > baseline["tp"]]
    return max(eligible, key=lambda row: (row["tp"], -row["fp"], row["threshold"]), default=None)


def evaluate_pair_probe(output, labels, model_dir, report_path):
    output = Path(output)
    meta = json.loads((output / "build.json").read_text(encoding="utf-8"))
    threshold = meta["threshold"]
    if threshold is None:
        raise ValueError("Use an existing build with a fixed baseline threshold.")
    dev = [label for label in labels if label.split == "dev"]
    test = [label for label in labels if label.split == "test"]
    if any(len({label.duplicate for label in split}) != 2 for split in (dev, test)):
        raise ValueError("Provide both positive and negative labels in each split.")
    labelled_pairs = {label.pair for label in labels}
    ids = sorted({question for pair in labelled_pairs for question in pair})
    corpus = {row["question_id"]: row for row in rows(
        output, "questions", ["question_id", "title", "body"], [("question_id", "in", ids)]
    )}
    if missing := set(ids) - corpus.keys():
        raise ValueError(f"Labelled questions missing from the build: {sorted(missing)[:10]}")
    lexical = {(row["left_id"], row["right_id"]): row["score"] for row in rows(
        output, "candidates", ["left_id", "right_id", "score"], [("left_id", "in", ids), ("right_id", "in", ids)]
    ) if (row["left_id"], row["right_id"]) in labelled_pairs and row["score"] is not None}
    if not lexical:
        raise ValueError("No scored candidate pairs intersect the labels.")

    start = time.monotonic()
    model = PairCrossEncoder(model_dir)
    pairs = sorted(lexical)
    scored = {}
    for name, include_body, max_tokens in (("title", False, 96), ("title_body", True, 192)):
        examples = [(question_input(corpus[left], include_body), question_input(corpus[right], include_body))
                    for left, right in pairs]
        results = model.predict(examples, max_tokens=max_tokens)
        scored[name] = dict(zip(pairs, results, strict=True))
        scored[f"{name}_hybrid"] = {pair: (score + lexical[pair]) / 2 for pair, score in scored[name].items()}

    def metrics_at(split, scores, cutoff):
        return classification(split, lambda pair: scores.get(pair, -1.0) >= cutoff)

    alternatives = {}
    for name, predictions in scored.items():
        best, trials = select_threshold(dev, predictions)
        alternatives[name] = {
            "dev_operating_point": best, "dev_thresholds": trials,
            "test": metrics_at(test, predictions, best["threshold"]) if best else None,
        }
    eligible = [name for name, record in alternatives.items() if record["dev_operating_point"] is not None]
    winner = max(eligible, key=lambda name: (
        alternatives[name]["dev_operating_point"]["recall"],
        alternatives[name]["dev_operating_point"]["precision"],
    ), default=None)
    best_lexical, _ = select_threshold(dev, lexical)
    revision = Path(model_dir) / "revision.txt"
    report = {
        "model": "cross-encoder/quora-distilroberta-base",
        "model_revision": revision.read_text(encoding="utf-8").strip() if revision.exists() else None,
        "source_build": str(output),
        "label_counts": {
            "dev": len(dev), "test": len(test), "dev_candidates": sum(label.pair in lexical for label in dev),
            "test_candidates": sum(label.pair in lexical for label in test),
        },
        "baseline": {
            "scorer": meta.get("scorer"), "threshold": threshold,
            "dev": metrics_at(dev, lexical, threshold), "test": metrics_at(test, lexical, threshold),
        },
        "baseline_tuned_for_pairs": {
            "dev_operating_point": best_lexical,
            "test": metrics_at(test, lexical, best_lexical["threshold"]) if best_lexical else None,
        },
        "winner_by_development_pairs": winner,
        "alternatives": alternatives,
        "pair_scores": [dict(
            pair=label.pair, duplicate=label.duplicate, split=label.split, lexical=lexical.get(label.pair),
            **{name: values.get(label.pair) for name, values in scored.items()},
        ) for label in labels],
        "seconds": round(time.monotonic() - start, 3),
    }
    write_json(report_path, report)
    return report
