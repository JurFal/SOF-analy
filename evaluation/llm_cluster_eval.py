"""Stratified DeepSeek LLM semantic evaluation for Stack Overflow clustering."""

import argparse
import asyncio
from collections import Counter
import json
import math
import os
from pathlib import Path
import random
import re
import time

import httpx

from so_dedup.text import VisibleHTML

DEEPSEEK_API_URL = "https://api.deepseek.com/v1/chat/completions"
DEFAULT_MODEL = "deepseek-chat"
Z_95 = 1.959963984540054
STRATA = ("size_2_5", "size_6_20", "size_21_99", "size_100_plus")
VERDICTS = ("strict_duplicate", "shared_solution", "distinct", "uncertain")

EXTRA_DUPLICATE_BANNER_RE = re.compile(
    r"(?is)"
    r"(?:possible|potential)\s+duplicate(?:\s+of)?\s*:.*?(?=\n\s*\n|$)|"
    r"this\s+question\s+(?:already\s+has\s+an?\s+answers?\s+here|was\s+closed\s+as\s+a\s+duplicate)\s*:.*?(?=\n\s*\n|$)"
)
HTML_DUP_BLOCK_RE = re.compile(
    r'(?is)<(?:blockquote|div)\b[^>]*>\s*(?:<[^>]+>\s*)*'
    r'(?:(?:possible|potential)\s+duplicate(?:\s+of)?|this\s+question\s+(?:already\s+has\s+an?\s+answers?\s+here|was\s+closed\s+as\s+a\s+duplicate))'
    r'.*?</(?:blockquote|div)>'
)

SYSTEM_PROMPT = """You are an expert MySQL and backend database engineer auditing whether two Stack Overflow questions are duplicates.
Judge strictly from the technical task, SQL/code context, error cause, and constraints shown in Question A and Question B.
Ignore surface differences in variable/table names, formatting, or phrasing, and DO NOT assume two questions are duplicates merely because they share a keyword, tag, or generic error code (such as MySQL 1064 or PDO HY093) if the underlying cause or concrete task differs.

Classify each pair into exactly one verdict:
- "strict_duplicate": Both questions ask essentially the same concrete technical task under compatible constraints; a single concrete Stack Overflow answer directly solves both.
- "shared_solution": Surface details or wrappers differ slightly, but the same core MySQL root cause, SQL pattern, or technical fix essentially solves both.
- "distinct": Different technical tasks, different root causes, incompatible constraints, or only superficial topic/keyword overlap.
- "uncertain": Essential code, schema, or error details are missing or ambiguous so a reliable judgment cannot be made.

Respond ONLY with a valid JSON object with these exact keys:
{
  "verdict": "strict_duplicate" | "shared_solution" | "distinct" | "uncertain",
  "confidence": <float between 0.0 and 1.0>,
  "core_issue_comparison": "<one concise English sentence comparing the two core technical issues>",
  "reason_zh": "<one concise Chinese sentence explaining why they are duplicate, shared-solution, distinct, or uncertain>"
}"""


def load_env_key(env_path: Path, key_name: str = "DEEPSEEK_API_KEY") -> str:
    if os.environ.get(key_name):
        return os.environ[key_name].strip()
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == key_name:
                return v.strip().strip('"').strip("'")
    raise RuntimeError(f"Missing {key_name} in environment or {env_path}")


def clean_for_llm(body_html: str, max_chars: int = 3000) -> str:
    """Extract readable body text while stripping Stack Overflow duplicate notices."""
    cleaned_html = HTML_DUP_BLOCK_RE.sub(" ", body_html or "")
    parser = VisibleHTML()
    parser.feed(cleaned_html)
    text = parser.text()
    text = EXTRA_DUPLICATE_BANNER_RE.sub(" ", text)
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    head_len = int(max_chars * 0.8)
    tail_len = max_chars - head_len - 5
    return f"{text[:head_len]} ... {text[-tail_len:]}"


def format_question(q: dict, max_chars: int = 3000) -> str:
    title = (q.get("title") or "").strip()
    tags = ", ".join(q.get("tags") or [])
    body = clean_for_llm(q.get("body_html") or "", max_chars=max_chars)
    return f"Title: {title}\nTags: {tags}\nBody: {body}"


def build_user_prompt(left: dict, right: dict, swapped: bool) -> str:
    first, second = (right, left) if swapped else (left, right)
    return (
        f"### Question A\n{format_question(first)}\n\n"
        f"### Question B\n{format_question(second)}"
    )


def wilson_ci(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def post_stratified_estimate(stratum_counts: dict[str, tuple[int, int]], weights: dict[str, float]) -> dict:
    """Compute Horvitz-Thompson post-stratified proportion, SE, and 95% CI."""
    active = [s for s in STRATA if s in stratum_counts and stratum_counts[s][1] >= 2 and weights.get(s, 0) > 0]
    if not active:
        raise ValueError("At least one active stratum with weight > 0 and n >= 2 is required")
    total_w = sum(weights[s] for s in active)
    if total_w <= 0:
        raise ValueError("Total stratum weight must be positive")
    norm_w = {s: weights[s] / total_w for s in active}
    estimate = 0.0
    variance = 0.0
    for s in active:
        k, n = stratum_counts[s]
        p = k / n
        w = norm_w[s]
        estimate += w * p
        variance += (w * w) * (p * (1.0 - p)) / (n - 1)
    se = math.sqrt(variance)
    return {
        "estimate": estimate,
        "se": se,
        "ci_95": [max(0.0, estimate - Z_95 * se), min(1.0, estimate + Z_95 * se)],
        "weights": norm_w,
    }


def approx_f1(precision: float, recall: float) -> float:
    return (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0


def build_tasks(samples: list[dict], seed: int = 20261215) -> list[dict]:
    rng = random.Random(seed)
    tasks = []
    by_stratum = {s: [] for s in STRATA}
    for rec in samples:
        swapped = bool(rng.getrandbits(1))
        task = {
            "task_id": rec["sample_id"],
            "sample_id": rec["sample_id"],
            "sample_group": rec["sample_group"],
            "stratum": rec["stratum"],
            "left_id": rec["left_id"],
            "right_id": rec["right_id"],
            "plan_b_same_cluster": rec.get("plan_b_same_cluster"),
            "plan_b_cluster_id": rec.get("plan_b_cluster_id"),
            "plan_b_cluster_size": rec.get("plan_b_cluster_size"),
            "swapped": swapped,
            "is_swap_check": False,
            "user_prompt": build_user_prompt(rec["left"], rec["right"], swapped),
        }
        tasks.append(task)
        if rec["sample_group"] == "within_cluster" and rec["stratum"] in by_stratum:
            by_stratum[rec["stratum"]].append((rec, swapped))

    # 20 swap-order consistency checks distributed evenly across non-empty within-cluster strata
    active = [s for s in STRATA if by_stratum[s]]
    base_k, rem = divmod(20, len(active))
    for i, s in enumerate(active):
        k = base_k + (1 if i < rem else 0)
        for rec, orig_swapped in by_stratum[s][:k]:
            inv_swapped = not orig_swapped
            tasks.append({
                "task_id": f"{rec['sample_id']}__swap",
                "sample_id": rec["sample_id"],
                "sample_group": "swap_consistency",
                "stratum": rec["stratum"],
                "left_id": rec["left_id"],
                "right_id": rec["right_id"],
                "plan_b_same_cluster": rec.get("plan_b_same_cluster"),
                "plan_b_cluster_id": rec.get("plan_b_cluster_id"),
                "plan_b_cluster_size": rec.get("plan_b_cluster_size"),
                "swapped": inv_swapped,
                "is_swap_check": True,
                "user_prompt": build_user_prompt(rec["left"], rec["right"], inv_swapped),
            })
    return tasks


async def judge_one(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    api_key: str,
    model: str,
    task: dict,
    max_retries: int = 6,
) -> dict:
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 350,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": task["user_prompt"]},
        ],
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    last_err = None
    for attempt in range(max_retries):
        async with sem:
            try:
                resp = await client.post(DEEPSEEK_API_URL, headers=headers, json=payload)
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"Transient HTTP {resp.status_code}: {resp.text[:200]}")
                resp.raise_for_status()
                body = resp.json()
                content = body["choices"][0]["message"]["content"]
                parsed = json.loads(content)
                verdict = parsed.get("verdict")
                if verdict not in VERDICTS:
                    raise ValueError(f"Invalid verdict {verdict!r} in {content!r}")
                usage = body.get("usage", {})
                return {
                    "task_id": task["task_id"],
                    "sample_id": task["sample_id"],
                    "sample_group": task["sample_group"],
                    "stratum": task["stratum"],
                    "left_id": task["left_id"],
                    "right_id": task["right_id"],
                    "plan_b_same_cluster": task["plan_b_same_cluster"],
                    "plan_b_cluster_id": task["plan_b_cluster_id"],
                    "plan_b_cluster_size": task["plan_b_cluster_size"],
                    "swapped": task["swapped"],
                    "is_swap_check": task["is_swap_check"],
                    "verdict": verdict,
                    "confidence": float(parsed.get("confidence", 0.0)),
                    "core_issue_comparison": str(parsed.get("core_issue_comparison", "")),
                    "reason_zh": str(parsed.get("reason_zh", "")),
                    "usage": {
                        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                        "completion_tokens": int(usage.get("completion_tokens", 0)),
                        "total_tokens": int(usage.get("total_tokens", 0)),
                        "prompt_cache_hit_tokens": int(usage.get("prompt_cache_hit_tokens", 0)),
                        "prompt_cache_miss_tokens": int(usage.get("prompt_cache_miss_tokens", 0)),
                    },
                }
            except Exception as exc:
                last_err = exc
        await asyncio.sleep(min(20.0, 1.5 * (2 ** attempt)))
    raise RuntimeError(f"Failed task {task['task_id']} after {max_retries} retries: {last_err}")


async def run_judgments(tasks: list[dict], out_jsonl: Path, api_key: str, model: str, concurrency: int) -> list[dict]:
    existing = {}
    if out_jsonl.is_file():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing[rec["task_id"]] = rec
    pending = [t for t in tasks if t["task_id"] not in existing]
    print(f"Tasks total={len(tasks)}, cached={len(existing)}, pending={len(pending)}", flush=True)

    if pending:
        sem = asyncio.Semaphore(concurrency)
        timeout = httpx.Timeout(60.0, connect=15.0)
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with out_jsonl.open("a", encoding="utf-8") as fh:
            async with httpx.AsyncClient(timeout=timeout) as client:
                coros = [judge_one(client, sem, api_key, model, task) for task in pending]
                done = 0
                for fut in asyncio.as_completed(coros):
                    res = await fut
                    existing[res["task_id"]] = res
                    fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                    fh.flush()
                    done += 1
                    if done % 25 == 0 or done == len(pending):
                        print(f"Completed {done}/{len(pending)} judgments", flush=True)

    return [existing[t["task_id"]] for t in tasks]


def summarize_group(records: list[dict]) -> dict:
    n = len(records)
    counts = Counter(r["verdict"] for r in records)
    strict_k = counts["strict_duplicate"]
    relaxed_k = counts["strict_duplicate"] + counts["shared_solution"]
    return {
        "n": n,
        "counts": {v: counts[v] for v in VERDICTS},
        "strict_count": strict_k,
        "strict_rate": strict_k / n if n else 0.0,
        "strict_wilson_95": list(wilson_ci(strict_k, n)),
        "relaxed_count": relaxed_k,
        "relaxed_rate": relaxed_k / n if n else 0.0,
        "relaxed_wilson_95": list(wilson_ci(relaxed_k, n)),
        "distinct_rate": counts["distinct"] / n if n else 0.0,
        "uncertain_rate": counts["uncertain"] / n if n else 0.0,
    }


def summarize_all(judgments: list[dict], cluster_metrics: dict, model: str, target_key: str = "plan_b") -> dict:
    pb = cluster_metrics["metrics_625k"][target_key]
    pb_strata = pb["strata"]

    within = [j for j in judgments if j["sample_group"] == "within_cluster" and not j["is_swap_check"]]
    active_strata = [s for s in STRATA if s in pb_strata and any(j["stratum"] == s for j in within)]
    by_stratum = {s: summarize_group([j for j in within if j["stratum"] == s]) for s in active_strata}

    strict_counts = {s: (by_stratum[s]["strict_count"], by_stratum[s]["n"]) for s in active_strata}
    relaxed_counts = {s: (by_stratum[s]["relaxed_count"], by_stratum[s]["n"]) for s in active_strata}

    weight_schemes = {
        "pair_weighted": {s: pb_strata[s]["within_cluster_pairs"] for s in active_strata},
        "cluster_weighted": {s: pb_strata[s]["clusters"] for s in active_strata},
        "question_weighted": {s: pb_strata[s]["questions"] for s in active_strata},
    }

    recall_all = pb["community"]["all_community"]["recall"]
    recall_test = pb["community"]["test"]["recall"]

    global_estimators = {}
    for scheme_name, w in weight_schemes.items():
        strict_est = post_stratified_estimate(strict_counts, w)
        relaxed_est = post_stratified_estimate(relaxed_counts, w)
        strict_est["approx_f1_all_community"] = approx_f1(strict_est["estimate"], recall_all)
        strict_est["approx_f1_test"] = approx_f1(strict_est["estimate"], recall_test)
        relaxed_est["approx_f1_all_community"] = approx_f1(relaxed_est["estimate"], recall_all)
        relaxed_est["approx_f1_test"] = approx_f1(relaxed_est["estimate"], recall_test)
        global_estimators[scheme_name] = {
            "strict": strict_est,
            "relaxed": relaxed_est,
        }

    near_miss = [j for j in judgments if j["sample_group"] == "cross_cluster_near_miss"]
    near_miss_summary = {
        "joint_v4_agreed": summarize_group([j for j in near_miss if j["stratum"] == "joint_v4_agreed"]),
        "lexical_near_miss": summarize_group([j for j in near_miss if j["stratum"] == "lexical_near_miss"]),
        "combined": summarize_group(near_miss),
    }

    cal = [j for j in judgments if j["sample_group"] == "community_calibration"]
    cal_summary = summarize_group(cal)
    cal_summary["by_plan_b_same_cluster"] = {
        "same_cluster_true": summarize_group([j for j in cal if j["plan_b_same_cluster"]]),
        "same_cluster_false": summarize_group([j for j in cal if not j["plan_b_same_cluster"]]),
    }

    primary_by_id = {j["sample_id"]: j for j in within}
    swaps = [j for j in judgments if j["is_swap_check"]]
    exact_agree = 0
    binary_agree = 0
    swap_pairs = []
    for s in swaps:
        orig = primary_by_id[s["sample_id"]]
        v1, v2 = orig["verdict"], s["verdict"]
        b1 = v1 in ("strict_duplicate", "shared_solution")
        b2 = v2 in ("strict_duplicate", "shared_solution")
        exact_agree += int(v1 == v2)
        binary_agree += int(b1 == b2)
        swap_pairs.append({
            "sample_id": s["sample_id"],
            "stratum": s["stratum"],
            "orig_verdict": v1,
            "swap_verdict": v2,
            "exact_agree": v1 == v2,
            "binary_agree": b1 == b2,
        })

    usage_totals = Counter()
    for j in judgments:
        for k, v in j.get("usage", {}).items():
            usage_totals[k] += v

    return {
        "model": model,
        "total_api_calls": len(judgments),
        "within_cluster_strata": by_stratum,
        "within_cluster_unweighted_200": summarize_group(within),
        "global_estimators": global_estimators,
        "community_recalls": {
            "all_community": recall_all,
            "test": recall_test,
        },
        "cross_cluster_near_miss": near_miss_summary,
        "community_calibration": cal_summary,
        "swap_consistency": {
            "n": len(swaps),
            "exact_4class_agreement": exact_agree / len(swaps) if swaps else 0.0,
            "binary_positive_agreement": binary_agree / len(swaps) if swaps else 0.0,
            "exact_count": exact_agree,
            "binary_count": binary_agree,
            "pairs": swap_pairs,
        },
        "token_usage": dict(usage_totals),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--cluster-metrics", type=Path, required=True)
    parser.add_argument("--target-key", default="plan_b")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261215)
    args = parser.parse_args()

    t0 = time.monotonic()
    api_key = load_env_key(args.env_file, "DEEPSEEK_API_KEY")
    samples = [json.loads(line) for line in args.samples.read_text(encoding="utf-8").splitlines() if line.strip()]
    cluster_metrics = json.loads(args.cluster_metrics.read_text(encoding="utf-8"))
    tasks = build_tasks(samples, seed=args.seed)

    judgments_path = args.output_dir / "deepseek_judgments.jsonl"
    judgments = asyncio.run(run_judgments(tasks, judgments_path, api_key, args.model, args.concurrency))
    summary = summarize_all(judgments, cluster_metrics, args.model, target_key=args.target_key)
    summary["elapsed_seconds"] = round(time.monotonic() - t0, 3)

    summary_path = args.output_dir / "llm_eval_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Summary written to {summary_path} in {summary['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
