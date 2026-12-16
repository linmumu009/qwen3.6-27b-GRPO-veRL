"""Paired, single-draw PI evaluation on the 200 frozen v8 validation questions."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import json
from pathlib import Path
import statistics
import sys

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.check_pi_v8_grpo import check_bundle
from scripts.pi_v8_calibration import SEED, category, sample_model, sample_seed, summarize
from scripts.prepare_pi_v8_grpo import dump, require, sha

MODELS = ("base", "step15", "grpo8")
TEMPERATURE = 0.6


def load_validation(bundle):
    check_bundle(bundle)
    rows = pq.read_table(bundle / "validation.parquet").to_pylist()
    plan, tasks = [], {}
    for row in rows:
        meta = row["extra_info"]
        tid = meta["task_id"]
        require(meta["split"] == "validation" and tid not in tasks and Path(tid).name == tid,
                "wrong split or duplicate")
        truth = row["reward_model"]["ground_truth"]
        goal = json.loads(truth["payload_json"])["goal"]
        require(sha(truth["payload_json"]) == truth["payload_sha256"], "reward binding")
        tasks[tid] = row
        plan.append(dict(task_id=tid, instruction_sha256=meta["instruction_sha256"],
                         environment=meta["environment_id"], category=category(goal) or goal["op"],
                         split="validation", payload_sha256=truth["payload_sha256"]))
    require(len(plan) == 200, "incomplete validation set")
    return sorted(plan, key=lambda x: sha(f"heldout/{SEED}/{x['task_id']}")), tasks


def summarize_answers(rows):
    info = summarize(rows)
    info.pop("shadow_penalized")
    info["failed"] = len(rows) - info["correct"] - info["unknown"]
    info["mean_seconds"] = statistics.mean(r["seconds"] for r in rows)
    info["mean_rounds"] = statistics.mean(r["rounds"] for r in rows)
    info["mean_calls"] = statistics.mean(r["calls"] for r in rows)
    info["within_six"] = sum(r["rounds"] <= 6 for r in rows)
    info["at_round_limit"] = sum(r["rounds"] >= 12 for r in rows)
    info["median_correct_seconds"] = (statistics.median(r["seconds"] for r in rows if r["success"])
                                      if info["correct"] else None)
    return info


def report(plan, records):
    expected = {item["task_id"]: item for item in plan}
    data = {model: {} for model in MODELS}
    for r in records:
        tid = r["task_id"]
        m = r["model"]
        require(tid in expected and m in data and tid not in data[m], "duplicate or unexpected trajectory")
        require(all(r[k] == v for k, v in expected[tid].items())
                and r["temperature"] == TEMPERATURE and r["sample"] == 0
                and r["seed"] == sample_seed(tid, 0) and r["seconds"] > 0,
                "mismatched question, seed or temperature")
        require(r["judge_state"] in ("PASS", "FAIL", "UNKNOWN")
                and r["success"] == (r["judge_state"] == "PASS")
                and r["train_mask"] == (r["judge_state"] != "UNKNOWN"), "inconsistent judgment")
        data[m][tid] = r
    require(len(expected) == len(plan) and all(set(d) == set(expected) for d in data.values()),
            "missing or unpaired trajectories")
    result = {}
    for model, keyed in data.items():
        rows = list(keyed.values())
        result[model] = summarize_answers(rows)
        result[model]["elapsed_seconds"] = max(r["end"] for r in rows) - min(r["start"] for r in rows)
        result[model]["by_category"] = {
            c: summarize_answers([r for r in rows if r["category"] == c])
            for c in sorted({r["category"] for r in rows})}
    for before, after in (("base", "step15"), ("step15", "grpo8"), ("base", "grpo8")):
        pairs = [(data[before][t], data[after][t]) for t in expected]
        common = [(a, b) for a, b in pairs if a["success"] and b["success"]]
        result[before + "_to_" + after] = dict(
            gained=sum(b["success"] > a["success"] for a, b in pairs),
            lost=sum(b["success"] < a["success"] for a, b in pairs),
            transitions=dict(Counter(a["judge_state"] + "->" + b["judge_state"] for a, b in pairs)),
            both_correct=len(common),
            mean_rounds_both_correct=[statistics.mean(p[i]["rounds"] for p in common)
                                      for i in (0, 1)] if common else [])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "sample", "report"])
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--tokenizer-path", type=Path)
    args = parser.parse_args()
    args.bundle = args.bundle.resolve()
    plan, tasks = load_validation(args.bundle)
    path = args.output / "plan.json"
    config = dump(dict(models=MODELS, temperature=TEMPERATURE, samples=1, seed=SEED, tasks=plan)) + "\n"
    if args.action == "plan":
        args.output.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text(config, encoding="utf-8")
        print(sha(config), dict(Counter(item["category"] for item in plan)))
    require(path.read_text(encoding="utf-8") == config, "changed validation plan")
    if args.action == "sample":
        require(args.model and args.model_path and args.tokenizer_path, "model and shared tokenizer required")
        args.shards, args.shard = 1, 0
        asyncio.run(sample_model(args, plan, tasks, samples=1, temperature=TEMPERATURE))
    elif args.action == "report":
        records = []
        for model in MODELS:
            for p in sorted((args.output / model).glob("*.json")):
                obj = json.loads(p.read_text(encoding="utf-8"))
                r, trace = obj["stats"], obj["trace"]
                require(r["model"] == model and p.stem == r["task_id"] + "-0"
                        and r["calls"] == len(trace["events"])
                        and r["rounds"] == len({e["assistant_turn_index"] for e in trace["events"]})
                        and all(sha(e["response_preview"]) == e["response_sha256"] for e in trace["events"]),
                        "trajectory mismatch")
                records.append(r)
        summary = report(plan, records)
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        for m in MODELS:
            print(m, summary[m]["correct"], "/", summary[m]["n"])


if __name__ == "__main__":
    main()
