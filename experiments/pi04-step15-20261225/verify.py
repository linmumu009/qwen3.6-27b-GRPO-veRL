"""Audit this archive offline. Supply --seal only when rebuilding the archive."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent


def check(ok, label):
    if not ok:
        raise ValueError(label)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def by(rows, key):
    index = defaultdict(list)
    for row in rows:
        index[row[key]].append(row)
    return index


def audit():
    ids = {}
    inp = ROOT / "inputs"
    sources = json.loads((ROOT / "configs/provenance.json").read_bytes())["sha256"]
    for name, n in [("train", 800), ("validation04", 200), ("validation01", 200)]:
        file = inp / (name + ".parquet")
        check(digest(file) == sources["bundle/" + file.name], name)
        rows = pq.read_table(file).to_pylist()
        ids[name] = {r["extra_info"]["task_id"] for r in rows}
        check(len(rows) == len(ids[name]) == n, name)
        for task, row in zip(rows, read(f"inputs/{name}.csv"), strict=True):
            gt = task["reward_model"]["ground_truth"]
            gold = json.loads(gt["payload_json"])
            check(gt["task_id"] == row["task_id"] and gt["payload_sha256"] == row["payload_sha256"]
                  and json.loads(row["expected"]) == gold["expected"]
                  and json.loads(row["fields"]) == gold["delivery"]["fields"]
                  and row["gold_sql"] == (gold.get("gold_sql") or "")
                  and task["prompt"][-1]["content"].endswith(row["task_section"]), row["task_id"])
    check(len(set.union(*ids.values())) == 1200, "split overlap")
    for run in ("r3", "r4"):
        for filename in ("train.parquet", "validation.parquet", "validation_groups.json"):
            path = inp / filename if filename == "train.parquet" else inp / "runtime" / filename
            check(digest(path) == sources[f"{run}/output/inputs/{filename}"], path)
    groups = read("metrics/training_groups.csv")
    samples = read("metrics/training_samples.csv")
    batches = read("metrics/training_batches.csv")
    check([int(b["batch"]) for b in batches] == list(range(1, 201)), "batches")
    check(len(groups) == 800 and {g["task_id"] for g in groups} == ids["train"], "train tasks")
    per_group = by(samples, "task_id")
    for group in groups:
        rows = per_group[group["task_id"]]
        check([int(r["sample"]) for r in rows] == list(range(8))
              and all(r["batch"] == group["batch"] for r in rows)
              and sum(int(r["active_tokens"]) > 0 for r in rows) == int(group["active_samples"])
              and sum(int(r["strict_score"]) for r in rows) == int(group["correct"]), group["task_id"])
    per_batch = by(samples, "batch")
    version = 0
    for batch in batches:
        rows = per_batch[batch["batch"]]
        check(len(rows) == 32 and int(batch["policy_in"]) == version, batch["batch"])
        version += 1 - int(batch["skipped"])
        check(int(batch["optimizer_step"]) == version
              and sum(int(r["active_tokens"]) > 0 for r in rows) == int(batch["effective_samples"])
              and sum(int(r["strict_score"]) for r in rows) == int(batch["correct"]), batch["batch"])
    check(version == 196 and len(samples) == 6400, "train coverage")
    details = read("metrics/validation_tasks.csv")
    steps = read("metrics/validation_steps.csv")
    check(len(details) == 8400 and len(steps) == 42, "validation size")
    for label in ("PI04", "PI01"):
        history = [r for r in steps if r["dataset"] == label]
        check([int(r["step"]) for r in history] == [*range(0, 191, 10), 196], label)
        for h in history:
            rows = [r for r in details if r["step"] == h["step"] and r["dataset"] == label]
            check(len(rows) == 200 and {r["task_id"] for r in rows} == ids["validation"+label[-2:]], label)
            count = Counter(r["state"] for r in rows)
            ratios = [int(r["calls"])/int(r["rounds"]) for r in rows if int(r["rounds"])]
            expected = dict(correct=count["PASS"], fail=count["FAIL"], unknown=count["UNKNOWN"],
                            accuracy_pct=count["PASS"]/2, timeouts=sum(int(r["timeout"]) for r in rows),
                            mean_rounds=mean(int(r["rounds"]) for r in rows),
                            mean_seconds=round(mean(float(r["seconds"]) for r in rows), 4),
                            calls_per_round=round(mean(ratios), 5), tool_tasks=len(ratios))
            for k, value in expected.items():
                check(math.isclose(float(h[k]), value), (label, h["step"], k))
    print("OK: 1,200 unique tasks, 6,400 training samples, 200 batches, 196 updates, 8,400 validation records")


def files():
    for folder in ["configs", "figures", "inputs", "metrics"]:
        for p in sorted((ROOT / folder).rglob("*")):
            if p.is_file():
                yield f"{digest(p)}  {p.relative_to(ROOT).as_posix()}\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()
    audit()
    path = ROOT / "SHA256SUMS"
    data = "".join(files()).encode("utf-8")
    if args.seal:
        path.write_bytes(data)
    check(path.read_bytes() == data, "archive checksum mismatch")
    print("SHA256SUMS OK")
