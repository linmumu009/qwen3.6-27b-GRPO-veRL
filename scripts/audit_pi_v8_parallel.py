"""Offline audit for the PI v8 dictionary A/B and its two paired controls.

Identify tool *requests* in one assistant turn, not backend timing. Branch
detection is specific to v8's table names and literal dates, not a SQL judge.
"""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import date, timedelta
from itertools import groupby
from pathlib import Path

TABLE = {"揽收": "fact_pickup", "分拣": "fact_sorting", "干线": "fact_transit",
         "派送": "fact_delivery", "签收": "fact_pod"}


EMPTY = hashlib.sha256(b"").hexdigest()


def kind(g):
    if g["op"] == "delta":
        return "dates"
    if len(g["domains"]) > 1:
        return "cross"
    if any(re.fullmatch(r"p\d+", m) for m in g["metrics"]):
        return "percentile"
    return "multi" if len(g["metrics"]) > 1 else "single"


def command(e):
    return e["arguments"].get("command", "").lower() if e["name"] == "bash" else ""


def fact_query(e):
    sql = command(e)
    return bool(re.search(r"\bselect\b", sql) and re.search(r"\bfact_\w+", sql))


def branch(e, g):
    """Return the named branches targeted by a query and its packaging."""
    sql = command(e)
    if not fact_query(e) or not re.search(r"\b(?:count|max|min|sum|avg|row_number)\s*\(|\boffset\b", sql):
        return set(), ""
    tables = set(re.findall(r"\bfact_\w+", sql))
    targets = {TABLE[d] for d in g["domains"]} & tables
    if not targets:
        return set(), ""
    bundled = re.search(r";[\s\"']*(?:--[^\n]*\n\s*)?(?:select|with|sqlite3)\b", sql)
    if g["op"] == "delta":
        literals = re.findall(r"\b\d{4}-\d\d-\d\d\b", sql)
        dates = [d for d in literals if d in g["days"]]
        start, end = sorted(g["days"])
        after_end = (date.fromisoformat(end) + timedelta(days=1)).isoformat()
        if start in dates and after_end in literals and re.search(r"\bgroup\s+by\b", sql):
            dates = [start, end]
        # The exclusive upper bound of day 1 may be day 2. One range does
        # not count as computing two values.
        combined = re.search(r"\b(?:group\s+by|case\s+when|union|filter\s*\(|iif\s*\()", sql)
        if not (combined or bundled or len(re.findall(r"\bselect\b", sql)) > 1):
            dates = dates[:1]
        targets = set(dates)
    return targets, "bundle" if bundled else "one_sql"


def classify(turns, g, ok_only=False):
    """First targeted attempt, with no lookahead to later retries."""
    need = set(g["days"]) if g["op"] == "delta" else {TABLE[d] for d in g["domains"]}
    for turn in turns:
        parts = [branch(e, g) for e in turn if not ok_only or e["ok"]]
        if not any(hit for hit, _ in parts):
            continue
        singles = set().union(*(hit for hit, _ in parts if len(hit) == 1))
        if len(need) > 1 and singles == need:
            return "parallel"
        for hit, mode in parts:
            if hit == need:
                return mode
        return "partial"
    return "none"


def load_goals(path):
    import duckdb

    with duckdb.connect(":memory:") as db:
        data = db.execute("SELECT extra_info.task_id, reward_model.ground_truth.payload_json "
                          "FROM read_parquet(?)", [str(path)]).fetchall()
    return {tid: json.loads(payload)["goal"] for tid, payload in data}


def read_run(path, goals, n_questions, samples):
    data = {}
    for file in sorted(path.glob("J*.json")):
        obj = json.loads(file.read_bytes())
        s = obj["stats"]
        tid, n = s["task_id"], s["sample"]
        events = obj["trace"]["events"]
        turns = [list(it) for _, it in groupby(events, key=lambda e: e["assistant_turn_index"])]
        if (tid, n) in data or n not in range(samples) or file.stem != f"{tid}-{n}":
            raise ValueError(f"unexpected task or sample in {file}")
        indices = [turn[0]["assistant_turn_index"] for turn in turns]
        if indices != sorted(set(indices)) or len(turns) != s["rounds"] or len(events) != s["calls"]:
            raise ValueError(f"inconsistent turns or calls in {file}")
        data[tid, n] = s, turns, goals[tid]
    if len({t for t, _ in data}) != n_questions or len(data) != n_questions * samples:
        raise ValueError(f"incomplete sample in {path}")
    return data


def datasets(runs, bundle):
    train = load_goals(bundle / "train.parquet")
    valid = load_goals(bundle / "validation.parquet")
    for label, folder, models, goals, tasks, samples in [
        ("paired", "pi-v8-paired-t06-20261215-01/results", ["base", "step15"], train, 32, 8),
        ("original", "pi-v8-dict-ab-20261216-01/results/original", ["step15", "grpo8"], train, 32, 8),
        ("guided", "pi-v8-dict-ab-20261216-01/results/guided", ["step15", "grpo8"], train, 32, 8),
        ("heldout", "pi-v8-step8-heldout-20261216-01/results", ["base", "step15", "grpo8"], valid, 200, 1),
    ]:
        for model in models:
            yield label, model, read_run(runs / folder / model, goals, tasks, samples)


def summarize(data):
    hist, four, four_details, single, by_kind = Counter(), Counter(), Counter(), Counter(), defaultdict(Counter)
    cases, single_errors = defaultdict(Counter), Counter()
    for (tid, n), (s, turns, g) in data.items():
        k = kind(g)
        group = by_kind[k]
        group["total"] += 1
        group["pass"] += int(s["success"])
        group["any_parallel"] += int(any(len(r) > 1 for r in turns))
        queries = [[e for e in r if fact_query(e)] for r in turns]
        queries = [r for r in queries if r]
        one = len(queries) == 1 and len(queries[0]) == 1
        group["one_fact_call"] += int(one)
        group["pass_one_fact_call"] += int(one and s["success"])
        group["parallel_fact"] += int(any(len(r) > 1 for r in queries))
        group["first_parallel_fact"] += int(bool(queries and len(queries[0]) > 1))
        group["count_then_offset"] += int(
            bool(queries) and any(re.search(r"\bcount\s*\(", command(e)) for e in queries[0])
            and any(re.search(r"\boffset\s+\d+", command(e)) for r in queries[1:] for e in r)
        )
        if k in ("dates", "cross"):
            mode = classify(turns, g)
            group[mode] += 1
            group["pass_" + mode] += int(s["success"])
            group["first_ok_" + classify(turns, g, ok_only=True)] += 1
            cases[tid][mode] += 1
        for turn in turns:
            hist[len(turn)] += 1
            if len(turn) == 4:
                four[f"{tid}-{n}"] += 1
                four_details["failed_call_present"] += int(any(not e["ok"] for e in turn))
                four_details["trace_passed"] += int(s["success"])
            if len(turn) == 1:
                e = turn[0]
                if not e["ok"]:
                    single_errors["failed"] += 1
                if e["name"] == "read":
                    is_dict = e["arguments"].get("path", "").endswith("schema_dictionary.md")
                    label = "dictionary" if is_dict else "other_read"
                    if is_dict and e["ok"] and e.get("response_sha256") == EMPTY:
                        single_errors["empty_dict"] += 1
                else:
                    label = "fact" if fact_query(e) else "other"
                single[label] += 1
    return dict(width=hist, singles=single, single_errors=single_errors, width4=four,
                width4_info=four_details, groups=by_kind, tasks=cases)


def audit(runs, bundle):
    report, pairs, sample_ids, base = {}, {}, {}, {}
    for arm, model, data in datasets(runs, bundle):
        seed = {key: s["seed"] for key, (s, _, _) in data.items()}
        split = "validation" if arm == "heldout" else "train"
        prompts = {key: s["instruction_sha256"] for key, (s, _, _) in data.items()}
        version = "original" if arm == "paired" else arm
        if sample_ids.setdefault(split, seed) != seed or pairs.setdefault(version, prompts) != prompts:
            raise ValueError(f"mismatched seeds or prompts in {arm}/{model}")
        result = summarize(data)
        if arm in ("paired", "heldout"):
            modes = {key: classify(turns, g) for key, (_, turns, g) in data.items()
                     if kind(g) in ("dates", "cross")}
            if model == "base":
                base[arm] = modes
            else:
                result["from_base"] = Counter(f"{base[arm][key]}->{mode}" for key, mode in modes.items())
        report[f"{arm}/{model}"] = result
    return report


def teacher(path):
    import pyarrow.parquet as pq

    widths, second = Counter(), Counter()
    any_parallel = 0
    for raw in pq.read_table(path, columns=["messages"]).column(0).to_pylist():
        turns = [len(t["tool_calls"]) for t in json.loads(raw) if t.get("tool_calls")]
        widths.update(turns)
        second[turns[1] if len(turns) > 1 else 0] += 1
        any_parallel += int(any(w > 1 for w in turns))
    return dict(width=widths, second=second, any_parallel=any_parallel)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--sft", type=Path)
    args = parser.parse_args()
    if bool(args.runs) != bool(args.bundle) or not (args.runs or args.sft):
        parser.error("supply --runs with --bundle, or --sft")
    result = audit(args.runs, args.bundle) if args.runs else {}
    if args.sft:
        result["teacher"] = teacher(args.sft)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
