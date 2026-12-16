"""Read-only diagnostics for the 200-question v8 held-out run. Never rescoring for training."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llin_verl import pi_v8_sql as sql

MODELS = ("base", "step15", "grpo8")
DICTIONARY = "/workspace/schema_dictionary.md"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def dictionary(event):
    return event["name"] == "read" and event["arguments"].get("path") == DICTIONARY


def empty(event):
    return dictionary(event) and event["ok"] and event["response_preview"] == ""


def fingerprint(event):
    return (event["name"], json.dumps(event["arguments"], sort_keys=True),
            event["ok"], event["response_sha256"])


def behavior(events, lines):
    turns = defaultdict(list)
    for event in events:
        require(sha(event["response_preview"]) == event["response_sha256"], "response mismatch")
        turns[event["assistant_turn_index"]].append(event)
        if dictionary(event) and event["ok"]:
            beyond = int(event["arguments"].get("offset", 1)) > lines
            require(beyond == empty(event), "unexpected dictionary response")
    first = [e for e in turns[min(turns)] if dictionary(e)] if turns else []
    start = "other"
    if first and all(map(empty, first)):
        start = "empty"
    elif any(e["ok"] and e["response_preview"] for e in first):
        start = "read"
    # Ignore arrival order within a turn, preserve duplicates and the actual outputs.
    rounds = [tuple(sorted(map(fingerprint, turns[t]))) for t in sorted(turns)]
    unique = set(rounds)
    seen = set()
    duplicates = []
    for n, signature in enumerate(rounds, 1):
        if signature in seen:
            duplicates.append(n)
        seen.add(signature)
    return dict(start=start, rounds=len(turns), repeat=len(turns) - len(unique),
                second_repeat=duplicates[1] if len(duplicates) >= 2 else None,
                repeated_calls=len(events) - len(set(map(fingerprint, events))),
                calls=len(events), failures=sum(not e["ok"] for e in events),
                empty=sum(map(empty, events)),
                recovered=start == "empty" and any(dictionary(e) and e["ok"]
                                                   and e["response_preview"] for e in events))


def count_pair(db, goal, expected, events):
    """Diagnostic only: do the same two columns prove total/filled on every fixture?"""
    candidates = []
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
        sql.restrict(conn)
        for e in events:
            if e["name"] != "bash" or not e["ok"] or e.get("response_truncated"):
                continue
            try:
                call = sql.sqlite_call(e["arguments"]["command"])
                if not call:
                    continue
                q, flags, sep = call
                names, rows = sql.query(conn, q)
                if len(rows) != 1 or not sql.output_matches(
                        e["response_preview"], sql.displayed(names, rows, flags, sep)):
                    continue
                for a, total in enumerate(rows[0]):
                    for b, filled in enumerate(rows[0]):
                        if a != b and [total, filled] == expected[:2]:
                            candidates.append((q, a, b))
            except (ValueError, sqlite3.Error, OverflowError):
                continue
    for seed in range(sql.WORLDS):
        if not candidates:
            return False
        records, (_, target) = sql._challenge_data(json.dumps(goal, ensure_ascii=False, sort_keys=True), seed)
        survivors = []
        with closing(sqlite3.connect(":memory:")) as conn:
            sql.fixture(conn, records)
            sql.restrict(conn)
            for q, a, b in candidates:
                try:
                    _, rows = sql.query(conn, q)
                    if len(rows) == 1 and [rows[0][a], rows[0][b]] == target:
                        survivors.append((q, a, b))
                except (ValueError, sqlite3.Error, OverflowError, IndexError):
                    continue
        candidates = survivors
    return bool(candidates)


def load_payloads(bundle):
    import duckdb

    with duckdb.connect(":memory:") as con:
        rows = con.execute("SELECT extra_info.task_id, reward_model.ground_truth.payload_json "
                           "FROM read_parquet(?)", [str(bundle / "validation.parquet")]).fetchall()
    require(len(rows) == len(dict(rows)) == 200, "invalid validation data")
    return dict(rows)


def read_rows(results, bundle):
    payloads = load_payloads(bundle)
    plan = json.loads((results / "plan.json").read_bytes())["tasks"]
    require(len(plan) == 200 and {x["task_id"] for x in plan} == set(payloads), "plan mismatch")
    summaries = []
    checked = {}
    requests = set()
    for item in plan:
        tid = item["task_id"]
        require(re.fullmatch(r"J1000X\d{4}", tid) and item["split"] == "validation"
                and sha(payloads[tid]) == item["payload_sha256"], "unexpected question")
        y = json.loads(payloads[tid])
        env = y["environment_id"]
        require(y["task_id"] == tid and env == item["environment"] and re.fullmatch(r"sft/\d+_v\d+", env),
                "wrong environment")
        folder = bundle / "sandbox" / env
        db = folder / "logistics.sqlite"
        if env not in checked:
            files = y["files"]
            for path in (db, folder / "schema_dictionary.md"):
                require(hashlib.sha256(path.read_bytes()).hexdigest() == files[path.name], "snapshot drift")
            checked[env] = (files, len((folder / "schema_dictionary.md").read_text(encoding="utf-8").splitlines()))
        hashes, lines = checked[env]
        require(y["files"] == hashes, "changed environment")
        peers = {}
        for model in MODELS:
            obj = json.loads((results / model / (tid + "-0.json")).read_bytes())
            s, trace = obj["stats"], obj["trace"]
            events = trace["events"]
            b = behavior(events, lines)
            require(all(s[k] == v for k, v in item.items()) and s["sample"] == 0 and s["model"] == model
                    and s["rounds"] == b["rounds"] and s["calls"] == b["calls"]
                    and s["temperature"] == 0.6 and trace["request_id"] not in requests, "bad pairing")
            requests.add(trace["request_id"])
            t = trace["telemetry"]
            row = dict(task=tid, category=s["category"], model=model, state=s["judge_state"],
                       reason=s["judge_reason"], seconds=s["seconds"], timeout=s["timeout"],
                       tool_seconds=t["trajectory_tool_seconds"], generation_seconds=t["trajectory_generation_seconds"],
                       generations=len(trace["per_turn_tokens"]), answered=bool(trace["answer"].strip()), **b)
            peers[model] = row
            lost = model == "grpo8" and peers["step15"]["state"] == "PASS" and row["state"] != "PASS"
            if (row["state"] == "UNKNOWN" or lost) and not row["timeout"] and row["answered"]:
                # Run the evidence stage separately. This does not validate prose or change the score.
                row["evidence"] = sql.verify_evidence(db, y["goal"], y["expected"], events) or "OK"
                if row["category"] == "audit":
                    row["counts_verified"] = count_pair(db, y["goal"], y["expected"], events)
        summaries.append(peers)
    return summaries


def summarize(pairs):
    rows = [x for pair in pairs for x in pair.values()]
    caps = [p["grpo8"] for p in pairs if p["grpo8"]["rounds"] == 12]
    lost = [p["grpo8"] for p in pairs if p["step15"]["state"] == "PASS" and p["grpo8"]["state"] != "PASS"]
    uncertain = [r for r in rows if r["state"] == "UNKNOWN"]

    def group(items):
        return dict(n=len(items), passed=sum(r["state"] == "PASS" for r in items),
                    limit=sum(r["rounds"] == 12 for r in items),
                    **{k: sum(r[k] for r in items) for k in (
                        "rounds", "repeat", "calls", "repeated_calls", "empty", "failures",
                        "seconds", "tool_seconds", "generation_seconds", "timeout", "answered", "recovered")})

    flags = {}
    for model in MODELS:
        flagged = [p[model] for p in pairs if p[model]["second_repeat"] is not None]
        flags[model] = dict(matched=group(flagged),
                            tail_rounds=sum(r["rounds"] - r["second_repeat"] for r in flagged),
                            passes=[r["task"] for r in flagged if r["state"] == "PASS"])
    return dict(
        by_model={m: {k: group([p[m] for p in pairs if k == "all" or p[m]["start"] == k])
                      for k in ("all", "read", "empty", "other")} for m in MODELS},
        matched={a + "_read_grpo_empty": {m: group([p[m] for p in pairs
                                                   if p[a]["start"] == "read" and p["grpo8"]["start"] == "empty"])
                                         for m in (a, "grpo8")} for a in ("base", "step15")},
        second_repeat=flags,
        capped=group(caps),
        caps_by_start=Counter(r["start"] for r in caps),
        cap_details=[{k: r[k] for k in ("task", "start", "repeat", "calls", "empty", "failures", "generations")}
                     for r in caps],
        losses=[{k: r.get(k) for k in ("task", "start", "rounds", "reason", "evidence")} for r in lost],
        unknown=Counter(r["reason"] for r in uncertain),
        evidence=Counter(r.get("evidence", "timeout") for r in uncertain),
        by_category={c: Counter(r.get("evidence", "timeout") for r in uncertain if r["category"] == c)
                     for c in sorted({r["category"] for r in uncertain})},
        audit_pairs=Counter(r.get("evidence") for r in uncertain if r.get("counts_verified")),
        evidence_only_ok=Counter(r["model"] for r in uncertain if r.get("evidence") == "OK"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(read_rows(args.results, args.bundle.resolve())), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
