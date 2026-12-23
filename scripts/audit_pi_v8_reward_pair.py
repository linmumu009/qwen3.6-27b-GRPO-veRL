"""Audit the two bounded PI v8 reward probes, with no model loads.

Run --collect on the machine with the raw logs. Only anonymous IDs, flags,
and measurements enter the snapshot. The second phase needs just that file.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import ceil, comb, isclose, isfinite
from pathlib import Path
from statistics import mean, median
import sys

ARMS = ("strict", "relative")
SHARED = """step score success acc train_mask judge_state judge_reason trajectory_timeout
trajectory_execution_seconds trajectory_generation_seconds trajectory_tool_seconds
pi_tool_rounds pi_tool_calls pi_parallel_rounds""".split()
TRAIN = """pi_eff_relative pi_eff_candidate pi_eff_applied pi_eff_verified pi_eff_repeated_reads
pi_eff_group pi_eff_policy pi_v8_generated pi_v8_behavior_valid pi_v8_behavior_version
pi_v8_budget_hit pi_v8_budget_limit trajectory_active_response_tokens trajectory_advantage_mean""".split()
VALID = "pi_failed_calls trajectory_generated_tokens_observed".split()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(s):
    return sha256(s.encode()).hexdigest()[:20]


def collect(root):
    snapshot = {}
    for arm in ARMS:
        snapshot[arm] = {}
        for folder in ("validation", "rollouts"):
            out = snapshot[arm][folder] = {}
            for path in sorted((root / arm / folder).glob("*.jsonl")):
                rows = []
                for line in path.read_text(encoding="utf-8").splitlines():
                    r = json.loads(line)
                    val = folder == "validation"
                    item = {k: r[k] for k in SHARED + (VALID if val else TRAIN)}
                    item["prompt"] = digest(r["input"])
                    if val:
                        for key in ("trajectory_generation_calls", "trajectory_timeout_active_generation_tokens",
                                    "trajectory_timeout_partial_generation_tokens", "trajectory_abort_aborted_count"):
                            item[key] = r.get(key)
                        item["task"] = digest(r["gts"]["task_id"])
                        item["truth"] = digest(r["gts"]["payload_json"])
                    rows.append(item)
                out[path.stem] = rows
    return snapshot


def metrics(rows):
    if not rows:
        return None
    for row in rows:
        require(row["score"] == row["acc"] == row["success"] == int(row["judge_state"] == "PASS"),
                "strict label drift")
        require(row["judge_state"] in ("PASS", "FAIL", "UNKNOWN"), "unknown state")
        require(0 <= row["pi_tool_rounds"] <= row["pi_tool_calls"], "missing tool counts")
        for key in ("trajectory_execution_seconds", "trajectory_generation_seconds", "trajectory_tool_seconds"):
            require(isfinite(row[key]) and row[key] >= 0, f"bad {key}")
    rounds = sum(r["pi_tool_rounds"] for r in rows)
    calls = sum(r["pi_tool_calls"] for r in rows)
    timed = [r["trajectory_execution_seconds"] for r in rows]
    lengths = [r["pi_v8_generated"] if "pi_v8_generated" in r else
               (r.get("trajectory_timeout_partial_generation_tokens") or r["trajectory_generated_tokens_observed"])
               for r in rows]
    pos = [v for v, r in zip(lengths, rows) if r["success"]]
    per_question = [r["pi_tool_calls"] / r["pi_tool_rounds"] for r in rows if r["pi_tool_rounds"]]
    return dict(n=len(rows), passed=sum(int(r["success"]) for r in rows),
                accuracy=mean(r["success"] for r in rows), states=dict(Counter(r["judge_state"] for r in rows)),
                reasons=dict(Counter(r["judge_reason"] for r in rows if not r["success"])),
                timeouts=sum(bool(r["trajectory_timeout"]) for r in rows),
                rounds=rounds / len(rows), calls=calls / len(rows),
                per_round=mean(per_question) if per_question else None,
                pooled_calls_per_round=calls / rounds if rounds else None,
                parallel_share=sum(r["pi_parallel_rounds"] for r in rows) / rounds if rounds else None,
                no_round=len(rows) - len(per_question),
                seconds=mean(timed), p50=median(timed), p90=sorted(timed)[ceil(.9 * len(timed)) - 1],
                generation=mean(r["trajectory_generation_seconds"] for r in rows),
                tool=mean(r["trajectory_tool_seconds"] for r in rows),
                tokens=mean(lengths), correct_median_tokens=median(pos) if pos else None,
                correct_p90_tokens=sorted(pos)[ceil(.9 * len(pos)) - 1] if pos else None)


def pair(left, right):
    def indexed(rows):
        result = {(r["task"], r["truth"], r["prompt"]): r for r in rows}
        require(len(result) == len(rows) == len({r["task"] for r in rows}), "duplicate validation question")
        return result

    a, b = indexed(left), indexed(right)
    require(a.keys() == b.keys(), "unpaired validation data")
    common = [i for i in a if a[i]["success"] and b[i]["success"]]
    lost = sum(1 for i in a if a[i]["success"] and not b[i]["success"])
    gained = sum(1 for i in a if b[i]["success"] and not a[i]["success"])
    n = lost + gained
    p = min(1., 2 * sum(comb(n, j) for j in range(min(gained, lost) + 1)) / 2**n)
    non_timeout = [i for i in a if not a[i]["trajectory_timeout"] and not b[i]["trajectory_timeout"]]
    differences = {i: a[i]["trajectory_execution_seconds"] - b[i]["trajectory_execution_seconds"] for i in a}
    return dict(gained=gained, lost=lost, both_right=len(common), neither=len(a)-n-len(common),
                no_timeout_left=metrics([a[i] for i in non_timeout]),
                no_timeout_right=metrics([b[i] for i in non_timeout]),
                seconds_saved=sum(differences.values()), median_paired_seconds_saved=median(differences.values()),
                timeout_seconds_saved=sum(differences[i] for i in a if i not in non_timeout),
                exact_p=p, both_right_left=metrics([a[i] for i in common]),
                both_right_right=metrics([b[i] for i in common]),
                faster=sum(b[i]["trajectory_execution_seconds"] < a[i]["trajectory_execution_seconds"] for i in a),
                fewer_rounds=sum(b[i]["pi_tool_rounds"] < a[i]["pi_tool_rounds"] for i in a))


def train(rows, apply):
    from llin_verl.pi_v8_efficiency import candidate
    from scripts.audit_pi_v8_efficiency import normalized

    groups = defaultdict(list)
    for r in rows:
        groups[r["step"], r["pi_eff_group"]].append(r)
    counts = Counter()
    details = []
    for (step, uid), group in groups.items():
        require(len(group) == 8 and len({r["prompt"] for r in group}) == 1, "bad prompt group")
        require(len({r["pi_eff_policy"] for r in group}) == 1, "mixed versions")
        require(all(r["pi_eff_relative"] and r["pi_v8_budget_limit"] == 4096 for r in group), "wrong preset")
        verified = all(r["pi_eff_verified"] for r in group)
        y = [r["success"] for r in group]
        lengths = [r["pi_v8_generated"] for r in group]
        d = [r["pi_eff_repeated_reads"] for r in group]
        proposed = candidate(y, lengths, d, relative=True) if verified else y
        expected = proposed if apply else y
        active = [i for i, r in enumerate(group) if r["trajectory_active_response_tokens"]]
        if active:
            require(len(active) >= 6 and set(y[i] for i in active) == {0, 1}, "gate activated uniform group")
            require(all(group[i]["train_mask"] and group[i]["pi_v8_behavior_valid"] and
                        group[i]["pi_v8_behavior_version"] == group[i]["pi_eff_policy"] for i in active),
                    "ineligible action")
            z = dict(zip(active, normalized([expected[i] for i in active])))
        else:
            z = {}
        counts["effective"] += int(bool(active))
        counts["active_rows"] += len(active)
        counts["candidate_groups"] += int(proposed != y)
        counts["applied_groups"] += int(expected != y)
        counts["unknown_groups"] += int(any(r["judge_state"] == "UNKNOWN" for r in group))
        counts["all_correct"] += int(sum(y) == 8)
        counts["all_wrong"] += int(not any(y) and all(r["judge_state"] == "FAIL" for r in group))
        require(all(isclose(r["pi_eff_candidate"], proposed[i], abs_tol=1e-6) and
                    isclose(r["pi_eff_applied"], expected[i], abs_tol=1e-6)
                    for i, r in enumerate(group)), "wrong applied reward")
        for i, r in enumerate(group):
            require(isclose(r["trajectory_advantage_mean"], z.get(i, 0), abs_tol=2e-5), "advantage drift")
            if proposed[i] != y[i]:
                require(i in active and y[i] and z[i] > 0, "incorrect reward target")
                details.append(dict(step=step, group=uid, length=lengths[i], candidate=proposed[i],
                                    applied=expected[i], advantage=z[i], repeated=d[i]))
    return dict(counts=dict(counts), details=details, metrics=metrics(rows))


def analyze(snap):
    report, inputs, vals = {}, {}, {}
    for arm in ARMS:
        logs = snap[arm]["rollouts"]
        require(set(logs) == {"1", "2"} and all(len(rs) == 32 for rs in logs.values()), "incomplete training")
        inputs[arm] = {s: Counter(r["prompt"] for r in rs) for s, rs in logs.items()}
        require(all(len(c) == 4 and set(c.values()) == {8} for c in inputs[arm].values()), "bad batch")
        v = snap[arm]["validation"]
        require("0" in v and all(len(rows) == 32 for rows in v.values()), "incomplete validation")
        require(not {r["prompt"] for vs in v.values() for r in vs}.intersection(
            r["prompt"] for g in logs.values() for r in g), "validation overlap")
        end = str(max(map(int, v)))
        vals[arm] = v["0"], v[end]
        report[arm] = dict(update_version=int(end), before=metrics(v["0"]), after=metrics(v[end]),
                           change=pair(*vals[arm]), training=train(sum(logs.values(), []), arm == "relative"))
    report["matched_train_per_batch"] = inputs["strict"] == inputs["relative"]
    report["matched_train_overall"] = sum(inputs["strict"].values(), Counter()) == sum(
        inputs["relative"].values(), Counter())
    active_sets = [{r["prompt"] for batch in snap[arm]["rollouts"].values() for r in batch
                    if r["trajectory_active_response_tokens"]} for arm in ARMS]
    report["common_active_prompts"] = len(active_sets[0] & active_sets[1])
    report["initial_pair"] = pair(vals["strict"][0], vals["relative"][0])
    report["final_pair"] = pair(vals["strict"][1], vals["relative"][1])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--collect", type=Path, help="directory with strict and relative runs")
    mode.add_argument("--analyze", type=Path, help="anonymous JSON snapshot")
    args = parser.parse_args()
    if args.collect:
        result = collect(args.collect)
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        result = analyze(json.loads(args.analyze.read_text(encoding="utf-8")))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
