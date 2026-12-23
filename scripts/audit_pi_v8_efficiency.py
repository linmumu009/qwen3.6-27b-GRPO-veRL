"""Replay anonymous pre-budget PI groups or verify a live dual-score dump."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from math import ceil
from pathlib import Path
from statistics import mean, median, stdev
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llin_verl.pi_v8_efficiency import candidate


def normalized(values):
    mu, sd = mean(values), stdev(values)
    return [(value - mu) / (sd + 1e-6) for value in values]


def historical(path, tag):
    # The old active count is only meaningful on unmasked, pre-budget mixed groups.
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["tag"] != tag:
            continue
        for group in record["groups"].values():
            yield record["n"], [dict(judge_state=x[0], judge_reason=x[1], train_mask=x[2],
                success=x[3], score=x[4], trajectory_active_response_tokens=x[7],
                trajectory_advantage_mean=x[8], pi_v8_generated=x[7]) for x in group]


def live(paths):
    for path in paths:
        groups = defaultdict(list)
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            groups[r["step"], r["pi_eff_group"]].append(r)
        for (step, _), rows in groups.items():
            if len({r["input"] for r in rows}) != 1 or len({r["pi_eff_policy"] for r in rows}) != 1:
                raise ValueError("mixed prompt or policy")
            yield step, rows


def summary(groups, *, is_live=False):
    counts, lengths, deltas, penalties, cases = Counter(), [], [], [], []
    for step, rows in groups:
        if len(rows) != 8:
            raise ValueError("incomplete dump")
        counts["groups"] += 1
        y = [float(r["success"]) for r in rows]
        if any(r["score"] != r["success"] or r["success"] != (r["judge_state"] == "PASS") for r in rows):
            raise ValueError("strict label or score drift")
        counts["pass"] += int(sum(y))
        counts["samples"] += len(y)
        counts["all_correct"] += int(sum(y) == 8)
        counts["unknown"] += sum(r["judge_state"] == "UNKNOWN" for r in rows)
        counts["timeouts" if is_live else "legacy_empty_or_incomplete"] += sum(
            r.get("trajectory_timeout", r["judge_reason"] == "trajectory_log_or_runtime_incomplete"
                  and not r["trajectory_active_response_tokens"]) for r in rows)
        d = [r.get("pi_eff_repeated_reads", 0) for r in rows]
        if is_live:
            counts["repeated_reads"] += sum(d)
        active = [r["trajectory_active_response_tokens"] > 0 for r in rows]
        counts["effective_groups"] += int(any(active))
        if not all(active):
            if is_live and any(r["pi_eff_candidate"] != r["success"]
                               or r["pi_eff_applied"] != r["success"] for r in rows):
                raise ValueError("shaped an incomplete or inactive group")
            continue
        if not all(r["train_mask"] for r in rows) or sum(y) in (0, 8):
            raise ValueError("unexpected active group")
        counts["complete_mixed"] += 1
        fallback = is_live and not all(r.get("pi_eff_verified", True) for r in rows)
        if fallback:
            if any(r["pi_eff_candidate"] != r["success"] or r["pi_eff_applied"] != r["success"]
                   for r in rows):
                raise ValueError("shaped a group without verified inputs")
            counts["unverified_fallback"] += 1
        n = [r["pi_v8_generated"] for r in rows]
        lengths.extend(size for size, label in zip(n, y) if label)
        counts["easy"] += int(5 <= sum(y) <= 7)
        variants = {r.get("pi_eff_relative", False) for r in rows}
        if len(variants) != 1:
            raise ValueError("mixed PI length settings within group")
        proposed = y if fallback else candidate(y, n, d, relative=variants.pop())
        before, after = normalized(y), normalized(proposed)
        if proposed != y:
            counts["changed_groups"] += 1
        applied = y
        if is_live:
            if any(abs(r["pi_eff_candidate"] - p) > 1e-6 for r, p in zip(rows, proposed)):
                raise ValueError("live reward disagrees with replay")
            applied = [r["pi_eff_applied"] for r in rows]
            if applied != y and any(abs(u-v) > 1e-6 for u, v in zip(applied, proposed)):
                raise ValueError("unknown reward vector")
        expected = normalized(applied)
        for i, r in enumerate(rows):
            if abs(r["trajectory_advantage_mean"] - expected[i]) > 2e-5:
                raise ValueError(f"advantage mismatch at step {step}")
            if ((after[i] > 0) != bool(y[i]) or (not y[i] and proposed[i] != 0)
                    or (y[i] and not .95 <= proposed[i] <= 1)):
                raise ValueError("wrong sign or rewarded failure")
            if y[i]:
                counts["eligible_correct"] += 1
                counts["correct_mass_before"] += before[i] * n[i]
                counts["correct_mass_after"] += after[i] * n[i]
            if proposed[i] != y[i]:
                penalties.append(y[i] - proposed[i])
                deltas.append(after[i] - before[i])
                counts["deducted_but_advantage_increased"] += int(after[i] > before[i])
                cases.append([step, n[i], *[round(v, 6) for v in (proposed[i], before[i], after[i])]])
    return dict(counts=dict(counts), correct_generated_complete_mixed=(
        [median(lengths), sorted(lengths)[ceil(.9 * len(lengths)) - 1]] if lengths else None),
        changed_passes=len(cases), mean_deduction=mean(penalties) if penalties else 0,
        mean_advantage_delta=mean(deltas) if deltas else 0, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    kind = parser.add_mutually_exclusive_group(required=True)
    kind.add_argument("--history", type=Path)
    kind.add_argument("--live", type=Path, nargs="+")
    parser.add_argument("--tag", default="C")
    args = parser.parse_args()
    results = summary(historical(args.history, args.tag) if args.history else live(args.live),
                      is_live=bool(args.live))
    print(json.dumps(results, ensure_ascii=False))
