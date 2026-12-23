"""Offline length sweep on anonymous PI v8 replay groups. No trainer imports.

Use the JSON snapshots produced by the SQL replay. Per-group fields are step,
g (1-based), kind, rows, and (for the probe) telemetry. Each row is recorded
state, replay state, active action count, reconstructed length, thought estimate,
rounds, calls, dictionary flag, bash count, replay reason, generated, duplicate
reads, recorded reason. Counts from a disabled historical mask are not lengths.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llin_verl.grpo_group_gate import strict_correctness_group_stats
from llin_verl.pi_v8_efficiency import candidate
from scripts.audit_pi_v8_efficiency import normalized


CONFIGS = [(1024, 1.25), (512, 1.25), (512, 1.15), (384, 1.15), (384, 1.10)]


def active(group, states):
    if len(states) != 8 or any(s not in {"PASS", "FAIL", "UNKNOWN"} for s in states):
        raise ValueError("expected eight strict outcomes")
    allowed = [s != "UNKNOWN" for s in states]
    versions = expected = None
    if "telemetry" in group:
        logs = group["telemetry"]
        versions = [t["pi_v8_behavior_version"] for t in logs]
        expected = logs[0]["pi_eff_policy"]
        if expected is None or expected < 0:
            return False
        allowed = [ok and t["pi_v8_behavior_valid"] and not t["trajectory_timeout"]
                   and not t["pi_v8_budget_hit"] and t["pi_eff_policy"] == expected
                   and 0 < t["pi_v8_final_turn"] <= t["pi_v8_generated"] == row[10] <= t["pi_v8_budget_limit"]
                   for ok, t, row in zip(allowed, logs, group["rows"], strict=True)]
    mask, _ = strict_correctness_group_stats([group["g"]] * 8, [s == "PASS" for s in states],
                                            allowed, versions, expected, 8)
    return all(mask)


def relative(labels, lengths, repeats, floor, alpha):
    """Mirror production B at 1024/1.25. Vary only the two length parameters."""
    if (len(labels) != 8 or len(lengths) != 8 or len(repeats) != 8 or not 5 <= sum(labels) <= 7
            or any(y not in (0, 1) for y in labels) or any(not 0 < n <= 4096 for n in lengths)):
        return list(labels), None
    threshold = max(floor, alpha * median(n for n, y in zip(lengths, labels, strict=True) if y))
    weight = (sum(labels) - 4) / 3
    scores = []
    for y, n, d in zip(labels, lengths, repeats, strict=True):
        length = min(1., max(0., (n - threshold) / threshold))
        duplicate = min(1., max(0., d / 2))
        scores.append(y * (1 - weight * (.04 * length + .01 * duplicate)))
    return scores, threshold


def sweep(groups, floor, alpha, *, measured_only=False):
    stats = Counter()
    cases = []
    before = after = 0.
    gaps = []
    for group in groups:
        rows = group["rows"]
        if not active(group, [r[1] for r in rows]):
            continue
        measured = all(r[10] or r[2] for r in rows)
        if measured_only and not measured:
            continue
        lengths = [r[10] or r[2] or r[3] for r in rows]
        labels = [int(r[1] == "PASS") for r in rows]
        repeats = [r[11] for r in rows]
        positive = [i for i, y in enumerate(labels) if y]
        scores, threshold = relative(labels, lengths, repeats, floor, alpha)
        if (floor, alpha) == CONFIGS[0] and scores != candidate(labels, lengths, repeats):
            raise ValueError("production score mismatch")
        z0, z = normalized(labels), normalized(scores)
        for y, score, a in zip(labels, scores, z, strict=True):
            if not (.95 <= score <= 1 and a > 0 if y else score == 0 and a < 0):
                raise ValueError("strict score or advantage sign violation")
        stats["mixed"] += 1
        stats["all_positive"] += len(positive)
        before += sum(lengths[i] * z0[i] for i in positive)
        after += sum(lengths[i] * z[i] for i in positive)
        if threshold is None:
            continue
        stats["eligible"] += 1
        stats["positive"] += len(positive)
        stats["groups"] += int(scores != labels)
        stats["floor_groups"] += int(threshold == floor)
        shortest, longest = (fn(positive, key=lengths.__getitem__) for fn in (min, max))
        gaps.append(z[shortest] - z[longest])
        m = median(lengths[i] for i in positive)
        thought = median(rows[i][4] for i in positive)
        calls = median(rows[i][6] for i in positive)
        for i in positive:
            penalty = 1 - scores[i]
            bucket = "short" if lengths[i] <= 512 else "middle" if lengths[i] <= 1024 else "tail"
            stats[bucket] += 1
            stats["up"] += int(z[i] > z0[i] + 1e-8)
            stats["down"] += int(z[i] < z0[i] - 1e-8)
            if penalty > 0:
                stats["hit"] += 1
                stats["hit_" + bucket] += 1
                stats["ge01"] += int(penalty >= .01 - 1e-12)
                stats["le_median"] += int(lengths[i] <= m)
                stats["low_thought_calls"] += int(rows[i][4] <= thought and rows[i][6] <= calls)
                stats["hit_down"] += int(z[i] < z0[i] - 1e-8)
                stats["hit_up"] += int(z[i] > z0[i] + 1e-8)
        cases.append(dict(step=group["step"], group=group["g"], kind=group["kind"][0],
                          measured=measured, median=m, threshold=threshold, lengths=lengths,
                          labels=labels, scores=scores, before=z0, after=z))
    stats["gap"] = mean(gaps) if gaps else None
    stats["mass_pct"] = 100 * (after / before - 1) if before else None
    return dict(stats=dict(stats), cases=cases)


def report(groups):
    return dict(states=dict(Counter(r[1] for g in groups for r in g["rows"])),
                groups=len(groups), recorded_mixed=sum(active(g, [r[0] for r in g["rows"]]) for g in groups),
                full={f"{f}/{a:.2f}": sweep(groups, f, a) for f, a in CONFIGS},
                measured={f"{f}/{a:.2f}": sweep(groups, f, a, measured_only=True)["stats"] for f, a in CONFIGS})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="folder with train.json (C) and probe.json (P)")
    root = parser.parse_args().directory
    result = {}
    for file, tag in [("train", "C"), ("probe", "P")]:
        groups = json.loads((root / f"{file}.json").read_text(encoding="utf8"))[tag]
        result[file] = report(groups)
        print(file, result[file]["states"], result[file]["full"]["512/1.15"]["stats"])
    (root / "relative.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    main()
