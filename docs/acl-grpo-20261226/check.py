"""Recount verifier changes from anonymized group counts. Python 3.10+, no dependencies."""

import argparse
import csv
import json
import math
from collections import Counter
from itertools import combinations_with_replacement, product
from pathlib import Path


STAGES = ("H", "S", "C", "A")
TABLE = Path(__file__).with_name("group-paths.csv")


def read_groups():
    """Each record represents groups with the same multiset of eight verdict paths."""
    with TABLE.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            count = int(row.pop("groups"))
            paths = []
            for path, value in row.items():
                n = int(value)
                if len(path) != len(STAGES) or set(path) - set("PFU") or n < 0:
                    raise ValueError(f"Invalid path or frequency on line {reader.line_num}")
                paths.extend([path] * n)
            if len(paths) != 8 or count < 1:
                raise ValueError(f"Invalid group on line {reader.line_num}")
            for _ in range(count):
                yield tuple(zip(*paths, strict=True))


def active(labels):
    # read_groups checks the archive size. The rule itself works for any n >= 2.
    return set(labels) == {"P", "F"}


def advantages(labels):
    """One scalar per response, before any token weighting, clipping or KL term."""
    n = len(labels)
    if not active(labels):
        return (0.0,) * n
    k = labels.count("P")
    scale = math.sqrt(k * (n - k) / (n * (n - 1))) + 1e-6
    return tuple(((x == "P") - k / n) / scale for x in labels)


def compare(groups, left, right):
    out = Counter()
    for group in groups:
        a, b = group[left], group[right]
        changed = sum(x != y for x, y in zip(a, b, strict=True))
        out["relabeled"] += changed
        if active(a) != active(b):
            out["entered" if active(b) else "exited"] += 1
            out["switched"] += len(a)
            out["own"] += changed
            out["peer"] += len(a) - changed
            if "U" in a or "U" in b:
                out["peer_unknown"] += len(a) - changed
        elif active(a) and changed:
            out["retained_with_edits"] += 1
            if a.count("P") != b.count("P"):
                out["retained_peers"] += len(a) - changed
        elif not active(a):
            out["edited_but_skipped"] += changed
    return out


def displacement(groups, left, right):
    """Pool absolute changes across responses before computing the unchanged share."""
    same, edited = [], []
    for group in groups:
        a, b = group[left], group[right]
        old, new = advantages(a), advantages(b)
        for u, v, x, y in zip(a, b, old, new, strict=True):
            if x != y:
                (same if u == v else edited).append(abs(x - y))
    peer = math.fsum(same)
    total = peer + math.fsum(edited)
    share = f"{peer / total:.4%}" if total else "undefined"
    return len(same), len(same) + len(edited), round(peer, 5), round(total, 5), share


def verify_archive(root, groups):
    """Cross-check the public counts against existing internal verdicts. No scoring."""
    def load_run(folder):
        source = root / folder / "train.json"
        batches = json.loads(source.read_text(encoding="utf-8-sig"))["C"]
        by_group = {(g["step"], g["g"]): g for g in batches}
        if (len(batches) != 256 or set(by_group) != set(product(range(121, 185), range(1, 5)))
                or len({g["task"] for g in batches}) != 256
                or len({g["k"] for g in batches}) != 256):
            raise ValueError("Unexpected batch, group or prompt identifiers")
        return by_group

    first = load_run("pi-v8-sft-efficiency-20261223")
    later = load_run("pi-v8-scorer-c-20261223")
    with (root / "pi-v8-47-fields-20261224/review_47.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        decisions = list(csv.DictReader(stream))
    reviewed = {tuple(map(int, r["轨迹"].split("/"))): r for r in decisions}
    accepted = {key for key, row in reviewed.items()
                if row["建议"] == "改判通过" and row["原SQL核验"] == "PASS"}
    if len(decisions) != 47 or len(reviewed) != 47 or len(accepted) != 8:
        raise ValueError("Unexpected field review size")

    code = {"PASS": "P", "FAIL": "F", "UNKNOWN": "U"}
    selected, archive = set(), Counter()
    originally_active = []
    for key, before in first.items():
        after = later[key]
        if any(before[k] != after[k] for k in ("k", "task", "kind")):
            raise ValueError("Replays disagree on group identity")
        left, right = before["rows"], after["rows"]
        if len(left) != 8 or len(right) != 8:
            raise ValueError("Incomplete replay group")
        historical = [code[r[0]] for r in left]
        if any(active(historical) != (r[2] > 0) for r in left):
            raise ValueError("Historical gate disagrees with recorded active tokens")
        if active([code[r[1]] for r in right]) and all(
            r[9] == "format_fields" for r in right if r[1] == "FAIL"
        ):
            selected.update((*key, i) for i, r in enumerate(right, 1) if r[1] == "FAIL")

        paths = []
        for i, (x, y) in enumerate(zip(left, right, strict=True), 1):
            # Only the replayed verdict (1) and its reason (9) may change.
            if x[0] != y[0] or x[2:9] != y[2:9] or x[10:] != y[10:]:
                raise ValueError("Responses are not aligned across replays")
            corrected = (*key, i) in accepted
            if corrected and y[2] > 0:
                originally_active.append(y[2])
            paths.append((code[x[0]], code[x[1]], code[y[1]], "P" if corrected else code[y[1]]))
        archive[tuple(sorted(paths))] += 1

    if selected != set(reviewed) or len({p[:2] for p in selected}) != 26:
        raise ValueError("Review does not match the field-only negative groups")
    released = Counter(tuple(sorted(zip(*g, strict=True))) for g in groups)
    if archive != released:
        raise ValueError("Archive and released group counts differ")
    print("Archive matched all 256 groups and 2,048 masks. Originally active alias edits",
          len(originally_active), "action positions", sum(originally_active))


def switch_floor(before, after, flows):
    """Bound switches for unedited responses with verdict totals but no group links."""
    net = 8 * (after - before)
    # In an expansion, an edited entrant must be judged afterwards. For a contraction
    # an edited exit must have been judged beforehand. Unresolved responses cannot count.
    side = 1 if net > 0 else 0
    possible = sum(n for pair, n in flows.items() if pair[0] != pair[1] and pair[side] != "U")
    return max(0, abs(net) - possible)


def check_calibration(root):
    """Earlier 32-prompt panels have aggregate transitions only."""
    panels = None
    if root is not None:
        path = root / "pi-v8-paired-t06-20261215/reward-replay-20261215.json"
        panels = json.loads(path.read_text(encoding="utf-8-sig"))
    with TABLE.with_name("calibration.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))

    keys = {(r["temperature"], r["model"]) for r in rows}
    if len(rows) != 4 or keys != set(product(("0.6", "1.0"), ("base", "step15"))):
        raise ValueError("Expected four calibration panels")
    print("temperature  model  passes-before/after  eligible-before/after  edits  peer-min")
    floors = []
    for row in rows:
        temp, model = row["temperature"], row["model"]
        before, after = int(row["groups_before"]), int(row["groups_after"])
        flows = Counter({a + b: int(row[a + b]) for a, b in product("PFU", repeat=2)})
        if (flows.total() != 256 or min(flows.values()) < 0
                or any(n < 0 or n > 32 for n in (before, after))):
            raise ValueError("Invalid calibration counts")
        if panels is not None:
            source = panels[{"0.6": "t06", "1.0": "t10"}[temp]][model]
            counts = Counter()
            for pair, count in source["transitions"].items():
                x, y = pair.split("->")
                counts[x[0] + y[0]] += count
            sizes = tuple(p["by_size"]["8"]["counts"]["mixed"] for p in (source["old"], source))
            if flows != counts or (before, after) != sizes:
                raise ValueError("Calibration counts differ from their archive")
        old_pass = sum(n for (x, _), n in flows.items() if x == "P")
        new_pass = sum(n for (_, y), n in flows.items() if y == "P")
        edits = sum(n for (x, y), n in flows.items() if x != y)
        floors.append(switch_floor(before, after, flows))
        print(temp, model, f"{old_pass}/{new_pass}", f"{before}/{after}", edits, floors[-1])
    if sum(floors) != 61:
        raise ValueError("Unexpected minimum switch count for the calibration panels")


def check_bounds():
    """Check all size-eight multisets of paired verdicts, ignoring order within a group."""
    maximum = 0
    for pairs in combinations_with_replacement(list(product("PFU", repeat=2)), 8):
        a, b = zip(*pairs, strict=True)
        delta = [abs(x - y) for x, y in zip(advantages(a), advantages(b), strict=True)]
        total = math.fsum(delta)
        if not total:
            continue
        same = math.fsum(d for d, (x, y) in zip(delta, pairs, strict=True) if x == y)
        share = same / total
        maximum = max(maximum, share)
        if "U" not in a + b:
            one_way = ("P", "F") not in pairs or ("F", "P") not in pairs
            if share > 0.5 + 1e-12 or (one_way and not math.isclose(share, 0.5)):
                raise ValueError(f"Binary bound failed for {pairs}")
        elif sum(x != y for x, y in pairs) == 1:
            x, y = next((x, y) for x, y in pairs if x != y)
            m = b.count(y) if x == "U" else a.count(x)
            if not math.isclose(share, 1 - 1 / (2 * m)):
                raise ValueError(f"Single unresolved verdict identity failed for {pairs}")
    if not math.isclose(maximum, 13 / 14):
        raise ValueError(f"Unexpected size-eight maximum {maximum}")
    print(f"Size-eight bounds verified. Maximum unchanged share {maximum:.4%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Optional internal outputs directory")
    args = parser.parse_args()
    groups = list(read_groups())
    if args.archive is not None:
        verify_archive(args.archive, groups)
    print("stage  pass  fail  unknown  active-groups  active-responses  active-pass  active-fail")
    for k, name in enumerate(STAGES):
        labels = Counter(x for group in groups for x in group[k])
        eligible = [g[k] for g in groups if active(g[k])]
        used = Counter(x for rows in eligible for x in rows)
        print(name, labels["P"], labels["F"], labels["U"], len(eligible),
              used.total(), used["P"], used["F"])
    columns = ("relabeled", "entered", "exited", "switched", "own", "peer",
               "peer_unknown", "retained_with_edits", "retained_peers", "edited_but_skipped")
    print("from/to", *columns)
    for left, right in [(0, 1), (1, 2), (2, 3), (0, 3)]:
        counts = compare(groups, left, right)
        label = f"{STAGES[left]}/{STAGES[right]}"
        print(label, *(counts[key] for key in columns))
        edits = Counter(x + y for g in groups for x, y in zip(g[left], g[right], strict=True)
                        if x != y)
        floor = switch_floor(counts["exited"], counts["entered"], edits)
        if floor > counts["peer"]:
            raise ValueError("Aggregate bound exceeds exact count")
        print("  verdict edits", dict(sorted(edits.items())), "peer minimum", floor)
    histories = Counter("".join("1" if active(rows) else "0" for rows in g) for g in groups)
    print("group eligibility H/S/C/A", dict(sorted(histories.items())))
    recovered = [g for g in groups if "U" in g[0] and active(g[1])]
    profile = Counter((g[0].count("U"), g[1].count("P")) for g in recovered)
    print("H/S recovered groups by (initial unknowns, resulting passes)",
          dict(sorted(profile.items())))
    print("comparison  groups  peer-n  changed-n  peer-L1  total-L1  peer-share")
    for subset, label in [(groups, "all"),
                          ([g for g in groups if "U" not in g[0]], "fully-judged"),
                          ([g for g in groups if "U" in g[0]], "initial-unknown")]:
        print("H/S", label, len(subset), *displacement(subset, 0, 1))
    for left, right in [(1, 2), (2, 3), (0, 3)]:
        print(f"{STAGES[left]}/{STAGES[right]}", "all", len(groups),
              *displacement(groups, left, right))
    expected = {"0000": 124, "0110": 3, "0111": 15, "1000": 1, "1110": 2, "1111": 111}
    if len(groups) != 256 or histories != expected:
        raise ValueError("Unexpected group count or eligibility paths")
    if any(compare(groups, l, r)["peer"] != n
           for l, r, n in [(0, 1, 129), (1, 2, 0), (2, 3, 32), (0, 3, 122)]):
        raise ValueError("Unexpected number of unchanged verdicts switching eligibility")
    check_bounds()
    check_calibration(args.archive)


if __name__ == "__main__":
    main()
