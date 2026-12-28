"""Recount archived verdicts and coefficients. Python 3.10+, standard library only."""

import csv
import json
import re
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
STAGES = "HSCA"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_rows(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def group_rows(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return groups


def eligible(labels):
    return set(labels) == {"P", "F"}


def vector(labels):
    """The effective strict-outcome coefficient, before token weighting."""
    if not eligible(labels):
        return [0.0] * len(labels)
    rewards = [int(x == "P") for x in labels]
    mu, sigma = mean(rewards), stdev(rewards)  # denominator n-1
    return [(x - mu) / (sigma + 1e-6) for x in rewards]


def load_main():
    records = read_rows("responses.csv")
    groups = group_rows(records, ["group"])
    require(set(groups) == {(str(i),) for i in range(1, 257)}, "Group IDs do not match")
    require(all(len({r["category"] for r in g}) == 1 for g in groups.values()), "Category mismatch")
    print("Question groups", dict(Counter(g[0]["category"] for g in groups.values())))
    blocks = []
    for gid in range(1, len(groups) + 1):
        block = groups[str(gid),]
        block.sort(key=lambda r: int(r["slot"]))
        require([r["slot"] for r in block] == list("12345678"), "Incomplete or repeated slot")
        labels = {s: "".join(r[s] for r in block) for s in STAGES}
        require(all(r[s] in {"P", "F", "U"} for r in block for s in STAGES), "Invalid verdict")
        require(all(r["active_H"] == str(int(eligible(labels["H"]))) for r in block),
                "Recorded active indicator differs from H")
        blocks.append(labels)
    return records, blocks


def check_logged(blocks):
    """Compare with training-time means from a third export, before any revisions."""
    logged = read_rows("historical.csv")
    slots = {(int(r["group"]), int(r["slot"])): r for r in logged}
    require(len(slots) == len(logged) == 8 * len(blocks), "Historical alignment")
    gate = json.loads((HERE / "checks.json").read_text(encoding="utf-8"))["logged_gate"]
    counts = Counter()
    errors = []
    nonzero = 0
    for group, block in enumerate(blocks, 1):
        labels = block["H"]
        key = ("skipped_hard_gate_groups" if "U" in labels else "strict_mixed_groups" if eligible(labels)
               else "skipped_all_correct_groups" if "P" in labels else "skipped_all_wrong_groups")
        counts[key] += 1
        for i, coefficient in enumerate(vector(labels), 1):
            record = slots[group, i]
            verdict = record["verdict"]
            value = float(record["advantage_mean"])
            require(verdict == labels[i - 1] and int(record["trainable"]) == (verdict != "U")
                    and int(record["reward"]) == (verdict == "P"), "Historical label mismatch")
            require((int(record["active_positions"]) > 0) == (value != 0) == eligible(labels),
                    "Inconsistent historical mask")
            errors.append(abs(value - coefficient))
            nonzero += int(value != 0)
    counts.update(total_groups=len(blocks), effective_samples=nonzero,
                  skipped_samples=len(logged) - nonzero,
                  skipped_uniform_groups=counts["skipped_all_correct_groups"] + counts["skipped_all_wrong_groups"])
    require(counts == Counter(gate), "Logged gate totals disagree")
    require(max(errors) < 6e-7, "Logged means differ from the historical formula")
    print(f"Logged H means {len(errors)}, nonzero {nonzero}, max error {max(errors):.5e}")


def batch_structure(records):
    """Recount observed masks and lengths. Do not apply artificial erasures."""
    logged = {(r["group"], r["slot"]): r for r in read_rows("historical.csv")}
    positions, by_type, flags = Counter(), defaultdict(Counter), Counter()
    causes = defaultdict(set)
    for r in records:
        g = int(r["group"])
        b = (g - 1) // 4 + 1
        entry = logged[r["group"], r["slot"]]
        total = int(entry["total_positions_positive"])
        present = int(entry["output_present"])
        require(present == total == int(r["reason_H"] != "incomplete"), "Inconsistent output flags")
        steps = int(entry["active_positions"])
        require(steps >= 0 and (not steps or total), "Missing response with active positions")
        positions[g] += steps
        c = by_type[r["category"]]
        c["slots"] += 1
        if r["H"] == "U":
            reason = r["reason_H"]
            require(reason in ("incomplete", "unrecognized"), "Unknown source of missingness")
            c["U"] += 1
            c[reason] += 1
            flags[reason, present, total] += 1
            causes[b].add(reason)
    require(flags == {("incomplete", 0, 0): 76, ("unrecognized", 1, 1): 48},
            "Original U records with and without output")
    categories = {k: (v["slots"], v["U"], v["unrecognized"]) for k, v in sorted(by_type.items())}
    require(categories == {"audit": (216, 9, 1), "delta": (176, 22, 13), "multi": (304, 25, 10),
                           "percentile": (424, 39, 17), "single": (280, 12, 1),
                           "top_day": (264, 1, 1), "winner": (200, 15, 5), "write": (184, 1, 0)},
            "Recorded task categories")
    print("H categories (slots, U, unsupported SQL)", categories)
    print("H unresolved (reason, output present, positive total positions)", dict(flags))
    grids, lengths, stats = Counter(), {}, defaultdict(Counter)
    for b in range(1, 65):
        row = [positions[g] for g in range(4*b - 3, 4*b + 1)]
        lengths[b] = row
        active = [x for x in row if x > 0]
        unequal = len(set(active)) > 1
        m = len(active)
        grids[bool(causes[b]), m] += 1
        source = "+".join(sorted(causes[b])) or "none"
        stats[source].update(batches=1, mixed=m, positions=sum(active),
                             multiple=int(m >= 2), unequal=int(unequal))
    no_u, has_u = [[grids[flag, m] for m in range(5)] for flag in (False, True)]
    require(no_u == [0, 2, 5, 4, 3] and has_u == [4, 21, 18, 7, 0],
            "Active group count by U status")
    print("Batches with 0 to 4 active groups, without U and with U", no_u, has_u)
    keys = ("batches", "mixed", "positions", "multiple", "unequal")
    summary = {s: tuple(r[k] for k in keys) for s, r in stats.items()}
    require({s: (*v[:3], v[4]) for s, v in summary.items()} == {
        "none": (14, 36, 155851, 11), "unrecognized": (10, 20, 75065, 7),
        "incomplete": (20, 31, 137408, 10), "incomplete+unrecognized": (20, 27, 101341, 8)
    }, "Batch-level evidence")
    totals = tuple(map(sum, zip(*summary.values(), strict=True)))
    require(totals == (64, 114, 469665, 37, 36), "Number of distinct within-batch lengths")
    print("Historical batches, active groups, positions, multi-group, unequal", totals)
    for s, counts in sorted(summary.items()):
        print("  ", s, counts)
    examples = {3: [1634, 2849, 8031, 7292], 10: [5162, 3549, 0, 0],
                23: [2905, 0, 0, 2905], 48: [0, 3343, 4628, 0]}
    require({b: lengths[b] for b in examples} == examples, "Examples of recorded token counts")
    require(all(not causes[b] for b in (3, 10, 23)) and len(causes[48]) == 2, "Example U types")
    print("Recorded positions by group in selected batches", examples)
    return summary, lengths, categories


def old_text():
    """Only the saved group totals are needed. No revised per-slot labels are inferred."""
    groups = sorted(read_rows("free_form.csv"), key=lambda g: int(g["group"]))
    diagnostics = read_rows("free_reviews.csv")
    unresolved = {(int(t["group"]), int(t["slot"])) for t in diagnostics}
    require([int(g["group"]) for g in groups] == list(range(1, 261)), "Text group order")
    require(len(unresolved) == len(diagnostics) == 366 and unresolved ==
            {(j, i) for j, g in enumerate(groups, 1)
             for i, v in enumerate(g["original_order"], 1) if v == "U"}, "Text U coverage")
    require(Counter(t["reason"] for t in diagnostics) ==
            {"presentation": 345, "unsupported": 4, "incomplete": 17}, "Text diagnoses")
    margins, summary = {}, {}
    for version in ("old", "first", "second"):
        counts = [tuple(int(g[version + "_" + letter]) for letter in "PFU") for g in groups]
        require(all(sum(row) == 8 and min(row) >= 0 for row in counts), "Eight responses")
        if version == "old":
            for g, row in zip(groups, counts, strict=True):
                require(row == tuple(g["original_order"].count(t) for t in "PFU"),
                        "Original text judgments")
                p, f, _ = row
                on = eligible(g["original_order"])
                require((int(g["positive"]), int(g["negative"])) == (p*on, f*on),
                        "Original text advantage signs")
        else:
            for g, old, curr in zip(groups, margins["old"], counts, strict=True):
                require(curr[0] >= old[0] and curr[1] >= old[1] and
                        0 <= old[2] - curr[2] <= int(g["ambiguous_U"]),
                        "Incompatible with the original review scope")
        margins[version] = counts
        summary[version] = [int(p > 0 and f > 0 and u == 0) for p, f, u in counts]
        print("Text", version, *(sum(x) for x in zip(*counts)), sum(summary[version]))
    require([sum(summary[v]) for v in summary] == [80, 138, 159], "Text active groups")
    require([sum(any(v[j:j+4]) for j in range(0, 260, 4)) for v in summary.values()]
            == [51, 64, 64], "Archive gate counts")
    return summary


def logged_norms(sizes):
    raw = json.loads((HERE / "checks.json").read_text(encoding="utf-8"))["training_loss"]
    require(raw["groups_per_batch"] == 4 and raw["global_norm_cap"] == 1
            and raw["mean"] == "active_positions", "Historical clipping configuration")
    by_batch = {}
    for update in raw["updates"]:
        b = (update["first_group"]-1)//4 + 1
        require(b not in by_batch and 4*b-3 == update["first_group"], "Norm batch number")
        require(sum(sizes[b]) == update["positions"] > 0
                and sum(n > 0 for n in sizes[b]) == update["mixed"], "Norm denominator")
        by_batch[b] = update
    require(sorted(by_batch) == [3, 8, *range(32, 42), *range(44, 63), 64], "Norm coverage")
    window = raw["update_window"]
    interval = list(range(window["first_batch"], window["last_batch"]+1))
    steps = dict(zip(interval, window["step_after_update"], strict=True))
    skipped = [i for i, step in steps.items() if step is None]
    require(interval == list(range(32, 65)) and skipped == window["documented_skips"] == [42, 43, 63]
            and [v for v in steps.values() if v is not None] == list(range(141, 171))
            and steps[37] == 146 and steps[62] == 169 and steps[64] == 170, "Update window")
    require(all(bool(sum(sizes[b])) == (step is not None) == (b in by_batch)
                for b, step in steps.items()), "Active positions and the original optimizer calls")
    print("Structured H window", len(interval), "batches", len(interval)-len(skipped),
          "updates", skipped, "skipped")
    norms = [Decimal(row["grad_norm"]) for row in by_batch.values()]
    print("Historical norms", len(norms), min(norms), max(norms))
    return by_batch


def prior_validation():
    """Earlier single-answer evaluation, never pooled with training groups."""
    archive = json.loads((HERE / "checks.json").read_text(encoding="utf-8"))["prior_validation"]
    expected = {"base": (86, 77, 37, 11), "step15": (71, 93, 36, 7), "grpo8": (77, 84, 39, 8)}
    require(archive["shared_free_text_ids"] == 0 and archive["questions"] == 200
            and archive["samples_per_question_per_model"] == 1
            and set(archive["models"]) == set(expected), "Separate validation set")
    for key, model in archive["models"].items():
        totals, family = model["all"], model["audit"]
        require(sum(totals[v] for v in ("correct", "failed", "unknown")) == totals["n"] == 200
                and family["correct"] == 0 and family["failed"] + family["unknown"] == family["n"] == 20
                and (totals["correct"], totals["failed"], totals["unknown"], family["unknown"])
                == expected[key], "Original model summaries for completeness")
        print("Prior evaluation", key, "overall passes", totals["correct"],
              "of 200, completeness P F U", family["correct"], family["failed"], family["unknown"])
    reasons = archive["audit_unknown_evidence"]
    require(sum(reasons.values()) == sum(row[-1] for row in expected.values()) == 26
            and reasons == {"OK": 2, "counterexample": 21, "timeout": 2, "wrong_query_result": 1}
            and archive["count_pairs_on_unknown"] == {"counterexample": 20}
            and archive["count_challenges"] == 16, "Question-level evidence checks")
    print("Prior completeness: 26 unknown, 21 counterexample failures, 20 with both counts verified.")
    return archive


def family_changes(panels):
    """Count stored disagreements without assigning any answers or re-running checks."""
    groups = read_rows("free_form.csv")
    reviews = read_rows("free_reviews.csv")
    by_group = {int(g["group"]): g for g in groups}
    categories = ("audit", "delta", "multi", "percentile", "single", "top_day", "winner", "write")
    on = {key: {i for i, g in by_group.items() if int(g[key+"_P"]) and int(g[key+"_F"])
                and not int(g[key+"_U"])} for key in ("old", "first", "second")}
    require(on["old"] <= on["first"] <= on["second"], "Nested archived activation sets")
    rows = {}
    for cat in categories:
        subset = {i for i, g in by_group.items() if g["category"] == cat}
        counts = [len(subset & k) for k in on.values()]
        extra = sum(int(by_group[i]["extra_count_evidence"]) for i in subset)
        rows[cat] = (len(subset), *counts, extra)
        print("Category", cat, *rows[cat])
    require(sum(row[0] for row in rows.values()) == 260 and rows["audit"] == (29, 0, 7, 28, 85),
            "Completeness family coverage")
    audit = {i for i, g in by_group.items() if g["category"] == "audit"}
    case = json.loads((HERE / "checks.json").read_text(encoding="utf-8"))["completeness_family"]
    require(case["groups"] == sorted(audit)
            and case["shared_fragment"] == "没填全就报缺数据，填全了就给均值。", "Documented request family")
    branch = case["expected_branch"]
    require(branch["columns"] == ["total_gt_filled", "missing_required"]
            and branch["train"] == [[1, 1]] * len(audit)
            and branch["validation"] == [[1, 1]] * 20, "Reference branch coverage")
    print("Missing-data references among completeness questions: 29/29 training, 20/20 validation.")
    extra = {i: int(g["extra_count_evidence"]) for i, g in by_group.items()}
    require(all(extra[i] == int(g["second_P"])-int(g["first_P"]) >= 0
                and g["second_U"] == g["first_U"] for i, g in by_group.items()),
            "Recorded increments equal pass count differences")
    require({i for i, n in extra.items() if n} == audit - {179}
            and all(by_group[i]["first_U"] == "0" for i in audit), "One unchanged group")
    entries = on["second"] - on["first"]
    continuing = on["first"] & audit
    require(len(entries) == 21 and entries | continuing == audit - {179}
            and sum(extra[i] for i in entries) == 67 and sum(extra[i] for i in continuing) == 18,
            "Added passes by status")
    require(all(by_group[i]["old_P"] == by_group[i]["mixed_masked"] ==
                by_group[i]["first_P"] == "0" for i in entries)
            and {i for i in entries if by_group[i]["old_F"] == "0"} == {192},
            "Original flag misses all 21 newly active groups")
    extra_checks = Counter(int(r["group"]) for r in reviews
                           if r["conclusion_review"] == "主要结论与参考值一致"
                           and r["query_review"] == "未通过反例测试"
                           and r["count_review"] == "多列中两项计数通过")
    require(extra_checks == Counter(extra), "Three archived tests and additional count evidence")
    checked = [r for r in reviews if r["count_review"] == "多列中两项计数通过"]
    require(len(checked) == 113 and all(int(r["group"]) in audit
            and r["query_review"] == "未通过反例测试" for r in checked)
            and Counter(r["conclusion_review"] for r in checked) ==
            {"主要结论与参考值一致": 85, "缺数据时仍附局部均值": 28},
            "Matched conclusions and means given despite incomplete information")
    require(sum(int(r["group"]) in audit for r in reviews) == 122, "Unresolved completeness answers")
    print("Completeness reviews: 122 unresolved, 113 with the count tag, 85 matched, 28 partial means.")
    empty = {key: {b+1 for b in range(65) if not any(mask[b*4:b*4+4])} for key, mask in panels.items()}
    require(empty["first"] == empty["second"] == {10} and len(empty["old"]) == 14, "Endpoint gate sets")
    print("Completeness evidence: 67 extra passes in 21 entering groups, 18 in 7 already active.")
    return rows


def overview(blocks):
    paths = Counter("".join(str(int(eligible(g[s]))) for s in STAGES) for g in blocks)
    print("Stage   P     F    U    Groups   Active      P     F")
    result = {}
    for s in STAGES:
        counts = Counter(x for g in blocks for x in g[s])
        active = Counter(x for g in blocks if eligible(g[s]) for x in g[s])
        k = active.total() // 8
        result[s] = (counts["P"], counts["F"], counts["U"], k, active["P"], active["F"])
        print(f"{s:>4} {counts['P']:5} {counts['F']:5} {counts['U']:4}   {k:5} "
              f"{active.total():8} {active['P']:6} {active['F']:5}")
    print("Eligibility histories in HSCA order", dict(sorted(paths.items())))
    print("All-pass and all-fail groups",
          {s: tuple(sum(g[s] == y * 8 for g in blocks) for y in "PF") for s in STAGES})
    return result


def check_keys(records, review, facts):
    """Match the archived field contract and pre-existing recommendations to each slot."""
    data = json.loads((HERE / "field_keys.json").read_text(encoding="utf-8"))
    groups = {g["group"]: g for g in data}
    slots = {(int(r["group"]), int(r["slot"])): r for r in records}
    decisions = {(int(r["group"]), int(r["slot"])): r for r in review}
    require(len(groups) == len(data) and set(groups) == {k[0] for k in decisions},
            "Field group coverage")
    reviewed = set()
    for group, item in groups.items():
        require(len(item["keys_by_slot"]) == 8 and item["stages"] and item["required"],
                "Incomplete contract")
        negatives = {i for i in range(1, 9) if slots[group, i]["C"] == "F"}
        notes = item["review_reason_by_slot"]
        require({int(i) for i in notes} == negatives and all(notes.values()),
                "Reason coverage")
        for i, fields in enumerate(item["keys_by_slot"], 1):
            require(fields and all(fields), "Empty field list")
            if i in negatives:
                reviewed.add((group, i))
                require((i in item["condensed_slots"]) ==
                        (decisions[group, i]["form"] == "wrong_unit"), "Key aggregation")
    require(reviewed == set(decisions), "Decisions differ from archived notes")
    print(f"Historical field keys for {len(data)} groups, {len(data) * 8} slots, "
          f"{len(reviewed)} review reasons")
    for gid, target in ((facts["worked_group"], facts), (facts["contract_contrast"]["group"],
                                                        facts["contract_contrast"])):
        actual = groups[gid]
        require(actual["required"] == [target["required_key"]]
                and actual["keys_by_slot"] == [[key] for key in target["submitted_fields_in_slot_order"]],
                "Worked keys disagree with contract")
    contrast = facts["contract_contrast"]["group"]
    same_key = [gid for gid, g in groups.items() if g["required"] == groups[contrast]["required"]
                and g["stages"] == groups[contrast]["stages"]]
    for gid in sorted(same_key):
        g = groups[gid]
        print("Same required field and stage as contrast", gid,
              dict(Counter((tuple(names), slots[gid, i]["C"] + slots[gid, i]["A"])
                           for i, names in enumerate(g["keys_by_slot"], 1))))


def check_review(records):
    def key(row):
        return row["group"], row["slot"]

    review = read_rows("fields.csv")
    selected = set()
    for group in group_rows(records, ["group"]).values():
        negatives = [r for r in group if r["C"] == "F"]
        if eligible([r["C"] for r in group]) and all(r["reason_C"] == "fields" for r in negatives):
            selected.update(key(r) for r in negatives)
    require(selected == {key(r) for r in review} and len(selected) == len(review), "Review subset")
    included = [r for r in review if r["proposed"] == "1" and r["sql_check"] == "PASS"]
    require({key(r) for r in included} == {key(r) for r in records if r["C"] != r["A"]},
            "A edits do not match archived supported aliases")
    require(all((r["C"], r["A"]) == ("F", "P") for r in records if r["C"] != r["A"]),
            "Unexpected edit direction")
    print("\nC field failures, reviewed groups, reviewed failures, matching targets",
          sum(r["reason_C"] == "fields" and r["C"] == "F" for r in records),
          len({r["group"] for r in review}), len(review), sum(int(r["target_matches"]) for r in review))
    print("Proposed changes, SQL-supported changes, originally active, active positions",
          sum(int(r["proposed"]) for r in review), len(included),
          sum(int(r["active_tokens_H"]) > 0 for r in included),
          sum(int(r["active_tokens_H"]) for r in included))
    print("Admitted alias types", dict(sorted(Counter(r["form"] for r in included).items())))
    active = [r for r in included if int(r["active_tokens_H"]) > 0]
    paired = group_rows(records, ["group"])
    for row in active:
        group = paired[row["group"],]
        require(all(r["H"] == r["S"] == r["C"] for r in group), "Prior field changes")
        print("Previously active A edit in an H/S/C-invariant group", *key(row),
              row["active_tokens_H"])
    logged = {key(r): r for r in read_rows("historical.csv")}
    exposure = defaultdict(Counter)
    for r in review:
        slot = logged[key(r)]
        n = int(r["active_tokens_H"])
        require(slot["verdict"] == "F" and int(slot["active_positions"]) == n
                and (float(slot["advantage_mean"]) < 0) == (n > 0), "Field exposure")
        form = ("nested" if r["form"] == "percentile_space" and r["sql_check"] != "PASS"
                else r["form"])
        for label in (form, "total"):
            exposure[label].update(rows=1, active=int(n > 0), positions=n)
    print("Field category, failures, negative H means, active H positions")
    for label, numbers in sorted(exposure.items()):
        print(label, numbers["rows"], numbers["active"], numbers["positions"])
    print("Review by form, target match, SQL and proposal",
          dict(Counter((r["form"], r["target_matches"], r["sql_check"], r["proposed"])
                       for r in review)))
    print("Review rows with matching target and SQL",
          sum(r["target_matches"] == "1" and r["sql_check"] == "PASS" for r in review))
    print("Accepted edits by group",
          {k[0]: [r["form"] for r in g] for k, g in group_rows(included, ["group"]).items()})
    print("H unresolved", dict(Counter(r["reason_H"] for r in records if r["H"] == "U")))
    print("H/S edits by historical reason",
          dict(Counter(r["reason_H"] for r in records if r["H"] != r["S"])))
    print("H unresolved, by outcome at S",
          dict(Counter((r["reason_H"], r["S"], r["reason_S"]) for r in records if r["H"] == "U")))
    facts = json.loads((HERE / "checks.json").read_text(encoding="utf-8"))
    check_keys(records, review, facts)
    case = [r for r in records if int(r["group"]) == facts["worked_group"]]
    case.sort(key=lambda r: int(r["slot"]))
    print("Worked example", {s: "".join(r[s] for r in case) for s in STAGES})
    opposite = facts["contract_contrast"]
    second = [r for r in records if int(r["group"]) == opposite["group"]]
    second.sort(key=lambda r: int(r["slot"]))
    print("Contrast", {s: "".join(r[s] for r in second) for s in STAGES})

    def signature(group):
        return Counter((r["H"], r["S"], r["C"], r["category"], r["active_H"],
                        r["reason_H"], r["reason_S"], r["reason_C"]) for r in group)

    require(signature(case) == signature(second), "Pre-review signatures differ")
    def tied_field(group):
        paths = Counter(r["H"] + r["S"] for r in group)
        return (paths == Counter(PP=6, UP=1, FF=1)
                and any(r["S"] == "F" and r["reason_S"] == "fields" for r in group))

    tied = sorted(int(k[0]) for k, group in group_rows(records, ["group"]).items() if tied_field(group))
    require(tied == sorted([facts["worked_group"], opposite["group"]]), "Tied field cases")
    print("Peak-tied single-U entries with a field failure", tied)
    for group, i, verdict in ((case, facts["reviewed_answer"]["slot"], "P"),
                              (second, opposite["slot"], "F")):
        row = group[i - 1]
        decision = next(r for r in review if key(r) == key(row))
        require(row["C"] == "F" and row["A"] == verdict and decision["sql_check"] == "PASS"
                and decision["target_matches"] == "1" and decision["active_tokens_H"] == "0",
                "Count-matched field cases")


def recorded_updates():
    """Recount negative positions from the four short-run logs, retaining selected rows only."""
    data = json.loads((HERE / "checks.json").read_text(encoding="utf-8"))["short_updates"]
    items = read_rows("short_run.csv")
    require(len(items) == 128 and (data["selected"], data["candidates"], data["actor_kl"]) ==
            (8, 12, .001), "Short-run setup")
    names = data["keys_in_first_batch"]
    key = {(x["arm"], x["row"]): x for x in names}
    require(len(key) == len(names) == 16 and data["required_key"] == "最长用时差值",
            "Two panels for the shared prompt")
    require(all(x["value_match"] and x["status"] == "已完成" and x["evidence"] == "PASS"
                and x["key_count"] == 1 for x in names), "Single keys, requested values and evidence")
    bare, stage, particle = "最长用时差值", "派送最长用时差值", "派送的最长用时差值"
    summary, keys = {}, {}
    for arm in ("strict", "relative"):
        observed = [r for r in items if r["arm"] == arm]
        require(len(observed) == 64 and {int(r["group"]) for r in observed} == set(range(1, 9)),
                "Same eight short-run questions")
        for b, update in enumerate(data[arm], 1):
            rows = [r for r in observed if int(r["batch"]) == b]
            groups = group_rows(rows, ["group"])
            require(sorted(int(r["row"]) for r in rows) == list(range(1, 33))
                    and len(groups) == 4 and all(len(g) == 8 for g in groups.values()),
                    "Original selection of four groups")
            passes = sum(r["label"] == "P" for r in rows)
            active = {n[0] for n, g in groups.items() if eligible([r["label"] for r in g])}
            require(all((int(r["active_tokens"]) > 0) == (int(r["advantage_sign"]) != 0)
                        == (r["group"] in active) for r in rows), "Observed group gate")
            require(update["step"] == b and update["skipped"] == 0
                    and Decimal(update["grad_norm"]) > 0
                    and update["nonbinary"] == int(arm == "relative" and b == 2)
                    and passes == update["passes"][0] and len(active) == update["active_groups"][0],
                    "Training step and unmodified verdict counts")
            aliases = [r for r in rows if int(r["particle_alias"])]
            negative = sum(int(r["active_tokens"]) for r in rows if r["advantage_sign"] == "-1")
            affected = sum(int(r["active_tokens"]) for r in aliases)
            positions = sum(int(r["active_tokens"]) for r in rows)
            require(len(aliases) == (2 if b == 1 else 0) and
                    all(r["group"] == "3" and r["label"] == "F" and r["advantage_sign"] == "-1"
                        and r["alias_mean_advantage"] == "-1.620182" for r in aliases),
                    "Recorded particle variants")
            require(update["passes"][1] == passes + len(aliases)
                    and update["active_groups"][1] == len(active) - bool(aliases),
                    "Recorded alternative totals")
            if b == 1:
                common = groups["3",]
                require(all(r["group"] == "3" or (arm == "relative" or r["label"] == "P")
                            for r in rows), "Strict first batch")
                require({int(r["row"]) for r in common} == {j for a, j in key if a == arm},
                        "Fixed row alignment")
                pairs = Counter((key[arm, int(r["row"])]["key"], r["label"]) for r in common)
                require(pairs == {(particle, "F"): 2, (stage, "P"): 4 if arm == "strict" else 5,
                                  (bare, "P"): 2 if arm == "strict" else 1}, "Key and label cross-tab")
                require(all((key[arm, int(r["row"])]["key"] == particle) ==
                            bool(int(r["particle_alias"])) for r in common), "Alias correspondence")
                keys[arm] = pairs
                print("One required key", arm, sorted(pairs.items()), "one-character share",
                      Fraction(pairs[stage, "P"], 6))
            summary[arm, b] = (passes, len(active), update["active_groups"][1], affected, negative,
                               positions, update["policy_loss"], update["grad_norm"])
            print("Short", arm, b, *summary[arm, b])
    require([v[:5] for v in summary.values()] == [(30, 1, 0, 1035, 1035), (28, 2, 2, 0, 1903),
                                                  (29, 2, 1, 1137, 1433), (30, 1, 1, 0, 1610)],
            "Short-run counts")
    require(summary["strict", 1][5:] == (4359, "-0.021599717438220978", "4.242957170049563"),
            "One active group in a non-skipped historical update")
    print("Particle-variant and total negative positions", sum(q[3] for q in summary.values()),
          sum(q[4] for q in summary.values()))
    return summary, keys


def matched_contracts():
    """Compare fixed question margins. Only the named judgments share the very same outputs."""
    facts = json.loads((HERE / "checks.json").read_text(encoding="utf-8"))
    raw = facts["matched_contracts"]
    scores, named = raw["literal_counts_PFU"], raw["named"]
    detail = {int(i): d for i, d in raw["field_details"].items()}
    require(len(named) == 200 and len(detail) == 69
            and set(detail) == {i for i, row in enumerate(named, 1) if row[3] == "format_fields"},
            "Diagnosed field mismatches")
    changes = Counter((before, after) for _, before, after, _, _ in named)
    require(changes == {("P", "P"): 97, ("F", "P"): 58, ("F", "U"): 3, ("F", "F"): 42}
            and all(a == b and x == y for i, (_, a, b, x, y) in enumerate(named, 1) if i not in detail),
            "Frozen named transitions")
    for model, cells in scores.items():
        earlier = facts["prior_validation"]["models"][model]["all"]
        require([sum(col) for col in zip(*cells.values(), strict=True)]
                == [earlier[k] for k in ("correct", "failed", "unknown")], "Earlier totals")
    totals = {}
    for category, (p, f, u) in scores["step15"].items():
        rows = [row for row in named if row[0] == category]
        require(len(rows) == p + f + u, "Common category sizes")
        original = sum(r[1] == "P" for r in rows)
        revised = sum(r[2] == "P" for r in rows)
        pending = sum(r[2] == "U" for r in rows)
        totals[category] = (len(rows), p, u, original, revised, pending)
        print("Matched", category, *totals[category])
    require(tuple(map(sum, zip(*totals.values(), strict=True))) == (200, 71, 36, 97, 155, 3)
            and totals["audit"] == (20, 0, 7, 16, 16, 0), "Matched SFT evaluations")
    require(all(r["status_and_values_match"] and len(r["keys"]) == len(set(r["keys"].values()))
                for r in detail.values()), "Value and status match under stored bindings")
    outcomes = Counter((bool(r["extra_keys"]), named[i-1][2]) for i, r in detail.items())
    require(outcomes == {(False, "P"): 58, (False, "F"): 1, (False, "U"): 3, (True, "F"): 7}
            and all(r["check"] == {"P": "PASS", "F": "counterexample", "U": "unsupported_sql"}
                    [named[i-1][2]] for i, r in detail.items() if not r["extra_keys"]),
            "Name-only outputs and disallowed surplus keys")
    pct = [r["keys"] for i, r in detail.items() if named[i-1][:3] == ["percentile", "F", "P"]]
    same_digits = sum(all(re.findall(r"[0-9]+", k) == re.findall(r"[0-9]+", v)
                          for k, v in row.items()) for row in pct)
    one_word = sum(all(k == v or k == v.replace("用时的", "用时") for k, v in row.items()) for row in pct)
    require((len(pct), same_digits, one_word) == (36, 33, 14)
            and sum(len(row) for row in pct) == 76 and all(any(k != v for k, v in row.items()) for row in pct)
            and any(row.get("用时第30百分位数") == "用时的第30百分位数" for row in pct),
            "Text of the stored percentile bindings")
    for category, gains in (("percentile", same_digits), ("delta", 13)):
        n, p, u, before, after, _ = totals[category]
        require(before < p <= p + u < before + gains <= after <= n, "Strict order on both sides")
    print("Changed percentile passes, identical digit sequences, particle alone", len(pct), same_digits,
          one_word)
    print("Named 97 to 155, failures 103 to 42, unresolved 0 to 3. Of 69, 62 name-only and 7 surplus.")
    return totals


def scale(p):
    """Sample deviation times eight, including the stored stabilizer."""
    return (Decimal(8 * p * (8-p)) / 7).sqrt() + Decimal("0.000008")


def language_contrasts():
    """All results below use the two archived margins, the tags and the nesting in the review rules."""
    notes = json.loads((HERE / "checks.json").read_text(encoding="utf-8"))["text_review_record"]
    tasks = {int(r["group"]): r for r in read_rows("free_form.csv") if r["category"] == "audit"}
    reviews = sorted((r for r in read_rows("free_reviews.csv") if int(r["group"]) in tasks),
                     key=lambda r: (int(r["group"]), int(r["slot"])))
    partial = [j for j, r in enumerate(reviews) if r["conclusion_review"] == "缺数据时仍附局部均值"]
    require(len(reviews) == 122 and all(r["reason"] == "presentation" for r in reviews)
            and partial == notes["partial_mean_indices_zero_based"] and len(partial) == 31
            and sum(r["conclusion_review"] == "主要结论与参考值一致" for r in reviews) == 91,
            "Original exception list")
    for entry in notes["suffixes"]:
        row = reviews[entry["index"]]
        require(int(row["group"]) == notes["group"] == 70 and int(row["slot"]) == entry["slot"]
                and row["count_review"] == "多列中两项计数通过" and row["query_review"] == "未通过反例测试",
                "Order of retained excerpts")
    tags = defaultdict(Counter)
    for r in reviews:
        if r["count_review"] == "多列中两项计数通过":
            require(r["query_review"] == "未通过反例测试", "Counterexample flag for the count tag")
            tags[int(r["group"])][r["conclusion_review"]] += 1
    cells = {}
    support = Counter()
    mass = Counter()
    old_batches, new_batches, originally_active = set(), set(), set()
    for r in read_rows("free_form.csv"):
        if int(r["positive"]) > 0:
            originally_active.add((int(r["group"])-1)//4 + 1)
    print("Group, R1 passes, R2 passes, X, Y, uniform X-by-Y pairs")
    for i, r in sorted(tasks.items()):
        batch = (i-1)//4 + 1
        a, p = int(r["first_P"]), int(r["second_P"])
        f = 8 - p
        x = tags[i]["主要结论与参考值一致"]
        y = tags[i]["缺数据时仍附局部均值"]
        require(0 <= a <= p < 8 and 0 <= y <= f and x == p-a == int(r["extra_count_evidence"])
                and int(r["first_F"]) == 8-a and int(r["second_F"]) == f, "Nested pass counts")
        cells[i] = (a, p, x, y)
        print("Contrast", i, a, p, x, y, x*y)
        if a:
            old_batches.add(batch)
        if p:
            new_batches.add(batch)
        # p and a are marginal counts, not lists of new slot labels. R1-P is a subset of R2-P.
        support.update(old=a*(8-a), new=p*f, shared=a*f, lost=a*x, added=x*f, target=x*y,
                       both_tags=int(bool(x*y)), entrants=int(a == 0 < p),
                       new_task_pairs=int(not a)*p*f, new_task_target=int(not a)*x*y,
                       active_y=int(p > 0)*y, all_x=x, all_y=y)
        # All weights here are before token reduction, with no unknown length imputation.
        bound = min(a*min(Decimal(8-a)/scale(a), Decimal(f)/scale(p)),
                    f*min(Decimal(a)/scale(a), Decimal(p)/scale(p)))
        uniform_shared = Decimal(a*f)/max(scale(a), scale(p))
        require(abs(bound-uniform_shared) < Decimal("1e-24"), "Overlap upper bound is attained")
        mass.update(old=Decimal(a*(8-a))/scale(a), new=Decimal(p*f)/scale(p), shared=bound,
                    lower=Decimal(max(0, x*f+y*p-p*f))/scale(p), equal=Decimal(x*y)/scale(p),
                    upper=Decimal(min(x*f, y*p))/scale(p))
    require(cells[70] == (0, 5, 5, 2) and cells[192] == (0, 7, 7, 1)
            and cells[179] == (0, 0, 0, 1), "Three language cases")
    require(dict(support) == dict(old=59, new=362, shared=37, lost=22, added=325, target=79,
                                  both_tags=17, entrants=21, new_task_pairs=271, new_task_target=71,
                                  active_y=27, all_x=85, all_y=28), "Comparison counts")
    additions = new_batches - old_batches
    require(old_batches <= new_batches and (len(old_batches), len(new_batches),
            len(additions & originally_active), len(additions - originally_active)) == (6, 25, 15, 4)
            and {((g-1)//4+1) for g, (a, p, _, _) in cells.items() if not a and p} == additions,
            "Coverage of batches containing an active completeness question")
    require([f"{mass[k]:.6f}" for k in ("old", "new", "shared", "lower", "equal", "upper")] ==
            ["18.855060", "93.524108", "9.390455", "18.924488", "20.402131", "21.396729"],
            "Contrast masses at the archived stabilizer")
    require(mass["old"] < mass["lower"] <= mass["equal"] <= mass["upper"] <= mass["new"],
            "Weight bounds across the 29 prompts")
    print("Batches with active completeness groups 0 6 25, of the 19 new ones 15 already active and 4 empty.")
    print("Conditional counts", dict(support))
    print("Mass R1 R2 preserved lower uniform upper", *(f"{mass[k]:.9f}" for k in
          ("old", "new", "shared", "lower", "equal", "upper")))
    print("New and removed mass at largest overlap", mass["new"]-mass["shared"], mass["old"]-mass["shared"])
    print("Share of R2 mass", *(f"{100*mass[k]/mass['new']:.5f}%" for k in ("lower", "equal", "upper")))
    return cells, support, mass


def structured_contrasts(blocks, norms):
    """Products count all pass-failure pairs in a uniform representation, without forming pairs."""
    pairs = {}
    closed = {}
    for name, target in (("HS", (1173, 1367, 1136, 37, 231)), ("SC", (1367, 1372, 1366, 1, 6)),
                         ("CA", (1372, 1324, 1324, 48, 0)), ("HA", (1173, 1324, 1122, 51, 202))):
        old = new = shared = 0
        for i, block in enumerate(blocks, 1):
            a, b = (block[v] for v in name)
            count_a = a.count("P") * a.count("F") if eligible(a) else 0
            count_b = b.count("P") * b.count("F") if eligible(b) else 0
            old += count_a
            new += count_b
            if count_a and count_b:
                matched = Counter(zip(a, b, strict=True))
                shared += matched["P", "P"] * matched["F", "F"]
            if name == "CA" and count_a != count_b:
                require(b == "P"*8, "A closes the group")
                closed[i] = count_a
        pairs[name] = old, new, shared, old-shared, new-shared
        require(pairs[name] == target, "Pair support " + name)
        print("Structured contrasts", name, *pairs[name])
    require(closed == {11: 7, 36: 7, 167: 15, 191: 7, 211: 12}, "C to A closures")
    print("C to A, removed pairs by group", closed)
    logged = {(int(r["group"]), int(r["slot"])): r for r in read_rows("historical.csv")}
    floor = Decimal(str(json.loads((HERE / "checks.json").read_text(encoding="utf-8"))
                        ["training_loss"]["fail_floor"]))
    require(floor == Decimal(".8"), "Recorded failure loss floor")
    loss = {}
    for g, slot, expected, size in ((11, 6, 1714, 19806), (191, 8, 668, 7971)):
        b = (g-1)//4 + 1
        count = int(logged[g, slot]["active_positions"])
        labels = blocks[g-1]["H"]
        require(count == expected and norms[b]["positions"] == size and labels.count("P") == 7
                and labels[slot-1] == "F", "One original failure at an audited slot")
        minimum = count * floor * 7 / scale(7) / size
        reported = Decimal(norms[b]["pg_loss"])
        loss[b] = count, size, minimum, reported
        print("Batch, negative positions, denominator, floor, observed loss, remainder upper bound",
              b, count, size, f"{minimum:.9f}", reported, f"{reported-minimum:.9f}")
    return pairs, closed, loss


def calibration_counts():
    """An earlier, separate 32-prompt record. Only transition counts and group margins survive."""
    table = {}
    for row in read_rows("calibration.csv"):
        cell = row["temperature"], row["model"]
        counts = {a+b: int(row[a+b]) for a in "PFU" for b in "PFU"}
        require(sum(counts.values()) == 256, "Calibration size")
        for side in ("before", "after"):
            require(sum(int(row[k + "_" + side]) for k in ("all_P", "all_F", "mixed", "masked")) == 32,
                    "Group margins")
        table[cell] = (sum(counts["P"+s] for s in "PFU"), sum(counts[s+"P"] for s in "PFU"),
                       int(row["mixed_before"]), int(row["mixed_after"]))
        print("Calibration", *cell, *table[cell])
    require(table == {("0.6", "base"): (178, 174, 11, 7), ("0.6", "sft"): (111, 150, 7, 16),
                      ("1.0", "base"): (168, 169, 12, 8), ("1.0", "sft"): (44, 54, 1, 2)},
            "Earlier fixed-answer panels")
    return table


def main():
    recorded_updates()
    panels = old_text()
    family_changes(panels)
    language_contrasts()
    records, blocks = load_main()
    check_logged(blocks)
    _, sizes, _ = batch_structure(records)
    norms = logged_norms(sizes)
    stages = overview(blocks)
    require([stages[s][3] for s in STAGES] == [114, 131, 131, 126], "Stage totals changed")
    check_review(records)
    structured_contrasts(blocks, norms)
    prior_validation()
    matched_contracts()
    calibration_counts()
    print("Paper checks complete. Only archived decisions and analytical bounds were used.")


if __name__ == "__main__":
    main()
