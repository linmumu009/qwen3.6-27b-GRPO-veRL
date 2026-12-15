"""Replay the semantic part of PI judging on the frozen first calibration.

The first archive stored tool events and visible answers but not wrapper events.
Keep original process verdicts and exclusions. Never invent wrapper records or
use these offline diagnostics as online training rewards.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from math import comb
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llin_verl.pi_v8_answers import NUMBER, _table_values, clean
from llin_verl.pi_v8_reward import CONTRACT, _numbers, judge_observed, sha, tool_rounds, with_round_cost
from llin_verl.pi_v8_sql import verify_evidence
from scripts.pi_v8_calibration import load_plan, MODELS, report, require

ANSWER_STATES = {"incorrect_answer", "ambiguous_presentation", "inconsistent_explanation",
                 "correct_with_replayed_evidence",
                 "wrong_query_result", "missing_sql", "unsupported_sql", "unverified_output", "counterexample"}


def rescore(item, row, bundle):
    old, trace = item["stats"], item["trace"]
    truth = row["reward_model"]["ground_truth"]
    payload = truth["payload_json"]
    task = json.loads(payload)
    require(sha(payload) == truth["payload_sha256"] and old["task_id"] == task["task_id"]
            and old["instruction_sha256"] == task["instruction_sha256"]
            and old["environment"] == task["environment_id"]
            and old["reward_contract"] == truth["contract"] == CONTRACT, "changed task or contract")
    events = trace["events"]
    info = dict(pi_tool_events=events, pi_tool_call_count=old["calls"])
    require(trace["request_id"] and tool_rounds(info) == old["rounds"], "missing trajectory or rounds")
    for event in events:
        require(event["source"] == "runtime_structured_pi_workspace" and event["command_origin"] == "model"
                and event["workspace_request_id"] == trace["request_id"]
                and event["environment_id"] == task["environment_id"]
                and sha(event["response_preview"]) == event["response_sha256"], "event integrity")
    if old["timeout"] or old["judge_reason"] not in ANSWER_STATES:
        return old.copy()
    folder = bundle / "sandbox" / task["environment_id"]
    verdict = judge_observed(trace["answer"], task, folder, events)
    return dict(old, **verdict, shadow_score=with_round_cost(verdict, info)["score"])


def regroup(tasks):
    """Exact sensitivity to partitioning each frozen eight into two fours."""
    mixed = 0
    potential = 0
    mixed8 = Counter()
    for row in tasks.values():
        require(row["n"] == 8, "incomplete task")
        p = row["correct"]
        f = 8 - p - row["unknown"]
        # A valid subset of four contains no UNKNOWN and is not unanimous.
        choices = comb(p + f, 4) - comb(p, 4) - comb(f, 4)
        row["mixed_subsets_of_70"] = choices
        mixed += choices
        potential += bool(choices)
        if row["gate"] == "mixed":
            mixed8[p] += 1
    return dict(mean_mixed_fours=2 * mixed / comb(8, 4), tasks_with_some_mixed_four=potential,
                mixed_eights_by_pass_count=dict(sorted(mixed8.items())))


def audit_failure(row, trace, task, bundle):
    """Flag cases for sensitivity analysis only. Never accept a bag of numbers."""
    if row["judge_reason"] != "incorrect_answer":
        return ""
    expected, goal = task["expected"], task["goal"]
    numbers = _numbers(trace["answer"])
    if not all(x in numbers for x in expected):
        return ""
    database = bundle / "sandbox" / task["environment_id"] / "logistics.sqlite"
    if verify_evidence(database, goal, expected, trace["events"]):
        return ""
    if goal["op"] == "stats" and goal["days"] and len(goal["domains"]) == 1:
        fields = _table_values(clean(trace["answer"]).splitlines(), False)
        if any(k not in goal["metrics"] and NUMBER.search(cell) for k, _, cell in fields):
            return "extra_metric"
    return "values_present"


def sensitivity(plan, rows, flags):
    # A pessimistic stress test, not a new definition of PASS.
    outputs = {}
    for label, mask in [("extra_metric", {"extra_metric"}), ("all_flagged", {"extra_metric", "values_present"})]:
        masked = [dict(row, train_mask=0) if flag in mask else row for row, flag in zip(rows, flags)]
        summary = report(plan, masked)
        outputs[label] = {
            m: dict(additional_unknown=sum(r["model"] == m and f in mask for r, f in zip(rows, flags)),
                    mixed={size: v["counts"]["mixed"] for size, v in summary[m]["by_size"].items()})
            for m in MODELS}
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    plan, tasks = load_plan(bundle)
    require(plan == json.loads((args.archive / "plan.json").read_text(encoding="utf8"))["tasks"], "plan drift")
    before, after, flags, request_ids = [], [], [], set()
    for model in MODELS:
        for path in sorted((args.archive / model).glob("*.json")):
            item = json.loads(path.read_text(encoding="utf8"))
            old, rid = item["stats"], item["trace"]["request_id"]
            require(model == old["model"] and rid not in request_ids, "duplicate or mislabeled run")
            request_ids.add(rid)
            before.append(old)
            row = tasks[old["task_id"]]
            after.append(rescore(item, row, bundle))
            task = json.loads(row["reward_model"]["ground_truth"]["payload_json"])
            flags.append(audit_failure(after[-1], item["trace"], task, bundle))
    baseline = report(plan, before)
    require(json.loads(json.dumps(baseline)) == json.loads((args.archive / "summary.json").read_text(encoding="utf8")),
            "original summary does not reproduce")
    current = report(plan, after)
    current["sensitivity"] = sensitivity(plan, after, flags)
    for model in MODELS:
        current[model]["correct_in_four"] = sum(
            r["model"] == model and r["success"] and r["rounds"] <= 4 for r in after)
        current[model]["partition_check"] = regroup(current[model]["by_task"])
        current[model]["transitions"] = Counter(
            f"{a['judge_state']}->{b['judge_state']}" for a, b in zip(before, after) if a["model"] == model)
        print(model, json.dumps({k: v for k, v in current[model].items() if k not in ("by_task", "by_category")}))
        for category, s in current[model]["by_category"].items():
            print(category, s["correct"], s["unknown"], s["correct_in_six"])
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json").write_text(json.dumps(current, indent=2, ensure_ascii=False), encoding="utf8")
    with (args.output / "transitions.jsonl").open("x", encoding="utf8") as f:
        for a, b, flag in zip(before, after, flags):
            print(json.dumps(dict(model=a["model"], task_id=a["task_id"], sample=a["sample"],
                                  old=a["judge_reason"], new=b["judge_reason"], state=b["judge_state"],
                                  review_flag=flag)), file=f)


if __name__ == "__main__":
    main()
