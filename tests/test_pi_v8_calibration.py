import json

import pytest

from llin_verl.pi_v8_reward import _result, tool_rounds, with_round_cost
from scripts.pi_v8_calibration import BUCKETS, MODELS, category, gate, report, sample_seed, select
from scripts.rescore_pi_v8_calibration import regroup, rescore, sensitivity


def info(n):
    events = [dict(assistant_turn_index=i, ok=ok)
              for i in range(1, n + 1) for ok in (False, True)]
    return dict(pi_tool_events=events, pi_tool_call_count=len(events))


@pytest.mark.parametrize(("n", "expected"), [(0, 1), (6, 1), (7, 1 - 0.05 / 6), (9, 0.975),
                                               (12, 0.95), (90, 0.95)])
def test_optional_cost_only_changes_correct_score(n, expected):
    data = info(n)
    assert tool_rounds(data) == n
    raw = _result("PASS", "ok")
    shaped = with_round_cost(raw, data)
    assert raw["score"] == raw["reward"] == 1
    assert shaped["score"] == shaped["reward"] == pytest.approx(expected)
    assert shaped["success"] == shaped["acc"] == shaped["train_mask"] == 1
    for state in ("FAIL", "UNKNOWN"):
        verdict = _result(state, "reason")
        assert with_round_cost(verdict, data) == verdict
        assert verdict["score"] == 0


def test_count_parallel_and_failed_calls_without_counting_final_answer():
    data = info(2)
    data["pi_tool_events"][-1]["assistant_turn_index"] = 1
    data["trajectory_assistant_turns"] = 3
    assert tool_rounds(data) == 2
    data["pi_tool_events"][0]["assistant_turn_index"] = 0
    assert with_round_cost(_result("PASS", "ok"), data)["judge_state"] == "UNKNOWN"


def test_strict_gate_ignores_shaping_and_masks_unknown():
    group = [dict(task_id="example", **with_round_cost(_result("PASS", "ok"), info(n)))
             for n in range(2, 10)]
    assert len({r["score"] for r in group}) > 1
    assert gate(group, 8) == "all_right"
    group[1].update(_result("FAIL", "wrong"))
    assert gate(group, 8) == "mixed"
    assert gate(group[:-1], 8) == "masked"
    group[3].update(_result("UNKNOWN", "timeout"))
    assert gate(group, 8) == "masked"


def test_selection_is_stable_and_train_only():
    rows = []
    for op, metrics in [("stats", ["peak"]), ("stats", ["avg", "n"]), ("delta", ["n", "n"]),
                        ("stats", ["p10", "total"]), ("winner", ["avg"])]:
        for clock in ["00:00", "06:00", "08:00", "12:00"]:
            for db in list(range(5)) * 2:
                goal = dict(op=op, metrics=metrics, clock=clock)
                meta = dict(task_id=str(len(rows)), split="train", environment_id=str(db), instruction_sha256="")
                truth = dict(payload_json=json.dumps(dict(goal=goal)))
                rows.append(dict(extra_info=meta, reward_model=dict(ground_truth=truth)))
    plan = select(rows)
    assert plan == select(reversed(rows))
    assert len({p["task_id"] for p in plan}) == 32
    assert category(dict(op="stats", metrics=["peak"])) == "single"
    for bucket in BUCKETS:
        assert len([p for p in plan if p["category"] == bucket]) == 8
    rows[0]["extra_info"]["split"] = "validation"
    with pytest.raises(ValueError, match="training data"):
        select(rows)


def test_paired_report_and_same_budget_regrouping():
    plan = [dict(task_id=b, category=b) for b in BUCKETS]
    rows = []
    for model in MODELS:
        for task in plan:
            for s in range(8):
                rows.append(dict(**task, model=model, sample=s, seed=sample_seed(task["task_id"], s),
                                 start=1, end=3601, seconds=8, rounds=6 + s, calls=10, generated_tokens=200,
                                 success=int(s < 2), shadow_score=[1, 0.99][s % 2] if s < 2 else 0,
                                 train_mask=1, timeout=False, judge_reason="test"))
    summary = report(plan, rows)["base"]
    assert summary["correct"] == 8 and summary["correct_in_six"] == 4
    assert summary["by_size"][4]["counts"] == {"all_wrong": 4, "mixed": 4}
    assert summary["by_size"][8]["effective_samples"] == 32
    assert summary["by_size"][8]["differing_correct_rewards"] == 4
    assert summary["by_size"][8]["mixed_per_hour"] == 4
    flags = ["extra_metric", "values_present"] + [""] * (len(rows) - 2)
    masked = sensitivity(plan, rows, flags)
    assert masked["extra_metric"]["base"] == dict(additional_unknown=1, mixed={4: 3, 8: 3})
    assert masked["all_flagged"]["base"]["additional_unknown"] == 2
    assert masked["all_flagged"]["step15"]["mixed"] == {4: 4, 8: 4}
    assert all(r["train_mask"] for r in rows)
    with pytest.raises(ValueError, match="missing"):
        report(plan, rows[1:])
    with pytest.raises(ValueError, match="duplicate"):
        report(plan, rows + rows[:1])


def test_regroup_does_not_select_the_best_partition():
    tasks = {
        "one_success": dict(n=8, correct=1, unknown=0, gate="mixed"),
        "four_known": dict(n=8, correct=2, unknown=4, gate="masked"),
        "pure": dict(n=8, correct=8, unknown=0, gate="all_right"),
    }
    result = regroup(tasks)
    assert [t["mixed_subsets_of_70"] for t in tasks.values()] == [35, 1, 0]
    assert result["mean_mixed_fours"] == pytest.approx(1 + 1 / 35)
    assert result["tasks_with_some_mixed_four"] == 2
    assert result["mixed_eights_by_pass_count"] == {1: 1}


def test_semantic_replay_preserves_process_exclusions_and_checks_binding(tmp_path, monkeypatch):
    from llin_verl.pi_v8_reward import CONTRACT, sha
    payload = json.dumps(dict(task_id="x", instruction_sha256="i", environment_id="e"))
    truth = dict(payload_json=payload, payload_sha256=sha(payload), contract=CONTRACT)
    row = dict(reward_model=dict(ground_truth=truth))
    old = dict(task_id="x", instruction_sha256="i", environment="e", reward_contract=CONTRACT,
               calls=0, rounds=0, timeout=True, judge_reason="trajectory_log_or_runtime_incomplete")
    item = dict(stats=old, trace=dict(request_id="a", events=[]))
    assert rescore(item, row, tmp_path) == old
    old.update(timeout=False, judge_reason="model_hard_unsafe_behavior")
    assert rescore(item, row, tmp_path) == old
    # A disagreement with a stated count or rank can be rechecked on a later replay.
    old.update(judge_reason="inconsistent_explanation")
    item["trace"]["answer"] = "example"
    monkeypatch.setattr("scripts.rescore_pi_v8_calibration.judge_observed",
                        lambda *args: _result("FAIL", "incorrect_answer"))
    assert rescore(item, row, tmp_path)["judge_reason"] == "incorrect_answer"
    truth["payload_sha256"] = "changed"
    with pytest.raises(ValueError, match="changed task"):
        rescore(item, row, tmp_path)
