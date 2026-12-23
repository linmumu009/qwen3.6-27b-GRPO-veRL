"""Guard measurement and pairing for the bounded PI v8 comparison."""
import json

import pytest

from scripts.audit_pi_v8_efficiency import normalized
from scripts.audit_pi_v8_reward_pair import collect, metrics, pair, train


def row(i, correct=True):
    return dict(task=str(i), truth=f"gold-{i}", step=0, prompt=f"hash-{i}", acc=int(correct),
                success=float(correct), score=int(correct), train_mask=1, trajectory_timeout=False,
                judge_state="PASS" if correct else "FAIL", judge_reason="test",
                trajectory_execution_seconds=4, trajectory_generation_seconds=3,
                trajectory_tool_seconds=1, trajectory_generated_tokens_observed=400,
                pi_tool_rounds=2, pi_tool_calls=3, pi_parallel_rounds=1, pi_failed_calls=0)


def test_paired_validation_does_not_use_row_order(tmp_path):
    before = [row(1), row(2, False), row(3)]
    after = [row(3, False), row(1), row(2, False)]
    after[-1].update(pi_tool_rounds=0, pi_tool_calls=0, pi_parallel_rounds=0)
    after[1].update(pi_tool_rounds=1, pi_tool_calls=4)
    outcome = pair(before, after)
    assert (outcome["lost"], outcome["gained"], outcome["both_right"]) == (1, 0, 1)
    assert outcome["both_right_right"]["per_round"] == 4
    assert metrics(after)["per_round"] == (4 + 1.5) / 2
    assert metrics(after)["pooled_calls_per_round"] == 7 / 3
    assert metrics(after)["no_round"] == 1
    after[-1].update(trajectory_timeout=True, trajectory_execution_seconds=900)
    check = pair(before, after)
    assert check["no_timeout_left"]["n"] == check["no_timeout_right"]["n"] == 2
    assert check["timeout_seconds_saved"] == check["seconds_saved"] == -896
    assert check["median_paired_seconds_saved"] == 0
    with pytest.raises(ValueError, match="duplicate"):
        pair(before, [after[0]] * 3)
    with pytest.raises(ValueError, match="unpaired"):
        pair(before, [dict(r, truth="replaced") for r in after])
    val = tmp_path / "strict/validation"
    val.mkdir(parents=True)
    r = dict(row(1), input="raw question", output="private result",
             gts=dict(task_id="my task", payload_json="gold values"))
    (val / "0.jsonl").write_text(json.dumps(r), encoding="utf8")
    text = json.dumps(collect(tmp_path))
    assert not any(v in text for v in ("raw question", "private result", "my task", "gold values"))


@pytest.mark.parametrize("apply", [False, True])
def test_compare_applied_scores_and_advantages(apply):
    lengths = [395, 410, 411, 409, 422, 555, 527, 393]
    labels = [1, 1, 1, 1, 1, 1, 0, 1]
    scores = labels.copy()
    scores[5] = .996640625
    actual = scores if apply else labels
    z = normalized(actual)
    rows = [dict(row(1, y), pi_eff_group=0, pi_eff_relative=True, pi_eff_verified=True,
                 pi_v8_behavior_valid=True, pi_eff_policy=0, pi_v8_behavior_version=0,
                 pi_eff_repeated_reads=0, pi_v8_budget_limit=4096, pi_v8_generated=lengths[i],
                 trajectory_active_response_tokens=lengths[i], trajectory_advantage_mean=z[i],
                 pi_eff_candidate=scores[i], pi_eff_applied=actual[i]) for i, y in enumerate(labels)]
    result = train(rows, apply)
    assert result["counts"]["candidate_groups"] == 1
    assert result["counts"]["applied_groups"] == int(apply)
    with pytest.raises(ValueError, match="wrong applied reward"):
        train(rows, not apply)
    rows[3]["trajectory_advantage_mean"] = -1
    with pytest.raises(ValueError, match="advantage drift"):
        train(rows, apply)
