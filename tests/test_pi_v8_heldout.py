from copy import deepcopy

import pytest

from scripts.eval_pi_v8_heldout import MODELS, TEMPERATURE, report, sample_seed


def paired_records():
    plan = [dict(task_id=str(i), category=c, split="validation")
            for i, c in enumerate(("delta", "audit", "write", "winner"))]
    rows = []
    for j, model in enumerate(MODELS):
        for i, item in enumerate(plan):
            state = (("PASS", "FAIL", "PASS", "UNKNOWN"),
                     ("PASS", "UNKNOWN", "PASS", "FAIL"),
                     ("PASS", "PASS", "FAIL", "PASS"))[j][i]
            rows.append(dict(**item, model=model, seed=sample_seed(item["task_id"], 0),
                             sample=0, start=3, end=8, seconds=5, temperature=TEMPERATURE,
                             rounds=4+j+i, calls=10, timeout=False, generated_tokens=40,
                             judge_state=state, judge_reason="test", success=int(state == "PASS"),
                             train_mask=int(state != "UNKNOWN"), shadow_score=int(state == "PASS")))
    return plan, rows


def test_heldout_pairs_by_task_and_preserves_unknown_denominator():
    plan, rows = paired_records()
    result = report(plan, rows[::-1])
    assert result["step15"]["accuracy"] == 0.5
    assert result["step15"]["unknown"] == result["step15"]["failed"] == 1
    assert result["grpo8"]["correct_in_six"] == 1
    assert result["grpo8"]["by_category"]["winner"]["accuracy"] == 1
    pair = result["step15_to_grpo8"]
    assert (pair["gained"], pair["lost"], pair["both_correct"]) == (2, 1, 1)
    assert pair["mean_rounds_both_correct"] == [5, 6]
    assert pair["transitions"]["UNKNOWN->PASS"] == 1


def test_heldout_rejects_missing_duplicate_and_unpaired_outputs():
    plan, rows = paired_records()
    for invalid in (rows[:-1], rows + rows[:1]):
        with pytest.raises(ValueError):
            report(plan, invalid)
    for key, val in (("temperature", 1.0), ("seed", -1), ("split", "train"),
                     ("sample", 1), ("category", "other"), ("success", 0), ("train_mask", 0)):
        changed = deepcopy(rows)
        changed[0][key] = val
        with pytest.raises(ValueError):
            report(plan, changed)
