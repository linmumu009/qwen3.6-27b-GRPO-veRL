"""Exercise offline length scoring and the strict PI group gate."""
import pytest

from llin_verl.pi_v8_efficiency import candidate
from scripts.audit_pi_v8_relative_length import active, relative, report


def test_probe_scores_and_old_zero_masks():
    lengths = [395, 410, 411, 409, 422, 555, 527, 393]
    states = ["PASS"] * 8
    states[6] = "FAIL"
    rows = [["UNKNOWN" if i == 1 else state, state, 0, 0, 0, 0, 0, 0, 0, "", length, 0, ""]
            for i, (state, length) in enumerate(zip(states, lengths))]
    telemetry = [dict(pi_v8_behavior_valid=True, trajectory_timeout=False, pi_v8_budget_hit=False,
                      pi_v8_behavior_version=0, pi_eff_policy=0, pi_v8_generated=n,
                      pi_v8_final_turn=30, pi_v8_budget_limit=4096) for n in lengths]
    group = dict(g=1, step=1, kind=["percentile"], rows=rows, telemetry=telemetry)
    result = report([group])
    assert not result["recorded_mixed"]
    assert not result["full"]["1024/1.25"]["stats"]["groups"]
    sample = result["full"]["512/1.15"]
    assert sample["stats"]["mixed"] == sample["stats"]["hit"] == 1
    case, = sample["cases"]
    assert (case["median"], case["threshold"]) == (410, 512)
    assert case["scores"] == pytest.approx([1, 1, 1, 1, 1, .996640625, 0, 1])
    assert case["after"][6] < 0 < case["after"][5] < case["after"][1]
    assert not active(group, ["PASS"] * 8)
    telemetry[0]["pi_v8_behavior_version"] = 1
    assert not active(group, states)


@pytest.mark.parametrize("count", range(9))
def test_offline_baseline_matches_runtime(count):
    labels = [int(i < count) for i in range(8)]
    lengths = [4096, 900, 800, 600, 750, 720, 700, 500]
    repeats = [2, 1] + [0] * 6
    baseline, _ = relative(labels, lengths, repeats, 1024, 1.25)
    assert baseline == candidate(labels, lengths, repeats)
    values, threshold = relative(labels, lengths, repeats, 512, 1.15)
    if 5 <= count <= 7:
        assert threshold > 512
        assert values[0] == pytest.approx(1 - .05 * (count - 4) / 3)
        assert all(.95 <= v <= 1 if y else v == 0 for v, y in zip(values, labels))
    else:
        assert threshold is None and values == labels
    assert relative(labels, [0] + lengths[1:], repeats, 512, 1.15) == (labels, None)
