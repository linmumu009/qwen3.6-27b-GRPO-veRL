from copy import deepcopy
import json

import pytest

from scripts.eval_pi_v8_dictionary import NOTE, cal, dump, metrics, sha, variant, verify


def example():
    text = "布局\n- 数据字典：/workspace/schema_dictionary.md（示例）\n\n任务：统计数量"
    meta = dict(task_id="one", split="train", instruction_sha256=sha(text))
    payload = dump(dict(task_id="one", instruction_sha256=sha(text), goal={"op": "stats"},
                        expected=[2], files={"schema_dictionary.md": "bound"}))
    truth = dict(task_id="one", payload_json=payload, payload_sha256=sha(payload))
    return dict(extra_info=meta, reward_model=dict(ground_truth=truth),
                prompt=[dict(role="system", content="PI"), dict(role="user", content=text)])


def test_control_is_unchanged_only_dictionary_note_and_binding_differ():
    original = example()
    saved = deepcopy(original)
    guided = variant(original, True)
    assert original == saved == variant(original, False)
    content = guided["prompt"][1]["content"]
    assert content == original["prompt"][1]["content"].replace("\n\n任务：", NOTE + "\n\n任务：")
    assert guided["prompt"][0] == original["prompt"][0]
    truth = guided["reward_model"]["ground_truth"]
    assert truth["payload_sha256"] == sha(truth["payload_json"])
    prev = json.loads(original["reward_model"]["ground_truth"]["payload_json"])
    assert json.loads(truth["payload_json"]) == dict(prev, instruction_sha256=sha(content))
    assert guided["extra_info"] == dict(original["extra_info"], instruction_sha256=sha(content))
    with pytest.raises(ValueError):
        variant(guided, True)


def test_unbound_input_and_validation_are_rejected():
    for key, value in [("task_id", "different"), ("split", "validation"), ("instruction_sha256", "bad")]:
        original = example()
        original["extra_info"][key] = value
        with pytest.raises(ValueError):
            variant(original, True)
    original = example()
    original["reward_model"]["ground_truth"]["payload_json"] += " "
    with pytest.raises(ValueError):
        variant(original, False)


def record(sample, state, text):
    item = dict(task_id="one", arm="guided")
    event = dict(assistant_turn_index=1, name="read", ok=True, arguments={"path": "/workspace/schema_dictionary.md"},
                 response_preview=text, response_sha256=sha(text))
    t = dict(trajectory_generation_seconds=7, trajectory_tool_seconds=2)
    s = dict(**item, model="grpo8", sample=sample, seed=cal.sample_seed("one", sample),
             temperature=0.6, judge_state=state, success=int(state == "PASS"), train_mask=int(state != "UNKNOWN"),
             seconds=10, start=sample, end=sample + 10, prompt_tokens=1500, calls=2, rounds=1,
             generated_tokens=100, timeout=False, judge_reason="fixture", shadow_score=int(state == "PASS"))
    return dict(stats=s, trace=dict(events=[event, deepcopy(event)], telemetry=t)), item


def test_metrics_count_parallel_tool_round_once_and_mask_unknown_group():
    batch = []
    for i in range(8):
        obj, item = record(i, "PASS" if i < 6 else "FAIL", "dict" if i else "")
        batch.append(verify(obj, item, "grpo8", i))
    result = metrics(batch)
    assert result["first"] == dict(empty=1, read=7)
    assert result["mean_rounds"] == 1 and result["mean_calls"] == 2
    assert result["accuracy"] == 0.75 and result["gates"] == {"mixed": 1}
    assert result["wall_seconds"] == 17 and result["mean_seconds"] == 10
    obj, item = record(7, "UNKNOWN", "valid")
    batch[-1] = verify(obj, item, "grpo8", 7)
    result = metrics(batch)
    assert result["accuracy"] == 0.75 and result["gates"] == {"masked": 1}
    assert result["unknown"] == 1 and result["failed"] == 1


def test_rejects_arm_seed_event_and_temperature_drift():
    obj, item = record(0, "PASS", "dictionary")
    for key, value in [("arm", "original"), ("seed", -1), ("sample", 2), ("temperature", 1.0),
                       ("model", "step15"), ("rounds", 2), ("calls", 3), ("success", 0)]:
        bad = deepcopy(obj)
        bad["stats"][key] = value
        with pytest.raises(ValueError):
            verify(bad, item, "grpo8", 0)
    obj["trace"]["events"][0]["response_preview"] = ""
    with pytest.raises(ValueError):
        verify(obj, item, "grpo8", 0)
