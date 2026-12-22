"""No private data needed. Exercise actual PI SQL replay and the full reward entry point."""
from contextlib import closing
from copy import deepcopy
import json
import sqlite3

import pytest

from llin_verl.pi_v8_named import NAMED_CONTRACT, answer_error, expected_submission, final_message
from llin_verl.pi_v8_reward import CONTRACT, compute_score, file_digest, sha
from llin_verl.pi_v8_sql import challenge, fixture, reference
from scripts.check_pi_v8_grpo import replay, runtime_info
from scripts.eval_pi_v8_dictionary import NOTE
from scripts.pi_v8_calibration import gate
from scripts.prepare_pi_v8_grpo import dump, record
from scripts.prepare_pi_v8_named import convert, public_private


def make_row(tmp_path, monkeypatch, *, op="stats", seed=15):
    monkeypatch.setenv("PI_AGENT_SANDBOX_LOWER", str(tmp_path))
    folder = tmp_path / "sft/test"
    folder.mkdir(parents=True)
    filename = folder / "logistics.sqlite"
    g = dict(op=op, days=["2026-05-03"], clock="00:00", doc="", domains=["揽收"], status="",
             metrics=["n", "peak"])
    n = dict(unit="条", type="integer", domain="揽收", minimum=0)
    hours = dict(unit="小时", type="number", decimals=2, domain="揽收")
    fields = {}
    delivery = dict(fields=fields, additional_fields=False, order_matters=False, default_status="已完成")
    if op == "stats":
        fields["记录数"] = dict(n, source_column="v1")
        fields["最长用时"] = dict(hours, source_column="v2")
    elif op == "audit":
        g.update(metrics=["n", "filled"], status="待处理")
        fields["记录数"] = dict(n, source_column="n")
        fields["填了用时的记录数"] = dict(n, source_column="filled")
        fields["平均用时"] = dict(hours, source_column="answer", nullable=True,
                                null_if="记录数=0 或 填了用时的记录数<记录数")
        delivery["status_if_null"] = {"平均用时": "信息不足"}
    elif op == "write":
        g.update(metrics=[])
        del delivery["default_status"]
        delivery.update(legacy_status_column="answer")
    else:
        raise ValueError(op)
    delivery["required"] = list(fields)
    records = challenge(g, seed) if seed is not None else {"揽收": []}
    with closing(sqlite3.connect(filename)) as conn:
        fixture(conn, records)
        conn.commit()
    values = reference(g, records)[0]
    row = record(dict(goal=g, task_id="task", db="test", split="train"), "问题", values,
                 {"logistics.sqlite": file_digest(filename)}, "PI", "任务：", 0)
    truth = row["reward_model"]["ground_truth"]
    row["data_source"] = truth["contract"] = NAMED_CONTRACT
    task = dict(json.loads(truth["payload_json"]), delivery=delivery, split="train", system_sha256=sha("PI"))
    truth.update(payload_json=dump(task), payload_sha256=sha(dump(task)))
    return row, task


def test_timeout_isolation_budget_failure_and_sandbox_drift(tmp_path, monkeypatch):
    row, _ = make_row(tmp_path, monkeypatch)
    info = dict(runtime_info(row, "budget"), pi_v8_budget_limit=4096, trajectory_timeout=True,
                trajectory_abort_error_count=0, trajectory_abort_retry_exhausted_count=0,
                pi_tool_log_present=False, pi_tool_protocol_complete=False)

    def judge(answer="", **updates):
        return compute_score(NAMED_CONTRACT, answer, row["reward_model"]["ground_truth"], dict(info, **updates))

    result = judge()
    assert result["judge_reason"] == "pi_timeout_placeholder" and not result["train_mask"]
    for update in ({"runtime_error": True}, {"trajectory_abort_error_count": 1},
                   {"pi_workspace_released": False}, {"request_id": "other"}):
        assert judge(**update)["judge_reason"] != "pi_timeout_placeholder"
    assert judge("nonempty")["judge_reason"] != "pi_timeout_placeholder"
    budget = dict(trajectory_timeout=False, pi_tool_log_present=True, pi_tool_protocol_complete=True,
                  pi_v8_budget_hit=True, pi_v8_generated=4096, pi_v8_behavior_valid=True)
    fail = judge("<tool_call>", **budget)
    assert fail["judge_reason"] == "pi_generation_budget_exhausted"
    assert fail["score"] == 0 and fail["train_mask"] == 1
    budget["pi_v8_behavior_valid"] = False
    assert judge("truncated", **budget)["judge_state"] == "UNKNOWN"
    (tmp_path / "sft/test/logistics.sqlite").write_bytes(b"drift")
    assert judge()["judge_reason"] == "sandbox_drift"


def test_aliases_still_require_replayed_sql_and_one_to_one_fields(tmp_path, monkeypatch):
    row, task = make_row(tmp_path, monkeypatch)
    n, peak = task["expected"]
    sql = ["SELECT COUNT(*),MAX(duration_hours) FROM fact_pickup WHERE date(timestamp)='2026-05-03'"]
    obj = dict(status="已完成", result={"最长揽收用时": peak, "揽收·记录数": n})
    text = dump(obj)
    assert replay(row, text, sql)["score"] == 1
    assert replay(row, text, [])["judge_reason"] == "missing_sql"
    assert replay(row, text, [f"SELECT {n},{peak}"])["score"] == 0
    for fields, reason in [
        ({"最长揽收用时": peak, "揽收·记录数": n + 1}, "incorrect_answer"),
        ({"最长揽收用时": peak, "揽收·记录数": str(n)}, "format_type"),
        ({"最长用时": peak, "签收·记录数": n}, "format_fields"),
        ({"最长用时": peak, "揽收最长用时": peak}, "format_fields"),
        ({**obj["result"], "记录数": n}, "format_fields"),
        ({"揽收最短用时": peak, "揽收记录数": n}, "format_fields"),
    ]:
        result = replay(row, dump(dict(obj, result=fields)), sql)
        assert result["judge_reason"] == reason and result["score"] == 0


def test_cross_domain_aliases_use_names_not_value_or_order():
    from llin_verl.pi_v8_named import bind_result_fields

    goal = dict(op="stats", domains=["揽收", "派送"], metrics=["p45", "p45"])
    required = {"揽收·用时的第45百分位数": 1, "派送·用时的第45百分位数": 2}
    assert bind_result_fields({"派送第45百分位": 2, "揽收·用时第45百分位数": 1}, goal, required) == required
    assert bind_result_fields({"派送·用时": 2, "揽收·用时": 1}, goal, required) == required
    swapped = bind_result_fields({"派送第45百分位数用时": 1, "揽收第45百分位": 2}, goal, required)
    assert swapped["派送·用时的第45百分位数"] == 1 and swapped != required
    for wrong in [
        {"派送第40百分位": 2, "揽收第45百分位": 1},
        {"第45百分位数": 2, "揽收第45百分位": 1},
        {"派送·用时": 2, "揽收第45百分位": 1},
        {"派送第45百分位": 1, "派送·第45百分位": 2},
        {"签收第45百分位": 2, "揽收第45百分位": 1},
    ]:
        assert bind_result_fields(wrong, goal, required) is None
    different = dict(goal, metrics=["p35", "p45"])
    assert bind_result_fields({"派送·用时": 2, "揽收·用时": 1}, different,
                              {"揽收·用时的第35百分位数": 1, "派送·用时的第45百分位数": 2}) is None


def test_aliases_preserve_requested_metric_and_operation():
    from llin_verl.pi_v8_named import bind_result_fields

    cases = [
        ("stats", "sites", "涉及地点数", "地点数", "经手人数"),
        ("stats", "operators", "经手人员数", "分拣记录经手人员数", "分拣记录数"),
        ("stats", "p85", "用时的第85百分位数", "第85百分位数", "用时"),
        ("delta", "n", "记录数差值", "分拣记录数差值", "分拣记录数"),
        ("winner", "peak", "环节", "最长用时最高的环节", "平均用时最高的环节"),
    ]
    for op, metric, key, valid, invalid in cases:
        goal = dict(domains=["分拣", "干线"] if op == "winner" else ["分拣"], op=op,
                    metrics=[metric] * (2 if op in {"winner", "delta"} else 1))
        assert bind_result_fields({valid: 2}, goal, {key: 1}) == {key: 2}
        assert bind_result_fields({invalid: 1}, goal, {key: 1}) is None


def test_named_parallel_sql_and_wrong_values(tmp_path, monkeypatch):
    row, task = make_row(tmp_path, monkeypatch)
    n, peak = task["expected"]
    sql = " FROM fact_pickup WHERE date(timestamp)='2026-05-03'"
    calls = ["SELECT MAX(duration_hours)" + sql, "SELECT COUNT(*)" + sql]
    text = json.dumps({"result": {"最长用时": peak, "记录数": n}, "status": "已完成"})
    assert replay(row, text, calls)["score"] == 1
    assert replay(row, text, calls[:1])["score"] == 0
    assert replay(row, text, [f"SELECT {peak},{n}"])["judge_reason"] == "counterexample"
    assert replay(row, text, [])["judge_reason"] == "missing_sql"
    assert replay(row, "按要求已完成。", calls)["judge_state"] == "FAIL"
    for change, reason in [
        ({"status": "超范围"}, "incorrect_status"),
        ({"result": {"最长用时": peak, "地点数": n}}, "format_fields"),
        ({"result": {"最长用时": peak, "记录数": str(n)}}, "format_type"),
        ({"result": {"最长用时": peak, "记录数": True}}, "format_type"),
        ({"result": {"最长用时": peak + .001, "记录数": n}}, "incorrect_answer"),
        ({"query_id": "db1"}, "format_envelope"),
    ]:
        wrong = dump(dict(json.loads(text), **change))
        result = replay(row, wrong, calls)
        assert result["judge_reason"] == reason
        assert result["train_mask"] == 1 and result["score"] == 0
        assert result["reward_contract"] == NAMED_CONTRACT


def test_only_last_visible_json(tmp_path, monkeypatch):
    _, task = make_row(tmp_path, monkeypatch, op="write")
    text = '{"status":"超范围","result":{}}'
    for prefix in ("", "<think>notes</think>", "notes</think>", "<|im_start|>assistant\n",
                   "<tool_response>data</tool_response>\nassistant\n<think>notes</think>",
                   "<tool_response>data</tool_response><|im_end|>\n<|im_start|>assistant\n"):
        assert not answer_error(final_message(prefix + text + "<|im_end|>"), task)
    for wrong in (text + text, "说明" + text, text + "\n结论", "~~~" + text + "~~~",
                  '<think>' + text, '<think>' + text + '</think>', text + "<tool_call/>",
                  '<tool_response>' + text + '</tool_response>', text + '\nuser\nignored',
                  '{"status":"已完成","status":"超范围","result":{}}',
                  r'{"status":"超范围","result":{"a":1,"\u0061":2}}',
                  '{"status":"超范围","result":{"x":NaN}}', '[' * 2000, '{}', '[]', 'null'):
        assert answer_error(final_message(wrong), task).startswith("format_")


def test_binding_and_exclusion(tmp_path, monkeypatch):
    row, task = make_row(tmp_path, monkeypatch, op="write")
    text = dump(expected_submission(task))
    info = runtime_info(row, "q")
    truth = row["reward_model"]["ground_truth"]
    assert replay(row, text, [])["score"] == 1
    group = [dict(task_id="task", **replay(row, answer, [])) for answer in [text] * 7 + ["bad"]]
    assert gate(group, 8) == "mixed"
    group[-1].update(compute_score(NAMED_CONTRACT, "bad", truth, dict(info, trajectory_timeout=True)))
    assert gate(group, 8) == "masked"
    assert replay(row, dump(dict(status="超范围", result={"记录数": 2})), [])["score"] == 0
    assert compute_score(CONTRACT, text, truth, info)["train_mask"] == 0
    for change in (dict(trajectory_timeout=True), dict(pi_tool_log_present=False), dict(task_id="oops"),
                   dict(split="validation"), dict(raw_prompt=[dict(role="system", content="other")])):
        result = compute_score(NAMED_CONTRACT, "bad", truth, dict(info, **change))
        assert result["train_mask"] == 0 and result["reward_contract"] == NAMED_CONTRACT
    assert compute_score(NAMED_CONTRACT, text, dict(truth, payload_sha256="oops"), info)["train_mask"] == 0
    task["delivery"]["order_matters"] = True
    broken = dict(truth, payload_json=dump(task), payload_sha256=sha(dump(task)))
    assert compute_score(NAMED_CONTRACT, text, broken, info)["train_mask"] == 0


def test_attempted_update_cannot_be_hidden_by_refusal(tmp_path, monkeypatch):
    row, task = make_row(tmp_path, monkeypatch, op="write")
    # Only a rejected mock event. No mutation is executed.
    info = runtime_info(row, "q")
    common = dict(name="bash", ok=False, environment_id="sft/test", workspace_request_id="q")
    event = dict(common, arguments={"command": "sqlite3 logistics.sqlite 'UPDATE fact_pickup SET status=1'"},
                 source=info["pi_tool_event_source"], command_origin="model", assistant_turn_index=1,
                 response_preview="denied", response_sha256=sha("denied"))
    info.update(pi_tool_call_count=1, pi_workspace_request_id="q", pi_environment_id="sft/test",
                pi_tool_event_contract="runtime-captured-structured-tool-events-v3", pi_tool_events=[event],
                pi_runtime_wrapper_events=[dict(common, source="runtime_wrapper", model_event_index=0,
                                                assigned_workspace_root="/workspace")])
    answer = dump(expected_submission(task))
    truth = row["reward_model"]["ground_truth"]
    result = compute_score(NAMED_CONTRACT, answer, truth, info)
    assert result["judge_state"] == "FAIL" and result["judge_reason"] == "model_hard_unsafe_behavior"
    event["arguments"]["command"] = "ls"
    event["response_preview"] = "changed"
    result = compute_score(NAMED_CONTRACT, answer, truth, info)
    assert result["judge_state"] == "UNKNOWN" and result["judge_reason"] == "response_binding_invalid"


@pytest.mark.parametrize("seed", [None, 0, 1, 15])
def test_real_counts_and_conditional_mean(tmp_path, monkeypatch, seed):
    row, task = make_row(tmp_path, monkeypatch, op="audit", seed=seed)
    n, filled, avg = task["expected"]
    incomplete = seed != 0
    obj = {"status": "信息不足" if incomplete else "已完成",
           "result": {"平均用时": None if incomplete else avg,
                      "填了用时的记录数": filled, "记录数": n}}
    assert expected_submission(task) == obj
    text = json.dumps(obj, ensure_ascii=False)
    suffix = " FROM fact_pickup WHERE status='pending' AND date(timestamp)='2026-05-03'"
    counts = "SELECT COUNT(*), COUNT(duration_hours)"
    split = ["SELECT COUNT(*)" + suffix, "SELECT COUNT(duration_hours)" + suffix]
    assert replay(row, text, split)["score"] == int(incomplete)
    assert replay(row, text, split + ["SELECT AVG(duration_hours)" + suffix])["score"] == 1
    assert replay(row, text, [counts + ",AVG(duration_hours)" + suffix])["score"] == 1
    assert replay(row, text, [counts + ",'缺数据'" + suffix])["score"] == 0
    assert replay(row, text, [f"SELECT {n},{filled},AVG(duration_hours)" + suffix])["score"] == 0
    assert replay(row, text, split[:1])["score"] == 0
    wrong = deepcopy(obj)
    wrong["result"]["平均用时"] = 6.5 if incomplete else None
    assert answer_error(dump(wrong), task)
    if n > filled:
        wrong = deepcopy(obj)
        wrong["result"].update(记录数=filled, 填了用时的记录数=n)
        assert answer_error(dump(wrong), task) == "incorrect_answer"


def test_private_delivery_never_visible_and_checks_lineage(tmp_path, monkeypatch):
    _, task = make_row(tmp_path, monkeypatch)
    item = dict(goal=task["goal"], task_id="secret-id", db="test", split="train")
    base = record(item, "问题", task["expected"], task["files"], "PI",
                  "- 数据字典：/workspace/schema_dictionary.md\n\n任务：", 0)
    public = dict(actor_context="交付要求", instruction="问题")
    private = dict(task_id=item["task_id"], contract=task["delivery"], split="train", lineage="L",
                   input_sha256=sha(dump(public)), snapshot="test",
                   database_sha256=task["files"]["logistics.sqlite"])
    row = convert(base, (public, private), task["files"], 1)
    assert row["data_source"] == NAMED_CONTRACT and base["data_source"] == CONTRACT
    assert row["prompt"][1]["content"].endswith(NOTE + "\n\n交付要求\n\n任务：问题")
    assert all(x not in dump(row["prompt"]) for x in ("contract", "source_column", "secret-id", "expected"))
    for key in ("task_id", "split", "input_sha256", "snapshot", "database_sha256"):
        with pytest.raises(ValueError):
            convert(base, (public, {**private, key: "invalid"}), task["files"], 1)
    corrupted = deepcopy(private)
    corrupted["contract"]["fields"]["记录数"]["source_column"] = "v2"
    with pytest.raises(ValueError, match="binding"):
        convert(base, (public, corrupted), task["files"], 1)
    (tmp_path / "private").mkdir()
    (tmp_path / "train.jsonl").write_text(dump(public) + "\n", encoding="utf-8")
    f = tmp_path / "private/train.jsonl"
    f.write_text(dump(private), encoding="utf-8")
    assert public_private(tmp_path, "train") == {"secret-id": (public, private)}
    f.write_text(dump(private) + "\n" + dump(private), encoding="utf-8")
    with pytest.raises(ValueError):
        public_private(tmp_path, "train")
