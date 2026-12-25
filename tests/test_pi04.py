"""Self-contained PI04 integration tests without the private data delivery."""
import json
import sqlite3

import pytest

from llin_verl.pi04_evidence import CONTRACT, answer_error, expected, read_only_bash
from llin_verl.pi_v8_checkpoints import validation_summary
from llin_verl.pi_v8_reward import sha
from scripts.check_pi04 import score, trace
from scripts.prepare_pi04 import dump, make_row


@pytest.fixture
def example(tmp_path, monkeypatch):
    monkeypatch.setenv("PI_AGENT_SANDBOX_LOWER", str(tmp_path))
    key = "PI04N1000T0001"
    folder = tmp_path / "sft" / key
    (folder / "documents").mkdir(parents=True)
    dag = {"schema_dictionary.md": [], "documents/a.md": [], "documents/b.md": ["documents/a.md"]}
    for name in dag:
        (folder / name).write_text(name, encoding="utf-8")
    db = folder / "logistics.sqlite"
    conn = sqlite3.connect(db)
    conn.executescript("CREATE TABLE fact_delivery(duration_hours REAL);"
                       "INSERT INTO fact_delivery VALUES (60),(80),(NULL);")
    conn.close()
    fields = {"fields": {"件数": {"type": "integer", "source_column": "answer"}}}
    goal = dict(op="single", metrics=["over40"], domains=["派送"], days=[], clock="00:00", status="", doc="")
    item = dict(task_id=key, split="train", db="20260628_v20", goal=goal, evidence=dag)
    gold = dict(values=[2], columns=["answer"],
                sql="SELECT COUNT(*) AS answer FROM fact_delivery WHERE duration_hours>40")
    files = {k: sha(k) for k in dag}
    from llin_verl.pi_v8_reward import file_digest
    files["logistics.sqlite"] = file_digest(db)
    row = make_row(item, dict(actor_context="规则", instruction="问题"), fields, gold, files,
                   dict(system="PI", header="沙箱\n\n"), 0)
    return row, dump({"status": "已完成", "result": {"件数": 2}}), folder


def test_same_reward_for_parallel_and_serial_with_necessary_dependencies(example):
    row, text, _ = example
    for serial in (True, False):
        info = trace(row, serial=serial)
        result = score(row, text, info)
        assert result["score"] == result["acc"] == result["train_mask"] == 1
        assert result["reward_contract"] == CONTRACT
        info["pi_tool_events"][-2]["assistant_turn_index"] = 1
        assert score(row, text, info)["judge_state"] == "FAIL"
    assert score(row, text, trace(row, omit="schema_dictionary.md"))["score"] == 0


def test_forged_outputs_wrong_pack_and_changed_files_are_not_training_labels(example):
    row, text, folder = example
    for key in ("pi_trajectory_environment_id", "pi_workspace_request_id"):
        info = trace(row)
        info[key] = "other"
        assert score(row, text, info)["train_mask"] == 0
    info = trace(row)
    info["pi_tool_events"][-1].update(response_preview="fake", response_sha256=sha("fake"))
    assert score(row, text, info)["judge_reason"] == "unverified_output"
    (folder / "documents/a.md").write_text("changed", encoding="utf-8")
    assert score(row, text, info)["judge_reason"] == "sandbox_drift"


def test_sql_lucky_constant_and_wrong_boundary(example):
    row, text, _ = example
    for expr in ("2", "COUNT(CASE WHEN duration_hours>=40 THEN 1 END)"):
        cmd = ('sqlite3 /workspace/logistics.sqlite "SELECT json_object(\'status\',\'已完成\','
               f"'result',json_object('件数',{expr})) FROM fact_delivery LIMIT 1\"")
        result = score(row, text, trace(row, command=cmd))
        assert result["judge_reason"] == "sql_counterexample"
        assert result["train_mask"] == 1 and result["reward"] == 0


def test_sql_scope(example):
    _, _, folder = example
    for command in ("cat /bundle/train.parquet", "sqlite3 ../other/logistics.sqlite 'select 1'",
                    "sqlite3 logistics.sqlite 'delete from fact_delivery'",
                    "sqlite3 logistics.sqlite 'select 1' && pwd",
                    "sqlite3 logistics.sqlite 'select 1;select 2'"):
        with pytest.raises((ValueError, sqlite3.Error)):
            read_only_bash(folder, command)


def test_four_prompt_batch_preserves_strict_mask(example):
    from types import SimpleNamespace
    torch = pytest.importorskip("torch")
    from llin_verl.grpo_group_gate import apply_strict_correctness_group_gate

    row, text, _ = example
    info = trace(row)
    good, bad = score(row, text, info), score(row, "{}", info)
    unknown = score(row, text, dict(info, pi_workspace_request_id="wrong"))
    groups = [[good] * 7 + [bad], [good] * 8, [bad] * 8, [good, bad] * 3 + [good, unknown]]
    results = [r for group in groups for r in group]
    columns = dict(uid=[i // 8 for i in range(32)], min_global_steps=[1] * 32, max_global_steps=[1] * 32,
                   success=[r["success"] for r in results], train_mask=[r["train_mask"] for r in results])
    signals = torch.tensor(columns["success"]).view(-1, 8)
    centered = (signals - signals.mean(1, keepdim=True)).view(-1, 1)
    batch = SimpleNamespace(meta_info=dict(strict_expected_policy_version=1, strict_expected_group_size=8),
                            non_tensor_batch=columns, batch=dict(advantages=centered, returns=centered,
                                                                 response_mask=torch.ones_like(centered)))
    masked, metrics = apply_strict_correctness_group_gate(batch)
    assert metrics["grpo/strict_mixed_groups"] == 1
    assert metrics["grpo/effective_samples"] == 8
    assert masked.batch["response_mask"].flatten().tolist() == [1] * 8 + [0] * 24
    assert masked.batch["advantages"][0] > 0 and masked.batch["advantages"][7] < 0


def test_answers():
    fields = {"件数": {"source_column": "answer", "nullable": True}}
    missing = expected(fields, ["answer"], ["缺数据"])
    assert not answer_error('{"status":"信息不足","result":{"件数":null}}', missing)
    assert answer_error('{"status":"信息不足","result":{}}', missing)
    assert answer_error('{"status":"信息不足","result":{"件数":0}}', missing)
    target = expected(fields, ["answer"], [1])
    for value in ('true', '"1"', 'NaN', 'null', '1,"件数":1'):
        assert answer_error('{"status":"已完成","result":{"件数":' + value + '}}', target)
    assert not answer_error('{"result":{"件数":1.0},"status":"已完成"}', target)
    assert expected({}, ["answer"], ["超范围"]) == {"status": "超范围", "result": {}}


def test_dual_validation_primary_and_frozen_control(tmp_path):
    path = tmp_path / "validation.jsonl"
    groups = {"04": {"new": [CONTRACT, "a"]}, "01": {"old": ["pi-v8-named-v1", "b"]}}
    rows = []
    for label in ("01", "04"):
        for key, (contract, digest) in groups[label].items():
            truth = dict(task_id=key, contract=contract, payload_sha256=digest)
            rows.append(dict(step=10, reward_contract=contract, gts=truth,
                             score=int(label == "01"), judge_state="PASS" if label == "01" else "UNKNOWN"))
    path.write_text("\n".join(map(json.dumps, rows)))
    result = validation_summary(path, 10, size=1, groups=groups)
    assert result["correct"] == 0 and result["total"] == 1 and result["correct01"] == 1
    path.write_text(json.dumps(rows[1]))
    with pytest.raises(ValueError):
        validation_summary(path, 10, size=1, groups=groups)


def test_shared_host_offload_restores_synchronously():
    from scripts.patch_pi04_shared import pageable
    source = '''def transfer(buffer):
    buffer.param_data.cpu_data = torch.empty(buffer.param_data.size(),
                                device="cpu",
                                pin_memory=True,
                            )
    buffer.param_data.cpu_data.copy_(buffer.param_data.data, non_blocking=False)
    buffer.param_data.storage().resize_(0)
    buffer.param_data.storage().resize_(buffer.param_data_size)
    buffer.param_data.copy_(buffer.param_data.cpu_data, non_blocking=True)
'''
    result = pageable(source)
    assert result == pageable(result)
    assert "pin_memory=False" in result and result.count("non_blocking=False") == 2
    with pytest.raises(ValueError):
        pageable(source.replace("non_blocking=False", "non_blocking=True"))
    with pytest.raises(ValueError):
        pageable(source.replace("pin_memory=True", "pin_memory=False"))


def test_sleep_backup_full_and_partial_blocks():
    import ctypes
    from scripts.patch_pi04_shared import transfer_backup
    torch = pytest.importorskip("torch")
    data = torch.arange(1031, dtype=torch.uint8)
    reference = data.clone()
    cpu = torch.empty_like(data)
    calls = []

    def copy(dst, capacity, src, size, direction):
        assert size == capacity
        calls.append((size, direction))
        ctypes.memmove(dst, src, size)
        return 0

    for restoring in (False, True):
        if restoring:
            data.zero_()
        transfer_backup(torch, copy, data.data_ptr(), cpu, restore=restoring, block=512, pinned=False)
        assert torch.equal(data, reference) and torch.equal(cpu, reference)
    assert calls == [(n, way) for way in (2, 1) for n in (512, 512, 7)]
    with pytest.raises(RuntimeError):
        transfer_backup(torch, lambda *args: 1, data.data_ptr(), cpu, restore=True, pinned=False)
