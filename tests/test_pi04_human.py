"""CPU checks for the PI04 collection contract. No models or private records."""
import json
from types import SimpleNamespace
import asyncio
import sys

import pytest

from scripts import sample_pi04_human as collect


TID = "PI04N1000T0001"
ROW = dict(extra_info=dict(task_id=TID), prompt=[{"role": "user", "content": "example"}])


def example(sample):
    turn = dict(params=dict(collect.PARAMS, seed=collect.seed(TID, sample, 0)), token_ids=[2, 4],
                logprobs=[-0.3, -0.1], input_ids=[10], turn=1,
                raw_text="<think>测试</think>", tool_calls=[dict(dispatched=True, response="数据")])
    return dict(task_id=TID, sample=sample, id=collect.key(TID, sample), config=collect.CONFIG,
                request_id=str(sample), turns=[turn], prompt=ROW["prompt"], human_score=None,
                environment_id="sft/" + TID, timeout=False, termination="stopped", generated=2,
                events=[dict(workspace_request_id=str(sample))], prompt_ids=[10],
                response_ids=[2, 4, 12], response_mask=[1, 1, 0], response_logprobs=[-0.3, -0.1, 0.])


def test_distinct_seeds():
    seeds = {collect.seed(f"PI04N1000T{i:04d}", s, t)
             for i in range(1, 1001) for s in range(32) for t in range(13)}
    assert len(seeds) == 1000 * 32 * 13
    assert max(seeds) < collect.seed(TID, 0, 0, 1)
    assert collect.seed("PI04N1000T9999", 31, 12, 1) < collect.seed(TID, 0, 0, 2)


def test_temperature_and_seed_isolation():
    default, base = collect.sampling_options({})
    new, second = collect.sampling_options({"PI04_TEMPERATURE": "1.0", "PI04_SEED_BASE": "1020261229"})
    assert base == 20261229 and default["temperature"] == 0.6
    assert second == 1020261229 and new == dict(default, temperature=1.0)
    for invalid in ("nan", "-1", "inf", "0"):
        with pytest.raises(ValueError):
            collect.sampling_options({"PI04_TEMPERATURE": invalid})
    rec = example(0)
    rec["turns"][0]["params"]["temperature"] += 0.1
    with pytest.raises(ValueError, match="turn sampling mismatch"):
        collect.validate(rec, ROW, 0)


def test_refill_resume_and_both_indexes(tmp_path, monkeypatch):
    source, root = tmp_path / "source", tmp_path / "results"
    base = source / "records" / TID
    base.mkdir(parents=True)
    root.mkdir()
    monkeypatch.setattr(collect, "OUT", root)
    rows = {TID: ROW}
    for s in range(32):
        rec = example(s)
        if s < 3:
            rec.update(termination=["timeout", "budget", "turn_limit"][s], timeout=s == 0)
        collect.save_record(base / f"{s:02d}.json.gz", rec)
    collect.export(rows, source)
    original = (source / "review_index.jsonl").read_bytes()
    collect.prepare_refill(rows, source, root)
    assert len(list((root / "records" / TID).glob("*.json.gz"))) == 29
    with pytest.raises(FileNotFoundError):
        collect.export(rows, root, source)
    assert not (root / "summary.json").exists()
    for s in range(3):
        path = root / "records" / TID / f"{s:02d}.json.gz"
        async def draw_record(draw):
            rec = example(s)
            rec.update(draw=draw, request_id=f"new-{s}-{draw}", events=[])
            rec["turns"][0]["params"]["seed"] = collect.seed(TID, s, 0, draw)
            if draw == 1:
                rec.update(timeout=True, termination="timeout")
            if draw == 2:
                rec.update(termination="budget")
            return rec
        if s == 0:
            failed = root / "attempts" / TID / "00"
            failed.mkdir(parents=True)
            collect.save_record(failed / "1.json.gz", asyncio.run(draw_record(1)))
            assert collect.next_draw(root, TID, 0) == 2
        asyncio.run(collect.fill_slot(path, TID, s, draw_record, True, collect.Counter()))
        assert collect.read_record(path)["draw"] == 3
    collect.prepare_refill(rows, source, root)
    collect.export(rows, root, source)
    assert (source / "review_index.jsonl").read_bytes() == original
    summary = json.loads((root / "summary.json").read_bytes())
    assert summary["counts"] == {"stopped": 32}
    assert summary["replaced"] == 3 and summary["retries"] == {"timeout": 3, "budget": 3}
    final = list(map(json.loads, (root / "review_index.jsonl").read_bytes().splitlines()))
    alt = list(map(json.loads, (root / "review_index_timeout_only.jsonl").read_bytes().splitlines()))
    assert [i for i in range(32) if alt[i] != final[i]] == [1, 2]
    assert [collect.read_record(root / i["path"])["termination"] for i in alt[:3]] == [
        "stopped", "budget", "turn_limit"]
    assert final[3:] == list(map(json.loads, original.splitlines()))[3:]
    (base / "04.json.gz").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="original hash mismatch"):
        collect.prepare_refill(rows, source, root)


def test_alignment_and_binding():
    collect.validate(example(0), ROW, 0)
    for mutation in (dict(response_ids=[2, 5, 12]), dict(response_mask=[1, 0, 1]),
                     dict(request_id="other"), dict(human_score=0), dict(sample=1),
                     dict(response_logprobs=[-0.1, -0.3, 0])):
        with pytest.raises(ValueError):
            collect.validate({**example(0), **mutation}, ROW, 0)
    rec = example(0)
    del rec["turns"][0]["tool_calls"][0]["response"]
    with pytest.raises(ValueError, match="missing tool output"):
        collect.validate(rec, ROW, 0)
    rec.update(timeout=True, termination="timeout", response_ids=[], response_mask=[],
               response_logprobs=None)
    collect.validate(rec, ROW, 0)
    assert rec["turns"][0]["token_ids"] == [2, 4]


def test_atomic_and_full_export(tmp_path):
    records = tmp_path / "records" / TID
    records.mkdir(parents=True)
    for i in range(32):
        if i == 31:
            with pytest.raises(FileNotFoundError):
                collect.export({TID: ROW}, tmp_path)
            assert not (tmp_path / "summary.json").exists()
        collect.save_record(records / f"{i:02d}.json.gz", example(i))
    with pytest.raises(ValueError):
        collect.save_record(records / "01.json.gz", example(1))
    collect.export({TID: ROW}, tmp_path)
    index = [json.loads(line) for line in (tmp_path / "review_index.jsonl").read_bytes().splitlines()]
    assert [row["sample"] for row in index] == list(range(32))
    assert all(row["human_score"] is None for row in index)
    assert collect.read_record(tmp_path / index[-1]["path"]) == example(31)


@pytest.mark.skipif(sys.platform == "win32", reason="collector runs on Linux with flock")
def test_steal_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, "OUT", tmp_path)
    rows = {TID: ROW}
    _, s, dest, owner = next(collect.slots(rows, 0))
    assert s == 0
    _, s, _, other = next(collect.slots(rows, 1))
    assert s == 1
    other.close()
    collect.save_record(dest, example(0))
    owner.close()
    _, s, _, resumed = next(collect.slots(rows, 2))
    assert s == 1
    resumed.close()


def test_stream_keeps_original_prompt_and_logprobs(monkeypatch):
    async def generate(prompt, params, uid):
        assert params["temperature"] == collect.PARAMS["temperature"]
        assert params["seed"] == collect.seed(TID, 3, 0)
        for token, finish in ((7, None), (9, "stop")):
            out = SimpleNamespace(token_ids=[token], logprobs=[{token: SimpleNamespace(logprob=-0.125)}],
                                  finish_reason=finish, stop_reason=None)
            yield SimpleNamespace(outputs=[out], finished=finish is not None)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=dict))
    monkeypatch.setitem(sys.modules, "vllm.sampling_params",
                        SimpleNamespace(RequestOutputKind=SimpleNamespace(DELTA=1)))
    tr = collect.Transport(SimpleNamespace(generate=generate),
                           SimpleNamespace(decode=lambda ids, **kw: "raw"), TID, 3)
    prompt = [1]
    with pytest.raises(ValueError, match="sampling override"):
        asyncio.run(tr.generate("req", prompt, {"temperature": 0.2, "max_tokens": 4}))
    output = asyncio.run(tr.generate("req", prompt, dict(collect.PARAMS, max_tokens=4)))
    prompt.append(2)
    assert tr.turns[0]["input_ids"] == [1]
    assert tr.turns[0]["token_ids"] == output.token_ids == [7, 9]
    assert output.log_probs == [-0.125] * 2
    assert output.extra_fields["pi_raw_finish"] == "stop"
