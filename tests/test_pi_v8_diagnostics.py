import asyncio
import io
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from llin_verl.pi_v8_diagnostics import dispatch, track_stream, validation_scope
from scripts.observe_pi_v8_validation import Markers, metrics
from scripts.patch_pi_v8_timeout_trace import AGENT, CLIENT, SERVER, install
from scripts.prepare_pi_v8_epoch import validation_rows


def scope(folder, key="a", validate=True):
    return validation_scope(
        {"step": 170, "validate": validate},
        {"extra_info": {"task_id": key, "prompt": "private"}, "__llin_request_id": "req-" + key},
        str(folder),
    )


def events(path):
    file, = path.glob("requests-*.jsonl")
    text = file.read_text(encoding="utf8")
    assert "private" not in text and "token_ids" not in text
    return [json.loads(line) for line in text.splitlines()]


def output(n, stop=None):
    return NS(outputs=[NS(token_ids=[31] * n, finish_reason=stop, text="private")],
              metrics=NS(queued_ts=100.5, scheduled_ts=102.5, first_token_ts=103, last_token_ts=104))


def test_parallel_scopes_and_retry_are_isolated(tmp_path):
    async def work(key):
        with scope(tmp_path, key):
            await asyncio.sleep(0)
            assert dispatch("wrong", key) is None
            for attempt in (1, 2):
                meta = dispatch("req-" + key, key + str(attempt))
                assert meta["attempt"] == attempt and meta["task_id"] == key
                await asyncio.sleep(0)

    async def run():
        await asyncio.gather(work("a"), work("b"))
        assert dispatch("req-a", "ended") is None

    asyncio.run(run())
    rows = events(tmp_path)
    assert {r["physical_id"] for r in rows if r["event"] == "dispatch"} == {"a1", "a2", "b1", "b2"}
    assert all(r["step"] == 170 and r["request_id"] == "req-" + r["task_id"] for r in rows)


@pytest.mark.parametrize("kind,expected", [("CUMULATIVE", 128), ("DELTA", 131)])
def test_stream_progress_preserves_last_positive_timestamp(tmp_path, kind, expected):
    async def run():
        with scope(tmp_path):
            meta = dispatch("req-a", "p")
            with track_stream(meta, NS(output_kind=NS(name=kind)), 170) as progress:
                progress.update(output(3))
                progress.update(output(128, "stop"))
                progress.record("progress")
                progress.update(NS(outputs=[]))
            assert progress.timer.cancelled()

    asyncio.run(run())
    rows = events(tmp_path)
    assert [r["event"] for r in rows] == [
        "trajectory_start", "dispatch", "server_start", "first_output", "progress", "server_end"
    ]
    assert rows[-3]["tokens"] == 3 and rows[-1]["tokens"] == expected
    assert rows[-1]["first_output_ns"] == rows[-3]["last_output_ns"]
    assert rows[-1]["last_output_ns"] == rows[-2]["last_output_ns"]
    assert rows[-1]["engine_monotonic_s"]["scheduled_ts"] == 102.5
    assert rows[-1]["repeated_4gram_fraction_128"] > .98 and rows[-1]["finish_reason"] == "stop"


@pytest.mark.parametrize("count", [0, 11])
def test_no_first_output_and_midstream_stall_survive_cancellation(tmp_path, count):
    async def run():
        with scope(tmp_path), pytest.raises(asyncio.CancelledError):
            with track_stream(dispatch("req-a", "p"), NS(output_kind=NS(name="CUMULATIVE")), 170) as p:
                if count:
                    p.update(output(count))
                # Trigger a real timer callback without waiting for its 10-second interval.
                p.timer.cancel()
                p.tick()
                raise asyncio.CancelledError()
        assert p.timer.cancelled()

    asyncio.run(run())
    tick, end = events(tmp_path)[-2:]
    assert tick["event"] == "progress" and tick["tokens"] == count
    assert (tick["first_output_ns"] is None) == (count == 0)
    assert tick["last_output_ns"] == end["last_output_ns"]
    assert end["error_type"] == "CancelledError"


def test_training_noop_and_io_failure_does_not_fail_validation(tmp_path):
    with scope(tmp_path, validate=False):
        assert dispatch("req-a", "a1") is None
        with track_stream(None, None, 0) as progress:
            assert progress is None
    assert not list(tmp_path.iterdir())
    with scope(tmp_path / "missing"):
        assert dispatch("req-a", "a1")["physical_id"] == "a1"


def test_validation_export_keeps_abort_outcome_separate_from_ack():
    fields = dict(request_id=["r1", "r2"], trajectory_timeout=[True, False],
                  trajectory_abort_aborted_count=[0, 0], trajectory_abort_acknowledged_count=[1, 0],
                  trajectory_abort_retry_exhausted_count=[1, 0], trajectory_abort_error_count=[0, 0],
                  trajectory_timeout_partial_generation_tokens=[45, 0],
                  trajectory_timeout_active_generation_tokens=[None, None])
    rows = validation_rows(dict(fields, results=["private", "private"]), [{}, {}])
    assert [{k: row[k] for k in fields} for row in rows] == [
        {k: v[i] for k, v in fields.items()} for i in range(2)]
    assert "private" not in json.dumps(rows)


def test_observer_detects_batches_when_a_log_line_is_split_across_polls():
    markers = Markers()
    start = b"test_gen_batch meta info: {'validate': True, 'global_steps': 170}\n"
    stream = io.BytesIO(start + b"validation generation e")
    assert markers.follow(stream) == [["start", 170, 1]]
    pos = stream.tell()
    stream.seek(0, 2)
    stream.write(b"nd\n" + start + b"validation generation end\nDumped generations to /out/validation/170.jsonl\n")
    stream.seek(pos)
    assert markers.follow(stream) == [
        ["end", 170, 1], ["start", 170, 2], ["end", 170, 2], ["dump", 170, 2]]
    assert not markers.active and markers.step is None


def test_observer_aggregate_metrics_do_not_silently_merge_engines():
    text = """vllm:generation_tokens_total{engine="0"} 2.3e+06
vllm:num_requests_running{engine="0"} 1.0
vllm:num_requests_waiting{engine="0"} 0.0
vllm:time_to_first_token_seconds_count{engine="0"} 130.0
vllm:request_generation_tokens_count{engine="0"} 129.0
vllm:request_success_total{engine="0",finished_reason="abort"} 2.0
"""
    assert metrics(text) == dict(generated=2300000, running=1, waiting=0,
                                 first_tokens=130, finished=129, end_abort=2)
    for broken in ("", text + text.replace('engine="0"', 'engine="1"')):
        with pytest.raises(ValueError):
            metrics(broken)


@pytest.mark.parametrize("use_factory", [False, True])
def test_patch_checks_all_sources_before_writing_and_is_idempotent(tmp_path, use_factory):
    sources = {
        AGENT: """async def agent(trajectory, kwargs, sampling_params, agent_loop):
        if True:
            output: AgentLoopOutput = await agent_loop.run(sampling_params, **kwargs)
            return output
""",
        CLIENT: """async def client(sampling_params, __llin_request_id, extra_info):
        request_id = __llin_request_id
        kwargs = {}
        if True:
            physical_request_id = uuid4().hex
            if True:
                output = await server.generate(sampling_params, **kwargs)
                global_steps = output.extra_fields.get("global_steps")
            return output
""",
        SERVER: """class Server:
    global_steps = 170
    async def generate(
        self, sampling_params,
        kv_transfer_params: Optional[dict] = None,
    ) -> TokenOutput:
        generator = tokens()
        if True:
            async for output in generator:
                final_res = output
            return final_res
""",
    }
    if use_factory:
        sources[CLIENT] = sources[CLIENT].replace("uuid4().hex", "self._vllm_request_id(request_id)")
    paths = [tmp_path / name for name in sources]
    for name, src in sources.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(src, encoding="utf8")
    directory = tmp_path / "diagnostics"
    paths[-1].write_text("", encoding="utf8")
    with pytest.raises(RuntimeError):
        install(tmp_path, directory)
    assert paths[0].read_text(encoding="utf8") == sources[AGENT]
    paths[-1].write_text(sources[SERVER], encoding="utf8")
    install(tmp_path, directory)
    patched = [p.read_bytes() for p in paths]
    install(tmp_path, directory)
    assert patched == [p.read_bytes() for p in paths]
    # Replay a complete validator -> client -> streamed server -> client call.
    from typing import Optional
    from uuid import uuid4

    last = output(3, "stop")
    last.extra_fields = {}

    async def tokens():
        yield output(1)
        yield last

    env = dict(uuid4=uuid4, Optional=Optional, TokenOutput=object, tokens=tokens,
               self=NS(_vllm_request_id=lambda request_id: request_id + "-stable"))
    for text in patched:
        exec(text, env)
    env["server"] = env["Server"]()
    args = dict(__llin_request_id="test", extra_info={"task_id": "42"})
    params = NS(output_kind=NS(name="CUMULATIVE"))
    for validation in (False, True):
        result = asyncio.run(env["agent"](dict(validate=validation, step=170), args, params, NS(run=env["client"])))
        assert result is last and "pi_trace" not in args
    trace = events(directory)
    assert [e["event"] for e in trace] == [
        "trajectory_start", "dispatch", "server_start", "first_output", "server_end", "client_received"]
    assert len({e["physical_id"] for e in trace[1:]}) == 1
    assert (trace[1]["physical_id"] == "test-stable") == use_factory
    with pytest.raises(RuntimeError):
        install(tmp_path, tmp_path / "another-run")
    launcher = Path(__file__).resolve().parents[1] / "scripts" / "run_pi_grpo_fully_async_tp4_pp2_cp2.sh"
    script = launcher.read_text(encoding="utf8")
    assert script.index("patch_verl_abort_partial_tokens.py") < script.index("patch_pi_v8_timeout_trace.py")
