"""Exercise Fastest-K and cancelled PI workspaces without starting Ray or a model."""
import asyncio
import importlib.util
import sys
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS
from uuid import uuid4

import numpy as np
import pytest

from scripts import patch_verl_fastest_k_abort_observability as observe
from scripts import patch_verl_fastest_k_abort_retry as retry
from scripts import patch_verl_fastest_k_oversampling as race

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def generate(tmp_path):
    # Run the actual injected coroutine block, with the engine and reward mocked.
    path = tmp_path / "agent_loop.py"
    source = ROOT / "reference/verl/verl/experimental/agent_loop/agent_loop.py"
    path.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    race.patch_agent_loop(path)
    observe.patch_agent_loop(path)
    retry.patch_agent_loop(path)
    assert race.patch_agent_loop(path) == "already-patched"
    text = path.read_text(encoding="utf-8")
    start = text.index("        # LLIN_FASTEST_K_TRAIN_ONLY_V5")
    stop = text.index("\n        )\n", text.index("        output = self._postprocess(", start))
    body = textwrap.dedent(text[start:stop + len("\n        )\n")])
    program = """async def run(self, batch):
    validate = batch.meta_info["validate"]
    trajectory_info = list(range(len(batch)))
    traced_indices, sampling_params, per_sample_do_sample = set(), {}, None
""" + textwrap.indent(body, "    ") + "    return output\n"
    scope = dict(time=time, uuid4=uuid4, asyncio=asyncio)
    exec(program, scope)
    return scope["run"]


class Batch:
    def __init__(self, ids, validate=False):
        self.meta_info = dict(validate=validate)
        self.non_tensor_batch = dict(uid=np.array(ids), slot=np.arange(len(ids)))

    def __len__(self):
        return len(self.non_tensor_batch["uid"])


def test_keep_first_eight_per_prompt_and_all_validation_rows(generate):
    started, cancelled, aborted = {}, set(), set()

    async def candidate(params, idx, **kw):
        started[idx] = kw["__llin_request_id"]
        if kw["uid"] == "train" and idx < 4:
            try:
                await asyncio.Future()
            finally:
                cancelled.add(idx)
        return idx

    async def abort(request_id, reset_prefix_cache):
        assert not reset_prefix_cache
        aborted.add(request_id)
        return dict(physical_request_count=1, acknowledged_count=1, aborted_count=1)

    worker = NS(config={"async_training": dict(fastest_k=8, oversample_candidates=12)},
                _run_agent_loop=candidate, llm_client=NS(abort_request=abort),
                _postprocess=lambda outputs, input_non_tensor_batch, validate:
                    (outputs, list(input_non_tensor_batch["slot"])))

    async def check():
        for ids in [["a"]*6 + ["b"]*6, ["a"]*11]:
            with pytest.raises(ValueError, match="complete training"):
                await generate(worker, Batch(ids))
        assert not started
        outputs, slots = await generate(worker, Batch(["train"]*12))
        assert set(outputs) == set(range(4, 12)) and slots == outputs
        assert len(set(started.values())) == 12
        assert cancelled == set(range(4))
        assert aborted == {started[i] for i in range(4)}
        outputs, slots = await generate(worker, Batch(list(range(32)), validate=True))
        assert list(outputs) == slots == list(range(32)) and len(aborted) == 4

    asyncio.run(asyncio.wait_for(check(), timeout=4))


def _load(monkeypatch, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / (name.replace(".", "/") + ".py"))
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("cancel_copy", [False, True])
def test_discard_joins_child_and_releases_workspace(tmp_path, monkeypatch, cancel_copy):
    ready, join = threading.Event(), threading.Event()
    lower = tmp_path / "lower"
    (lower / "sft/test").mkdir(parents=True)
    (lower / "sft/test/input").write_text("test")
    root = tmp_path / "runs"
    exited = []

    class ToolLoop:
        async def run(self, sampling_params, **kwargs):
            try:
                await tools.WORKSPACES.ensure("discard", "sft/test", lower, root, "job")
                ready.set()
                await asyncio.Future()
            finally:
                exited.append(True)

    monkeypatch.setitem(sys.modules, "verl.tools.base_tool", NS(BaseTool=object))
    monkeypatch.setitem(sys.modules, "verl.tools.schemas", NS(OpenAIFunctionToolSchema=dict, ToolResponse=dict))
    monkeypatch.setitem(sys.modules, "verl.experimental.agent_loop.agent_loop", NS(AgentLoopOutput=object))
    monkeypatch.setitem(sys.modules, "verl.experimental.agent_loop.tool_agent_loop",
                        NS(AgentData=object, AgentState=object, ToolAgentLoop=ToolLoop))
    tools = _load(monkeypatch, "llin_verl.pi_workspace_tools")
    loop = _load(monkeypatch, "llin_verl.pi_agent_loop")
    if cancel_copy:
        copytree = tools.shutil.copytree

        def slow_copy(*args, **kwargs):
            ready.set()
            assert join.wait(3)
            return copytree(*args, **kwargs)

        monkeypatch.setattr(tools.shutil, "copytree", slow_copy)

    async def check():
        agent = object.__new__(loop.PiAgentLoop)
        agent.agent_timeout_seconds, agent.generation_budget = 900, 0
        task = asyncio.create_task(agent.run({}, __llin_request_id="discard"))
        assert await asyncio.to_thread(ready.wait, 2)
        task.cancel()
        await asyncio.sleep(0)
        join.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert exited == [True]
        assert not tools.WORKSPACES.snapshot("discard")
        assert not (root / "job/discard").exists()
        assert (lower / "sft/test/input").read_text() == "test"

    asyncio.run(check())
