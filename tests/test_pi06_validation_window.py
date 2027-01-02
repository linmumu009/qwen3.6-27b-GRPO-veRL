"""Regression tests for PI06 shared16 validation and the split-specific deadline."""
import ast
import asyncio
import concurrent.futures
import json
from pathlib import Path
import time
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from llin_verl.pi_v8_budget import GenerationBudget
from llin_verl.pi_v8_diagnostics import validation_scope, dispatch
from scripts.patch_pi_v8_shared import isolate_validation
from scripts.patch_pi_v8_timeout_trace import AGENT, patched as install_trace

ROOT = Path(__file__).resolve().parents[1]

# Match the real trainer entry and return sites, including the skipped-update
# early return. The underlying reset releases the next group on the rollouter.
SOURCE = """
class Trainer:
    async def run(self):
        rollout_reset_timing_raw = await self._fit_update_weights()
        await self._fit_validate()
        self._fit_save_checkpoint()
        return rollout_reset_timing_raw

    async def _fit_update_weights(self):
        self.events.append("weights")
        if self.skip:
            return await asyncio.wrap_future(self.rollouter.reset_staleness.remote().future())
        timing_raw = await asyncio.wrap_future(self.rollouter.reset_staleness.remote().future())
        return timing_raw

    async def _fit_validate(self):
        if self.current_param_version % 10 or self._pi_v8_validated_version == self.current_param_version:
            return
        self._pi_v8_validated_version = self.current_param_version
        self.events.append("validating")
        await self.wait_for_validation.wait()
        if self.fail:
            raise RuntimeError("selection failed")
        self.events.append("published")

    def _fit_save_checkpoint(self):
        self.events.append("save")
    # PI_V8_SHARED_BATCH
"""


def trainer(step, skip=False):
    scope = dict(asyncio=asyncio, time=time)
    patched = isolate_validation(SOURCE)
    assert isolate_validation(patched) == patched
    exec(patched, scope)
    t = scope["Trainer"]()
    t.skip, t.fail, t.events, t.logger = skip, False, [], Mock()
    t.config = NS(trainer=NS(test_freq=10))
    t.current_param_version = step
    t._pi_v8_validated_version = step if skip else 0
    t.local_trigger_step, t.only_hybrid, t.staleness_threshold = 1, True, 0
    t.wait_for_validation = asyncio.Event()

    def reset():
        t.events.append("release")
        f = concurrent.futures.Future()
        f.set_result({"samples": 4})
        return NS(future=lambda: f)

    t.rollouter = NS(reset_staleness=NS(remote=reset))
    return t


@pytest.mark.parametrize("step", [10, 110, 200])
def test_validation_holds_the_next_window_until_published(step):
    async def check():
        t = trainer(step)
        task = asyncio.create_task(t.run())
        await asyncio.sleep(0)
        assert t.events == ["weights", "validating"]
        t.wait_for_validation.set()
        assert await task == {"samples": 4}
        assert t.events == ["weights", "validating", "published", "release", "save"]
        t.current_param_version += 1
        await t.run()
        assert t.events[-3:] == ["weights", "release", "save"]

    asyncio.run(check())


def test_failure_does_not_admit_more_groups():
    t = trainer(10)
    t.fail = True
    t.wait_for_validation.set()
    with pytest.raises(RuntimeError, match="selection failed"):
        asyncio.run(t.run())
    assert t.events == ["weights", "validating"]


def test_initial_sync_skipped_update_and_ordinary_step():
    for step, skip in [(0, False), (9, False), (10, True)]:
        t = trainer(step, skip)
        assert asyncio.run(t.run()) == {"samples": 4}
        assert t.events == ["weights", "release", "save"]
    with pytest.raises(ValueError):
        isolate_validation(SOURCE.replace("await self._fit_validate()", "pass"))


def test_split_timeout_and_budget():
    # Import only this method, without initializing veRL, Ray or a tokenizer.
    tree = ast.parse((ROOT / "llin_verl/pi_agent_loop.py").read_text(encoding="utf-8"))
    func = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_request_timeout")
    env = {}
    exec(compile(ast.Module([func], type_ignores=[]), "timeout", "exec"), env)
    agent = NS(train_timeout_seconds=1800, agent_timeout_seconds=900)
    for split, expected in [("validation", 900), ("train", 1800), ("validation", 900)]:
        assert env["_request_timeout"](agent, {"extra_info": {"split": split}}) == expected
    agent.train_timeout_seconds = 0
    assert env["_request_timeout"](agent, {"extra_info": {"split": "train"}}) == 900
    b = GenerationBudget(8192)
    for n, finish in [(4110, "stop"), (4082, "length")]:
        assert b.cap({}, 45056, 49152)["max_tokens"] == 8192 - b.generated
        assert b.observe(NS(extra_fields=dict(min_global_steps=0, max_global_steps=0,
                                              pi_raw_finish=finish),
                            token_ids=[3] * n, log_probs=[-0.2] * n))
    assert b.exhausted and b.valid and b.generated == 8192


def test_training_diagnostics_cannot_pollute_validation(tmp_path):
    train = tmp_path / "training"
    train.mkdir()
    kwargs = dict(__llin_request_id="abc", extra_info=dict(split="train"))
    with pytest.raises(asyncio.CancelledError):
        with validation_scope(dict(validate=False, step=11), kwargs, str(tmp_path), train_directory=str(train)):
            assert dispatch("abc", "physical")["split"] == "train"
            raise asyncio.CancelledError()
    assert not list(tmp_path.glob("requests-*.jsonl"))
    events = [json.loads(line) for line in next(train.glob("*.jsonl")).read_text().splitlines()]
    assert [e["event"] for e in events] == ["trajectory_start", "dispatch", "trajectory_exit"]
    assert events[-1]["error_type"] == "CancelledError"
    assert dispatch("abc", "after") is None


def test_upgrade_the_preinstalled_validation_hook():
    source = ("async def run():\n        if True:\n"
              "            output: AgentLoopOutput = await agent_loop.run(sampling_params, **kwargs)\n")
    previous = install_trace(AGENT, source, "/out/validation_diagnostics")
    args = ("/out/validation_diagnostics", "/out/train_diagnostics")
    updated = install_trace(AGENT, previous, *args)
    assert updated == install_trace(AGENT, source, *args) == install_trace(AGENT, updated, *args)
    with pytest.raises(RuntimeError):
        install_trace(AGENT, previous, "/wrong", args[1])
