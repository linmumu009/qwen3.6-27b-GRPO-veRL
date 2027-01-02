"""Exercise launch argument generation and the shared-worker lifecycle without a model."""
import asyncio
import concurrent.futures
import os
from pathlib import Path
import shutil
import subprocess
import time
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

import pytest

from scripts.patch_pi_v8_shared import patched
from scripts.patch_verl_grpo_strict_variance_gate import patch_fully_async_trainer


ROOT = Path(__file__).resolve().parents[1]
HOST = "scripts/run_pi_v8_grpo_single_host.sh"


def shell():
    if os.name == "nt":
        git_bash = Path(shutil.which("git")).parents[1] / "bin/bash.exe"
        if git_bash.is_file():
            return str(git_bash)
    return shutil.which("bash")


def plan(*args, ok=True, **extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("PI_V8_")}
    env.update(extra)
    # Fail if even a preflight import, file operation or cluster startup is attempted.
    stub = """
    function forbidden { echo "unexpected side effect" >&2; exit 77; }
    function python3 { forbidden; }
    function ray { forbidden; }
    function mkdir { forbidden; }
    export -f forbidden python3 ray mkdir
    bash "$@"
    """
    result = subprocess.run([shell(), "-c", stub, "test", HOST, "--plan", *args], cwd=ROOT,
                            env=env, capture_output=True, text=True, timeout=12)
    assert result.returncode == (0 if ok else 2), (result.stdout, result.stderr)
    if ok:
        lines = result.stdout.splitlines()
        i = lines.index("--config-name=fully_async_ppo_megatron_trainer.yaml")
        return dict(arg.lstrip("+").split("=", 1) for arg in lines[i + 1:])


def check_reference(c):
    assert c["actor_rollout_ref.model.path"] == "/model"
    assert c["actor_rollout_ref.model.lora_rank"] == "0"
    assert c["actor_rollout_ref.actor.use_kl_loss"] == "True"
    assert c["actor_rollout_ref.actor.kl_loss_type"] == "low_var_kl"
    assert c["actor_rollout_ref.actor.kl_loss_coef"] == "0.001"
    assert c["algorithm.use_kl_in_reward"] == "False"
    assert c["reward.custom_reward_function.name"] == "compute_score"
    assert c["actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu"] == "1"
    ref = "actor_rollout_ref.ref.megatron."
    assert c[ref+"forward_only"] == c[ref+"param_offload"] == "True"
    assert c[ref+"use_dist_checkpointing"] == "False"
    assert c[ref+"override_transformer_config.use_flash_attn"] == "True"
    for key in ["tensor_model_parallel_size", "pipeline_model_parallel_size", "context_parallel_size", "dtype"]:
        assert c[ref+key] == c["actor_rollout_ref.actor.megatron."+key]


@pytest.mark.parametrize("layout,count,train,dp,cp,val", [
    ("auto", 12, 8, 1, 1, 16), ("split12", 12, 8, 1, 1, 16),
    ("auto", 16, 8, 2, 1, 32), ("split16", 16, 8, 2, 1, 32),
    ("shared16", 16, 16, 4, 2, 32),
])
def test_real_launch_overrides(layout, count, train, dp, cp, val):
    c = plan(str(count), "--full", PI_V8_LAYOUT=layout, PREWARM_GROUPS="8",
             STALENESS_THRESHOLD="1", OVERSAMPLE_CANDIDATES="6", ROLLOUT_NNODES="2")
    check_reference(c)
    shared = layout == "shared16"
    actor = "actor_rollout_ref.actor.megatron."
    roll = "actor_rollout_ref.rollout."
    assert int(c["trainer.n_gpus_per_node"]) == train
    assert int(c["rollout.nnodes"]) * int(c["rollout.n_gpus_per_node"]) + train == count
    assert int(c[actor+"context_parallel_size"]) == cp
    assert int(c[actor+"tensor_model_parallel_size"]) * int(c[actor+"pipeline_model_parallel_size"]) * cp == train
    assert int(c[roll+"data_parallel_size"]) == dp
    assert int(c[roll+"tensor_model_parallel_size"]) * dp == int(c["rollout.n_gpus_per_node"])
    assert c[actor+"param_offload"] == str(shared)
    assert c.get("async_training.use_dynamic_resource_scheduling", "False") == str(shared)
    assert float(c[roll+"gpu_memory_utilization"]) == (0.45 if shared else 0.60)
    assert c[roll+"mode"] == "async" and c[roll+"enable_prefix_caching"] == "True"
    assert c[roll+"enable_chunked_prefill"] == "True"
    assert c["actor_rollout_ref.actor.ppo_mini_batch_size"] == "4"
    assert c[roll+"n"] == c["rollout.n"] == c["async_training.fastest_k"] == "8"
    assert c["async_training.oversample_candidates"] == "12"
    assert c["async_training.staleness_threshold"] == c["async_training.prewarm_groups"] == "0"
    assert int(c["async_training.max_queue_tokens"]) >= 32 * int(c[roll+"max_model_len"])
    assert c[roll+"multi_turn.pi_v8_generation_budget"] == "4096"
    assert c[roll+"multi_turn.max_parallel_calls"] == "15"
    assert c["trainer.test_freq"] == "10" and c["data.val_max_samples"] == "-1"
    assert c["data.val_batch_size"] == str(val) and c[roll+"val_kwargs.n"] == "1"
    assert c["trainer.total_training_steps"] == "200" and c["rollout.total_rollout_steps"] == "800"
    assert c["actor_rollout_ref.actor.checkpoint.save_contents"] == "[model,optimizer,extra]"


def test_pi06_isolated_run_changes_only_training_limits_in_hydra():
    opt = dict(PI_V8_LAYOUT="shared16", PI_V8_EFFICIENCY="off", AGENT_TIMEOUT_SECONDS="900")
    original = plan("16", "--full", PI_TRAIN_TIMEOUT_SECONDS="900", **opt)
    actual = plan("16", "--full", PI_V8_GENERATION_BUDGET="8192", PI_TRAIN_TIMEOUT_SECONDS="1800",
                  PI_ISOLATE_VALIDATION="1", **opt)
    prefix = "actor_rollout_ref.rollout.multi_turn."
    assert actual == {**original, prefix + "pi_v8_generation_budget": "8192",
                      prefix + "pi_train_timeout_seconds": "1800"}
    assert actual[prefix + "agent_timeout_seconds"] == "900"
    check_reference(actual)
    for overrides in [dict(PI_TRAIN_TIMEOUT_SECONDS="0"), dict(PI_V8_GENERATION_BUDGET="8193"),
                      dict(PI_V8_GENERATION_BUDGET="8192", PI_V8_EFFICIENCY="on")]:
        plan("16", "--full", ok=False, **{**opt, **overrides})


def test_preserve_control_and_pilot():
    c = plan("16", "--full", PI_V8_VAL_BATCH_SIZE="16", PI_V8_RESUME_FROM="/resume/global_step_130")
    assert c["data.val_batch_size"] == "16"
    assert c["trainer.resume_from_path"] == "/resume/global_step_130"
    check_reference(c)
    pilot = plan("16")
    check_reference(pilot)
    assert pilot["trainer.total_training_steps"] == "8"
    assert pilot["async_training.oversample_candidates"] == "12"
    control = plan("16", "--full", PI_V8_CANDIDATES="8")
    assert control == {**plan("16", "--full"), "async_training.oversample_candidates": "8"}


def test_alternate_tp_and_validation_control():
    for layout, dp in [("split16", "1"), ("shared16", "2")]:
        c = plan("16", "--full", PI_V8_LAYOUT=layout, PI_V8_ROLLOUT_TP="8")
        assert c["actor_rollout_ref.rollout.tensor_model_parallel_size"] == "8"
        assert c["actor_rollout_ref.rollout.data_parallel_size"] == dp


def test_resume_preserves_actor_size(tmp_path, monkeypatch):
    from scripts.prepare_pi_v8_epoch import check_resume

    monkeypatch.setenv("PI_SINGLE_HOST", "1")
    monkeypatch.setenv("PI_V8_LAYOUT", "shared16")
    monkeypatch.setenv("TRAIN_NPUS", "16")
    monkeypatch.setattr("llin_verl.pi_v8_checkpoints.verify_checkpoint", lambda *a, **kw: None)
    path = tmp_path / "global_step_130"
    (path / "actor").mkdir(parents=True)
    manifest = path / "actor/ckpt_contents.json"
    manifest.write_text('{"world_size":8}', encoding="utf-8")
    with pytest.raises(ValueError, match="world_size"):
        check_resume(path)
    manifest.write_text('{"world_size":16}', encoding="utf-8")
    check_resume(path)


def test_reject_ambiguous_launches():
    for value in ["0", "7", "17", "10.5", "invalid"]:
        plan("16", "--full", ok=False, PI_V8_CANDIDATES=value)
    for args in [(), ("0",), ("15",), ("16", "--typo")]:
        plan(*args, ok=False)
    plan("12", ok=False, PI_V8_LAYOUT="shared16")
    plan("16", ok=False, PI_V8_LAYOUT="split12")
    plan("16", ok=False, PI_V8_LAYOUT="unknown")
    plan("12", ok=False, PI_V8_VAL_BATCH_SIZE="32")
    plan("12", ok=False, PI_V8_ROLLOUT_TP="8")
    plan("16", ok=False, PI_V8_ROLLOUT_TP="0")
    plan("16", ok=False, PI_V8_RESUME_FROM="/resume/global_step_130")


TRAINER = """
class Trainer:
    async def step(self):
        if True:
            ctrl = self.dynamic_resource_controller
            if self.dynamic_schedule_enabled and ctrl.policy.should_deactivate(
                global_steps=self.current_param_version
            ):
                raise AssertionError("would wait for a full queue even at EOF")
            batch = await self._fit_generate(None)
            batch = self._fit_update_actor(batch)
        if self.skipped:
            self.metrics["training/rollout_window_reset_without_optimizer_step"] = 1.0
            return await asyncio.wrap_future(self.rollouter.reset_staleness.remote().future())
"""


@pytest.mark.parametrize("shared,skipped,end", [(True, True, False), (True, False, False),
                                                (True, False, True), (False, True, False)])
def test_worker_lifecycle(shared, skipped, end):
    namespace = {"time": time, "asyncio": asyncio}
    code = patched(TRAINER)
    assert patched(code) == code
    exec(code, namespace)
    t = namespace["Trainer"]()
    events = []
    t.only_hybrid = t.dynamic_schedule_enabled = shared
    t.skipped, t.metrics, t.current_param_version = skipped, {}, 7
    t.dynamic_schedule_ctx = NS(last_deactivate_duration_s=0)
    t.dynamic_resource_controller = NS(
        is_hybrid_active=True,
        deactivate_hybrid_replicas=AsyncMock(side_effect=lambda v: events.append(("sleep", v))),
        sync_hybrid_weights=AsyncMock(side_effect=lambda global_steps: events.append(("sync", global_steps))),
        activate_hybrid_replicas=AsyncMock(side_effect=lambda v: events.append(("wake", v))),
    )
    t._fit_generate = AsyncMock(side_effect=EOFError if end else None)
    t._fit_update_actor = Mock(side_effect=lambda b: events.append("gate"))
    future = concurrent.futures.Future()
    future.set_result({})
    def reset():
        events.append("reset")
        return NS(future=lambda: future)
    t.rollouter = NS(reset_staleness=NS(remote=reset))
    if end:
        with pytest.raises(EOFError):
            asyncio.run(t.step())
        assert events == []
    else:
        asyncio.run(t.step())
        expected = ([("sleep", 7)] if shared else []) + ["gate"]
        if skipped:
            expected += ([("sync", 7), ("wake", 7)] if shared else []) + ["reset"]
        assert events == expected and t.current_param_version == 7


def test_shared_patch_fails_on_drift():
    with pytest.raises(ValueError):
        patched(TRAINER.replace("_fit_generate(None)", "_fit_generate()"))
    with pytest.raises(ValueError):
        patched(patched(TRAINER).replace("if self.only_hybrid:", "if False:", 1))


def test_private_verl_after_gate(tmp_path):
    original = ROOT / "reference/verl/verl/experimental/fully_async_policy/fully_async_trainer.py"
    if not original.is_file():
        pytest.skip("optional upstream veRL checkout unavailable")
    target = tmp_path / original.name
    shutil.copyfile(original, target)
    patch_fully_async_trainer(target)
    text = patched(target.read_text(encoding="utf-8"))
    assert patched(text) == text
