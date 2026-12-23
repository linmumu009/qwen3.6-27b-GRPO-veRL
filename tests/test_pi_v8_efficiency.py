"""Exercise training-only PI scoring against real veRL normalization on CPU."""
import ast
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Optional

import numpy as np
import pytest
import torch

from llin_verl.grpo_group_gate import apply_strict_correctness_group_gate
from llin_verl.pi_v8_efficiency import candidate, repeated_reads, training_scores
from scripts.audit_pi_v8_efficiency import summary
from scripts.patch_pi_v8_generation_budget import reward_source
from scripts.patch_verl_force_final_config import patch as patch_config
from scripts.patch_verl_grpo_strict_variance_gate import patch_trainer
from test_pi_v8_budget import batch
from test_pi_v8_acceleration import plan, check_reference

ROOT = Path(__file__).resolve().parents[1] / "reference/verl/verl"


def test_upgrade_existing_worker_dataclass_accepts_budget(tmp_path):
    path = tmp_path / "rollout.py"
    path.write_bytes((ROOT / "workers/config/rollout.py").read_bytes())
    patch_config(path)
    # Simulate the previous deployment with timeout fields but without the new budget.
    text = path.read_text(encoding="utf-8").replace("    pi_v8_generation_budget: int = 0\n", "")
    path.write_text(text, encoding="utf-8")
    assert patch_config(path) == "patched"
    assert patch_config(path) == "already-patched"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree.body = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MultiTurnConfig"]
    scope = dict(dataclass=dataclass, BaseConfig=object, Optional=Optional)
    exec(compile(tree, str(path), "exec"), scope)
    cfg = scope["MultiTurnConfig"](pi_v8_generation_budget=4096, max_parallel_calls=15)
    assert cfg.pi_v8_generation_budget == 4096


def test_probe_plan():
    c = plan("16", "--reward-probe")
    check_reference(c)
    assert c["trainer.save_freq"] == "-1"
    assert c["trainer.total_training_steps"] == "2"
    assert c["data.val_max_samples"] == c["rollout.total_rollout_steps"] == "8"
    assert c["async_training.oversample_candidates"] == "12"
    assert c["actor_rollout_ref.rollout.multi_turn.pi_v8_generation_budget"] == "4096"
    short = plan("16", "--reward-probe", PI_V8_PROBE_BATCHES="1")
    assert short["trainer.total_training_steps"] == "1" and short["rollout.total_rollout_steps"] == "4"
    plan("16", "--reward-probe", PI_V8_PROBE_BATCHES="3", ok=False)
    plan("16", "--reward-probe", PI_V8_RESUME_FROM="old", ok=False)
    plan("16", "--full", PI_V8_EFFICIENCY="invalid", ok=False)


def test_hook_installed_after_score_and_before_gate(tmp_path):
    path = tmp_path / "trainer.py"
    path.write_bytes((ROOT / "experimental/separation/ray_trainer.py").read_bytes())
    patch_trainer(path)
    original = path.read_text(encoding="utf-8")
    code = reward_source(original, "on")
    assert code.index("with training_scores(") < code.index("batch = compute_advantage(")
    assert code.index("batch = compute_advantage(") < code.index("apply_strict_correctness_group_gate(batch)")
    assert reward_source(code, "on") == code
    assert reward_source(code, "off") == original
    assert "apply=False" in reward_source(code, "audit")


@pytest.mark.parametrize("correct", range(9))
def test_bounded_and_sign_safe(correct):
    y = [1] * correct + [0] * (8 - correct)
    r = candidate(y, [4096] + [400] * 7, [2] + [0] * 7)
    if 5 <= correct <= 7:
        assert r[0] == pytest.approx(1 - (correct - 4) / 3 * .05)
        assert min(r[:correct]) > np.mean(r) > max(r[correct:])
    else:
        assert r == y


def test_parallel_duplicates_require_model_and_event_agreement():
    call = NS(name="read", arguments='{"path":"a"}')
    e = dict(assistant_turn_index=2, name="read", ok=True, response_preview="same",
             observed_tool_response=True, response_truncated=False, command_origin="model",
             source="runtime_structured_pi_workspace", arguments={"path": "a"})
    assert repeated_reads([call]*3, [e]*3, 2) == 2
    assert repeated_reads([call], [e]*2, 2) == 0
    for change in [dict(ok=False), dict(name="bash"), dict(response_truncated=True),
                   dict(response_preview="different"), dict(assistant_turn_index=1),
                   dict(arguments={"path": "a", "offset": 2})]:
        assert repeated_reads([call]*2, [e, dict(e, **change)], 2) == 0


def normalize(b):
    tree = ast.parse((ROOT / "trainer/ppo/core_algos.py").read_text(encoding="utf-8"))
    tree.body = [node for node in tree.body if getattr(node, "name", None) == "compute_grpo_outcome_advantage"]
    tree.body[0].decorator_list = []
    scope = dict(torch=torch, defaultdict=defaultdict)
    exec("from __future__ import annotations\n" + ast.unparse(tree), scope)
    data = b.batch
    data["advantages"], data["returns"] = scope["compute_grpo_outcome_advantage"](
        data["token_level_rewards"], data["response_mask"], np.array(b.non_tensor_batch["uid"]))


@pytest.mark.parametrize("mode", ["on", "audit", "stale", "timeout", "unknown", "bad_mask", "missing"])
def test_real_advantages_and_loss_support(mode):
    labels = {"timeout": "PPPPPFET", "unknown": "PPPPPFUE"}.get(mode, "PPPPPPPE")
    b = batch(labels, 600)
    f, data = b.non_tensor_batch, b.batch
    f["acc"] = f["success"].copy()
    f["pi_v8_repeated_reads"] = [None] * 8
    f["pi_tool_events"] = [[{"assistant_turn_index": t} for t in (1, 1, 2)]] * 8
    f["trajectory_execution_seconds"] = [1.5] * 8
    f["pi_v8_generated"][0] = 2600
    data["response_mask"][0, 3:2602] = 1
    data["attention_mask"][0, :2602] = 1
    if mode == "stale":
        f["min_global_steps"][0] = 9
    if mode == "bad_mask":
        f["pi_v8_generated"][0] -= 1
    if mode == "missing":
        del f["acc"]
    original = data["token_level_rewards"]
    data["token_level_scores"] = original
    metrics, audit = {}, {}
    with training_scores(b, 10, metrics, audit, apply=mode != "audit"):
        normalize(b)
    assert data["token_level_scores"] is data["token_level_rewards"] is original
    assert audit["pi_eff_verified"] == [mode in ("on", "audit")] * 8
    assert audit["trajectory_execution_seconds"] == [1.5] * 8
    assert audit["pi_tool_rounds"] == [2] * 8 and audit["pi_tool_calls"] == [3] * 8
    assert audit["pi_parallel_rounds"] == [1] * 8 and "pi_tool_events" not in audit
    assert metrics["pi_eff/changed_rows"] == int(mode in ("on", "audit"))
    assert audit["pi_eff_applied"][0] == pytest.approx(.96 if mode == "on" else 1.)
    b, m = apply_strict_correctness_group_gate(b)
    if mode == "on":
        assert m["grpo/effective_samples"] == 8
        assert 0 < data["advantages"][0, 0] < data["advantages"][1, 0]
        assert data["response_mask"][-1].sum() == 512
        logits = torch.zeros_like(data["advantages"], requires_grad=True)
        loss = -(logits.exp() * data["advantages"] * data["response_mask"]).sum()
        loss.backward()
        assert logits.grad[1, 0] < logits.grad[0, 0] < 0
        assert logits.grad[-1, -1] > 0 and not logits.grad[:, 1:3].any()
    elif mode == "timeout":
        assert m["grpo/effective_samples"] == 7
    elif mode in ("bad_mask", "stale", "unknown"):
        assert not m["grpo/effective_samples"]
    if mode in ("on", "audit", "missing"):
        rows = [dict(success=f["success"][i], score=f["success"][i],
                     judge_state=f["judge_state"][i], judge_reason=f["judge_reason"][i],
                     train_mask=1, pi_v8_generated=f["pi_v8_generated"][i],
                     trajectory_active_response_tokens=int(data["response_mask"][i].sum()),
                     trajectory_advantage_mean=float(
                         data["advantages"][i, data["response_mask"][i].bool()].mean()),
                     **{k: v[i] for k, v in audit.items()}) for i in range(8)]
        report = summary([(1, rows)], is_live=True)
        assert report["changed_passes"] == int(mode != "missing")
        if mode == "missing":
            assert report["counts"]["unverified_fallback"] == 1
        rows[0]["trajectory_advantage_mean"] = 0
        with pytest.raises(ValueError, match="advantage mismatch"):
            summary([(1, rows)], is_live=True)


def test_relative_probe_only_and_same_plan():
    kwargs = dict(PI_V8_PROBE_VALIDATION="32")
    a = plan("16", "--reward-probe", PI_V8_EFFICIENCY="c-audit", **kwargs)
    c = plan("16", "--reward-probe", PI_V8_EFFICIENCY="c-on", **kwargs)
    assert a == c
    assert a["data.val_max_samples"] == a["data.val_batch_size"] == "32"
    assert a["trainer.total_training_steps"] == "2"
    plan("16", "--reward-probe", PI_V8_PROBE_VALIDATION="0", ok=False)
    plan("16", "--full", PI_V8_EFFICIENCY="c-on", ok=False)


@pytest.mark.parametrize("apply", [False, True])
def test_relative_training_vs_strict_audit(tmp_path, apply):
    path = tmp_path / "trainer.py"
    path.write_bytes((ROOT / "experimental/separation/ray_trainer.py").read_bytes())
    patch_trainer(path)
    original = path.read_text(encoding="utf-8")
    mode = "c-on" if apply else "c-audit"
    code = reward_source(reward_source(original, "on"), mode)
    assert f"apply={apply}, relative=True" in code
    assert reward_source(code, mode) == code
    assert reward_source(code, "off") == original
    b = batch("PPPPPPPE")
    f, data = b.non_tensor_batch, b.batch
    f["acc"] = f["success"].copy()
    f["pi_v8_generated"][0] = 555
    data["response_mask"][0, 3:557] = 1
    data["attention_mask"][0, :557] = 1
    audit = {}
    initial = data["token_level_rewards"]
    with training_scores(b, 10, {}, audit, apply=apply, relative=True):
        normalize(b)
    assert data["token_level_rewards"] is initial
    assert audit["pi_eff_relative"] == [True] * 8
    assert audit["pi_eff_candidate"][0] == pytest.approx(.996640625)
    assert audit["pi_eff_applied"][0] == pytest.approx(.996640625 if apply else 1.)
    b, m = apply_strict_correctness_group_gate(b)
    assert m["grpo/effective_samples"] == 8
    assert bool(data["advantages"][0, 0] < data["advantages"][1, 0]) == apply
    assert data["advantages"][7, -1] < 0
    rows = [dict(success=f["success"][i], score=f["success"][i], judge_state=f["judge_state"][i],
                 judge_reason=f["judge_reason"][i], train_mask=1, pi_v8_generated=f["pi_v8_generated"][i],
                 trajectory_active_response_tokens=int(data["response_mask"][i].sum()),
                 trajectory_advantage_mean=float(data["advantages"][i, data["response_mask"][i].bool()].mean()),
                 **{k: v[i] for k, v in audit.items()}) for i in range(8)]
    assert summary([(1, rows)], is_live=True)["changed_passes"] == 1
    rows[0]["pi_eff_relative"] = False
    with pytest.raises(ValueError, match="mixed PI length"):
        summary([(1, rows)], is_live=True)
