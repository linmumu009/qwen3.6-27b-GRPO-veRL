"""Offline checks for the pinned export and the veRL actor KL term, without Ray."""

import __future__
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from llin_verl.grpo_group_gate import apply_strict_correctness_group_gate
from scripts import check_pi_v8_step15 as check


ROOT = Path(__file__).resolve().parents[1]


def test_pinned_export_checks_actual_bytes(tmp_path, monkeypatch):
    # Same filenames, shapes and manifest do not imply the same weights.
    names = {"a": "first.safetensors", "b": "second.safetensors"}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": names}))
    for name in ["config.json", "llin_export_manifest.json"]:
        (tmp_path / name).write_text("{}")
    for name in check.METADATA:
        monkeypatch.setitem(check.METADATA, name, hashlib.sha256((tmp_path / name).read_bytes()).hexdigest())
    lines = []
    for name in names.values():
        (tmp_path / name).write_bytes(b"step15")
        lines.append(hashlib.sha256(b"step15").hexdigest() + "  " + name + "\n")
    monkeypatch.setattr(check, "WEIGHTS", hashlib.sha256("".join(lines).encode()).hexdigest())
    check.verify_step15(tmp_path)
    (tmp_path / names["a"]).write_bytes(b"step30")
    with pytest.raises(ValueError, match="weights mismatch"):
        check.verify_step15(tmp_path)
    (tmp_path / names["a"]).unlink()
    with pytest.raises(ValueError, match="missing"):
        check.verify_step15(tmp_path)
    (tmp_path / "llin_export_manifest.json").write_text('{"actor_checkpoint":"global_step_150"}')
    with pytest.raises(ValueError, match="manifest"):
        check.verify_step15(tmp_path)


def test_identity_checked_before_ray():
    script = (ROOT / "scripts/run_pi_v8_grpo_single_host.sh").read_text(encoding="utf-8")
    assert script.index("check_pi_v8_step15.py /model") < script.index("ray start")


def _load_functions(scope, filename, names):
    # Extract the original functions without importing distributed dependencies.
    path = ROOT / "reference/verl/verl" / filename
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in tree.body} == set(names)
    exec(compile(tree, str(path), "exec", flags=__future__.annotations.compiler_flag), scope)


def test_actor_kl_gradient_respects_strict_groups_and_tool_mask():
    torch = pytest.importorskip("torch")

    class Data(dict):
        def select(self, *fields):
            return Data((key, self[key]) for key in fields)

        def to_padded_tensor(self):
            return self

    # Isolate the KL contribution by zeroing just the policy gradient term.
    scope = dict(
        torch=torch, no_padding_2_padding=lambda value, data: value,
        get_policy_loss_fn=lambda mode: lambda **kw: (kw["log_prob"].sum() * 0, {}),
        AggregationType=NS(SUM=1, MEAN=2),
        Metric=type("Metric", (NS,), {"from_dict": staticmethod(lambda values, **kw: values)}),
        verl_F=NS(masked_sum=lambda values, mask: (values * mask).sum()),
    )
    _load_functions(scope, "trainer/ppo/core_algos.py", ["kl_penalty", "kl_penalty_forward", "agg_loss"])
    _load_functions(scope, "workers/utils/losses.py", ["ppo_loss"])
    _load_functions(scope, "trainer/ppo/utils.py", ["need_reference_policy"])
    actor = NS(use_kl_loss=True, kl_loss_type="low_var_kl", kl_loss_coef=0.001, policy_loss={},
               global_batch_info={}, loss_scale_factor=None, loss_agg_mode="token-mean")
    assert scope["need_reference_policy"](NS(algorithm={"use_kl_in_reward": False}, actor_rollout_ref=NS(actor=actor)))
    ref = torch.full((24, 2), -2.0, dtype=torch.float64)
    data = Data(response_mask=torch.tensor([[1, 0]] * 24), ref_log_prob=ref, old_log_probs=ref - 0.2,
                advantages=torch.ones_like(ref), returns=torch.ones_like(ref),
                dp_size=1, global_batch_size=24, batch_num_tokens=None)
    batch = NS(batch=data, meta_info={"strict_expected_group_size": 8},
               non_tensor_batch=dict(uid=["mixed"]*8 + ["all"]*8 + ["none"]*8,
                                     success=[0, 1]*4 + [1]*8 + [0]*8))
    apply_strict_correctness_group_gate(batch)
    assert data["response_mask"].sum().item() == 8
    data["batch_num_tokens"] = data["response_mask"].sum().item()
    for delta in (0.0, 0.5, -0.5):
        current = (ref + delta).requires_grad_()
        loss, metrics = scope["ppo_loss"](actor, {"log_probs": current}, data)
        loss.backward()
        assert metrics["kl_coef"] == 0.001
        expected = (1 - torch.exp(ref - current.detach())) * data["response_mask"] * 0.001 / 8
        torch.testing.assert_close(current.grad, expected, atol=1e-12, rtol=1e-10)
        assert ref.grad is None
        if delta:
            assert loss.item() > 0
        else:
            assert loss.item() == 0
