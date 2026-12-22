"""CPU regression tests for PI action budgets, isolation and loss support."""
from types import SimpleNamespace as NS

import pytest
import torch

from llin_verl.grpo_group_gate import apply_strict_correctness_group_gate
from llin_verl.pi_v8_budget import EXHAUSTED, TIMEOUT, GenerationBudget
from scripts.patch_pi_v8_generation_budget import CLIENT, SERVER, TOOL, TRAINER, install


def turn(n, reason="stop", step=10):
    return NS(token_ids=[1] * n, log_probs=[-0.1] * n,
              extra_fields=dict(min_global_steps=step, max_global_steps=step, pi_raw_finish=reason))


def test_raw_action_budget_does_not_count_tools_or_mutate_params():
    b = GenerationBudget(4096)
    params = dict(max_new_tokens=3600, temperature=0.6)
    assert b.cap(params, 45056, 49000) == dict(max_tokens=3600, temperature=0.6)
    assert b.observe(turn(3500))
    assert b.cap(params, 34000, 40000)["max_tokens"] == 596
    assert b.cap(params, 500, 40000)["max_tokens"] == 500
    assert b.cap(params, 500, 400)["max_tokens"] == 400
    assert params == dict(max_new_tokens=3600, temperature=0.6)
    assert b.observe(turn(596, "length"))
    mask = [1] * 3500 + [0] * 5000 + [1] * 596
    output = NS(response_ids=[5] * len(mask), response_mask=mask,
                response_logprobs=[-.1 * i for i in mask],
                extra_fields=dict(min_global_steps=10, max_global_steps=10))
    b.annotate(output)
    assert output.extra_fields["pi_v8_behavior_valid"] and output.extra_fields["pi_v8_budget_hit"]
    assert b.cap({}, 10, 10) is None
    normal = GenerationBudget(4096)
    assert normal.observe(turn(4096)) and not normal.exhausted


@pytest.mark.parametrize("failure", ["missing", "short", "nan", "version", "interrupted", "context", "unknown"])
def test_bad_stream_metadata_is_never_a_trainable_failure(failure):
    b = GenerationBudget(10)
    assert b.observe(turn(2))
    out = turn(3)
    if failure == "missing":
        out.log_probs = None
    elif failure == "short":
        out.log_probs.pop()
    elif failure == "nan":
        out.log_probs[-1] = float("nan")
    elif failure == "version":
        out = turn(3, step=11)
    elif failure == "interrupted":
        out.extra_fields["pi_interrupted"] = True
    elif failure == "context":
        out.extra_fields["pi_raw_finish"] = "length"
    else:
        out.extra_fields.clear()
    b.observe(out)
    assert not b.valid and not b.exhausted
    row = NS(extra_fields={}, response_ids=[1, 2], response_mask=[1, 1], response_logprobs=[-1., -1.])
    b.annotate(row)
    assert row.extra_fields["runtime_error"] and row.response_logprobs is None
    assert row.response_mask == [0, 0]


def batch(labels="PPPPPFET", final=600):
    # T is an empty timeout. E is an observed budget exhaustion. U is unrelated UNKNOWN.
    n = len(labels)
    sizes = [4096 if c == "E" else 0 if c == "T" else 3 for c in labels]
    mask = torch.zeros(n, max(sizes) + 2, dtype=torch.long)
    for i, size in enumerate(sizes):
        if size:
            mask[i, :1] = 1
            mask[i, 3:size+2] = 1
    attention = mask.clone()
    attention[mask.any(-1), 1:3] = 1
    scores = torch.tensor([float(c == "P") for c in labels])
    rewards = torch.zeros_like(mask, dtype=torch.float)
    rewards[:, -1] = scores
    a = (scores - scores.mean()) / (scores.std() + 1e-6)
    states = dict(P="PASS", F="FAIL", E="FAIL", U="UNKNOWN", T="UNKNOWN")
    reasons = dict(P="correct", F="incorrect", E=EXHAUSTED, U="unsupported_sql", T=TIMEOUT)
    fields = dict(uid=["x"] * n, train_mask=[int(c not in "UT") for c in labels],
                  success=scores.tolist(), judge_state=[states[c] for c in labels],
                  judge_reason=[reasons[c] for c in labels], trajectory_timeout=[c == "T" for c in labels],
                  min_global_steps=[10] * n, max_global_steps=[10] * n,
                  pi_v8_behavior_valid=[c != "T" for c in labels],
                  pi_v8_behavior_version=[-1 if c == "T" else 10 for c in labels],
                  pi_v8_budget_limit=[4096] * n, pi_v8_generated=sizes,
                  pi_v8_budget_hit=[c == "E" for c in labels],
                  pi_v8_final_turn=[final if c == "E" else s for c, s in zip(labels, sizes)])
    return NS(meta_info=dict(strict_expected_policy_version=10, strict_expected_group_size=8),
              non_tensor_batch=fields, batch=dict(advantages=a[:, None] * mask, returns=a[:, None] * mask,
              token_level_rewards=rewards, response_mask=mask, attention_mask=attention,
              rollout_log_probs=mask.float() * -0.1))


@pytest.mark.parametrize("labels,tail", [("PPPPPFET", 512), ("PPPPPETT", 60), ("PPPPPPPE", 512)])
def test_gradient_signs_mask_and_recentering(labels, tail):
    b, m = apply_strict_correctness_group_gate(batch(labels, 60 if tail == 60 else 600))
    assert b.meta_info["strict_group_should_update_actor"]
    assert m["grpo/effective_samples"] == 8 - labels.count("T")
    assert m["grpo/budget_failures_trained"] == 1
    assert m["grpo/recovered_groups"] == int("T" in labels)
    data = b.batch
    a, mask = data["advantages"], data["response_mask"]
    assert torch.equal(a, data["returns"])
    assert mask[labels.index("E")].sum() == tail
    assert not mask[:, 1:3].any()
    means = a.sum(1) / mask.sum(1).clamp_min(1)
    assert abs(means.sum()) < 1e-5
    assert means[0] > 0 and means[labels.index("E")] < 0
    lp = data["rollout_log_probs"].clone().requires_grad_()
    loss = -((lp - lp.detach()).exp() * a * mask).sum() / mask.sum()
    loss.backward()
    assert not lp.grad[mask == 0].any()
    assert lp.grad[0, 0] < 0 and lp.grad[labels.index("E"), -1] > 0
    assert int((lp.grad[labels.index("E")] > 0).sum()) == tail


@pytest.mark.parametrize("labels", ["PPPPPPPT", "FFFFFFET", "PPPFETTT", "PPPPFUTT", "PPPPFET", "TTTTTTTT"])
def test_no_update_without_contrast_or_complete_group(labels):
    b, m = apply_strict_correctness_group_gate(batch(labels))
    assert not b.meta_info["strict_group_should_update_actor"] and not b.batch["response_mask"].any()
    assert m["grpo/recovered_groups"] == 0


@pytest.mark.parametrize("key,value", [("min_global_steps", 9), ("pi_v8_behavior_version", -1),
                                       ("pi_v8_behavior_valid", False), ("pi_v8_generated", 100)])
def test_stale_or_invalid_action_closes_whole_group(key, value):
    b = batch()
    b.non_tensor_batch[key][0] = value
    assert not apply_strict_correctness_group_gate(b)[1]["grpo/effective_samples"]


def test_unknown_is_not_inferred_to_be_timeout_from_size_alone():
    b = batch()
    b.non_tensor_batch["judge_reason"][-1] = "trajectory_log_or_runtime_incomplete"
    assert not apply_strict_correctness_group_gate(b)[1]["grpo/effective_samples"]
    b = batch()
    b.batch["attention_mask"][-1, -1] = 1
    assert not apply_strict_correctness_group_gate(b)[1]["grpo/effective_samples"]


def test_private_hooks_apply_atomically_and_before_tool_parsing(tmp_path):
    for name, body in [
        (CLIENT, "        if True:\n            final_output.stop_reason = output.stop_reason\n"),
        (SERVER, "        finish_reason = final_res.outputs[0].finish_reason\n"),
        (TOOL, "        # first time to set num_preempted\n        # Check termination conditions\n"
               "        parse_tools()\n        response_ids = agent_data.prompt_ids[-len(agent_data.response_mask) :]\n"),
        (TRAINER, "        reward_extra_infos_dict = dict(self.reward_extra_infos_dict)\n"),
    ]:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text("class C:\n    def run(self):\n" + body, encoding="utf8")
    trainer = (tmp_path / TRAINER)
    original = trainer.read_text()
    trainer.write_text("pass")
    with pytest.raises(RuntimeError):
        install(tmp_path)
    assert "pi_raw_finish" not in (tmp_path / SERVER).read_text()
    trainer.write_text(original)
    install(tmp_path)
    install(tmp_path)
    code = (tmp_path / TOOL).read_text()
    assert code.index("pi_budget.observe") < code.index("pi_budget.finish") < code.index("parse_tools")
