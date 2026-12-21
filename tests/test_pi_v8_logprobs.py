import pytest

torch = pytest.importorskip("torch")

from llin_verl.pi_v8_logprobs import actor_log_probs
from scripts.prepare_pi_v8_epoch import tiled_actor_sources


def _kernel(scores, ids):
    return scores.log_softmax(-1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)


@pytest.mark.parametrize("length", [1, 8, 9, 24, 29])
def test_actor_tiling_matches_fp32_loss_and_gradients(length):
    gen = torch.Generator().manual_seed(37)
    x = torch.randn(1, length, 64, generator=gen, dtype=torch.bfloat16, requires_grad=True)
    before = x.detach().clone()
    y = torch.randint(64, (1, length), generator=gen)
    temp = torch.full(y.shape, 0.6)
    upstream = torch.randn(y.shape, generator=gen)
    temp[:, -1] = 1e-8
    upstream[:, -1] = 0
    reference = _kernel(x.float().div_(temp.unsqueeze(-1)), y)
    grad, = torch.autograd.grad(reference, x, upstream)
    calls = []

    def checked(scores, labels):
        assert scores.dtype == torch.float32
        calls.append(scores.shape[1])
        return _kernel(scores, labels)

    result = actor_log_probs(x, y, temp, checked, tile=8)
    actual, = torch.autograd.grad(result, x, upstream)
    assert max(calls) <= 8 and sum(calls) == length * (2 if length > 8 else 1)
    torch.testing.assert_close(result, reference)
    torch.testing.assert_close(actual, grad, atol=0, rtol=0)
    assert torch.equal(x, before)


def test_reject_aliasing_fp32_scores():
    y = torch.zeros((1, 8), dtype=torch.long)
    with pytest.raises(ValueError, match="BF16"):
        actor_log_probs(torch.ones(1, 8, 64), y, y.float(), _kernel)


def test_patch_both_sides_once_and_detect_drift():
    engine = """\
class Actor:
    def process(self):
        logits.div_(temperature.unsqueeze(dim=-1).to(logits.dtype))
        if True:
            response_attention_mask = None
            if attention_mask is not None and not loss_mask.is_nested:
                pass
"""
    forward = """\
def forward():
    if True:
        output_orig = model(
            input_ids=input_ids_bshd,
            **model_kwargs,
        )
"""
    a, b = tiled_actor_sources(engine, forward)
    assert tiled_actor_sources(a, b) == (a, b)
    assert a.count("return {\"log_probs\": actor_log_probs(") == 1
    assert b.count('model_kwargs["fp32_output"] = False') == 1
    with pytest.raises(RuntimeError, match="unexpected"):
        tiled_actor_sources(engine, forward.replace("input_ids_bshd", "other"))
    with pytest.raises(RuntimeError, match="incomplete"):
        tiled_actor_sources(a.replace("pi_bf16_output", "other"), b)
