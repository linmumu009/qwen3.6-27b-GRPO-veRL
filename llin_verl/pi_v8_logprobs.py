"""Memory-bounded PI actor log probabilities for the single-host Megatron engine."""
from __future__ import annotations

import torch


def _evaluate(logits, labels, temperature, kernel):
    # Megatron's Float16Module normally promotes the entire output before
    # veRL divides by temperature. Keep that order, including the FP32 divide.
    # The vocab-parallel kernel can overwrite its input, so never pass a view
    # of the saved BF16 output directly to the kernel.
    scores = logits.float()
    scores.div_(temperature.unsqueeze(-1).float())
    return kernel(scores, labels)


class _TiledLogProbs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, labels, temperature, kernel, tile):
        ctx.save_for_backward(logits, labels, temperature)
        ctx.kernel = kernel
        ctx.tile = tile
        # Only the small per-token results survive each iteration.
        pieces = []
        for start in range(0, logits.size(1), tile):
            s = slice(start, start + tile)
            pieces.append(_evaluate(logits[:, s], labels[:, s], temperature[:, s], kernel))
        return torch.cat(pieces, dim=1)

    @staticmethod
    def backward(ctx, upstream):
        logits, labels, temperature = ctx.saved_tensors
        grad = torch.empty_like(logits)
        # Recompute a single tile with Megatron's original TP collectives and
        # backward. A plain split + cat would retain all FP32 softmax tensors.
        for start in range(0, logits.size(1), ctx.tile):
            s = slice(start, start + ctx.tile)
            with torch.enable_grad():
                part = logits[:, s].detach().requires_grad_(True)
                prob = _evaluate(part, labels[:, s], temperature[:, s], ctx.kernel)
                (part_grad,) = torch.autograd.grad(prob, part, upstream[:, s])
            grad[:, s].copy_(part_grad)
            del prob, part_grad, part
        return grad, None, None, None, None


def actor_log_probs(logits, labels, temperature, kernel, tile=4096):
    """For one BSHD sequence, after veRL's padding-temperature sanitization."""
    if (logits.ndim != 3 or logits.size(0) != 1 or logits.dtype != torch.bfloat16
            or logits.shape[:2] != labels.shape or labels.shape != temperature.shape
            or temperature.requires_grad or tile < 1):
        raise ValueError("PI tiled log probabilities require one BF16 sequence and tokenwise labels/temperatures")
    if logits.size(1) <= tile:
        return _evaluate(logits, labels, temperature, kernel)
    return _TiledLogProbs.apply(logits, labels, temperature, kernel, tile)
