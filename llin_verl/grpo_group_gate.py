"""Fail-closed GRPO group gating for strict outcome supervision.

Current three-state reward functions emit a binary ``success`` value plus a
``train_mask``; legacy rewards emit ``acc``.  This module keeps only prompt
groups containing both a strict failure and a strict success.  Uniform groups
are masked out after all reward/KL processing so they cannot acquire an
advantage from process proxies or the KL penalty.
"""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any, Iterable


def _binary(value: Any) -> int:
    number = float(value)
    if not math.isfinite(number) or number not in (0.0, 1.0):
        raise ValueError(f"strict correctness must be binary, got {value!r}")
    return int(number)


def strict_correctness_group_stats(
    uids: Iterable[Any],
    correctness: Iterable[Any],
    eligibility: Iterable[Any] | None = None,
    policy_versions: Iterable[Any] | None = None,
    expected_policy_version: int | None = None,
    expected_group_size: int | None = None,
    *,
    isolated_timeouts: Iterable[bool] | None = None,
) -> tuple[list[bool], dict[str, float]]:
    """Return the active-sample mask and aggregate gate metrics.

    A group is active only when its strict correctness labels contain both 0
    and 1.  The returned metrics intentionally contain counts only; prompt
    identifiers never leave the private training batch.
    """

    uid_list = list(uids)
    labels = [_binary(value) for value in correctness]
    if not uid_list or len(uid_list) != len(labels):
        raise ValueError("uids and strict correctness must have the same non-zero length")
    eligible = (
        [_binary(value) for value in eligibility]
        if eligibility is not None
        else [1] * len(uid_list)
    )
    if len(eligible) != len(uid_list):
        raise ValueError("eligibility must have the same length as uids")
    versions = list(policy_versions) if policy_versions is not None else [None] * len(uid_list)
    if len(versions) != len(uid_list):
        raise ValueError("policy_versions must have the same length as uids")

    excluded = list(isolated_timeouts) if isolated_timeouts is not None else [False] * len(labels)
    if isolated_timeouts is not None and (expected_group_size != 8 or expected_policy_version is None):
        raise ValueError("PI timeout exclusion requires 8 physical samples and a policy version")
    grouped: dict[Any, list[tuple[int, int, Any]]] = defaultdict(list)
    physical = defaultdict(int)
    for uid, label, allowed, version, omit in zip(uid_list, labels, eligible, versions, excluded, strict=True):
        physical[uid] += 1
        values = grouped[uid]
        if not omit:
            values.append((label, allowed, version))
        elif allowed or label:
            raise ValueError("only an ineligible timeout can be excluded")

    bad_size_uids = {
        uid
        for uid, values in grouped.items()
        if expected_group_size is not None and physical[uid] != int(expected_group_size)
    }
    invalid_uids = bad_size_uids | {
        uid for uid, values in grouped.items() if not all(allowed for _, allowed, _ in values)
    }
    if isolated_timeouts is not None:
        invalid_uids.update(uid for uid, values in grouped.items() if len(values) < 6)
    stale_uids: set[Any] = set()
    if expected_policy_version is not None:
        stale_uids = {
            uid
            for uid, values in grouped.items()
            if any(version is None or int(version) != int(expected_policy_version) for _, _, version in values)
        }
        invalid_uids |= stale_uids
    active_uids = {
        uid
        for uid, values in grouped.items()
        if uid not in invalid_uids and {label for label, _, _ in values} == {0, 1}
    }
    all_wrong = sum(
        uid not in invalid_uids and {label for label, _, _ in values} == {0}
        for uid, values in grouped.items()
    )
    all_correct = sum(
        uid not in invalid_uids and {label for label, _, _ in values} == {1}
        for uid, values in grouped.items()
    )
    mixed = len(active_uids)
    mask = [uid in active_uids and not omit for uid, omit in zip(uid_list, excluded, strict=True)]
    metrics = {
        "grpo/strict_mixed_groups": float(mixed),
        "grpo/skipped_uniform_groups": float(all_wrong + all_correct),
        "grpo/skipped_all_wrong_groups": float(all_wrong),
        "grpo/skipped_all_correct_groups": float(all_correct),
        "grpo/skipped_hard_gate_groups": float(len(invalid_uids)),
        "grpo/skipped_stale_policy_groups": float(len(stale_uids)),
        "grpo/skipped_bad_group_size_groups": float(len(bad_size_uids)),
        "grpo/effective_samples": float(sum(mask)),
        "grpo/skipped_samples": float(len(mask) - sum(mask)),
        "grpo/total_groups": float(len(grouped)),
    }
    if isolated_timeouts is not None:
        recovered = [u for u in active_uids if len(grouped[u]) < physical[u]]
        metrics.update({
            "grpo/excluded_timeouts": float(sum(excluded)),
            "grpo/recovered_groups": float(len(recovered)),
            "grpo/recovered_samples": float(sum(len(grouped[u]) for u in recovered)),
        })
    return mask, metrics


def apply_strict_correctness_group_gate(batch: Any) -> tuple[Any, dict[str, float]]:
    """Zero advantages/returns for uniform groups and mark empty updates.

    ``batch`` is deliberately duck-typed so the core policy can be unit-tested
    without importing veRL.  At runtime it is a ``DataProto`` with torch
    tensors in ``batch.batch`` and numpy arrays in ``non_tensor_batch``.
    """

    if "uid" not in batch.non_tensor_batch:
        raise KeyError("strict GRPO gate requires non_tensor_batch['uid']")
    required_tensor_fields = ("advantages", "returns", "response_mask")
    if not all(field in batch.batch for field in required_tensor_fields):
        raise KeyError(
            "strict GRPO gate requires advantages, returns, and response_mask "
            "after reward/KL assembly"
        )

    expected_policy_version = batch.meta_info.get("strict_expected_policy_version")
    expected_group_size = batch.meta_info.get("strict_expected_group_size")
    version_values = None
    if expected_policy_version is not None:
        minimum = batch.non_tensor_batch.get("min_global_steps")
        maximum = batch.non_tensor_batch.get("max_global_steps")
        if minimum is None or maximum is None:
            version_values = [None] * len(batch.non_tensor_batch["uid"])
        else:
            version_values = [
                int(left) if left is not None and right is not None and int(left) == int(right) else None
                for left, right in zip(minimum, maximum, strict=True)
            ]
    success_values = batch.non_tensor_batch.get("success")
    if success_values is None:
        success_values = batch.non_tensor_batch.get("acc")
    if success_values is None:
        raise KeyError("strict GRPO gate requires reward extra field 'success' or 'acc'")
    train_mask_values = batch.non_tensor_batch.get("train_mask")
    if train_mask_values is None:
        train_mask_values = batch.non_tensor_batch.get("online_eligible")
    isolated = None
    if "pi_v8_budget_limit" in batch.non_tensor_batch:
        from llin_verl.pi_v8_budget import eligible_actions, repair_advantages

        train_mask_values, isolated = eligible_actions(batch, train_mask_values, expected_policy_version)
    mask, metrics = strict_correctness_group_stats(
        batch.non_tensor_batch["uid"],
        success_values,
        train_mask_values,
        version_values,
        expected_policy_version,
        expected_group_size,
        isolated_timeouts=isolated,
    )
    if isolated is not None:
        repair_advantages(batch, mask, isolated, metrics)
    advantages = batch.batch["advantages"]
    returns = batch.batch["returns"]
    response_mask = batch.batch["response_mask"]
    try:
        import torch

        sample_mask = torch.as_tensor(mask, device=advantages.device, dtype=advantages.dtype)
        while sample_mask.ndim < advantages.ndim:
            sample_mask = sample_mask.unsqueeze(-1)
        batch.batch["advantages"] = advantages * sample_mask
        batch.batch["returns"] = returns * sample_mask.to(dtype=returns.dtype)
        response_sample_mask = torch.as_tensor(
            mask, device=response_mask.device, dtype=response_mask.dtype
        )
        while response_sample_mask.ndim < response_mask.ndim:
            response_sample_mask = response_sample_mask.unsqueeze(-1)
        batch.batch["response_mask"] = response_mask * response_sample_mask
    except ImportError as exc:  # pragma: no cover - veRL always provides torch
        raise RuntimeError("torch is required to apply the runtime GRPO gate") from exc

    batch.meta_info["strict_group_should_update_actor"] = bool(
        metrics["grpo/strict_mixed_groups"] > 0
    )
    return batch, metrics
