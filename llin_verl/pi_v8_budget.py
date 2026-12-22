"""PI training budgets count sampled actions, never tool observations or padding."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Integral

TIMEOUT = "pi_timeout_placeholder"
EXHAUSTED = "pi_generation_budget_exhausted"
NEGATIVE_TAIL = 512


@dataclass
class GenerationBudget:
    limit: int
    generated: int = 0
    last_turn: int = 0
    version: int | None = None
    finish: str = ""
    exhausted: bool = False
    valid: bool = True

    def cap(self, params, response_room, context_room):
        """Return a fresh dict. The partial-rollout client mutates its copy."""
        remaining = self.limit - self.generated
        result = dict(params)
        limits = [remaining, response_room, context_room]
        for key in ("max_tokens", "max_new_tokens"):
            if key in result:
                limits.append(int(result.pop(key)))
        if min(limits) <= 0:
            if remaining == 0:
                self.exhausted = True
            else:
                self.valid = False
            return None
        result["max_tokens"] = min(limits)
        return result

    def observe(self, output):
        """Check each turn before CT merge, including the raw vLLM finish reason."""
        fields = output.extra_fields
        lo, hi = fields.get("min_global_steps"), fields.get("max_global_steps")
        self.finish = fields.get("pi_raw_finish") or "unknown"
        self.last_turn = len(output.token_ids)
        self.generated += self.last_turn
        if self.version is None:
            self.version = lo
        probs = output.log_probs
        if (not isinstance(lo, Integral) or lo < 0 or lo != hi or lo != self.version
                or fields.get("pi_interrupted") or self.finish not in ("stop", "length")
                or not self.last_turn or self.generated > self.limit
                or not probs or len(probs) != self.last_turn
                or not all(p is not None and isfinite(p) for p in probs)):
            self.valid = False
            return False
        if self.finish == "length":
            # A context/force-final limit must never be scored as budget exhaustion.
            self.exhausted = self.generated == self.limit
            if not self.exhausted:
                self.valid = False
        return True

    def annotate(self, output):
        fields = output.extra_fields
        timeout = bool(fields.get("trajectory_timeout"))
        mask = output.response_mask
        probs = output.response_logprobs
        # CT can insert non-action tokens. Recheck the final alignment after
        # all merges and before the trainer normalizes missing version fields.
        valid = bool(self.valid and not timeout and self.generated > 0
                     and self.version is not None and self.version == fields.get("min_global_steps")
                     and self.version == fields.get("max_global_steps")
                     and probs and len(probs) == len(mask) == len(output.response_ids)
                     and all(isfinite(p) for p in probs)
                     and sum(mask) == self.generated)
        fields.update(pi_v8_budget_limit=self.limit, pi_v8_generated=self.generated,
                      pi_v8_budget_hit=self.exhausted, pi_v8_final_turn=self.last_turn,
                      pi_v8_finish=self.finish if not timeout else "timeout",
                      pi_v8_behavior_valid=valid,
                      pi_v8_behavior_version=int(self.version) if valid else -1)
        if not valid:
            output.response_logprobs = None
            output.response_mask = [0] * len(mask)
            if not self.valid or not timeout:
                fields["runtime_error"] = True


def eligible_actions(batch, train_mask, expected_version):
    """Only externally attested empty timeouts may leave a physical group of eight."""
    import torch

    fields, data = batch.non_tensor_batch, batch.batch
    mask = data["response_mask"]
    counts = mask.sum(-1).tolist()
    width = mask.shape[1]
    lengths = data["attention_mask"][:, -width:].sum(-1).tolist()
    finite = torch.isfinite(data["rollout_log_probs"]).all(-1).tolist()
    scores = data["token_level_rewards"].sum(-1).tolist()
    allowed, excluded = [], []
    for i, eligible in enumerate(train_mask):
        timeout = fields["trajectory_timeout"][i]
        reason = fields["judge_reason"][i]
        state = fields["judge_state"][i]
        success = fields["success"][i]
        hit = fields["pi_v8_budget_hit"][i]
        valid = fields["pi_v8_behavior_valid"][i]
        size = fields["pi_v8_generated"][i]
        limit = fields["pi_v8_budget_limit"][i]
        version = fields["pi_v8_behavior_version"][i]
        last = fields["pi_v8_final_turn"][i]
        excluded.append(bool(
            timeout and reason == TIMEOUT and state == "UNKNOWN" and not eligible
            and not hit and not valid and version == -1 and limit > 0
            and lengths[i] == counts[i] == scores[i] == success == 0
        ))
        allowed.append(int(
            eligible == 1 and not timeout and valid and version == expected_version
            and state == ("PASS" if success else "FAIL") and scores[i] == success
            and finite[i] and 0 < last <= size == counts[i] <= limit
            and counts[i] <= lengths[i] and (not hit or size == limit)
            and (reason != EXHAUSTED or (hit and not success))
        ))
    return allowed, excluded


def repair_advantages(batch, active, excluded, metrics):
    """Recompute only affected groups from the real rewards before the actor update."""
    from collections import defaultdict
    import torch

    data, fields = batch.batch, batch.non_tensor_batch
    mask = data["response_mask"]
    groups = defaultdict(list)
    affected = set()
    tail_count = 0
    for i, uid in enumerate(fields["uid"]):
        if excluded[i]:
            affected.add(uid)
        if not active[i]:
            continue
        groups[uid].append(i)
        if fields["pi_v8_budget_hit"][i] and not fields["success"][i]:
            # Limit the weight of one long negative under token-mean. Only
            # sampled positions from the final assistant turn may be penalized.
            tail = min(NEGATIVE_TAIL, int(fields["pi_v8_final_turn"][i]))
            positions = torch.nonzero(mask[i], as_tuple=True)[0]
            mask[i, positions[:-tail]] = 0
            tail_count += 1
    for uid in affected:
        rows = groups.get(uid)
        if not rows:
            continue
        rewards = data["token_level_rewards"][rows].sum(-1)
        z = (rewards - rewards.mean()) / (rewards.std() + 1e-6)
        for key in ("advantages", "returns"):
            data[key][rows] = (z[:, None] * mask[rows]).to(data[key].dtype)
    if tail_count:
        for key in ("advantages", "returns"):
            data[key] = data[key] * mask
    metrics["grpo/budget_failures_trained"] = float(tail_count)
