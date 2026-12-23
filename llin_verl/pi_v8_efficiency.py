"""Training-only PI score transform. No persistent state or cross-batch grouping."""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager
import json
from numbers import Integral, Real
from statistics import median
from time import perf_counter


def repeated_reads(calls, events, turn):
    """Only charge exact duplicate parallel reads requested by the model itself."""
    if not calls or len(events) != len(calls) or any(c.name != "read" for c in calls):
        return 0
    try:
        def key(args):
            if not isinstance(args, dict) or not args.get("path"):
                raise ValueError
            return json.dumps(args, sort_keys=True, allow_nan=False)

        requested = Counter(key(json.loads(c.arguments)) for c in calls)
        observed = defaultdict(list)
        for e in events:
            if not (e["assistant_turn_index"] == turn and e["name"] == "read" and e["ok"]
                    and e["observed_tool_response"] and not e["response_truncated"]
                    and e["command_origin"] == "model" and e["response_preview"]
                    and e["source"] == "runtime_structured_pi_workspace"):
                return 0
            observed[key(e["arguments"])].append(e["response_preview"])
        if requested != {k: len(v) for k, v in observed.items()}:
            return 0
        return sum(len(v) - 1 for v in observed.values() if len(set(v)) == 1)
    except (AttributeError, KeyError, ValueError, TypeError):
        return 0


def candidate(labels, lengths, repeats, *, relative=False):
    """Return binary scores unchanged outside the complete 5/8 through 7/8 region."""
    if (len(labels) != 8 or len(lengths) != 8 or len(repeats) != 8
            or any(y not in (0, 1) for y in labels)
            or any(not isinstance(n, Integral) or not 0 < n <= 4096 for n in lengths)
            or not 5 <= sum(labels) <= 7):
        return list(labels)
    floor, scale = (512, 1.15) if relative else (1024, 1.25)
    budget = max(floor, scale * median(n for n, y in zip(lengths, labels) if y))
    weight = (sum(labels) - 4) / 3
    result = []
    for y, n, d in zip(labels, lengths, repeats):
        excess = min(1., max(0., (n - budget) / budget))
        duplicate = min(1., d / 2) if isinstance(d, Integral) and d > 0 else 0.
        result.append(y * (1 - weight * (.04 * excess + .01 * duplicate)))
    return result


@contextmanager
def training_scores(batch, version, metrics, audit, *, apply, relative=False):
    """Expose shaped rewards only while veRL computes the ordinary GRPO advantages."""
    import torch
    from llin_verl.pi_v8_budget import eligible_actions

    start = perf_counter()
    data, f = batch.batch, batch.non_tensor_batch
    strict = data["token_level_rewards"]
    baseline = strict.sum(-1).tolist()
    size = len(baseline)
    scores = baseline.copy()
    verified = [False] * size
    groups = defaultdict(list)
    for i, uid in enumerate(f["uid"]):
        groups[uid].append(i)
    repeats = f.get("pi_v8_repeated_reads")
    if repeats is None or len(repeats) != size:
        repeats = [0] * size
    repeats = [int(n) if isinstance(n, Integral) and n >= 0 else 0 for n in repeats]
    metrics["pi_eff/groups"] = len(groups)
    complete = changed = easy = 0
    required = ("success", "acc", "judge_state", "judge_reason", "train_mask", "trajectory_timeout",
                "min_global_steps", "max_global_steps", "pi_v8_generated", "pi_v8_final_turn",
                "pi_v8_budget_hit", "pi_v8_budget_limit", "pi_v8_behavior_valid", "pi_v8_behavior_version")
    if (all(k in f and len(f[k]) == size for k in required)
            and "rollout_log_probs" in data and "attention_mask" in data):
        allowed, _ = eligible_actions(batch, f["train_mask"], version)
        for uid, rows in groups.items():
            if uid is None or not str(uid) or len(rows) != 8 or not all(
                allowed[i] and f["min_global_steps"][i] == f["max_global_steps"][i] == version
                and f["pi_v8_budget_limit"][i] == 4096
                and f["success"][i] == f["acc"][i] == baseline[i] in (0, 1)
                for i in rows
            ):
                continue
            labels = [baseline[i] for i in rows]
            complete += int(0 < sum(labels) < 8)
            easy += int(5 <= sum(labels) <= 7)
            new = candidate(labels, [f["pi_v8_generated"][i] for i in rows], [repeats[i] for i in rows],
                            relative=relative)
            changed += int(new != labels)
            for i, score in zip(rows, new):
                scores[i] = score
                verified[i] = True
    audit["pi_eff_relative"] = [relative] * size
    audit["pi_eff_verified"] = verified
    audit["pi_eff_candidate"] = scores
    audit["pi_eff_applied"] = scores if apply else baseline
    audit["pi_eff_repeated_reads"] = repeats
    group_index = {uid: i for i, uid in enumerate(groups)}
    audit["pi_eff_group"] = [group_index[uid] for uid in f["uid"]]
    audit["pi_eff_policy"] = [int(version)] * size
    # Persist numeric diagnostics even if this batch never creates a new policy.
    # Use the same event grouping as validation, never decoded text delimiters.
    for key in ("trajectory_execution_seconds", "trajectory_generation_seconds", "trajectory_tool_seconds"):
        if key in f and len(f[key]) == size:
            audit[key] = [float(x) if isinstance(x, Real) else None for x in f[key]]
    if "pi_tool_events" in f and len(f["pi_tool_events"]) == size:
        try:
            turns = [Counter(e["assistant_turn_index"] for e in events) for events in f["pi_tool_events"]]
        except (KeyError, TypeError):
            pass
        else:
            audit["pi_tool_rounds"] = [len(t) for t in turns]
            audit["pi_tool_calls"] = [sum(t.values()) for t in turns]
            audit["pi_parallel_rounds"] = [sum(n > 1 for n in t.values()) for t in turns]
    metrics.update({"pi_eff/complete_mixed": complete, "pi_eff/easy_mixed": easy,
                    "pi_eff/changed_groups": changed, "pi_eff/changed_rows": sum(
                        a != b for a, b in zip(baseline, scores)), "pi_eff/applied": int(apply)})
    if apply and changed:
        # Do not mutate the alias shared with token_level_scores and the strict reward.
        factors = [score if y == 1 else 1. for score, y in zip(scores, baseline)]
        data["token_level_rewards"] = strict.float() * torch.tensor(
            factors, device=strict.device, dtype=torch.float32
        )[:, None]
    metrics["pi_eff/seconds"] = perf_counter() - start
    try:
        yield
    finally:
        # The strict gate checks binary scores. Timeout repair only sees unshaped groups.
        data["token_level_rewards"] = strict
