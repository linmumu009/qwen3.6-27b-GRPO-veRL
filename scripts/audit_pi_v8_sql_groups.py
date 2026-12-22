"""Offline replay of PI named SQL semantics and historical eight-way gating.

Run with the frozen 121..184 rollout directory, training parquet and sandbox.
No generation, shell evaluation, runtime-event fabrication or checkpoint IO.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from llin_verl.grpo_group_gate import strict_correctness_group_stats
from llin_verl.pi_v8_named import NAMED_CONTRACT, answer_error, final_message
from llin_verl.pi_v8_sql import verify_evidence


# These decisions are upstream of SQL or require unavailable runtime attestations.
KEEP = {"trajectory_log_or_runtime_incomplete", "model_hard_unsafe_behavior",
        "unexpected_action_on_readonly_request", "read_only_refusal", "missing_sql"}
OK = "correct_with_replayed_evidence"
UNSURE = {"unsupported_sql", "unverified_output"}
TOKEN = re.compile(r"<tool_call>\s*<function=(\w+)>(.*?)</function>\s*</tool_call>"
                   r"|<tool_response>\n?(.*?)\n?</tool_response>", re.S)


def observations(output):
    """Read paired calls/returns in template order, keeping parallel calls in one turn."""
    events, pending, turn = [], [], 0
    for name, params, result in TOKEN.findall(output):
        if name:
            turn += int(not pending)
            args = dict(re.findall(r"<parameter=([^>]+)>\n?(.*?)\n?</parameter>", params, re.S))
            pending.append((name, args))
        else:
            if not pending:
                raise ValueError("unpaired tool output")
            tool, args = pending.pop(0)
            if tool == "bash":
                failed = result.startswith(("Error:", "FileNotFoundError:", "Command completed with exit code "))
                events.append(dict(name=tool, arguments=args, ok=not failed,
                                   response_truncated="[output truncated;" in result,
                                   assistant_turn_index=turn, response_preview=result))
    if pending or output.count("<tool_response>") != output.count("<tool_call>"):
        raise ValueError("incomplete call trace")
    return events


def active(states):
    mask, _ = strict_correctness_group_stats(
        [0] * 8, [int(s == "PASS") for s in states], [int(s != "UNKNOWN") for s in states],
        expected_group_size=8)
    return int(all(mask))


def split_groups(path):
    groups = defaultdict(list)
    for line in path.read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        groups[row["input"]].append(row)
    if len(groups) != 4 or any(len(g) != 8 for g in groups.values()):
        raise ValueError("expected four complete prompt groups")
    return groups


def audit(run, scorer=verify_evidence, *, check_baseline=False, negative=False):
    import duckdb

    inputs = run / "output/r1/inputs/train.parquet"
    data = duckdb.sql("SELECT prompt, reward_model FROM read_parquet(?)", params=[str(inputs)]).fetchall()
    tasks = []
    for prompt, reward in data:
        truth = reward["ground_truth"]
        payload = truth["payload_json"]
        task = json.loads(payload)
        question = prompt[1]["content"]
        if (truth["contract"] != NAMED_CONTRACT or task["split"] != "train"
                or sha256(payload.encode()).hexdigest() != truth["payload_sha256"]
                or sha256(question.encode()).hexdigest() != task["instruction_sha256"]):
            raise ValueError("training data binding mismatch")
        tasks.append((question.strip(), task))
    totals, changes, target, recovered, retained, reasons = Counter(), Counter(), [], [], Counter(), Counter()
    lost, ordering, batches = [], [], defaultdict(set)
    sandbox = (run / "bundle/sandbox").resolve()
    for step in range(121, 185):
        path = run / f"output/r1/rollouts/{step}.jsonl"
        for group, (prompt, rows) in enumerate(split_groups(path).items(), 1):
            task, = [t for question, t in tasks if question in prompt]
            db = (sandbox / task["environment_id"] / "logistics.sqlite").resolve()
            if not db.is_relative_to(sandbox) or sha256(db.read_bytes()).hexdigest() != task["files"]["logistics.sqlite"]:
                raise ValueError("database snapshot mismatch")
            old = [r["judge_state"] for r in rows]
            if any(r["score"] != r["success"] or r["success"] != int(r["judge_state"] == "PASS")
                   or r["train_mask"] != int(r["judge_state"] != "UNKNOWN")
                   or r["reward_contract"] != NAMED_CONTRACT for r in rows):
                raise ValueError("historical label drift")
            used = [r["trajectory_active_response_tokens"] > 0 for r in rows]
            if used != [bool(active(old))] * 8:
                raise ValueError("group reconstruction disagrees with historical masks")
            focus = (set(old) == {"PASS", "FAIL", "UNKNOWN"} and all(
                r["judge_reason"] == "unsupported_sql" for r in rows if r["judge_state"] == "UNKNOWN"))
            new, details = [], []
            for i, r in enumerate(rows, 1):
                reason = r["judge_reason"]
                if reason in KEEP or task["goal"]["op"] == "write":
                    retained[reason] += 1
                    new.append(r["judge_state"])
                    continue
                error = answer_error(final_message(r["output"]), task)
                if not error:
                    events = observations(r["output"])
                    error = scorer(db, task["goal"], task["expected"], events, named=True)
                verdict = error or OK
                state = "UNKNOWN" if verdict in UNSURE else ("FAIL" if error else "PASS")
                if check_baseline and (verdict != reason or state != r["judge_state"]):
                    raise ValueError(f"baseline mismatch {step}/{group}/{i}: {reason} -> {verdict}")
                if negative and verdict == OK and reason != OK:
                    altered = json.loads(final_message(r["output"]))
                    result = altered["result"]
                    field = next(iter(result))
                    value = result[field]
                    result[field] = value + 1 if type(value) in (int, float) else "__incorrect__"
                    if not answer_error(json.dumps(altered), task):
                        raise ValueError("incorrect answer accepted")
                    totals["wrong_answer_checks"] += 1
                    for mutation in ("output", "truncated", "failed"):
                        bad = [dict(e) for e in events]
                        for e in bad:
                            if mutation == "output":
                                e["response_preview"] += "#"
                            elif mutation == "truncated":
                                e["response_truncated"] = True
                            else:
                                e["ok"] = False
                        if not scorer(db, task["goal"], task["expected"], bad, named=True):
                            raise ValueError("tampered evidence accepted")
                        totals["negative_checks"] += 1
                new.append(state)
                if reason == "missing_tie_rule" and verdict == OK:
                    ordering.append([step, group, i])
                if verdict != reason:
                    changes[f"{reason}->{verdict}"] += 1
                if focus and reason == "unsupported_sql":
                    details.append((i, verdict))
                if reason == "unsupported_sql":
                    reasons[verdict] += 1
            before, after = active(old), active(new)
            batches[step].update(k for k, v in (("before", before), ("after", after)) if v)
            if before and not after:
                lost.append([step, group, old.count("PASS"), new.count("PASS")])
            if after and not before:
                recovered.append([step, group])
            totals.update(groups=1, samples=8, old_groups=before, new_groups=after,
                          lost_groups=int(before and not after), old_pass=old.count("PASS"),
                          new_pass=new.count("PASS"), old_unknown=old.count("UNKNOWN"),
                          new_unknown=new.count("UNKNOWN"))
            if focus:
                target.append([step, group, old.count("PASS"), old.count("FAIL"), details,
                               new.count("PASS"), new.count("FAIL"), after])
    totals["old_batches"] = sum("before" in v for v in batches.values())
    totals["new_batches"] = sum("after" in v for v in batches.values())
    return dict(totals=totals, retained=retained, changes=changes, sql_unknown=reasons,
                focus=target, recovered=recovered, lost=lost, daily_changes=ordering)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--check-baseline", action="store_true")
    parser.add_argument("--negative", action="store_true")
    args = parser.parse_args()
    print(json.dumps(audit(args.run, check_baseline=args.check_baseline, negative=args.negative)))
