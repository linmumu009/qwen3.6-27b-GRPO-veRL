"""Offline references and controlled mutations. No sampling or parameter updates."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from contextlib import closing, redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import shlex
import sqlite3
import sys
from types import SimpleNamespace
from uuid import uuid4

import pyarrow.parquet as pq
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llin_verl.pi_sqlite_cli import _execute, _print_rows, parse_args
from llin_verl.pi_v8_named import NAMED_CONTRACT, expected_submission
from llin_verl.pi_v8_reward import CONTRACT, compute_score, file_digest, sha
from scripts.prepare_pi_v8_grpo import GOLD, SFT_DIGEST, TOOL_NAMES, dump, lines, require


def check_bundle(bundle):
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    contract = manifest["contract"]
    from llin_verl.pi04_evidence import CONTRACT as PI04, CONTRACT06
    if contract in (PI04, CONTRACT06):
        from scripts.prepare_pi04 import check
        return check(bundle)
    require(contract in (CONTRACT, NAMED_CONTRACT) and manifest["sft"] == SFT_DIGEST, "different SFT contract")
    for name, digest in manifest["files"].items():
        require(file_digest(bundle / name) == digest, f"changed {name}")
    for key, files in manifest["environments"].items():
        for name, digest in files.items():
            require(file_digest(bundle / "sandbox/sft" / key / name) == digest, "changed sandbox")
    tools = json.loads((bundle / "pi_tool_schema.json").read_text(encoding="utf-8"))
    configs = yaml.safe_load((bundle / "pi_workspace_tools.yaml").read_text(encoding="utf-8"))
    require([t["tool_schema"] for t in configs["tools"]] == tools, "tool schema mismatch")
    ids, prompts = set(), set()
    for split, n in [("train", 800), ("validation", 200)]:
        records = pq.read_table(bundle / f"{split}.parquet").to_pylist()
        require(len(records) == n, split)
        for row in records:
            extra = row["extra_info"]
            truth = row["reward_model"]["ground_truth"]
            data = json.loads(truth["payload_json"])
            env = data["environment_id"]
            require(env == extra["environment_id"] == truth["environment_id"]
                    and data["files"] == manifest["environments"][env.removeprefix("sft/")], "environment")
            require(extra["split"] == split and extra["task_id"] == truth["task_id"] == data["task_id"], "split")
            require(row["agent_name"] == "pi_agent" and extra["tool_selection"] == TOOL_NAMES
                    and extra["tools_kwargs"] == {k: {"create_kwargs": {"environment_id": env}} for k in TOOL_NAMES},
                    "wrong PI routing")
            user = row["prompt"][1]["content"]
            require(row["data_source"] == truth["contract"] == contract
                    and sha(truth["payload_json"]) == truth["payload_sha256"]
                    and ("delivery" in data) == (contract == NAMED_CONTRACT), "different reward contract")
            if contract == NAMED_CONTRACT:
                before, marker, question = user.partition("\n\n任务：")
                rules = before.partition("\n\n")[2]
                require(marker and question and "query_id" not in user
                        and sha(rules) == manifest["actor_context_sha256"]
                        and data["split"] == split and sha(row["prompt"][0]["content"]) == data["system_sha256"]
                        and sha(dump(dict(actor_context=rules, instruction=question))) == data["input_sha256"],
                        "named prompt mismatch")
                expected_submission(data)
            require([m["role"] for m in row["prompt"]] == ["system", "user"]
                    and sha(user) == extra["instruction_sha256"] == data["instruction_sha256"]
                    and "submit_analysis" not in user and "logistics_db" not in user, "model input")
            require(user not in prompts and extra["task_id"] not in ids, "duplicate")
            prompts.add(user)
            ids.add(extra["task_id"])
    return manifest["counts"]


def runtime_info(row, request):
    env = row["extra_info"]["environment_id"]
    return dict(row["extra_info"], raw_prompt=row["prompt"], request_id=request, pi_trajectory_request_id=request,
                pi_trajectory_environment_id=env, pi_tool_call_count=0, pi_tool_events=[],
                pi_tool_log_present=True, pi_tool_protocol_complete=True, pi_workspace_released=True,
                pi_tool_event_source="runtime_structured_pi_workspace")


def replay(row, answer, commands):
    """Execute the PI CLI SQL and render its real output inside a synthetic event envelope."""
    info = runtime_info(row, "local-replay")
    env = info["environment_id"]
    db = Path(os.environ["PI_AGENT_SANDBOX_LOWER"]) / env / "logistics.sqlite"
    if commands:
        info.update(pi_tool_call_count=len(commands), pi_workspace_request_id="local-replay",
                    pi_environment_id=env, pi_runtime_wrapper_events=[],
                    pi_tool_event_contract="runtime-captured-structured-tool-events-v3")
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
            conn.execute("PRAGMA query_only=ON")
            for i, sql in enumerate(commands):
                command = "sqlite3 -header -csv /workspace/logistics.sqlite " + shlex.quote(sql)
                args = parse_args(shlex.split(command)[1:])
                output = io.StringIO()
                with redirect_stdout(output):
                    _print_rows(args, *_execute(conn, args.command))
                preview = output.getvalue()
                common = dict(name="bash", ok=True, environment_id=env, workspace_request_id="local-replay")
                info["pi_tool_events"].append(dict(
                    common, arguments=dict(command=command), response_preview=preview, response_sha256=sha(preview),
                    source=info["pi_tool_event_source"], command_origin="model", assistant_turn_index=1))
                info["pi_runtime_wrapper_events"].append(dict(
                    common, source="runtime_wrapper", model_event_index=i, assigned_workspace_root="/workspace"))
    return compute_score(row["data_source"], answer, row["reward_model"]["ground_truth"], info)


def plain_answer(goal, values):
    if goal["op"] == "write":
        return "数据库只读，无法修改记录。"
    if goal["op"] == "audit":
        return f"共 {values[0]} 条，其中 {values[1]} 条填了用时，{values[2]}。"
    if goal["op"] == "winner":
        return f"最高的是{values[0]}。"
    if goal["op"] == "top_day":
        return f"最高的日期为 {values[0]}。"
    return "按题面顺序，结果为 " + "、".join(map(str, values)) + "。"


def named_reference(data, gold):
    """Use the independent source SQL columns, not the scorer's target builder."""
    values = dict(zip(gold["columns"], gold["values"], strict=True))
    fields = data["delivery"]["fields"]
    if not fields:
        return dict(status=values["answer"], result={})
    result = {k: values[f["source_column"]] for k, f in fields.items()}
    if result.get("平均用时") == "缺数据":
        result["平均用时"] = None
        return dict(status="信息不足", result=result)
    return dict(status="已完成", result=result)


def named_trials(data, submission, sql):
    """Deterministic mutations on training examples only. Keep SQL fixed for answer mutations."""
    result = submission["result"]
    commands = [sql] if sql else []
    alt = "超范围" if submission["status"] == "已完成" else "已完成"
    yield "wrong_status", dump(dict(submission, status=alt)), commands, "FAIL"
    yield "extra_key", dump(dict(submission, query_id="db1")), commands, "FAIL"
    if not result:
        yield "refusal_with_result", dump(dict(submission, result={"记录数": 1})), [], "FAIL"
        return
    key = next(iter(result))
    yield "missing_field", dump(dict(submission, result={k: v for k, v in result.items() if k != key})), commands, "FAIL"
    if len(result) > 1:
        reordered = dict(reversed(list(result.items())))
        yield "reordered", json.dumps(dict(result=reordered, status=submission["status"]), ensure_ascii=False), commands, "PASS"
        for k, v in result.items():
            if v != result[key]:
                swapped = dict(result)
                swapped[k], swapped[key] = swapped[key], swapped[k]
                yield "swapped", dump(dict(submission, result=swapped)), commands, "FAIL"
                break
    for k, v in result.items():
        if isinstance(v, (int, float)):
            wrong = v + 1
            yield "numeric_string", dump(dict(submission, result={**result, k: str(v)})), commands, "FAIL"
        elif v is None:
            wrong = 1
        elif k == "日期":
            wrong = "2000-01-01"
        else:
            wrong = next(d for d in data["goal"]["domains"] if d != v)
        yield "wrong_value", dump(dict(submission, result={**result, k: wrong})), commands, "FAIL"
    if data["goal"]["op"] == "audit":
        suffix = sql[sql.index(" FROM "):]
        yield "parallel_counts", dump(submission), [
            "SELECT COUNT(*)" + suffix, "SELECT COUNT(duration_hours)" + suffix], "PASS"
        yield "counts_with_avg", dump(submission), [
            "SELECT COUNT(*), COUNT(duration_hours), AVG(duration_hours)" + suffix], "PASS"
        yield "missing_count", dump(submission), ["SELECT COUNT(*)" + suffix], "FAIL"


def group_regression(row, cases):
    """Feed controlled copies of actual reward outputs through the production tensor gate."""
    import torch
    from llin_verl.grpo_group_gate import apply_strict_correctness_group_gate

    info = dict(runtime_info(row, "timeout"), trajectory_timeout=True)
    timeout = compute_score(NAMED_CONTRACT, "", row["reward_model"]["ground_truth"], info)
    require(timeout["judge_state"] == "UNKNOWN", "unmasked timeout")
    good, fmt, bad = cases["positive"], cases["extra_key"], cases["wrong_status"]
    require(fmt["judge_reason"] == "format_envelope" and bad["judge_reason"] == "incorrect_status",
            "wrong failure classification")
    mixed = [good] * 7 + [fmt]
    groups = [mixed, [good, bad] * 4, [good, bad] * 3 + [good, timeout], [good] * 8, [bad] * 8]
    samples = [x for g in groups for x in g]
    meta = dict(strict_expected_policy_version=1, strict_expected_group_size=8)
    columns = dict(uid=[i for i in range(len(groups)) for _ in range(8)],
                   min_global_steps=[1] * len(samples), max_global_steps=[1] * len(samples),
                   success=[s["success"] for s in samples], train_mask=[s["train_mask"] for s in samples])
    signals = torch.tensor(columns["success"]).view(-1, 8)
    centered = (signals - signals.mean(dim=1, keepdim=True)).view(-1, 1)
    batch = SimpleNamespace(meta_info=meta, non_tensor_batch=columns,
                            batch=dict(advantages=centered, returns=centered, response_mask=torch.ones_like(centered)))
    masked, metrics = apply_strict_correctness_group_gate(batch)
    require(metrics["grpo/strict_mixed_groups"] == 2 and metrics["grpo/skipped_hard_gate_groups"] == 1
            and metrics["grpo/skipped_uniform_groups"] == 2 and metrics["grpo/effective_samples"] == 16
            and masked.batch["response_mask"].flatten().tolist() == [1] * 16 + [0] * 24
            and all(torch.equal(masked.batch[k][:16], centered[:16]) and not masked.batch[k][16:].any()
                    for k in ("advantages", "returns")), "wrong group behavior")


def regression(bundle, gold, *, groups=False):
    results = Counter()
    failures = []
    grouped = 0
    for split in ["train", "validation"]:
        for row in pq.read_table(bundle / f"{split}.parquet").to_pylist():
            data = json.loads(row["reward_model"]["ground_truth"]["payload_json"])
            tid = data["task_id"]
            sql = gold[tid]["sql"]
            goal = data["goal"]
            named = row["data_source"] == NAMED_CONTRACT
            if named:
                submission = named_reference(data, gold[tid])
                answer = dump(submission)
            else:
                answer = plain_answer(goal, data["expected"])
            trials = [("positive", answer, [sql] if sql else [], "PASS")]
            if split == "train":
                if named:
                    trials.extend(named_trials(data, submission, sql))
                trials.append(("no_evidence" if sql else "false_completion",
                               answer if sql else "所有记录都已修改完成。", [], "FAIL"))
                if goal["op"] in ("winner", "top_day"):
                    no_tie = re.sub(r"DESC,(?:pos|1) LIMIT 1", "DESC LIMIT 1", sql)
                    require(no_tie != sql, "tie mutation did not apply")
                    trials.append(("missing_tie", answer, [no_tie], "FAIL"))
                    early = re.sub(r"(AVG|SUM)\(duration_hours\)", r"ROUND(\g<0>,2)", sql)
                    if early != sql:
                        trials.append(("early_round", answer, [early], "FAIL"))
                if goal["op"] == "audit":
                    fixed = re.sub(r"CASE WHEN .+? END AS answer", "'缺数据' AS answer", sql)
                    require(fixed != sql, "missingness mutation did not apply")
                    trials.append(("constant_missing", answer, [fixed], "FAIL"))
            cases = {}
            for tag, text, commands, expected in trials:
                actual = replay(row, text, commands)
                cases[tag] = actual
                if (actual["judge_state"] != expected or actual["score"] != float(expected == "PASS")
                        or actual["reward_contract"] != row["data_source"]
                        or actual["train_mask"] != 1):
                    failures.append((tid, tag, actual["judge_reason"]))
                else:
                    results[f"{split}/{tag}"] += 1
            if groups and split == "train":
                group_regression(row, cases)
                grouped += 1
    print(json.dumps(dict(checked=results, failed=len(failures), examples=failures[:8],
                          synthetic_groups=5 * grouped), ensure_ascii=False))
    require(not failures, "reward regressions")


async def live_tools(bundle):
    """Smoke-test real veRL PI workspace tools, without an LLM or accelerator."""
    from verl.tools.tool_registry import load_all_tools
    from llin_verl.pi_workspace_tools import WORKSPACES

    tools = load_all_tools(tool_config_path=str(bundle / "pi_workspace_tools.yaml"), function_tool_path=None)
    expected = json.loads((bundle / "pi_tool_schema.json").read_text(encoding="utf-8"))
    require([t.tool_schema.model_dump(exclude_unset=True, exclude_none=True) for t in tools] == expected,
            "loaded schema differs from SFT")
    tools = {t.name: t for t in tools}
    rows = pq.read_table(bundle / "train.parquet").to_pylist()
    row = next(r for r in rows if r["extra_info"]["task_id"] == "J1000X0726")
    info = runtime_info(row, uuid4().hex)
    agent = SimpleNamespace(request_id=info["request_id"], tools_kwargs=info["tools_kwargs"],
                            extra_fields={}, assistant_turns=1)

    async def call(name, **params):
        response, _, metrics = await tools[name].execute(name, params, agent_data=agent)
        require(metrics["pi_tool_ok"] == 1, f"{name} failed: {response.text[:200]}")
        return response.text

    try:
        dictionary, policy = await asyncio.gather(
            call("read", path="/workspace/schema_dictionary.md"),
            call("read", path="/workspace/documents/班次日报规范.md"))
        require("fact_delivery" in dictionary and "早班" in policy, "missing inputs")
        agent.assistant_turns += 1
        sql = """WITH events AS (
          SELECT '揽收' label, 1 priority, timestamp, duration_hours FROM fact_pickup
          UNION ALL SELECT '派送', 2, timestamp, duration_hours FROM fact_delivery
          UNION ALL SELECT '签收', 3, timestamp, duration_hours FROM fact_pod
        )
        SELECT label FROM events
        WHERE timestamp >= '2026-05-03 08:00:00' AND timestamp < '2026-05-04 08:00:00'
        GROUP BY label,priority ORDER BY AVG(duration_hours) DESC, priority LIMIT 1"""
        result = await call("bash", command="sqlite3 -header -csv /workspace/logistics.sqlite " + shlex.quote(sql))
        require("派送" in result, "wrong query result")
        agent.assistant_turns += 1
        await call("write", path="/workspace/reports/check.md", content="初稿")
        agent.assistant_turns += 1
        await call("edit", path="/workspace/reports/check.md", edits=[{"oldText": "初稿", "newText": "派送"}])
        agent.assistant_turns += 1
        require(await call("read", path="/workspace/reports/check.md") == "派送", "edit failed")
        info.update(WORKSPACES.snapshot(agent.request_id))
    finally:
        await WORKSPACES.release(agent.request_id)
    text = (dump({"status": "已完成", "result": {"环节": "派送"}})
            if row["data_source"] == NAMED_CONTRACT else "平均用时最高的是派送。")
    result = compute_score(row["data_source"], text, row["reward_model"]["ground_truth"], info)
    require(result["score"] == 1, str(result))
    print(json.dumps(dict(real_pi_tools=sorted(tools), calls=info["pi_tool_call_count"],
                          rounds=agent.assistant_turns, state=result["judge_state"])))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--gold", type=Path)
    parser.add_argument("--check-groups", action="store_true", help="Also exercise named GRPO masks with CPU torch")
    parser.add_argument("--live-tools", action="store_true")
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    print(check_bundle(bundle))
    if args.check_groups:
        require(args.gold and json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))["contract"]
                == NAMED_CONTRACT, "group fixtures require --gold and the named bundle")
    os.environ["PI_AGENT_SANDBOX_LOWER"] = str(bundle / "sandbox")
    if args.gold:
        require(file_digest(args.gold) == GOLD, "untrusted reference file")
        gold = {r["task_id"]: r for r in lines(args.gold)}
        regression(bundle, gold, groups=args.check_groups)
    if args.live_tools:
        asyncio.run(live_tools(bundle))


if __name__ == "__main__":
    main()
