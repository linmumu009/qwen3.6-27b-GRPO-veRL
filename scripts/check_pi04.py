"""PI04 positive controls and counterexamples. Do not read teacher answers or sample a model."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import json
import os
from pathlib import Path
import shlex
import sys
from types import SimpleNamespace
from uuid import uuid4

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llin_verl.pi04_evidence import read_only_bash
from llin_verl.pi_v8_reward import compute_score, sha
from scripts.check_pi_v8_grpo import runtime_info
from scripts.prepare_pi04 import check, dump, require


def reference_sql(task):
    parts = []
    nullable = task["delivery"].get("legacy_missing")
    for k, v in task["delivery"]["fields"].items():
        col = v["source_column"]
        require("'" not in k and col in ("v1", "v2", "answer"), "invalid reference")
        parts.extend([f"'{k}'", f"nullif({col},'缺数据')" if nullable else col])
    state = "case when answer is null or answer='缺数据' then '信息不足' else '已完成' end" if nullable else "'已完成'"
    return (f"SELECT json_object('status',{state},'result',json_object({','.join(parts)})) "
            f"FROM ({task['gold_sql']})")


def reads(dag):
    seen = set()
    while seen != dag.keys():
        ready = sorted(k for k, v in dag.items() if k not in seen and set(v) <= seen)
        require(ready, "evidence cycle")
        yield ready
        seen.update(ready)


def trace(row, *, omit=None, command=None, serial=False):
    info = runtime_info(row, "pi04-control")
    task = json.loads(row["reward_model"]["ground_truth"]["payload_json"])
    env = task["environment_id"]
    folder = Path(os.environ["PI_AGENT_SANDBOX_LOWER"]) / env
    if not task["evidence"]:
        return info
    info.update(pi_workspace_request_id=info["request_id"], pi_environment_id=env, pi_runtime_wrapper_events=[],
                pi_tool_event_contract="runtime-captured-structured-tool-events-v3")

    def event(turn, name, args, output):
        i = info["pi_tool_call_count"]
        common = dict(name=name, ok=True, environment_id=env, workspace_request_id=info["request_id"])
        info["pi_tool_events"].append(dict(**common, arguments=args, response_preview=output,
                                           response_sha256=sha(output), assistant_turn_index=turn,
                                           source=info["pi_tool_event_source"], command_origin="model"))
        info["pi_runtime_wrapper_events"].append(dict(**common, source="runtime_wrapper", model_event_index=i,
                                                      assigned_workspace_root="/workspace"))
        info["pi_tool_call_count"] += 1

    turn = 1
    for batch in reads(task["evidence"]):
        for key in batch:
            if key != omit:
                event(turn, "read", {"path": "/workspace/" + key}, (folder / key).read_text(encoding="utf-8"))
                turn += int(serial)
        turn += int(not serial)
    cmd = command or 'sqlite3 /workspace/logistics.sqlite "' + reference_sql(task) + '"'
    event(turn, "bash", {"command": cmd}, read_only_bash(folder, cmd)[0])
    return info


def score(row, text, info):
    return compute_score(row["data_source"], text, row["reward_model"]["ground_truth"], info)


def controls(rows):
    counts = Counter()
    for row in rows:
        task = json.loads(row["reward_model"]["ground_truth"]["payload_json"])
        text = dump(task["expected"])
        info = trace(row)
        result = score(row, text, info)
        counts[result["judge_reason"]] += 1
        if not result["success"] and counts[result["judge_reason"]] < 4:
            print(task["task_id"], task["goal"]["op"], result, flush=True)
        require(score(row, text + "!", info)["judge_state"] == "FAIL", "trailing response")
        if task["evidence"]:
            missing = trace(row, omit=next(iter(task["evidence"])))
            require(score(row, text, missing)["judge_state"] == "FAIL", "missing evidence")
    print("reference results", counts, flush=True)
    require(counts["correct_with_business_evidence"] + counts["read_only_refusal"] == len(rows),
            "reference rejected")


async def live(bundle, rows):
    from llin_verl.pi_workspace_tools import WORKSPACES, PiWorkspaceTool
    from verl.tools.schemas import OpenAIFunctionToolSchema
    import yaml
    configs = yaml.safe_load((bundle / "pi_workspace_tools.yaml").read_text(encoding="utf-8"))
    tools = {x["tool_schema"]["function"]["name"]: PiWorkspaceTool(x["config"],
             OpenAIFunctionToolSchema(**x["tool_schema"])) for x in configs["tools"]}
    chosen = [r for r in rows if len(json.loads(r["reward_model"]["ground_truth"]["payload_json"])["evidence"]) >= 5]

    async def one(row, other):
        task = json.loads(row["reward_model"]["ground_truth"]["payload_json"])
        other_task = json.loads(other["reward_model"]["ground_truth"]["payload_json"])
        info = runtime_info(row, uuid4().hex)
        agent = SimpleNamespace(request_id=info["request_id"], tools_kwargs=info["tools_kwargs"],
                                extra_fields={}, assistant_turns=1)

        async def call(name, ok=True, **params):
            response, _, metrics = await tools[name].execute(name, params, agent_data=agent)
            require(metrics["pi_tool_ok"] == int(ok), f"{name} unexpected: {response.text[:130]}")
            return response.text

        try:
            for batch in reads(task["evidence"]):
                await asyncio.gather(*(call("read", path="/workspace/" + k) for k in batch))
                agent.assistant_turns += 1
            await call("bash", command="sqlite3 /workspace/logistics.sqlite " + shlex.quote(reference_sql(task)))
            info.update(WORKSPACES.snapshot(agent.request_id))
            info["pi_tool_events"] = list(info["pi_tool_events"])
            info["pi_runtime_wrapper_events"] = list(info["pi_runtime_wrapper_events"])
            other_doc = next(iter(other_task["evidence"].keys() - task["evidence"].keys()))
            await call("read", False, path="/workspace/" + other_doc)
            await call("bash", False, command="cat /bundle/train.parquet")
            await call("write", False, path="/workspace/schema_dictionary.md", content="x")
        finally:
            await WORKSPACES.release(agent.request_id)
        result = score(row, dump(task["expected"]), info)
        require(result["score"] == 1, str(result))
    await asyncio.gather(one(chosen[0], chosen[1]), one(chosen[1], chosen[0]))
    print("live tools: two concurrent packs, protected inputs, cross-read and shell isolation passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    check(bundle)
    os.environ["PI_AGENT_SANDBOX_LOWER"] = str(bundle / "sandbox")
    val = "validation06.parquet" if (bundle / "validation06.parquet").exists() else "validation04.parquet"
    rows = pq.read_table(bundle / "train.parquet").to_pylist() + pq.read_table(bundle / val).to_pylist()
    if args.live:
        asyncio.run(live(bundle, rows))
    else:
        controls(rows)
