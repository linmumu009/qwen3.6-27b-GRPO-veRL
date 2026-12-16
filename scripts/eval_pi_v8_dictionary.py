"""Matched, training-only dictionary instruction ablation on the original v8 sample plan."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import pi_v8_calibration as cal
from scripts.prepare_pi_v8_grpo import dump, require, sha

ORIGINAL_PLAN = "b17cfdbbc70ec63f4170174b34074da0298577fca6df4d7dffe0c81b9023e908"
NOTE = "数据字典较短，首次读取时请从第 1 行开始读取。不要在未确认文件结构之前猜测行号。如果读取结果为空，请从文件开头重新读取。"
MODELS = ("step15", "grpo8")
ARMS = ("original", "guided")
TEMPERATURE = 0.6


def variant(row, guided, *, split="train"):
    row = deepcopy(row)
    meta = row["extra_info"]
    truth = row["reward_model"]["ground_truth"]
    payload = json.loads(truth["payload_json"])
    user = row["prompt"][1]
    header, marker, question = user["content"].partition("\n\n任务：")
    require(marker and question and header.splitlines()[-1].startswith("- 数据字典：/workspace/schema_dictionary.md")
            and NOTE not in user["content"] and split in ("train", "validation") and meta["split"] == split
            and meta["task_id"] == truth["task_id"] == payload["task_id"]
            and sha(user["content"]) == meta["instruction_sha256"] == payload["instruction_sha256"]
            and sha(truth["payload_json"]) == truth["payload_sha256"], "input binding drift")
    if guided:
        user["content"] = header + NOTE + marker + question
        payload["instruction_sha256"] = meta["instruction_sha256"] = sha(user["content"])
        truth["payload_json"] = dump(payload)
        truth["payload_sha256"] = sha(truth["payload_json"])
    return row


def prepare(bundle):
    plan, tasks = cal.load_plan(bundle)
    previous = dump(dict(seed=cal.SEED, samples=cal.SAMPLES, models=cal.MODELS, tasks=plan)) + "\n"
    require(len(plan) == 32 and cal.SAMPLES == 8 and sha(previous) == ORIGINAL_PLAN, "not the original 32")
    arms = {}
    for arm in ARMS:
        items, rows = [], {}
        for item in plan:
            tid = item["task_id"]
            row = rows[tid] = variant(tasks[tid], arm == "guided")
            items.append(dict(item, arm=arm, instruction_sha256=row["extra_info"]["instruction_sha256"],
                              payload_sha256=row["reward_model"]["ground_truth"]["payload_sha256"]))
        arms[arm] = (items, rows)
    return arms


def metrics(rows):
    info = cal.summarize(rows)
    info.pop("shadow_penalized")
    groups = {}
    for r in rows:
        groups.setdefault(r["task_id"], []).append(r)
    info.update(failed=len(rows) - info["correct"] - info["unknown"],
                mean_rounds=statistics.mean(r["rounds"] for r in rows),
                mean_calls=statistics.mean(r["calls"] for r in rows),
                mean_seconds=statistics.mean(r["seconds"] for r in rows),
                mean_generation_seconds=statistics.mean(r["generation_seconds"] for r in rows),
                mean_tool_seconds=statistics.mean(r["tool_seconds"] for r in rows),
                wall_seconds=max(r["end"] for r in rows) - min(r["start"] for r in rows),
                first=Counter(r["first"] for r in rows),
                at_limit=sum(r["rounds"] == 12 for r in rows),
                gates=Counter(cal.gate(g, cal.SAMPLES) for g in groups.values()))
    return info


def verify(obj, item, model, sample):
    s, trace = obj["stats"], obj["trace"]
    events = trace["events"]
    t = trace["telemetry"]
    require(all(s[k] == v for k, v in item.items()) and s["model"] == model and s["sample"] == sample
            and s["temperature"] == TEMPERATURE and s["seed"] == cal.sample_seed(item["task_id"], sample)
            and s["judge_state"] in ("PASS", "FAIL", "UNKNOWN")
            and s["success"] == (s["judge_state"] == "PASS") and s["train_mask"] == (s["judge_state"] != "UNKNOWN")
            and s["seconds"] == s["end"] - s["start"] > 0 and 0 < s["prompt_tokens"] <= 4096
            and s["calls"] == len(events) and s["rounds"] == len({e["assistant_turn_index"] for e in events})
            and all(sha(e["response_preview"]) == e["response_sha256"] for e in events), "trajectory mismatch")
    reads = [e for e in events if e["assistant_turn_index"] == 1 and e["name"] == "read"
             and e["arguments"].get("path") == "/workspace/schema_dictionary.md"]
    first = "other"
    if reads and all(e["ok"] and not e["response_preview"] for e in reads):
        first = "empty"
    elif any(e["ok"] and e["response_preview"] for e in reads):
        first = "read"
    return dict(s, first=first, generation_seconds=t["trajectory_generation_seconds"],
                tool_seconds=t["trajectory_tool_seconds"])


def report(arms, output):
    summary = {}
    requests = set()
    for model in MODELS:
        stats = summary[model] = {}
        groups = {}
        for arm, (plan, _) in arms.items():
            folder = output / arm / model
            rows = groups[arm] = {}
            for item in plan:
                for s in range(cal.SAMPLES):
                    tid = item["task_id"]
                    obj = json.loads((folder / f"{tid}-{s}.json").read_bytes())
                    rid = obj["trace"]["request_id"]
                    require(rid and rid not in requests, "reused request")
                    requests.add(rid)
                    rows[tid, s] = verify(obj, item, model, s)
            require(len(rows) == len(list(folder.glob("*.json"))) == 256, "sample count")
            stats[arm] = metrics(list(rows.values()))
        old, new = (groups[k] for k in ARMS)
        require(old.keys() == new.keys(), "incomplete pairs")
        diff = Counter()
        for key in old:
            diff[key[0]] += int(new[key]["success"]) - int(old[key]["success"])
        stats["pairs"] = dict(gain=sum(new[k]["success"] > old[k]["success"] for k in old),
                              loss=sum(new[k]["success"] < old[k]["success"] for k in old),
                              better=sum(v > 0 for v in diff.values()), equal=sum(v == 0 for v in diff.values()),
                              worse=sum(v < 0 for v in diff.values()))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "sample", "report"))
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--tokenizer-path", type=Path)
    args = parser.parse_args()
    args.bundle = args.bundle.resolve()
    arms = prepare(args.bundle)
    text = dump(dict(source_sha256=ORIGINAL_PLAN, seed=cal.SEED, samples=cal.SAMPLES, models=MODELS,
                     temperature=TEMPERATURE, note=NOTE, arms={a: x[0] for a, x in arms.items()})) + "\n"
    path = args.output / "plan.json"
    if args.action == "plan":
        args.output.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(text.encode())
        print("plan", sha(text))
    require(path.read_bytes() == text.encode(), "changed plan")
    if args.action == "sample":
        require(args.model and args.arm and args.model_path and args.tokenizer_path, "missing arguments")
        args.shards, args.shard = 1, 0
        args.output = args.output / args.arm
        asyncio.run(cal.sample_model(args, *arms[args.arm], temperature=TEMPERATURE))
    elif args.action == "report":
        body = json.dumps(report(arms, args.output), ensure_ascii=False, indent=2) + "\n"
        tmp = args.output / "summary.tmp"
        tmp.write_bytes(body.encode())
        tmp.replace(args.output / "summary.json")
        print(body)


if __name__ == "__main__":
    main()
