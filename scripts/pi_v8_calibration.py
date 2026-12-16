"""Paired PI calibration on training prompts only. Never changes model parameters."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import statistics
import sys
import time
from types import SimpleNamespace
from uuid import uuid4

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llin_verl.grpo_group_gate import strict_correctness_group_stats
from llin_verl.pi_v8_reward import CONTRACT, _visible, compute_score, file_digest, sha, tool_rounds, with_round_cost
from scripts.prepare_pi_v8_grpo import SFT_DIGEST, TOOL_NAMES, dump, require

BUCKETS = ("single", "multi", "delta", "percentile")
SEED = 20261214
SAMPLES = 8
MAX_PARALLEL_CALLS = 15
MODELS = ("base", "step15")


def category(goal):
    if goal["op"] == "delta":
        return "delta"
    if goal["op"] != "stats":
        return None
    if any(re.fullmatch("p[0-9]+", m) for m in goal["metrics"]):
        return "percentile"
    return "single" if len(goal["metrics"]) == 1 else "multi"


def select(rows):
    """Stable paired design. Cover all snapshots, plus each available shift."""
    pools = defaultdict(list)
    ids = set()
    for row in rows:
        meta = row["extra_info"]
        tid = meta["task_id"]
        require(meta["split"] == "train" and tid not in ids, "not unique training data")
        ids.add(tid)
        goal = json.loads(row["reward_model"]["ground_truth"]["payload_json"])["goal"]
        bucket = category(goal)
        if bucket:
            pools[bucket, goal["clock"]].append(dict(
                task_id=tid, category=bucket, clock=goal["clock"], environment=meta["environment_id"],
                instruction_sha256=meta["instruction_sha256"]))
    chosen, count, total = [], Counter(), Counter()
    for i in range(8):
        for bucket in BUCKETS:
            clock = ("06:00", "08:00", "12:00")[i] if i < 3 and bucket != "percentile" else "00:00"
            pool = pools[bucket, clock]
            require(pool, f"missing stratum {bucket}/{clock}")
            def priority(x):
                env = x["environment"]
                return count[bucket, env], total[env], sha(f"{SEED}/{x['task_id']}")
            item = min(pool, key=priority)
            pool.remove(item)
            chosen.append(item)
            count[bucket, item["environment"]] += 1
            total[item["environment"]] += 1
    require(len(count) == 20, "each stratum must cover all five snapshots")
    return sorted(chosen, key=lambda x: sha(f"order/{SEED}/{x['task_id']}"))


def load_plan(bundle):
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    require(manifest["contract"] == CONTRACT and manifest["sft"] == SFT_DIGEST, "wrong SFT contract")
    for name in ("train.parquet", "pi_workspace_tools.yaml", "pi_tool_schema.json"):
        require(file_digest(bundle / name) == manifest["files"][name], name)
    for key, files in manifest["environments"].items():
        for name, digest in files.items():
            require(file_digest(bundle / "sandbox/sft" / key / name) == digest, name)
    rows = pq.read_table(bundle / "train.parquet").to_pylist()
    require(len(rows) == 800, "wrong training set")
    plan = select(rows)
    tasks = {row["extra_info"]["task_id"]: row for row in rows}
    for item in plan:
        row = tasks[item["task_id"]]
        require(row["agent_name"] == "pi_agent" and row["data_source"] == CONTRACT
                and row["extra_info"]["tool_selection"] == TOOL_NAMES
                and [m["role"] for m in row["prompt"]] == ["system", "user"]
                and sha(row["prompt"][1]["content"]) == item["instruction_sha256"], "PI input drift")
    return plan, tasks


def sample_seed(tid, sample, turn=0):
    return int(sha(f"{SEED}/{tid}/{sample}/{turn}")[:8], 16) % (2**31 - 1)


def gate(group, size):
    active, metrics = strict_correctness_group_stats(
        [r["task_id"] for r in group], [r["success"] for r in group],
        [r["train_mask"] for r in group], expected_group_size=size)
    if all(active):
        return "mixed"
    if metrics["grpo/skipped_hard_gate_groups"]:
        return "masked"
    return "all_right" if group[0]["success"] else "all_wrong"


def summarize(rows):
    require(rows, "empty experiment")
    correct = [r for r in rows if r["success"]]
    def median(key, records):
        return statistics.median(r[key] for r in records) if records else None
    return dict(n=len(rows), correct=len(correct),
                accuracy=len(correct) / len(rows),
                correct_in_six=sum(r["rounds"] <= 6 for r in correct),
                accuracy_in_six=sum(r["rounds"] <= 6 for r in correct) / len(rows),
                unknown=sum(not r["train_mask"] for r in rows),
                timeouts=sum(r["timeout"] for r in rows),
                median_rounds=median("rounds", rows), median_calls=median("calls", rows),
                median_correct_rounds=median("rounds", correct),
                median_generated_tokens=median("generated_tokens", rows),
                median_seconds=median("seconds", rows),
                shadow_penalized=sum(r["shadow_score"] < 1 for r in correct),
                reasons=dict(Counter(r["judge_reason"] for r in rows)))


def report(plan, records):
    """Compare the same sample budget regrouped into disjoint fours or eights."""
    expected = {(m, p["task_id"], s) for m in MODELS for p in plan for s in range(SAMPLES)}
    groups = defaultdict(list)
    strata = {item["task_id"]: item["category"] for item in plan}
    for row in records:
        key = row["model"], row["task_id"], row["sample"]
        require(key in expected and row["seed"] == sample_seed(*key[1:]), "extra, duplicate or unpaired sample")
        require(row["category"] == strata[key[1]] and row["end"] > row["start"], "bad sample metadata")
        expected.remove(key)
        groups[key[:2]].append(row)
    require(not expected, f"{len(expected)} missing samples")
    result = {}
    for model in MODELS:
        rows = [r for r in records if r["model"] == model]
        seconds = max(r["end"] for r in rows) - min(r["start"] for r in rows)
        info = dict(**summarize(rows), wall_seconds=seconds, by_category={}, by_size={}, by_task={})
        info["correct_per_hour"] = 3600 * info["correct"] / seconds
        info["correct_in_six_per_hour"] = 3600 * info["correct_in_six"] / seconds
        for bucket in BUCKETS:
            info["by_category"][bucket] = summarize([r for r in rows if r["category"] == bucket])
        for size in (4, 8):
            counts = Counter()
            pressure = 0
            for item in plan:
                tid = item["task_id"]
                batch = sorted(groups[model, tid], key=lambda r: r["sample"])
                if size == 8:
                    info["by_task"][tid] = dict(**summarize(batch), gate=gate(batch, size))
                for start in range(0, SAMPLES, size):
                    part = batch[start:start + size]
                    state = gate(part, size)
                    counts[state] += 1
                    if state == "mixed" and len({r["shadow_score"] for r in part if r["success"]}) > 1:
                        pressure += 1
            info["by_size"][size] = dict(counts=counts, mixed_fraction=counts["mixed"] / sum(counts.values()),
                                          effective_samples=counts["mixed"] * size,
                                          mixed_per_hour=3600 * counts["mixed"] / seconds,
                                          differing_correct_rewards=pressure)
        result[model] = info
    deltas = [result["step15"]["by_task"][p["task_id"]]["correct"]
              - result["base"]["by_task"][p["task_id"]]["correct"] for p in plan]
    result["paired"] = dict(step15_better=sum(d > 0 for d in deltas), equal=deltas.count(0),
                            base_better=sum(d < 0 for d in deltas))
    return result


class LocalEngine:
    """In-process vLLM transport. Tool parsing, rendering and execution stay in PI."""

    def __init__(self, model, tokenizer_path):
        from vllm import AsyncEngineArgs, AsyncLLMEngine
        args = AsyncEngineArgs(
            model=model, tokenizer=tokenizer_path, dtype="bfloat16", tensor_parallel_size=4,
            max_model_len=49152, gpu_memory_utilization=0.8,
            max_num_seqs=16, max_num_batched_tokens=8192, enable_chunked_prefill=True,
            enable_prefix_caching=True, enforce_eager=True, load_format="safetensors",
            limit_mm_per_prompt={"image": 0, "video": 0}, seed=SEED)
        self.engine = AsyncLLMEngine.from_engine_args(args)
        self.active = {}

    async def generate(self, request_id, prompt_ids, sampling_params, **kwargs):
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind
        params = SamplingParams(**sampling_params, max_tokens=min(45056, 49152 - len(prompt_ids)),
                                output_kind=RequestOutputKind.FINAL_ONLY, detokenize=False)
        physical = uuid4().hex
        self.active[request_id] = physical
        try:
            async for result in self.engine.generate({"prompt_token_ids": prompt_ids}, params, physical):
                if result.finished:
                    ids = list(result.outputs[0].token_ids)
                    return token_output(ids)
            raise RuntimeError("incomplete generation")
        finally:
            self.active.pop(request_id, None)

    async def abort_request(self, request_id, **kwargs):
        physical = self.active.get(request_id)
        if physical:
            await self.engine.abort(physical)
        return dict(physical_request_count=int(bool(physical)), acknowledged_count=int(bool(physical)))


def token_output(ids):
    return SimpleNamespace(token_ids=ids, num_preempted=None, log_probs=None, extra_fields={},
                           routed_experts=None)


class Candidate:
    def __init__(self, engine, task_id, sample):
        self.engine, self.task_id, self.sample = engine, task_id, sample
        self.lengths = []

    async def generate(self, sampling_params, **kwargs):
        params = dict(sampling_params, seed=sample_seed(self.task_id, self.sample, len(self.lengths)))
        output = await self.engine.generate(sampling_params=params, **kwargs)
        self.lengths.append(len(output.token_ids))
        return output

    async def abort_request(self, *args, **kwargs):
        return await self.engine.abort_request(*args, **kwargs)


@lru_cache(maxsize=1)
def load_tools(bundle):
    from verl.tools.tool_registry import load_all_tools

    tools = load_all_tools(tool_config_path=str(bundle / "pi_workspace_tools.yaml"), function_tool_path=None)
    schema = json.loads((bundle / "pi_tool_schema.json").read_text(encoding="utf-8"))
    require([t.tool_schema.model_dump(exclude_unset=True, exclude_none=True) for t in tools] == schema,
            "PI tool schema drift")
    return tools


def build_loop(bundle, model, tokenizer, engine):
    from omegaconf import OmegaConf
    from verl.experimental.agent_loop.agent_loop import DictConfigWrap, ToolListWrap
    from llin_verl.pi_agent_loop import PiAgentLoop

    tools = load_tools(bundle)
    multi = dict(enable=True, max_user_turns=12, max_assistant_turns=13, max_parallel_calls=MAX_PARALLEL_CALLS,
                 max_tool_response_length=32768, tool_response_truncate_side="middle",
                 format="qwen3_coder", agent_timeout_seconds=900, tokenization_sanity_check_mode="disable")
    rollout = dict(prompt_length=4096, response_length=45056, multi_turn=multi)
    data = dict(continuous_token=dict(enable=True, model_family="qwen35"), return_multi_modal_inputs=False,
                apply_chat_template_kwargs=dict(enable_thinking=True, preserve_thinking=True))
    config = OmegaConf.create(dict(data=data, actor_rollout_ref=dict(
        rollout=rollout, model=dict(path=model, tokenizer_path=tokenizer.name_or_path))))
    return PiAgentLoop(trainer_config=DictConfigWrap(config), data_config=DictConfigWrap(config.data),
                       server_manager=engine, tokenizer=tokenizer, processor=None,
                       dataset_cls=None, tools=ToolListWrap(tools))


async def run_one(loop, row, item, sample, name, *, temperature=1.0):
    start = time.time()
    meta = row["extra_info"]
    tid = item["task_id"]
    params = dict(temperature=temperature, top_p=0.95, top_k=-1, repetition_penalty=1.0)
    output = await loop.run(params, raw_prompt=row["prompt"], extra_info=meta,
                            tools_kwargs=meta["tools_kwargs"])
    info = dict(meta, **output.extra_fields)
    text = loop.tokenizer.decode(output.response_ids, skip_special_tokens=True)
    verdict = await asyncio.to_thread(compute_score, row["data_source"], text,
                                      row["reward_model"]["ground_truth"], info)
    cost = with_round_cost(verdict, info)
    end = time.time()
    stats = dict(**item, model=name, sample=sample, seed=sample_seed(tid, sample), temperature=temperature,
                 start=start, end=end, max_parallel_calls=MAX_PARALLEL_CALLS,
                 seconds=end - start, rounds=tool_rounds(info), calls=info["pi_tool_call_count"],
                 failed_calls=sum(not e["ok"] for e in info["pi_tool_events"]),
                 timeout=info["trajectory_timeout"], prompt_tokens=len(output.prompt_ids),
                 generated_tokens=info["trajectory_generated_tokens_observed"],
                 response_tokens=info["trajectory_response_tokens_observed"],
                 shadow_score=cost["score"], **verdict)
    trace = dict(answer=_visible(text), events=info["pi_tool_events"], request_id=info["request_id"],
                 per_turn_tokens=loop.server_manager.lengths,
                 telemetry={k: v for k, v in info.items() if k.startswith("trajectory_")})
    return stats, trace


async def sample_model(args, plan, tasks, *, samples=SAMPLES, temperature=1.0):
    from transformers import AutoTokenizer
    from llin_verl.pi_workspace_tools import WORKSPACES

    model = str(args.model_path.resolve(strict=True))
    tokenizer_path = str((args.tokenizer_path or args.model_path).resolve(strict=True))
    os.environ.update(PI_AGENT_TOKENIZER_PATH=tokenizer_path, PI_AGENT_SANDBOX_LOWER=str(args.bundle / "sandbox"),
                      PI_AGENT_RUN_TAG="cal-" + uuid4().hex)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    if model != tokenizer_path:
        own = AutoTokenizer.from_pretrained(model, local_files_only=True)
        require(own.get_vocab() == tokenizer.get_vocab() and own.eos_token_id == tokenizer.eos_token_id,
                "incompatible tokenizer")
    engine = LocalEngine(model, tokenizer_path)
    slots = asyncio.Semaphore(16)
    directory = args.output / args.model
    directory.mkdir(parents=True, exist_ok=True)

    async def run(item, sample):
        tid = item["task_id"]
        key = f"{tid}-{sample}"
        dest = directory / (key + ".json")
        if dest.exists():
            old = json.loads(dest.read_text(encoding="utf-8"))["stats"]
            require(old["task_id"] == tid and old["sample"] == sample and old["model"] == args.model
                    and old["seed"] == sample_seed(tid, sample)
                    and old.get("temperature", 1.0) == temperature
                    and old.get("max_parallel_calls", 4) == MAX_PARALLEL_CALLS
                    and all(old.get(k) == v for k, v in item.items()), "mismatched resume")
            return
        async with slots:
            server = Candidate(engine, tid, sample)
            loop = build_loop(args.bundle, model, tokenizer, server)
            stats, trace = await run_one(loop, tasks[tid], item, sample, args.model, temperature=temperature)
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(dump(dict(stats=stats, trace=trace)), encoding="utf-8")
            tmp.replace(dest)
            print(dump(stats), flush=True)

    try:
        targets = plan[args.shard::args.shards]
        await asyncio.gather(*(run(item, sample) for item in targets for sample in range(samples)))
        require(not WORKSPACES._states, "unreleased PI workspace")
    finally:
        engine.engine.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "sample", "report"])
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--tokenizer-path", type=Path)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    args.bundle = args.bundle.resolve()
    plan, tasks = load_plan(args.bundle)
    text = dump(dict(seed=SEED, samples=SAMPLES, models=MODELS, tasks=plan)) + "\n"
    path = args.output / "plan.json"
    if args.action == "plan":
        args.output.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text(text, encoding="utf-8")
        require(path.read_text(encoding="utf-8") == text, "plan drift")
        print(len(plan), "training tasks", len(plan) * len(MODELS) * SAMPLES, "trajectories", sha(text))
        return
    require(path.read_text(encoding="utf-8") == text, "plan drift")
    if args.action == "sample":
        require(args.model and args.model_path and 0 <= args.shard < args.shards <= len(plan), "model/shard")
        asyncio.run(sample_model(args, plan, tasks))
        return
    records = [json.loads(p.read_text(encoding="utf-8"))["stats"]
               for m in MODELS for p in sorted((args.output / m).glob("*.json"))]
    summary = report(plan, records)
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    for model, stats in summary.items():
        print(model, dump({k: v for k, v in stats.items() if k != "by_task"}))


if __name__ == "__main__":
    main()
