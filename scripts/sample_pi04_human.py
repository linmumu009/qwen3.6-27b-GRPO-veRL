"""Collect 32 independent PI04 training trajectories per task, with no judge."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import copy
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
import traceback
from types import SimpleNamespace
from uuid import uuid4

TRAIN_SHA = "b6046e9c91bec4503063b53b6f3ac3886f3758d2367723b45c5d26fccdd4d464"
WEIGHTS = "db450f0fbca9315c3bff34efd56da38992cbaee36be32ae496310957f7b1fe7a"
SAMPLES = 32
BUDGET = 4096
MODEL = "/model"


def sampling_options(env):
    temperature = float(env.get("PI04_TEMPERATURE", "0.6"))
    base = int(env.get("PI04_SEED_BASE", "20261229"))
    if not math.isfinite(temperature) or temperature <= 0 or not 0 <= base < 2**31:
        raise ValueError("invalid PI04 sampling parameters")
    return dict(temperature=temperature, top_p=0.95, top_k=-1, repetition_penalty=1.0), base


PARAMS, SEED_BASE = sampling_options(os.environ)
BUNDLE = Path("/bundle")
OUT = Path("/results")
CONFIG = dict(schema="pi04-human-v1", model="Qwen3.6-27B SFT Step 15",
              train_sha256=TRAIN_SHA, weights_digest=WEIGHTS, samples=SAMPLES,
              generation_budget=BUDGET, timeout_seconds=900, max_parallel_calls=15,
              max_user_turns=12, max_assistant_turns=13, sampling=PARAMS,
              logprobs_mode="processed_logprobs", context=49152, preserve_thinking=True)
if SEED_BASE != 20261229:
    CONFIG["seed_base"] = SEED_BASE


def ensure(ok, msg):
    if not ok:
        raise ValueError(msg)


def dump(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def key(tid, sample):
    return f"{tid}-{sample:02d}"


def seed(tid, sample, turn, draw=0):
    # Disjoint blocks for new draws. Transport retries reuse the same seed.
    ensure(re.fullmatch(r"PI04N1000T\d{4}", tid) and 0 <= sample < SAMPLES and 0 <= turn < 13,
           "invalid slot")
    ensure(type(draw) is int and draw >= 0, "invalid draw")
    return SEED_BASE + ((draw * 10000 + int(tid[-4:])) * SAMPLES + sample) * 16 + turn


def tasks(bundle):
    import pyarrow.parquet as pq
    path = bundle / "train.parquet"
    ensure(hashlib.sha256(path.read_bytes()).hexdigest() == TRAIN_SHA, "training file changed")
    rows = pq.read_table(path, columns=["prompt", "extra_info"]).to_pylist()
    result = {}
    for row in rows:
        meta = row["extra_info"]
        tid = meta["task_id"]
        seed(tid, 0, 0)
        eid = "sft/" + tid
        ensure(meta["split"] == "train" and tid not in result and meta["environment_id"] == eid
               and meta["tools_kwargs"] == {n: {"create_kwargs": {"environment_id": eid}}
                                             for n in ("bash", "read", "edit", "write")}
               and [m["role"] for m in row["prompt"]] == ["system", "user"]
               and hashlib.sha256(row["prompt"][1]["content"].encode()).hexdigest()
               == meta["instruction_sha256"], "invalid task binding")
        ensure((bundle / "sandbox" / eid / "logistics.sqlite").is_file(), "missing sandbox")
        result[tid] = row
    ensure(len(result) == 800, "training cardinality")
    return result


def atomic(path, data):
    tmp = path.with_name("." + path.name + "." + uuid4().hex)
    with tmp.open("xb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())
    os.replace(tmp, path)


def save_record(path, value):
    ensure(not path.exists(), "slot already committed")
    atomic(path, gzip.compress(dump(value).encode(), compresslevel=1, mtime=0))


def read_record(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


class Transport:
    """One logical request. Preserve raw actions before continuous-token merging."""

    def __init__(self, engine, tokenizer, tid, sample, draw=0):
        self.draw = draw
        self.engine, self.tokenizer = engine, tokenizer
        self.tid, self.sample = tid, sample
        self.turns = []
        self.active = None

    async def generate(self, request_id, prompt_ids, sampling_params, **kwargs):
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind
        number = len(self.turns)
        ensure(all(sampling_params.get(k) == v for k, v in PARAMS.items()), "sampling override")
        opts = dict(sampling_params, seed=seed(self.tid, self.sample, number, self.draw))
        params = SamplingParams(**opts, logprobs=0, detokenize=False,
                                output_kind=RequestOutputKind.DELTA)
        physical = f"{request_id}-{number}"
        self.active = physical
        ids, lps = [], []
        turn = dict(turn=number + 1, input_ids=list(prompt_ids), params=opts, token_ids=ids,
                    logprobs=lps, tool_calls=[], finish="interrupted", started=time.time())
        self.turns.append(turn)
        try:
            async for chunk in self.engine.generate({"prompt_token_ids": list(prompt_ids)}, params, physical):
                out = chunk.outputs[0]
                batch = list(out.token_ids)
                if batch:
                    ensure(out.logprobs is not None and len(out.logprobs) == len(batch), "missing logprobs")
                    lps.extend(float(lp[t].logprob) for t, lp in zip(batch, out.logprobs))
                    ids.extend(batch)
                if chunk.finished:
                    turn["finish"] = out.finish_reason
                    turn["stop_reason"] = out.stop_reason
                    break
            ensure(turn["finish"] in ("length", "stop") and ids, "incomplete physical request")
            fields = dict(global_steps=0, min_global_steps=0, max_global_steps=0,
                          pi_raw_finish=turn["finish"], pi_interrupted=False)
            return SimpleNamespace(token_ids=ids.copy(), log_probs=lps.copy(), extra_fields=fields,
                                   routed_experts=None, num_preempted=None)
        finally:
            turn["ended"] = time.time()
            self.active = None
            turn["raw_text"] = self.tokenizer.decode(ids, skip_special_tokens=False,
                                                     clean_up_tokenization_spaces=False)

    async def abort_request(self, request_id, **kwargs):
        physical = self.active
        if physical:
            await self.engine.abort(physical)
        return dict(physical_request_count=int(bool(physical)), acknowledged_count=int(bool(physical)),
                    aborted_count=int(bool(physical)),
                    partial_response_tokens=len(self.turns[-1]["token_ids"]) if physical else 0)


def make_factory(tokenizer):
    from omegaconf import OmegaConf
    from verl.experimental.agent_loop.agent_loop import DictConfigWrap, ToolListWrap
    from verl.tools.tool_registry import load_all_tools
    from llin_verl.pi_agent_loop import PiAgentLoop

    class CaptureLoop(PiAgentLoop):
        async def _handle_processing_tools_state(self, agent_data):
            turn = self.server_manager.turns[-1]
            self.call_indices = {id(call): i for i, call in enumerate(agent_data.tool_calls)}
            turn["tool_calls"] = [dict(name=c.name, arguments=c.arguments, dispatched=i < self.max_parallel_calls)
                                  for i, c in enumerate(agent_data.tool_calls)]
            return await super()._handle_processing_tools_state(agent_data)

        async def _call_tool(self, tool_call, tools_kwargs, agent_data):
            call = self.server_manager.turns[-1]["tool_calls"][self.call_indices[id(tool_call)]]
            call["started"] = time.time()
            result = await super()._call_tool(tool_call, tools_kwargs, agent_data)
            call.update(response=result[0].text or "", ended=time.time())
            return result

    tools = load_all_tools(tool_config_path=str(BUNDLE / "pi_workspace_tools.yaml"), function_tool_path=None)
    schema = json.loads((BUNDLE / "pi_tool_schema.json").read_bytes())
    ensure([t.tool_schema.model_dump(exclude_unset=True, exclude_none=True) for t in tools] == schema,
           "PI tool schema changed")
    multi = dict(enable=True, max_user_turns=12, max_assistant_turns=13, max_parallel_calls=15,
                 max_tool_response_length=32768, tool_response_truncate_side="middle",
                 format="qwen3_coder", agent_timeout_seconds=900, pi_v8_generation_budget=BUDGET,
                 tokenization_sanity_check_mode="disable")
    rollout = dict(prompt_length=4096, response_length=45056, multi_turn=multi)
    data = dict(continuous_token=dict(enable=True, model_family="qwen35"), return_multi_modal_inputs=False,
                apply_chat_template_kwargs=dict(enable_thinking=True, preserve_thinking=True))
    config = OmegaConf.create(dict(data=data, actor_rollout_ref=dict(
        rollout=rollout, model=dict(path=MODEL, tokenizer_path=MODEL))))
    def make(server):
        return CaptureLoop(trainer_config=DictConfigWrap(config), data_config=DictConfigWrap(config.data),
                           server_manager=server, tokenizer=tokenizer, processor=None,
                           dataset_cls=None, tools=ToolListWrap(tools))
    return make, schema


def validate(rec, row, sample):
    tid = row["extra_info"]["task_id"]
    ensure(rec["termination"] in ("stopped", "timeout", "turn_limit", "budget")
           and rec["timeout"] == (rec["termination"] == "timeout"), "termination mismatch")
    ensure(rec["task_id"] == tid and rec["sample"] == sample and rec["id"] == key(tid, sample)
           and rec["config"] == CONFIG and rec["prompt"] == row["prompt"]
           and rec["environment_id"] == "sft/" + tid and rec["human_score"] is None, "slot mismatch")
    ids, probs = [], []
    for i, turn in enumerate(rec["turns"]):
        ensure(all(turn["params"].get(k) == v for k, v in PARAMS.items()), "turn sampling mismatch")
        ensure(turn["params"]["seed"] == seed(tid, sample, i, rec.get("draw", 0))
               and turn["turn"] == i + 1
               and len(turn["token_ids"]) == len(turn["logprobs"]) and turn["input_ids"]
               and all(math.isfinite(p) for p in turn["logprobs"]), "raw alignment")
        ids.extend(turn["token_ids"])
        probs.extend(turn["logprobs"])
        for call in turn["tool_calls"]:
            ensure(not call["dispatched"] or "response" in call or rec["timeout"], "missing tool output")
    ensure(len(ids) == rec["generated"] <= BUDGET, "generation count")
    if rec["timeout"]:
        return
    mask = rec["response_mask"]
    ensure(ids and rec["turns"][0]["input_ids"] == rec["prompt_ids"]
           and len(mask) == len(rec["response_ids"]) == len(rec["response_logprobs"])
           and set(mask) <= {0, 1} and sum(mask) == len(ids)
           and [v for v, m in zip(rec["response_ids"], mask) if m] == ids
           and [v for v, m in zip(rec["response_logprobs"], mask) if m] == probs,
           "merged action alignment")
    ensure(all(e.get("workspace_request_id") == rec["request_id"] for e in rec["events"]),
           "cross-request evidence")


async def collect(engine, tokenizer, factory, schema, row, sample, replica, draw=0):
    from llin_verl.pi_workspace_tools import WORKSPACES
    meta = row["extra_info"]
    tid = meta["task_id"]
    server = Transport(engine, tokenizer, tid, sample, draw)
    req = uuid4().hex
    start = time.time()
    try:
        output = await factory(server).run(dict(PARAMS), raw_prompt=copy.deepcopy(row["prompt"]),
            extra_info=copy.deepcopy(meta), tools_kwargs=copy.deepcopy(meta["tools_kwargs"]), __llin_request_id=req)
        info = output.extra_fields
        timeout = bool(info["trajectory_timeout"])
        ensure(timeout or info.get("pi_v8_behavior_valid"), "invalid PI action mask or policy version")
        turns = server.turns
        reason = ("timeout" if timeout else "budget" if info["pi_v8_budget_hit"] else
                  "turn_limit" if len(turns) >= 13 and "<tool_call>" in turns[-1]["raw_text"]
                  else "stopped")
        rec = dict(id=key(tid, sample), task_id=tid, sample=sample, replica=replica, config=CONFIG,
                   prompt=row["prompt"], tools=schema, environment_id=meta["environment_id"],
                   request_id=req, started=start, ended=time.time(), turns=turns,
                   generated=sum(len(t["token_ids"]) for t in turns),
                   prompt_ids=output.prompt_ids, response_ids=output.response_ids,
                   response_mask=output.response_mask, response_logprobs=output.response_logprobs,
                   events=info["pi_tool_events"], wrapper_events=info["pi_runtime_wrapper_events"],
                   telemetry={k: v for k,v in info.items() if k.startswith("trajectory_")},
                   termination=reason, timeout=timeout, human_score=None)
        if draw:
            rec["draw"] = draw
        validate(rec, row, sample)
        return rec
    finally:
        if req in WORKSPACES._states:
            await WORKSPACES.release(req)


def slots(rows, replica):
    import fcntl
    # Prefer consecutive samples of one prompt. Neighbouring replicas can steal
    # unclaimed slots, but never sample a slot currently owned by a live worker.
    order = list(rows)
    for offset in range(4):
        for tid in order[(replica + offset) % 4::4]:
            folder = OUT / "records" / tid
            folder.mkdir(parents=True, exist_ok=True)
            for sample in range(SAMPLES):
                path = folder / f"{sample:02d}.json.gz"
                if path.exists():
                    continue
                lock = (folder / f".{sample:02d}.lock").open("a")
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    lock.close()
                    continue
                if path.exists():
                    lock.close()
                    continue
                yield tid, sample, path, lock


def stage_original(job):
    """Read the immutable source. Copy good records without reserializing them."""
    source, root, item = job
    relative = Path(item["path"])
    data = (source / relative).read_bytes()
    ensure(hashlib.sha256(data).hexdigest() == item["sha256"], "original hash mismatch")
    rec = json.loads(gzip.decompress(data))
    reason = rec["termination"]
    ensure(all(rec[k] == item[k] for k in ("id", "task_id", "sample", "human_score"))
           and rec["config"] == CONFIG and not rec.get("draw") and rec["human_score"] is None
           and reason in ("stopped", "timeout", "turn_limit", "budget")
           and rec["timeout"] == (reason == "timeout"), "unexpected original record")
    if reason != "timeout":
        dest = root / relative if reason == "stopped" else root / "original_limits" / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            ensure(dest.read_bytes() == data, "changed retained record")
        else:
            atomic(dest, data)
    return reason


def prepare_refill(rows, source, root):
    index = (source / "review_index.jsonl").read_bytes()
    digest = hashlib.sha256(index).hexdigest()
    summary = json.loads((source / "summary.json").read_bytes())
    ensure(source.resolve() != root.resolve() and digest == summary["review_sha256"]
           and summary["config"] == CONFIG, "source mismatch")
    items = [json.loads(line) for line in index.splitlines()]
    expected = {(tid, s) for tid in rows for s in range(SAMPLES)}
    ensure(len(items) == len(expected) and {(i["task_id"], i["sample"]) for i in items} == expected,
           "source coverage mismatch")
    for item in items:
        tid, s = item["task_id"], item["sample"]
        ensure(item["path"] == f"records/{tid}/{s:02d}.json.gz" and item["id"] == key(tid, s),
               "source path mismatch")
    plan = root / "refill.json"
    if plan.exists():
        ensure(json.loads(plan.read_bytes())["review_sha256"] == digest, "changed source")
    else:
        ensure(not (root / "attempts").exists() and not (root / "plan.json").exists(),
               "refill needs a dedicated directory")
    with ProcessPoolExecutor(max_workers=8) as pool:
        reasons = list(pool.map(stage_original, ((source, root, i) for i in items), chunksize=32))
    counts = Counter(reasons)
    ensure(counts == summary["counts"], "source count mismatch")
    replace = {item["id"]: reason for item, reason in zip(items, reasons) if reason != "stopped"}
    manifest = dict(review_sha256=digest, counts=counts, replace=replace)
    atomic(plan, (dump(manifest) + "\n").encode())
    print("PI04_REFILL", dump(counts), len(replace), flush=True)


def next_draw(root, tid, sample):
    folder = root / "attempts" / tid / f"{sample:02d}"
    draw = 1
    while (folder / f"{draw}.json.gz").exists():
        draw += 1
    return draw


async def fill_slot(path, tid, sample, generate, refill, done):
    # Keep the per-slot lock across all draws. A truncated draw is evidence,
    # never a committed replacement or an invitation to select by answer.
    draw = next_draw(OUT, tid, sample) if refill else 0
    while True:
        for attempt in range(2):
            try:
                rec = await generate(draw)
                break
            except Exception:
                print("PI04_ERROR", tid, sample, draw, attempt, flush=True)
                traceback.print_exc()
                if attempt:
                    raise
                await asyncio.sleep(2)
        if not refill or rec["termination"] == "stopped":
            await asyncio.to_thread(save_record, path, rec)
            return rec
        folder = OUT / "attempts" / tid / f"{sample:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(save_record, folder / f"{draw}.json.gz", rec)
        done["retry_" + rec["termination"]] += 1
        print("PI04_RETRY", key(tid, sample), draw, rec["termination"], flush=True)
        draw += 1


async def run(replica, concurrency, refill=False):
    from transformers import AutoTokenizer
    from vllm import AsyncEngineArgs, AsyncLLMEngine
    from llin_verl.pi_workspace_tools import WORKSPACES
    rows = tasks(BUNDLE)
    ensure((OUT / "refill.json").exists() == refill, "refill mode mismatch")
    targets = json.loads((OUT / "refill.json").read_bytes())["replace"] if refill else None
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    factory, schema = make_factory(tokenizer)
    args = AsyncEngineArgs(model=MODEL, tokenizer=MODEL, dtype="bfloat16", tensor_parallel_size=4,
        max_model_len=49152, gpu_memory_utilization=0.86, max_num_seqs=concurrency,
        max_num_batched_tokens=8192, enable_prefix_caching=True, enable_chunked_prefill=True,
        load_format="safetensors", enforce_eager=True, limit_mm_per_prompt={"image": 0, "video": 0},
        logprobs_mode=CONFIG["logprobs_mode"], seed=SEED_BASE)
    engine = AsyncLLMEngine.from_engine_args(args)
    jobs = slots(rows, replica)
    done = Counter()
    started = time.time()
    print("PI04_READY", replica, concurrency, started, flush=True)

    async def work():
        for tid, sample, path, lock in jobs:
            with lock:
                ensure(targets is None or key(tid, sample) in targets, "missing original success")
                async def generate(draw):
                    return await collect(engine, tokenizer, factory, schema, rows[tid], sample, replica, draw)
                rec = await fill_slot(path, tid, sample, generate, refill, done)
                n = rec["generated"]
                done.update(records=1, tokens=n, tools=len(rec["events"]))
                done[rec["termination"]] += 1
                if done["records"] <= 5 or done["records"] % 16 == 0:
                    print("PI04_SAVED", key(tid, sample), dump(done), round(time.time() - started, 2), flush=True)
    try:
        await asyncio.gather(*(work() for _ in range(concurrency)))
        ensure(not WORKSPACES._states, "workspace leak")
        print("PI04_DONE", replica, dump(done), flush=True)
    finally:
        engine.shutdown()


def export(rows, root, source=None):
    """Publish a blind review index only after a full, slot-by-slot audit."""
    counts, requests = Counter(), set()
    ensure((root / "refill.json").exists() == (source is not None), "export mode mismatch")
    retries, alternate, replacements = Counter(), [], []
    if source is not None:
        plan = json.loads((root / "refill.json").read_bytes())
        raw = (source / "review_index.jsonl").read_bytes()
        ensure(hashlib.sha256(raw).hexdigest() == plan["review_sha256"], "changed source index")
        originals = {i["id"]: i for i in map(json.loads, raw.splitlines())}
    index = root / "review_index.jsonl"
    tmp = root / (".index-" + uuid4().hex)
    with tmp.open("x", encoding="utf-8") as f:
        for tid, row in rows.items():
            for sample in range(SAMPLES):
                path = root / "records" / tid / f"{sample:02d}.json.gz"
                rec = read_record(path)
                validate(rec, row, sample)
                ensure(rec["request_id"] not in requests, "duplicate request")
                requests.add(rec["request_id"])
                counts[rec["termination"]] += 1
                item = dict(id=rec["id"], task_id=tid, sample=sample, human_score=None,
                            path=path.relative_to(root).as_posix(),
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                if source is not None:
                    uid = rec["id"]
                    before = originals[uid]
                    reason = plan["replace"].get(uid)
                    ensure(rec["termination"] == "stopped", "unfinished slot")
                    if reason is None:
                        ensure(before == item, "original success changed")
                    else:
                        ensure(rec.get("draw", 0) > 0 and before["sha256"] != item["sha256"],
                               "missing replacement")
                        for draw in range(1, rec["draw"]):
                            failed = read_record(root / "attempts" / tid / f"{sample:02d}" / f"{draw}.json.gz")
                            validate(failed, row, sample)
                            ensure(failed["draw"] == draw and failed["termination"] != "stopped",
                                   "invalid retry chain")
                            retries[failed["termination"]] += 1
                        replacements.append(dump(dict(id=uid, original=reason, draw=rec["draw"],
                                                      old_sha256=before["sha256"], new_sha256=item["sha256"])))
                    if reason in ("budget", "turn_limit"):
                        old = dict(before, path="original_limits/" + before["path"])
                        ensure(hashlib.sha256((root / old["path"]).read_bytes()).hexdigest() == old["sha256"],
                               "changed original limit")
                        alternate.append(dump(old))
                    else:
                        alternate.append(dump(item))
                f.write(dump(item) + "\n")
    ensure(len(requests) == len(rows)*SAMPLES == len(list((root/"records").glob("*/*.json.gz"))),
           "coverage mismatch")
    summary = dict(config=CONFIG, tasks=len(rows), records=len(requests), counts=counts,
                   review_sha256=hashlib.sha256(tmp.read_bytes()).hexdigest())
    if source is not None:
        ensure(len(replacements) == len(plan["replace"]) and
               sum(retries.values()) == len(list((root / "attempts").glob("*/*/*.json.gz"))),
               "incomplete refill history")
        alt = ("\n".join(alternate) + "\n").encode()
        atomic(root / "review_index_timeout_only.jsonl", alt)
        atomic(root / "replacements.jsonl", "".join(s + "\n" for s in replacements).encode())
        summary.update(source_review_sha256=plan["review_sha256"], replaced=len(replacements),
                       retries=retries, timeout_only_sha256=hashlib.sha256(alt).hexdigest())
    os.replace(tmp, index)
    atomic(root/"summary.json", (dump(summary)+"\n").encode())
    print(dump(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["sample", "export", "check"])
    parser.add_argument("--refill", action="store_true")
    parser.add_argument("--replica", type=int, choices=range(4), default=0)
    parser.add_argument("--concurrency", type=int, choices=[32, 64, 96, 128], default=128)
    args = parser.parse_args()
    os.umask(0o077)
    plan = OUT / "plan.json"
    if plan.exists():
        ensure(json.loads(plan.read_bytes())["config"] == CONFIG, "cannot mix sampling configurations")
    else:
        ensure(args.action == "check", "check inputs before sampling or exporting")
    source = Path("/original") if args.refill else None
    if args.action == "export":
        export(tasks(BUNDLE), OUT, source)
    elif args.action == "check":
        rows = tasks(BUNDLE)
        if source is not None:
            prepare_refill(rows, source, OUT)
        else:
            ensure(not (OUT / "refill.json").exists(), "refill mode mismatch")
        atomic(OUT / "plan.json", (dump(dict(config=CONFIG, tasks=list(rows))) + "\n").encode())
    else:
        asyncio.run(run(args.replica, args.concurrency, args.refill))
