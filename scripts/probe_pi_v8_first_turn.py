"""Matched first-turn probe. No tools executed and no generated text persisted."""
import argparse
import asyncio
from collections import Counter
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.pi_v8_calibration import build_loop, load_plan, require, sample_seed, sha, SEED


async def probe(args):
    from transformers import AutoTokenizer
    from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
    from vllm.sampling_params import RequestOutputKind

    plan, tasks = load_plan(args.bundle)
    os.environ.update(PI_AGENT_TOKENIZER_PATH=args.tokenizer, PI_AGENT_SANDBOX_LOWER=str(args.bundle / "sandbox"))
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
        model=args.model, tokenizer=args.tokenizer, dtype="bfloat16", tensor_parallel_size=4,
        max_model_len=49152, gpu_memory_utilization=0.8, max_num_seqs=16,
        max_num_batched_tokens=8192, enable_chunked_prefill=True, enforce_eager=True,
        enable_prefix_caching=args.cache, load_format="safetensors",
        limit_mm_per_prompt={"image": 0, "video": 0}, seed=SEED))
    try:
        loop = build_loop(args.bundle, args.model, tokenizer, None)
        schemas = loop.tool_schemas
        tool_schemas = [t.tool_schema for t in loop.tools.values()]
        inputs = {}
        for item in plan:
            tid = item["task_id"]
            messages = tasks[tid]["prompt"]
            ids = await loop.ct_build_initial_tokens(messages, tools=schemas)
            reference = tokenizer.apply_chat_template(messages, tools=schemas, enable_thinking=True,
                                                       preserve_thinking=True, add_generation_prompt=True,
                                                       tokenize=True, return_dict=False)
            require(ids == reference, "continuous token renderer mismatch")
            inputs[tid] = ids
        print("inputs", len(inputs), sha(json.dumps(inputs)), flush=True)

        async def one(tid, temp, top_k, sample):
            params = SamplingParams(
                temperature=temp, top_k=top_k, top_p=0.95 if temp else 1., max_tokens=256,
                output_kind=RequestOutputKind.FINAL_ONLY, detokenize=False, seed=sample_seed(tid, sample))
            async for output in engine.generate({"prompt_token_ids": inputs[tid]}, params, uuid4().hex):
                if output.finished:
                    result = output.outputs[0]
                    ids = list(result.token_ids)
                    _, calls = await loop.tool_parser.extract_tool_calls(ids, tool_schemas)
                    reads = []
                    for call in calls[:4]:
                        if call.name == "read":
                            try:
                                reads.append(json.loads(call.arguments)["path"])
                            except (ValueError, KeyError, TypeError):
                                pass
                    return dict(task_id=tid, first_tool=calls[0].name if calls else "none",
                                dictionary=any(x in ("schema_dictionary.md", "./schema_dictionary.md",
                                                     "/workspace/schema_dictionary.md") for x in reads),
                                truncated=result.finish_reason == "length", tokens=len(ids),
                                token_sha256=sha(json.dumps(ids)), sample=sample)
            raise RuntimeError("engine stopped before completion")

        variants = (("original", 1., -1), ("greedy", 0., -1), ("cool", 0.6, 20))
        if args.isolate:
            variants = (("temperature_only", 0.6, -1), ("top_k_only", 1., 20))
        for name, temp, top_k in variants:
            rows = []
            jobs = [(t, i) for t in inputs for i in range(2 if temp else 1)]
            for start in range(0, len(jobs), 16):
                rows.extend(await asyncio.gather(*(one(tid, temp, top_k, i) for tid, i in jobs[start:start+16])))
            print(name, len(rows), Counter(r["first_tool"] for r in rows),
                  "dictionary", sum(r["dictionary"] for r in rows),
                  "capped", sum(r["truncated"] for r in rows), flush=True)
            with (args.out / f"{name}.json").open("x", encoding="utf8") as f:
                json.dump(rows, f, ensure_ascii=False)
    finally:
        engine.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--isolate", action="store_true", help="Separate the two changes in cool sampling")
    asyncio.run(probe(parser.parse_args()))
