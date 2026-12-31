"""Prepare run-local guided inputs and validation scheduling for the v8 single-host epoch."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
import sys

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.audit_pi_v8_parallel import EMPTY, classify, kind
from llin_verl.pi_v8_named import NAMED_CONTRACT
from scripts.eval_pi_v8_dictionary import NOTE, variant
from scripts.patch_verl_fully_async_validation_step import patch_rollouter, patch_trainer
from scripts.prepare_pi_v8_grpo import require


def prepare_inputs(bundle, out):
    # The launcher has verified the frozen bundle. Never rewrite it or combine the splits.
    out.mkdir(parents=True, exist_ok=False)
    if any((bundle / f"validation{k}.parquet").is_file() for k in ("04", "06")):
        from scripts.prepare_pi04 import prepare_dual
        return prepare_dual(bundle, out)
    seen = set()
    for split, expected in (("train", 800), ("validation", 200)):
        table = pq.read_table(bundle / f"{split}.parquet")
        require(table.num_rows == expected, f"wrong {split} count")
        rows = table.to_pylist()
        if rows[0]["data_source"] == NAMED_CONTRACT:
            # The named bundle already carries both the dictionary note and the JSON rules.
            require(all(r["data_source"] == NAMED_CONTRACT and r["extra_info"]["split"] == split
                        and r["prompt"][1]["content"].count(NOTE) == 1 for r in rows),
                    "named split or dictionary guidance drift")
        else:
            rows = [variant(row, True, split=split) for row in rows]
        ids = {row["extra_info"]["task_id"] for row in rows}
        require(len(ids) == expected and ids.isdisjoint(seen), "duplicate task or split overlap")
        seen.update(ids)
        path = out / f"{split}.parquet"
        pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)
        require(pq.read_table(path).to_pylist() == rows, "input round trip changed rows")


def scheduled_source(source):
    """Apply only to a private veRL trainer with parameter sync after each actual update."""
    marker = "# PI_V8_EPOCH_VALIDATION"
    if marker in source:
        return source
    # In this build the terminal call still checks the normal modulo, so it
    # misses a final non-multiple. With sync interval one, weights are current.
    start = "        if self.current_param_version % self.config.trainer.test_freq != 0 or self.local_trigger_step > 1:\n"
    end = "            await self._fit_validate()\n        self._fit_save_checkpoint(force=True)"
    header = "    async def _fit_validate(self, val_before_train=False):\n"
    guard = "        if not need_validate and not val_before_train:\n            return\n"
    for anchor in (start, end, header, guard):
        if source.count(anchor) != 1:
            raise RuntimeError(f"unexpected veRL validation code near {anchor!r}")
    left = source.index(start)
    right = source.index(end) + len(end)
    if not left < right or source[left:right].count("await self._fit_update_weights()") != 1:
        raise RuntimeError("unexpected veRL final sync block")
    source = source[:left] + f"""        {marker}
        await self._fit_validate(final=True)
        self._fit_save_checkpoint(force=True)""" + source[right:]
    source = source.replace(header, header.replace("False):", "False, *, final=False):"))
    # A strict-gate skip can revisit the same version on consecutive batches.
    source = source.replace(guard, """        if not (need_validate or val_before_train or final):
            return
        if getattr(self, "_pi_v8_validated_version", None) == self.current_param_version:
            return
        self._pi_v8_validated_version = self.current_param_version
""")
    compile(source, "<v8 validation schedule>", "exec")
    return source


def selection_source(source, change_pp, keep):
    """Both trainer- and rollout-side validation have returned at this point."""
    if not 1 <= change_pp <= 100 or keep < 1:
        raise ValueError("invalid checkpoint selection policy")
    hook = f"""        from llin_verl.pi_v8_checkpoints import after_validation
        after_validation(self, change_pp={change_pp}, keep={keep})

"""
    if hook in source:
        return source
    anchor = "    async def _trainer_side_validate(self):\n"
    if (source.count(anchor) != 1 or "_pi_v8_validated_version" not in source
            or "pi_v8_checkpoints import after_validation" in source):
        raise RuntimeError("unexpected validation hook location or selection policy")
    start = source.index("    async def _fit_validate(")
    body = source[start:source.index(anchor)].rstrip()
    if not body.endswith("self.logger.log(data=val_metrics, step=self.current_param_version)"):
        raise RuntimeError("unexpected validation completion code")
    source = source.replace(anchor, hook + anchor)
    compile(source, "<PI validation selection>", "exec")
    return source


def selection_engine(source):
    """Select checkpoint contents on the worker, where the manager actually lives."""
    hook = "        from llin_verl.pi_v8_checkpoints import selected_contents\n"
    if hook in source:
        return source
    old = """        self.checkpoint_mananager.save_checkpoint(
            local_path=local_path, hdfs_path=hdfs_path, global_step=global_step, max_ckpt_to_keep=max_ckpt_to_keep
        )
"""
    if source.count(old) != 1:
        raise RuntimeError("unexpected Megatron checkpoint writer")
    wrapped = hook + "        with selected_contents(self.checkpoint_mananager, local_path):\n"
    source = source.replace(old, wrapped + "".join("    " + line for line in old.splitlines(True)))
    compile(source, "<PI checkpoint contents>", "exec")
    return source


def resume_engine(source):
    hook = "        from llin_verl.pi_v8_checkpoints import resume_cpu_adam\n"
    if hook in source:
        return source
    old = """        self.checkpoint_mananager.load_checkpoint(
            local_path=local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load
        )
"""
    if source.count(old) != 1:
        raise RuntimeError("unexpected Megatron checkpoint reader")
    wrapped = hook + "        with resume_cpu_adam(self.checkpoint_mananager, local_path):\n"
    source = source.replace(old, wrapped + "".join("    " + line for line in old.splitlines(True)))
    compile(source, "<PI checkpoint reader>", "exec")
    return source


def tiled_actor_sources(engine, forward):
    """Delay the last pipeline stage's FP32 upcast until after slicing by token."""
    marker = "# PI_V8_TILED_LOG_PROBS"
    scale = "        logits.div_(temperature.unsqueeze(dim=-1).to(logits.dtype))\n"
    processor = "            response_attention_mask = None\n            if attention_mask is not None and not loss_mask.is_nested:\n"
    bshd = "        output_orig = model(\n            input_ids=input_ids_bshd,\n"
    pieces = [
        (scale, f"""        {marker}
        if data_format == "bshd" and not (
            calculate_entropy or calculate_sum_pi_squared or distillation_use_topk or distillation_only
        ):
            from llin_verl.pi_v8_logprobs import actor_log_probs
            return {{"log_probs": actor_log_probs(logits, label, temperature, vocab_parallel_log_probs_from_logits)}}
"""),
        (processor, """            logits_processor.pi_bf16_output = not (
                calculate_entropy or calculate_sum_pi_squared or distillation_use_topk or distillation_only
            )
"""),
        (bshd, f"""        {marker}
        if post_process and getattr(logits_processor, "pi_bf16_output", False):
            model_kwargs["fp32_output"] = False
"""),
    ]
    def insert(source, changes):
        applied = marker in source
        for anchor, hook in changes:
            if source.count(anchor) != 1:
                raise RuntimeError("unexpected PI actor log-probability path")
            if applied:
                if source.count(hook + anchor) != 1:
                    raise RuntimeError("incomplete PI actor log-probability patch")
            else:
                source = source.replace(anchor, hook + anchor)
        compile(source, "<PI tiled actor>", "exec")
        return source

    return insert(engine, pieces[:2]), insert(forward, pieces[2:])


def validation_rows(fields, truths):
    """Record PI diagnostics alongside validation answers, outside the reward path."""
    rows = []
    for i, truth in enumerate(truths):
        row = {}
        # Allowlist numeric diagnostics and the join key only. Keep these out of
        # reward_extra_info so validation metrics and selection remain unchanged.
        for key in (
            "request_id", "trajectory_timeout", "trajectory_timeout_seconds",
            "trajectory_execution_seconds", "trajectory_generation_seconds",
            "trajectory_tool_seconds", "trajectory_generation_calls",
            "trajectory_assistant_turns", "trajectory_generated_tokens_observed",
            "trajectory_timeout_partial_response_tokens", "trajectory_timeout_partial_generation_tokens",
            "trajectory_timeout_active_generation_tokens", "trajectory_abort_physical_request_count",
            "trajectory_abort_acknowledged_count", "trajectory_abort_aborted_count",
            "trajectory_abort_completed_before_count", "trajectory_abort_retry_exhausted_count",
            "trajectory_abort_error_count", "trajectory_abort_start_ns", "trajectory_abort_end_ns",
        ):
            if key in fields:
                row[key] = fields[key][i]
        try:
            events = fields["pi_tool_events"][i]
            by_turn = defaultdict(list)
            for event in events:
                by_turn[event["assistant_turn_index"]].append(event)
            turns = [by_turn[t] for t in sorted(by_turn)]
            goal = json.loads(truth["payload_json"])["goal"]
            row.update(
                pi_tool_rounds=len(turns), pi_tool_calls=len(events),
                pi_failed_calls=sum(not e["ok"] for e in events),
                pi_empty_dictionary=sum(
                    e["name"] == "read" and e["ok"] and e["response_sha256"] == EMPTY
                    and e["arguments"].get("path", "").endswith("schema_dictionary.md") for e in events
                ),
                pi_parallel_rounds=sum(len(turn) > 1 for turn in turns),
                pi_query_mode=classify(turns, goal) if kind(goal) in ("dates", "cross") else "not_applicable",
            )
        except (KeyError, IndexError, ValueError, TypeError, AttributeError):
            row["pi_query_mode"] = "unavailable"
        rows.append(row)
    return rows


def validation_source(source):
    """The v8 scorer echoes reward in extra_info. veRL already collected the tensor."""
    marker = "# PI_V8_VALIDATION_SINGLE_REWARD"
    if marker in source:
        return source
    changes = [
        ("        sample_gts = []\n        sample_scores = []\n",
         "        sample_gts = []\n        sample_scores = []\n        pi_rows = []\n"),
        ('''            reward_extra_infos_dict["reward"].extend(scores)
            for key, values in reward_extra_info.items():
''', f'''            {marker}
            from scripts.prepare_pi_v8_epoch import validation_rows
            pi_rows.extend(validation_rows(test_batch.non_tensor_batch, ground_truths))
            reward_extra_infos_dict["reward"].extend(scores)
            for key, values in reward_extra_info.items():
                if key == "reward":
                    continue
'''),
        ('''                reward_extra_infos_dict=reward_extra_infos_dict,
                dump_path=val_data_dir,
''', '''                reward_extra_infos_dict=dict(reward_extra_infos_dict, **{
                    key: [row.get(key) for row in pi_rows] for key in sorted(set().union(*pi_rows))
                }),
                dump_path=val_data_dir,
'''),
    ]
    for old, new in changes:
        if source.count(old) != 1:
            raise RuntimeError(f"unexpected veRL validation aggregation near {old!r}")
        source = source.replace(old, new, 1)
    compile(source, "<v8 validation aggregation>", "exec")
    return source


def synchronous_validation_source(source):
    """Finish the validation JSONL before the trainer can select a checkpoint."""
    marker = "# PI_V8_VALIDATION_SYNC_WRITE"
    start = "        if val_data_dir:\n"
    end = "                dump_path=val_data_dir,\n"
    writer = f"            {marker}\n            self._write_generations(\n"
    step = "                global_steps=self.global_steps,\n"
    if marker in source:
        if source.count(start + writer) != 1 or source.count(end + step) != 1:
            raise RuntimeError("incomplete PI v8 validation writer patch")
        return source
    # Reuse veRL's writer (including file close and error propagation). Ordinary
    # training dumps still go through _dump_generations and its thread pool.
    call = start + "            self._dump_generations(\n"
    if source.count(call) != 1 or source.count(end) != 1 or source.index(call) >= source.index(end):
        raise RuntimeError("unexpected veRL validation writer")
    source = source.replace(call, start + writer, 1).replace(end, end + step, 1)
    compile(source, "<v8 validation writer>", "exec")
    return source


def parent_source(source):
    """Load the actor before the first weight sync, without consuming the old sampler."""
    original = """    async def load_checkpoint(self):
        if self.config.trainer.resume_mode == "disable":
            return 0"""
    replacement = """    async def load_checkpoint(self):
        if self.config.trainer.resume_mode == "disable":
            if self.current_param_version != 0 or self.trigger_parameter_sync_step != 1:
                raise RuntimeError("unexpected PI06 starting state")
            self.actor_rollout_wg.load_checkpoint("/parent/global_step_50/actor", del_local_after_load=False)
            print("[PI06_START] PI04 actor+Adam=50, PI06 policy=0, fresh sampler", flush=True)
            return 0"""
    require(source.count(original) == 1, "unexpected PI06 fresh-start path")
    updated = source.replace(original, replacement)
    compile(updated, "<PI06 parent>", "exec")
    return updated


def check_selection_storage(out, keep, resume=None):
    """Budget for the 27B single-host layout, including temporary replacement files."""
    selection = out / "selection"
    selection.mkdir(parents=True, exist_ok=True)
    index = selection / "index.json"
    reuse = resume is not None and resume.parent == selection / "best"
    if reuse:
        state = json.loads(index.read_text())
        require(selection / state["best"]["path"] == resume and state["keep"] == keep
                and (resume / ".pi-owner").read_text() == state["run"], "wrong best checkpoint owner")
    else:
        require(not index.exists(), "use a fresh selection directory for a new run")
    # A new best must fit alongside its predecessor until the commit point.
    changes = selection / "changes"
    separate = changes.is_dir() and changes.stat().st_dev != selection.stat().st_dev
    if separate:
        require(shutil.disk_usage(changes).free >= (keep + 1) * 52 * 2**30,
                "insufficient reserve for change checkpoints")
    estimate = (1 if reuse else 2) * 460 + (0 if separate else (keep + 1) * 52)
    if os.environ.get("PI06_ADAM_STORE"):
        store = Path(os.environ["PI06_ADAM_STORE"])
        require(not resume and separate and store.is_absolute() and not any(store.iterdir())
                and store.stat().st_dev not in {selection.stat().st_dev, changes.stat().st_dev}
                and selection.stat().st_dev == out.stat().st_dev
                and shutil.disk_usage(store).free >= 355 * 2**30, "PI06 separate Adam storage unavailable")
        # One complete staging/final checkpoint plus at most 140 GiB of the published best.
        estimate = 620
    free = shutil.disk_usage(selection).free // 2**30
    if free < estimate:
        advice = (f"PI checkpoint selection needs about {estimate} GiB, {free} GiB available. "
                  f"Mount a larger volume at {selection} before starting training.")
        require(os.environ.get("PI_SINGLE_HOST") != "1", advice)
        print(f"WARNING: {advice}", file=sys.stderr)
    if selection.stat().st_dev != out.stat().st_dev:
        require(shutil.disk_usage(out).free >= 460 * 2**30,
                f"reserve 460 GiB under {out} for the final checkpoint")


def check_resume(path):
    from llin_verl.pi_v8_checkpoints import verify_checkpoint
    step = path.name.removeprefix("global_step_")
    require(path.is_absolute() and step.isdecimal() and path.name == f"global_step_{int(step)}",
            "use the absolute path of a resumable global_step_N folder")
    verify_checkpoint(path, int(step), full=True)
    if os.environ.get("PI_SINGLE_HOST") == "1" and os.environ.get("PI_V8_LAYOUT"):
        manifest = json.loads((path / "actor/ckpt_contents.json").read_text(encoding="utf-8"))
        require(manifest["world_size"] == int(os.environ["TRAIN_NPUS"]),
                "PI actor world_size differs from TRAIN_NPUS. Use the original actor topology or a fresh HF start.")


def resume_pi04(source, rollouter, checkpoint, out, change_pp):
    """Only reuse a validated policy with the same selection, inputs and replayed cursor."""
    from scripts.recover_pi04 import digest
    from llin_verl.pi_v8_checkpoints import validation_summary

    audit = json.loads((checkpoint / "pi04_resume.json").read_text())
    version, batches = audit["step"], audit["batches"]
    require(type(version) is int and type(batches) is int and 0 < version <= batches < 200
            and checkpoint == out.parent / "selection/best" / f"global_step_{version}"
            and audit["consumed"] == 4 * batches and audit["remaining"] == 800 - 4 * batches
            and audit["seed"] == 20261214 and digest(checkpoint / "data.pt") == audit["cursor_sha256"],
            "PI04 recovery cursor mismatch")
    for name in ("train.parquet", "validation.parquet", "validation_groups.json"):
        require(digest(out / name) == audit["inputs"][name], f"PI04 recovery input changed: {name}")
    state = json.loads((out.parent / "selection/index.json").read_text())
    groups = json.loads((out / "validation_groups.json").read_text())
    result = validation_summary(out.parent / "validation" / f"{version}.jsonl", version, groups=groups)
    require(state["history"][-1] == result and state["change_pp"] == change_pp
            and state["best"]["step"] == version, "cannot reuse unverified validation")
    # This veRL snapshot contains a previous experiment's literal 120/481 offsets.
    # Replace exactly its two load blocks, leaving sampling and optimization alone.
    def replace_block(text, anchor, end, replacement):
        require(text.count(anchor) == 1 and text.count(end, text.index(anchor)) == 1,
                "unrecognized PI resume source")
        left = text.index(anchor)
        right = text.index(end, left)
        require(left < right and '"/resume/global_step_110"' in text[left:right], "unexpected resume block")
        updated = text[:left] + replacement + text[right:]
        compile(updated, "<PI04 resume>", "exec")
        return updated

    source = replace_block(source, "        # PI resume: 120 consumed batches,",
                           "        self.last_ckpt_version = self.current_param_version", f'''
        if global_step_folder != {str(checkpoint)!r} or self.trigger_parameter_sync_step != 1:
            raise ValueError("wrong PI04 resume path or sync interval")
        self.global_steps = {batches}
        self._pi_v8_validated_version = {version}
''')
    feed = replace_block(rollouter.read_text(), "        # PI resume: the next unused group",
                         '        print(f"[FullyAsyncRollouter] Setting global_steps', f'''
        if (global_step_folder != {str(checkpoint)!r} or self.required_samples != 4 or
                self.total_rollout_steps != 800 or self.config.async_training.trigger_parameter_sync_step != 1):
            raise ValueError("wrong PI04 sampler configuration")
        if not os.path.isfile(os.path.join(global_step_folder, "data.pt")):
            raise ValueError("missing PI04 cursor")
        self.global_steps = {4 * batches + 1}
''')
    hook = "            self.train_dataloader.load_state_dict(dataloader_state_dict)"
    require(feed.count(hook) == 1, "unexpected dataloader restore")
    feed = feed.replace(hook, f'''            if dataloader_state_dict["_snapshot"]["_snapshot_step"] != {4*batches}:
                raise ValueError("PI04 dataloader cursor mismatch")
{hook}''')
    compile(feed, "<PI04 dataloader>", "exec")
    rollouter.write_text(feed)
    print(f"[PI04_RESUME] validation reused at {version}, next batch {batches+1}, next group {4*batches+1}")
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trainer", type=Path, required=True)
    parser.add_argument("--change-pp", type=int, default=8)
    parser.add_argument("--keep-changes", type=int, default=3)
    parser.add_argument("--resume-from", type=Path)
    args = parser.parse_args()
    parent = os.environ.get("PI06_PARENT")
    if parent or (args.bundle / "validation06.parquet").exists() or os.environ.get("PI06_ADAM_STORE"):
        require(parent == "/parent/global_step_50" and not args.resume_from and os.getenv("PI_V8_REWARD_PROBE", "0") == "0"
                and (args.bundle / "validation06.parquet").is_file() and os.environ.get("PI06_ADAM_STORE")
                and os.environ.get("PI_V8_LAYOUT") == "shared16" and os.environ.get("PI_SINGLE_HOST") == "1",
                "PI06 requires the shared16 PI04 parent and a fresh run")
        check_resume(Path(parent))
    if args.resume_from:
        check_resume(args.resume_from)
    probe = os.environ.get("PI_V8_REWARD_PROBE") == "1"
    if probe:
        require(not args.resume_from and os.environ["TOTAL_TRAINING_STEPS"] in ("1", "2")
                and os.environ["SAVE_FREQ"] == "-1", "probe must be bounded and checkpoint-free")
    else:
        check_selection_storage(args.out.parent, args.keep_changes, args.resume_from)
    patch_trainer(args.trainer)
    patch_rollouter(args.trainer.with_name("fully_async_rollouter.py"))
    source = scheduled_source(args.trainer.read_text(encoding="utf-8"))
    source = selection_source(source, args.change_pp, args.keep_changes)
    if probe:
        start = source.index("        from llin_verl.pi_v8_checkpoints import after_validation\n")
        stop = source.index("    async def _trainer_side_validate(self):", start)
        source = source[:start] + source[stop:]
        compile(source, "<PI v8 probe>", "exec")
    engine = args.trainer.parents[2] / "workers/engine/megatron/transformer_impl.py"
    writer = selection_engine(engine.read_text(encoding="utf-8"))
    if parent:
        source = parent_source(source)
    if (args.resume_from or parent) and os.environ.get("PI_SINGLE_HOST") == "1":
        writer = resume_engine(writer)
    if os.environ.get("PI_SINGLE_HOST") == "1":
        forward = args.trainer.parents[2] / "models/mcore/model_forward.py"
        writer, model_forward = tiled_actor_sources(writer, forward.read_text(encoding="utf-8"))
        forward.write_text(model_forward, encoding="utf-8")
    base = args.trainer.parents[2] / "trainer/ppo/ray_trainer.py"
    aggregation = synchronous_validation_source(validation_source(base.read_text(encoding="utf-8")))
    prepare_inputs(args.bundle, args.out)
    if args.resume_from and (args.out / "validation_groups.json").exists():
        source = resume_pi04(source, args.trainer.with_name("fully_async_rollouter.py"),
                             args.resume_from, args.out, args.change_pp)
    args.trainer.write_text(source, encoding="utf-8")
    engine.write_text(writer, encoding="utf-8")
    base.write_text(aggregation, encoding="utf-8")
    if probe:
        print(f"PI v8 reward probe, {4 * int(os.environ['TOTAL_TRAINING_STEPS'])} training prompts, "
              f"{os.environ.get('PI_V8_PROBE_VALIDATION', '8')} validation prompts, no checkpoints")
    elif parent:
        print("PI 06 train=800 validation=06:200 selection=06 initial, periodic and final")
    elif (args.out / "validation_groups.json").exists():
        print("PI 04 train=800 validation=04:200+01:200 selection=04 initial, periodic and final")
    else:
        print("PI v8 guided train=800 validation=200, validate initial, periodic and final policy")


if __name__ == "__main__":
    main()
