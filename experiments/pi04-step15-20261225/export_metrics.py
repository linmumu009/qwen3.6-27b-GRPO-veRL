"""Extract PI04 numeric traces and effective configs without dumping prompts or server logs."""
import argparse
import ast
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean

import pyarrow.parquet as pq


def require(ok, where):
    if not ok:
        raise ValueError(where)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def read_config(log):
    lines = []
    for line in log:
        if "(FullyAsyncTaskRunner pid=" not in line:
            continue
        part = re.sub(r'\x1b\[[0-9;]*m', '', line).split(') ',1)[-1].rstrip()
        if not lines and not part.startswith("{'actor_rollout_ref'"):
            continue
        lines.append(part)
        if part.endswith("}}") and len(lines)>500:
            try:
                return ast.literal_eval("\n".join(lines))
            except (SyntaxError,ValueError):
                pass
    raise ValueError(f"no valid config in {len(lines)} lines")


def metrics(log):
    result = defaultdict(dict)
    extra = ["actor/loss", "actor/kl_loss", "actor/kl_coef", "actor/ppo_kl", "actor/pg_clipfrac",
             "actor/perf/max_memory_allocated_gb", "perf/total_num_tokens", "perf/throughput",
             "fully_async/processing_time/avg", "fully_async/processing_time/tp95"]
    for line in log:
        core = re.search(r"\[PI_V8_(BATCH|UPDATE)\] (\d+) ", line)
        stage = re.search(r"\[LLIN_TRAIN_STAGE\] step=(\d+) ", line)
        if core:
            b = int(core[2])
            vals = {key: float(v) for key, v in re.findall(
                r"'((?:actor|training|grpo)/[\w_]+)': (?:np\.float64\()?([-+\d.eE]+)", line)}
        elif stage:
            b = int(stage[1])
            vals = {key: float(v) for key, v in re.findall(r"(\w+_s)=([-+\d.eE]+)", line)}
        elif "training/global_step:" in line:
            data = dict(re.findall(r"([\w/]+):([-+\d.eE]+)", line))
            b = int(float(data["training/global_step"]))
            vals = {key: float(data[key]) for key in extra if key in data}
            vals["training/optimizer_step"] = float(data["training/optimizer_step"])
        else:
            continue
        for k, v in vals.items():
            require(math.isfinite(v) and result[b].get(k, v) == v, (b, k))
            result[b][k] = v
    return result, extra


def verdict(row):
    require(row["judge_state"] in {"PASS", "FAIL", "UNKNOWN"}
            and row["score"] == int(row["judge_state"] == "PASS")
            and re.fullmatch("[a-z0-9_]+", row["judge_reason"]), "unexpected verdict")
    return dict(state=row["judge_state"], reason=row["judge_reason"], strict_score=int(row["score"]),
                timeout=int(row["trajectory_timeout"]))


def training(root, out, batches, extra):
    dataset = pq.read_table(root / "bundle/train.parquet").to_pylist()
    prompts = {r["prompt"][-1]["content"]: r["extra_info"]["task_id"] for r in dataset}
    require(len(prompts) == len(dataset) == 800, "duplicate training prompt")
    raw, groups, timeline = [], [], []
    policy = 0
    seen = set()
    for batch in range(1, 201):
        run = "r3" if batch <= 10 else "r4"
        data = batches[batch]
        rows = list(read_jsonl(root / run / "output/rollouts" / f"{batch}.jsonl"))
        require(len(rows) == 32 and all(r["step"] == batch for r in rows), batch)
        by_input = defaultdict(list)
        for row in rows:
            by_input[row["input"]].append(row)
        require(len(by_input) == 4 and all(len(a) == 8 for a in by_input.values()), batch)
        next_policy = int(data["training/optimizer_step"])
        skipped = int(data["actor/update_skipped_no_strict_mixed"])
        require(next_policy == policy + 1 - skipped, batch)
        common = dict(batch=batch, policy_in=policy, optimizer_step=next_policy, run=run)
        for text, subset in by_input.items():
            match = [tid for prompt, tid in prompts.items() if prompt in text]
            require(len(match) == 1 and match[0] not in seen, (batch, match))
            tid = match[0]
            seen.add(tid)
            active = sum(r["trajectory_active_response_tokens"] > 0 for r in subset)
            for i, row in enumerate(subset):
                require(row["pi_v8_behavior_version"] == policy, (batch, tid, "version"))
                raw.append(dict(**common, task_id=tid, sample=i, **verdict(row),
                                judge_mask=int(row["train_mask"]), generated_tokens=row["pi_v8_generated"],
                                budget_hit=int(row["pi_v8_budget_hit"]),
                                active_tokens=row["trajectory_active_response_tokens"],
                                total_response_tokens=row["trajectory_total_response_tokens"],
                                advantage_mean=row["trajectory_advantage_mean"],
                                return_mean=row["trajectory_return_mean"]))
            states = Counter(r["judge_state"] for r in subset)
            gate = ("mixed" if active else "all_correct" if states["PASS"] == 8
                    else "all_wrong" if states["FAIL"] == 8 else "hard_gate")
            groups.append(dict(**common, task_id=tid, correct=states["PASS"], fail=states["FAIL"],
                               unknown=states["UNKNOWN"], gate=gate, active_samples=active,
                               mean_generated_tokens=mean(r["pi_v8_generated"] for r in subset)))
        gates = Counter(g["gate"] for g in groups[-4:])
        for gate, key in [("mixed", "strict_mixed_groups"), ("all_correct", "skipped_all_correct_groups"),
                          ("all_wrong", "skipped_all_wrong_groups"), ("hard_gate", "skipped_hard_gate_groups")]:
            require(gates[gate] == data[f"grpo/{key}"], (batch, gates, key))
        require(sum(g["active_samples"] for g in groups[-4:]) == data["grpo/effective_samples"], batch)
        counts = Counter(r["judge_state"] for r in rows)
        rec = dict(**common, skipped=skipped, correct=counts["PASS"], fail=counts["FAIL"],
                   unknown=counts["UNKNOWN"], accuracy_pct=counts["PASS"] * 100 / 32,
                   mean_generated_tokens=mean(r["pi_v8_generated"] for r in rows))
        rec.update({k.split("/")[1]: int(v) for k, v in data.items() if k.startswith("grpo/")})
        rec.update({k.replace("/", "_"): data.get(k) for k in ["actor/pg_loss", "actor/grad_norm", "actor/lr", *extra]})
        rec.update({k: v for k, v in data.items() if k.endswith("_s")})
        timeline.append(rec)
        policy = next_policy
    require(len(seen) == 800 and policy == 196, "incomplete training")
    write_csv(out / "training_batches.csv", timeline)
    write_csv(out / "training_groups.csv", groups)
    write_csv(out / "training_samples.csv", raw)
    return timeline

def validation(root, out):
    starts = defaultdict(list)
    for run in ("r3", "r4"):
        for path in (root / run / "output/validation_diagnostics").glob("requests-*.jsonl"):
            for r in read_jsonl(path):
                if r["event"] == "trajectory_start":
                    starts[r["step"]].append(r["ts_ns"])
    index = json.loads((root / "r4/selection/index.json").read_bytes())
    groups = json.loads((root / "r4/output/inputs/validation_groups.json").read_bytes())
    details, summary = [], []
    require([s["step"] for s in index["history"]] == [*range(0, 191, 10), 196], "step gap")
    for state in index["history"]:
        step = state["step"]
        run = "r3" if step <= 10 else "r4"
        path = root / run / f"output/validation/{step}.jsonl"
        require(len(starts[step]) == 400, step)
        elapsed = round((path.stat().st_mtime_ns - min(starts[step])) / 60e9, 2)
        records = list(read_jsonl(path))
        by_task = {r["gts"]["task_id"]: r for r in records}
        require(len(records) == len(by_task) == 400, step)
        for label in ("04", "01"):
            ids = groups[label]
            rows = []
            for tid in sorted(ids):
                r = by_task[tid]
                g = r["gts"]
                require([g["contract"], g["payload_sha256"]] == ids[tid] and r["step"] == step, tid)
                rows.append(dict(step=step, dataset="PI"+label, task_id=tid, **verdict(r),
                                 rounds=r["pi_tool_rounds"], calls=r["pi_tool_calls"],
                                 parallel_rounds=r["pi_parallel_rounds"], failed_calls=r["pi_failed_calls"],
                                 seconds=r["trajectory_execution_seconds"],
                                 generation_s=r["trajectory_generation_seconds"],
                                 tools_s=r["trajectory_tool_seconds"],
                                 observed_tokens=r["trajectory_generated_tokens_observed"],
                                 timeout_active_tokens=r["trajectory_timeout_active_generation_tokens"]))
            details.extend(rows)
            states = Counter(r["state"] for r in rows)
            ratios = [r["calls"] / r["rounds"] for r in rows if r["rounds"]]
            require(len(rows) == 200 and states["PASS"] == state["correct" if label == "04" else "correct01"], step)
            summary.append(dict(step=step, dataset="PI"+label, run=run, n=len(rows), correct=states["PASS"],
                                fail=states["FAIL"], unknown=states["UNKNOWN"], accuracy_pct=states["PASS"]/2,
                                mean_rounds=mean(r["rounds"] for r in rows), tool_tasks=len(ratios),
                                calls_per_round=round(mean(ratios), 5), mean_calls=mean(r["calls"] for r in rows),
                                mean_seconds=round(mean(r["seconds"] for r in rows), 4),
                                timeouts=sum(r["timeout"] for r in rows),
                                mean_observed_tokens=mean(r["observed_tokens"] for r in rows),
                                validation_minutes_both=elapsed))
    write_csv(out / "validation_tasks.csv", details)
    write_csv(out / "validation_steps.csv", summary)
    return index


def main(root, dest):
    metrics_dir = dest / "metrics"
    configs = dest / "configs"
    for folder in [metrics_dir, configs]:
        folder.mkdir(parents=True, exist_ok=True)
    batches = {}
    for name in ("r3", "r4"):
        log = (root / f"{name}.log").read_text(errors="replace").splitlines()
        config = read_config(log)
        require(set(config["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"])
                <= {"HCCL_CONNECT_TIMEOUT", "HCCL_EXEC_TIMEOUT"}, "review environment")
        require(not re.search(r'password|secret|access_key|api_key|private_key|bearer |authorization|credential',
                              str(config), re.I), "review config entries")
        write_json(configs / f"{name}.json", config)
        b, extra = metrics(log)
        require(set(b) == set(range(1, 11) if name == "r3" else range(11, 201)), name)
        batches.update(b)
    timeline = training(root, metrics_dir, batches, extra)
    index = validation(root, metrics_dir)
    files = [root / "bundle" / n for n in ("train.parquet", "validation04.parquet", "validation01.parquet")]
    for run in ("r3", "r4"):
        files += [root / f"{run}.log", *sorted((root / run / "output/inputs").iterdir())]
    metadata = dict(dataset_digest=index["best"]["dataset"], best=index["best"]["step"], final=timeline[-1]["optimizer_step"],
                    changes=sorted(s["step"] for s in index["changes"]),
                    sha256={f.relative_to(root).as_posix(): digest(f) for f in files})
    write_json(configs / "provenance.json", metadata)
    print("Verified", len(timeline), "batches,", len(index["history"]), "evaluations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="run directory with original validation file timestamps")
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    main(args.root, args.dest)
