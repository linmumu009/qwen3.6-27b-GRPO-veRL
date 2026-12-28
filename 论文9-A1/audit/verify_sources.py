"""Verify the paper's redacted inputs against the original local exports.

Run without options for a read-only comparison. --write updates the small
release files and the local-source fingerprint list. Git only reads the
specified revision. No scoring, model execution or SQL. Python 3.10+ and PyArrow (tested with 23.0.0).
"""

import argparse
import csv
import hashlib
import io
import json
import re
import subprocess
import tarfile
from collections import Counter
from itertools import product
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
PROJECT = PAPER.parent
EVIDENCE = PAPER / "evidence"
ARCHIVES = {
    "free_signals": "pi-v8-paper9-a1-archive/free-form-20261228.json",
    "lexemes": "pi-v8-paper9-a1-archive/lexicon21-20261228.json",
    "recorded_inputs": "pi-v8-paper9-a1-archive/task21-20261228.json",
    "named_manifest": "pi-v8-named-20261217/manifest.json",
    "named_train": "pi-v8-named-20261217/train.parquet",
    "archive": "pi-v8-paper9-a1-archive/observed-20261227.json",
    "hs": "pi-v8-sft-efficiency-20261223/train.json",
    "hc": "pi-v8-scorer-c-20261223/train.json",
    "logged": "pi-v8-timeout-learning-20261222/groups.jsonl",
    "group_audit": "pi-v8-timeout-learning-20261222/groups_audit.csv",
    "gate_audit": "pi-v8-timeout-learning-20261222/gate_summary.csv",
    "provenance": "pi-v8-timeout-learning-20261222/report.md",
    "prior_lengths": "pi-v8-timeout-learning-20261222/lengths.jsonl",
    "baseline": "pi-v8-sql-groups-20261222/baseline.json",
    "replay": "pi-v8-sql-groups-20261222/replay.json",
    "checks": "pi-v8-scorer-c-20261223/checks.json",
    "review": "pi-v8-47-fields-20261224/review_47.csv",
    "diagnostics": "pi-v8-47-fields-20261224/checked.json",
    "peers": "pi-v8-47-fields-20261224/peers.json",
    "fields": "pi-v8-47-fields-20261224/summary.json",
    "early": "pi-v8-paired-t06-20261215/reward-replay-20261215.json",
    "early_t06": "pi-v8-paired-t06-20261215/verified-summary.json",
    "early_t10": "pi-v8-paired-calibration-20261214/rescored-20261215.json",
    "early_review": "pi-v8-paired-t06-20261215/diagnosis-summary.json",
    "field_scope": "pi-v8-47-fields-20261224/inputcheck.json",
    "task_manifest": "pi-v8-grpo-20261214/manifest.json",
    "free_plan_train": "pi-v8-grpo-20261214/train.parquet",
    "free_plan_valid": "pi-v8-grpo-20261214/validation.parquet",
    "named_rows": "pi-v8-named-step15-grpo-full-20261217-01/field-audit/step0.jsonl",
    "named_review": "pi-v8-named-step15-grpo-full-20261217-01/field-audit/review200.json",
    "prior_plan": "pi-v8-step8-heldout-20261216-01/plan.json",
    "prior_scores": "pi-v8-step8-heldout-20261216-01/summary.json",
    "prior_checks": "pi-v8-step8-heldout-20261216-01/diagnostics.json",
    "free_manifest": "pi-v8-step15-grpo-full-20261216-01/run.json",
    "free_code": "pi-v8-step15-grpo-full-20261216-01/run-code.tgz",
    "free_rows": "pi-v8-step15-grpo-full-20261216-01/groups065/trajectories-2080.csv",
    "free_groups": "pi-v8-step15-grpo-full-20261216-01/groups065/groups-260.csv",
    "free_margins": "pi-v8-step15-grpo-full-20261216-01/groups065/format-check/group-scenarios.csv",
    "short_metrics": "pi-v8-strict-c-20261223-01/run_metrics.json",
    "short_raw": "pi-v8-strict-c-20261223-01/snapshot.json",
    "short_fields": "pi-v8-pair-audit-20261223/fields.json",
    "short_checks": "pi-v8-pair-audit-20261223/field_check.json",
}
TRAINING = {
    "short_note": "docs/pi-v8-strict-c-20261223.md",
    "named_note": "docs/pi-v8-fields-replay-20261217.md",
    "named_spec": "docs/pi-v8-named-20261217.md",
    "prior_note": "docs/pi-v8-heldout-20261216.md",
    "prior_diagnosis": "docs/pi-v8-heldout-audit-20261216.md",
    "revision_note": "docs/pi-v8-sql-groups-20261222.md",
    "implementation_record": "docs/pi-v8-19q-q17-20261224.md",
    "batch_log": "docs/pi-v8-19q-q19-20261224/updates.csv",
    "loss_record": "docs/pi-v8-19q-q19-20261224.md",
    "late_log": "docs/pi-v8-19q-b08-20261224/updates.csv",
    "late_record": "docs/pi-v8-19q-b08-20261224.md",
}
CODES = {"PASS": "P", "FAIL": "F", "UNKNOWN": "U"}
REASONS = {
    "correct_with_replayed_evidence": "supported",
    "missing_tie_rule": "tie",
    "unsupported_sql": "unrecognized",
    "trajectory_log_or_runtime_incomplete": "incomplete",
    "format_fields": "fields",
    "counterexample": "counterexample",
    "wrong_query_result": "query_result",
    "read_only_refusal": "refusal",
    "format_invalid_json": "invalid_json",
}
FORMS = {"extras", "status", "particle", "shift", "percentile_space",
         "domain_only", "wrong_unit", "missing_metric", "missing_p"}


def require(condition, issue):
    if not condition:
        raise ValueError(issue)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def csv_text(header, rows):
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(header.split(","))
    writer.writerows(rows)
    return output.getvalue()


# Historical revision used for the named-result runs, before changes to timeouts.
REVISION = "327477f1bb6e12c3747ea4f23b40920c15102487"
FREE_REVISION = "55a3c0c090e50f600f3fab8316f26f82965250f4"
CONTROL = {
    "rollout": ("pi_agent_loop", "6e5ceff37d463ac17a796dab723f6454e617014d7c6a14f4eef70bd99c02fa49"),
    "runtime": ("minimal_grounded_reward", "8583e9a89b2177edc1b98adb2b7c65e459b405cff2c36b34830567d7fafba427"),
    "verifier": ("pi_v8_reward", "c87e21be1c37b1634a7c231c628627d97ec784e36e889f293217f60fc72ae79b"),
    "named_literal": ("pi_v8_named", "746abc07bfd5d1354e4fdb41790c92884f5491a8d4de44383f96753fb996e28a"),
    "tie_sql": ("pi_v8_sql", "f9e8782a2343ec1d757264a005041369dabf23c802200a123d593c0a1b99e2b4"),
    "gate": ("grpo_group_gate", "9eb2ff1736f8e73772fb76f69c2769493f4ae8a8a02c2954b8caf72174a3ef63"),
}


def read_sources():
    data, files = {}, []
    sources = {key: "outputs/" + name for key, name in ARCHIVES.items()} | TRAINING
    for key, name in sources.items():
        blob = (PROJECT / name).read_bytes()
        files.append([key, name, len(blob), digest(blob)])
        if key in ("lexemes", "recorded_inputs", "free_signals"):
            require(digest(blob.rstrip(b"\r\n")) == {
                "free_signals": "12ee2aad242e13adb7e32da49f256a198e393e2865ea1352b541262a9db98633",
                "lexemes": "e42a05b8110d19d167e9fbdbbf92a988771c842ad33dbbc84001188aa0c98332",
                "recorded_inputs": "d6adcb163eba30b8089589b1b1a9df966f084abfd1dd96e33a95b09a8d5b45b5",
            }[key], "Archive supplement checksum")
        if key == "archive":
            require(digest(blob.rstrip(b"\r\n")) == "a9a1f78ebe9c60d80091b86adbcb4b321831d9708f814e495e3c846462c8e3ad",
                    "Drift in the private archive projection")
        if key == "named_rows":
            require(digest(blob) == "f3e89411afea6788b683a4978efadbcd26144ae3a2dc16cec2476501cd2c4f07",
                    "Named validation export against archived digest")
        if key == "free_code":
            data[key] = blob
            continue
        if name.endswith(".parquet"):
            import pyarrow.parquet as pq

            manifest = "named_manifest" if key == "named_train" else "task_manifest"
            require(digest(blob) == data[manifest]["files"][Path(name).name],
                    "Reference file digest against archived task manifest")
            data[key] = pq.ParquetFile(io.BytesIO(blob)).read(columns=["reward_model", "prompt"]).to_pylist()
            continue
        text = blob.decode("utf-8-sig")
        if name.endswith((".md", ".py")):
            data[key] = text
        elif name.endswith(".csv"):
            data[key] = list(csv.DictReader(io.StringIO(text)))
        elif key in ("logged", "prior_lengths", "named_rows"):
            data[key] = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            data[key] = json.loads(text)
    free_control = {
        "free_gate_source": CONTROL["gate"],
        "free_reward_source": ("pi_v8_reward", "08be630866fe1c80dc4cf96f5c7793bf4e2bc04312f9beaaa645f0cca8b4d878"),
    }
    for key, (stem, fingerprint) in (CONTROL | free_control).items():
        revision = FREE_REVISION if key in free_control else REVISION
        name = f"{revision}:llin_verl/{stem}.py"
        blob = subprocess.run(["git", "show", name], cwd=PROJECT,
                              check=True, stdout=subprocess.PIPE).stdout
        require(digest(blob) == fingerprint, f"Source revision changed: {stem}")
        files.append([key, name, len(blob), digest(blob)])
        data[key] = blob.decode("utf-8")
    prior_revision = "18b6b65b0feec4140b9fcf82b77cf76037a89678"
    for key, filename, expected in (
        ("prior_audit", "scripts/audit_pi_v8_heldout.py",
         "30ad62bd2184c8f9f4866901361a1ed91b891a28bc9671d8454ee8df1ba01b5f"),
        ("prior_worlds", "llin_verl/pi_v8_sql.py",
         "8886a7efadc8912e3ef61114fa483b0b5bc3eec89cae9cdea30418ef697a25c4"),
    ):
        name = f"{prior_revision}:{filename}"
        blob = subprocess.run(["git", "show", name], cwd=PROJECT,
                              check=True, stdout=subprocess.PIPE).stdout
        require(digest(blob) == expected, f"Earlier diagnostic source changed: {key}")
        files.append([key, name, len(blob), digest(blob)])
        data[key] = blob.decode("utf-8")
    return data, csv_text("source,relative_to_project,bytes,sha256", files)


def control_flow(data):
    """Extract only short static excerpts. No execution or evaluation of the verifier."""
    require('与仓库 `327477f1` 三个文件逐个摘要一致' in data["implementation_record"]
            and '`llin_verl/pi_v8_reward.py`' in data["implementation_record"],
            "Contemporaneous verifier identification")
    require(all(x in data["loss_record"] for x in (
        "对照各段原始", "实际调用 `compute_score`", "PPO 遍历一次",
        "工具回包、系统插入边界及填充为 0", "全部组被屏蔽时跳过优化器",
    )), "Training implementation cross-check")
    require("from llin_verl.minimal_grounded_reward import JudgeState, _runtime_events"
            in data["verifier"], "The verifier's actual runtime helper")
    # Keep line offsets. Strip project-specific prefixes from identifiers.
    keep = {"rollout": (180, 183, 198, 240, 244, 295, 296),
            "runtime": (63, 64, 65, 77, 78),
            "verifier": (149, 151, 183, 184, 185, 195, 206, 211, 267),
            "gate": (63, 64, 65, 74, 75, 76, 77, 78, 88, 139, 145)}
    source = {}
    for key, positions in keep.items():
        lines = data[key].splitlines()
        source[key] = [[i, lines[i-1].strip().replace("pi_", "").replace(
            '"logistics.sqlite"', '"database.sqlite"')] for i in positions]
    fragments = [
        "每批 4 组 × 8 条，每次更新只有一个 32 条的 mini-batch，PPO 遍历一次。",
        "`token-mean` 在这个分母上归一化。关闭奖励 KL 和 actor KL 损失，熵系数 0。",
        "这里每个微批 1 条，先做局部掩码均值，空掩码记 0，再对微批取均值。",
        "优化器另有梯度范数裁剪阈值 1.0", "这一步作用于合并梯度。",
        "r = exp(clamp(logp_actor − logp_rollout, −20, 20))",
        "正优势时，`−A × min(r, 1.2) / N`。", "负优势时，`|A| × min(max(r, 0.8), 3) / N`。",
        "实际 r 未逐位置存档。",
    ]
    require(all(s in data["loss_record"] for s in fragments), "Training record excerpt")
    source["training_notes"] = fragments
    return source


def prior_validation(data):
    """Read the prior split and model summaries. The earlier SQL checker remains text."""
    plan = data["prior_plan"]
    scores = data["prior_scores"]
    checks = data["prior_checks"]
    require(plan["models"] == ["base", "step15", "grpo8"] and plan["samples"] == 1,
            "Earlier evaluation roster")
    train = {r["题号"] for r in data["free_groups"]}
    tasks = plan["tasks"]
    validation = {t["task_id"] for t in tasks}
    categories = Counter(t["category"] for t in tasks)
    require(len(train) == 260 and len(validation) == len(tasks) == 200
            and all(t["split"] == "validation" for t in tasks)
            and all(t.startswith("J1000X") and len(t) == 10 for t in train | validation)
            and not validation & train and categories["audit"] == 20,
            "Earlier archive question IDs and categories")
    require("SFT 第 15 步" in data["prior_note"] and "GRPO 第 8 步" in data["prior_note"]
            and "Qwen3.6-27B" in data["prior_note"]
            and "21 条里有 20 条满足" in data["prior_diagnosis"]
            and "16 组反例" in data["prior_diagnosis"], "Earlier diagnostic documentation")
    code = data["prior_audit"]
    require(all(part in code for part in (
        'uncertain = [r for r in rows if r["state"] == "UNKNOWN"]',
        'if row["category"] == "audit":', 'row["counts_verified"] = count_pair(',
        'audit_pairs=Counter(r.get("evidence") for r in uncertain if r.get("counts_verified"))',
        'for seed in range(sql.WORLDS):', "if a != b and [total, filled] == expected[:2]:",
        "[rows[0][a], rows[0][b]] == target:", "return bool(candidates)",
    )) and "WORLDS = 16" in data["prior_worlds"], "Prior count evidence definition")
    models = {}
    for key in plan["models"]:
        original = scores[key]
        cat = original["by_category"]["audit"]
        summary = checks["by_model"][key]["all"]
        require((original["n"], original["correct"]) == (summary["n"], summary["passed"])
                and original["n"] == len(tasks)
                and {c: v["n"] for c, v in original["by_category"].items()} == categories
                and cat["n"] == categories["audit"] and cat["correct"] == 0
                and cat["n"] == cat["unknown"] + cat["failed"], "Prior grouped evaluation")
        models[key] = {section: {k: info[k] for k in ("n", "correct", "failed", "unknown")}
                       for section, info in (("all", original), ("audit", cat))}
    reasons = checks["by_category"]["audit"]
    require(sum(reasons.values()) == sum(t["audit"]["unknown"] for t in models.values()) == 26
            and reasons == {"OK": 2, "counterexample": 21, "timeout": 2, "wrong_query_result": 1}
            and checks["audit_pairs"] == {"counterexample": 20}, "Separate count diagnostic")
    return {"questions": len(validation), "shared_free_text_ids": len(validation & train),
            "samples_per_question_per_model": plan["samples"], "models": models,
            "audit_unknown_evidence": reasons, "count_pairs_on_unknown": checks["audit_pairs"],
            "count_challenges": 16}


def expected_branches(data, completeness):
    """Bind the two archived rosters to pre-existing, unmodified reference labels."""
    plan = data["task_manifest"]
    require(plan["contract"] == "pi-v8-literal-v1" and plan["counts"] ==
            {"train": data["free_manifest"]["train"], "validation": data["free_manifest"]["validation"]},
            "Task manifest and run sizes")
    index = {}
    for split, name in (("train", "free_plan_train"), ("validation", "free_plan_valid")):
        rows = data[name]
        roster = {}
        for row in rows:
            ground = row["reward_model"]["ground_truth"]
            payload = json.loads(ground["payload_json"])
            prompt = row["prompt"][-1]["content"]
            task = ground["task_id"]
            require(task not in roster and task == payload["task_id"]
                    and ground["contract"] == plan["contract"]
                    and ground["payload_sha256"] == digest(ground["payload_json"].encode("utf-8"))
                    and payload["instruction_sha256"] == digest(prompt.encode("utf-8")),
                    "Stored task identity, original instruction and payload")
            roster[task] = (prompt, payload, ground["payload_sha256"])
        require(len(roster) == plan["counts"][split], "Archive split size")
        index[split] = roster
    training = index["train"]
    validation = index["validation"]
    requests = data["free_margins"]
    history = data["prior_plan"]["tasks"]
    require(all(r["题面"] in training[r["题号"]][0] for r in requests)
            and {r["题号"] for r in requests if training[r["题号"]][1]["goal"]["op"] == "audit"}
            == {r["题号"] for _, r in completeness}, "Training roster and category")
    require(all(validation[r["task_id"]][2] == r["payload_sha256"]
                and (validation[r["task_id"]][1]["goal"]["op"] == "audit") == (r["category"] == "audit")
                for r in history), "Evaluation roster and archived payload fingerprints")
    # Expose only branch indicators. Never release task IDs, counts or database records.
    out = {}
    for name, records in (
        ("train", [training[r["题号"]][1] for _, r in completeness]),
        ("validation", [validation[r["task_id"]][1] for r in history if r["category"] == "audit"]),
    ):
        out[name] = []
        for task in records:
            total, filled, status = task["expected"]
            require(total > filled and status == "缺数据", "Reference arm of the conditional request")
            out[name].append([int(total > filled), int(status == "缺数据")])
    require(len(out["train"]) == 29 and len(out["validation"]) == 20, "Coverage of the two rosters")
    code = data["free_reward_source"].splitlines()
    require('if op == "audit":' in code[113] and 'if expected[2] == "缺数据":' in code[114]
            and "not MISSING.search(text)" in code[115] and "expected = expected[:2]" in code[117]
            and "len(numbers) == len(expected)" in code[142] and "equal(n, v, exact=True)" in code[142]
            and "final = answer_matches(text, goal, expected)" in code[222]
            and 'return _result("FAIL", "incorrect_answer")' in code[236]
            and 'return _result("UNKNOWN", "ambiguous_presentation")' in code[240],
            "An assertion of missingness alone does not pass the historical answer check")
    return {"columns": ["total_gt_filled", "missing_required"], **out}


def matched_contracts(data):
    """Join the older free-text roster to a named-field archive and its existing review."""
    free = {t["reward_model"]["ground_truth"]["task_id"]: t for t in data["free_plan_valid"]}
    family = {t["task_id"]: t["category"] for t in data["prior_plan"]["tasks"]}
    archive, review = data["named_rows"], data["named_review"]
    require(len(archive) == len(review) == len(free) == len(family) == 200
            and {r["id"] for r in review} == set(family) == set(free), "Full matched task roster")
    require("SFT Step 15 初始化后、首次 GRPO 参数更新前" in data["named_note"]
            and "规则开发参考了本批验证集的错误" in data["named_note"]
            and "f3e89411afea6788b683a4978efadbcd26144ae3a2dc16cec2476501cd2c4f07" in data["named_note"]
            and "历史 `pi-v8-literal-v1`" in data["named_spec"], "Historical protocol documentation")
    states = []
    fields = {}
    for line, (raw, r) in enumerate(zip(archive, review), 1):
        key = r["id"]
        prior = free[key]
        literal = json.loads(prior["reward_model"]["ground_truth"]["payload_json"])
        ground = raw["gts"]
        named = json.loads(ground["payload_json"])
        require(raw["reward_contract"] == ground["contract"] == "pi-v8-named-v1"
                and raw["step"] == 0 and ground["task_id"] == named["task_id"] == key
                and ground["payload_sha256"] == digest(ground["payload_json"].encode("utf-8"))
                and r["question"] and r["question"] in prior["prompt"][-1]["content"]
                and r["question"] in raw["input"]
                and all(named[k] == literal[k] for k in ("goal", "expected", "task_id", "environment_id"))
                and named["instruction_sha256"] != literal["instruction_sha256"],
                "Match task content and verify the instructions changed")
        old_files, new_files = literal["files"], named["files"]
        require(all(old_files[k] == new_files[k] for k in ("documents/班次日报规范.md", "logistics.sqlite"))
                and old_files["schema_dictionary.md"] != new_files["schema_dictionary.md"],
                "Matched database and shift document, changed dictionary")
        require(r["line"] == line and raw["score"] == r["old_score"] == (raw["judge_state"] == "PASS")
                and raw["judge_reason"] == r["old_reason"] and r["score"] == (r["judge_state"] == "PASS"),
                "Old and reviewed fields against original named sample")
        before, after = CODES[raw["judge_state"]], CODES[r["judge_state"]]
        states.append([family[key], before, after, raw["judge_reason"], r["judge_reason"]])
        if raw["judge_reason"] != "format_fields":
            require(before == after and r["judge_reason"] == raw["judge_reason"],
                    "Only recorded field failures change")
            continue
        binding = r["bindings"]
        got = r["delivered"]["result"]
        wanted = r["expected"]["result"]
        surplus = list(r["extra"])
        require(r["core_match"] is True and r["delivered"]["status"] == r["expected"]["status"]
                and set(binding) == set(got) - set(surplus) and set(surplus) == set(got) - set(binding)
                and len(binding) == len(wanted) and set(binding.values()) == set(wanted)
                and all(got[k] == wanted[v] for k, v in binding.items())
                and r["category"] == ("附加字段" if surplus else "仅字段名"),
                "Stored binding is one-to-one and the archived requested values agree")
        keys = list(binding) + list(binding.values()) + surplus
        require(all(k and len(k) < 50 and all("一" <= c <= "鿿" or c.isdigit() or c == "·" for c in k)
                    for k in keys), "Public key fragments")
        fields[str(line)] = {"keys": binding, "extra_keys": surplus, "status_and_values_match": True,
                             "check": r["proof"]}
    require(len(fields) == 69, "Named field failure subset")
    totals = {}
    for model in data["prior_plan"]["models"]:
        panel = data["prior_scores"][model]
        totals[model] = {c: [row[s] for s in ("correct", "failed", "unknown")]
                         for c, row in panel["by_category"].items()}
        require([sum(col) for col in zip(*totals[model].values())] ==
                [panel[k] for k in ("correct", "failed", "unknown")], "Earlier category margins")
    return {"literal_counts_PFU": totals,
            "columns": ["category", "initial", "review", "initial_reason", "review_reason"],
            "named": states, "field_details": fields}


def free_gate(data):
    """Trace the early training entry point and skip branch without running the code."""
    record = data["free_manifest"]
    require(record["git_revision"] == FREE_REVISION and record["prompts_per_batch"] == 4
            and record["rollouts_per_prompt"] == 8
            and record["entrypoint"].endswith("run_pi_v8_grpo_single_host.sh --full"),
            "Training entry point for the free-text interval")
    blob = data["free_code"]
    require(digest(blob) == "00a3080318ea475512b9c5253790a6a0f28266a0a911220be109dac739e52665",
            "Check archived launch and optimization sources")
    sources = {}
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as archive:
        # Only these three scripts are read in memory. Never extract members to disk.
        for name in ("run_pi_v8_grpo_single_host.sh", "run_pi_v8_grpo.sh",
                     "patch_verl_grpo_strict_variance_gate.py"):
            item = archive.getmember("scripts/" + name)
            require(item.isfile() and item.size < 30000, "Unexpected script member")
            sources[name] = archive.extractfile(item).read().decode("utf8").splitlines()
    entry, launch, patch = sources.values()
    require("exec bash scripts/run_pi_v8_grpo.sh" in entry[39] and
            "patch_verl_grpo_strict_variance_gate.py" in launch[55]
            and "ray_trainer.py" in launch[56] and "fully_async_trainer.py" in launch[57],
            "Archived control flow")
    gate = data["free_gate_source"].splitlines()
    require(data["free_gate_source"] == data["gate"], "Gate source comparison between revisions")
    require("apply_strict_correctness_group_gate" in patch[215]
            and "apply_strict_correctness_group_gate(batch)" in patch[226]
            and "_fit_update_actor" in patch[241]
            and "strict_group_should_update_actor" in gate[169]
            and 'metrics["grpo/strict_mixed_groups"] > 0' in gate[170]
            and 'if batch.meta_info.get("strict_group_should_update_actor") is False:' in patch[247]
            and 'metrics["actor/update_skipped_no_strict_mixed"] = 1.0' in patch[250]
            and "self.strict_optimizer_steps)" in patch[252]
            and patch[253].strip() == "return batch"
            and "self.strict_optimizer_steps += 1" in patch[268], "Early gate and actor branch")
    return {
        "prompts": record["prompts_per_batch"],
        "answers": record["rollouts_per_prompt"],
        "gate_source": [[i, gate[i-1].strip()] for i in (90, 170, 171, 172)],
        "trainer_patch": [[i, patch[i-1].strip()] for i in (227, 242, 248, 251, 252, 253, 254, 269)],
    }


def rule_notes(data):
    """Extract statements of the historical acceptance criterion, never apply it."""
    lines = data["revision_note"].splitlines()
    rule = ("旧规则把按日期展示完整明细也当成只取第一名的排名。"
            "具名版允许完整升序日期明细作为证据，要求日期、未舍入逐日指标、并列取最早日期在原库和全部反例中都一致。"
            "截断、倒序、漏日、提前舍入以及只取首名却缺并列规则的查询继续拒绝。")
    counts = "另有 14 条原判缺并列规则的样本改为通过，全部满足完整日期明细规则。"
    require(rule in lines[41] and counts in lines[53], "Original tie-handling note")
    return {"date_order": rule, "recorded_ties": counts}


def group_map(run):
    rows = run["C"]
    grouped = {(g["step"], g["g"]): g for g in rows}
    require(len(rows) == 256 and set(grouped) == set(product(range(121, 185), range(1, 5))),
            "Check batch and group coverage")
    for key in ["k", "task"]:
        require(len({g[key] for g in rows}) == 256, "Repeated input or task digest")
    return grouped


def verdicts(data):
    hs, hc = group_map(data["hs"]), group_map(data["hc"])
    review = {v["轨迹"]: v for v in data["review"]}
    diagnostics = {v["id"]: v for v in data["diagnostics"]}
    require(len(review) == len(data["review"]) == len(diagnostics) == 47
            and review.keys() == diagnostics.keys(), "Field review coverage")
    eligible_review, decisions, fields = set(), [], []
    entered, exited, reasons = [], [], Counter()
    for number, key in enumerate(sorted(hs), 1):
        old, new = hs[key], hc[key]
        require(all(old[k] == new[k] for k in ("task", "kind", "k")), "Prompt alignment")
        left, right = old["rows"], new["rows"]
        require(len(left) == len(right) == 8, "Missing response")
        active_h = {x[0] for x in left} == {"PASS", "FAIL"}
        active_s = {x[1] for x in left} == {"PASS", "FAIL"}
        active_c = {x[1] for x in right} == {"PASS", "FAIL"}
        if active_h != active_s:
            (entered if active_s else exited).append(list(key))
        if active_c and all(r[9] == "format_fields" for r in right if r[1] == "FAIL"):
            for i, r in enumerate(right, 1):
                if r[1] == "FAIL":
                    eligible_review.add(f"{key[0]}/{key[1]}/{i}")

        for i, (x, y) in enumerate(zip(left, right, strict=True), 1):
            require(len(x) == len(y) == 13 and x[0] == y[0] and x[2:9] == y[2:9]
                    and x[10:] == y[10:], "Mismatch in the invariant response fields")
            require(isinstance(x[2], int) and x[2] >= 0 and active_h == (x[2] > 0),
                    "Gate disagrees with logged active-token indicator")
            h, s, c = CODES[x[0]], CODES[x[1]], CODES[y[1]]
            if h != s:
                reasons[x[12] + "->" + x[9]] += 1
            if s != c:
                require(data["checks"]["t" + str(key[0])]["new"] == [y[1], y[9]],
                        "Boundary check disagrees with C")
            record = f"{key[0]}/{key[1]}/{i}"
            a = c
            if record in review:
                v, z = review[record], diagnostics[record]
                require(c == "F" and y[9] == "format_fields" and z["form"] in FORMS,
                        "Unexpected review source or field category")
                require(z["active"] == int(v["原有效动作数"]) == x[2] and z["sql"] == v["原SQL核验"]
                        and z["line"] == int(v["文件行号"]), "Field reviewer and replay disagree")
                require(z["content"] in {"PASS", "no_binding"}
                        and (z["content"] == "PASS") == (v["目标内容"] == "通过")
                        and z["sql"] in {"PASS", "counterexample", "wrong_query_result"},
                        "Unrecognized field diagnostic")
                require(v["建议"] in {"改判通过", "保留失败"}, "Review decision missing")
                suggested = int(v["建议"] == "改判通过")
                if suggested and z["sql"] == "PASS":
                    a = "P"
                fields.append([number, i, z["form"], int(z["content"] == "PASS"),
                               z["sql"], suggested, z["active"]])
            category = old["kind"][0]
            require(category in {"percentile", "multi", "single", "delta", "audit", "winner",
                                 "top_day", "write"}, "Unknown question family")
            decisions.append([number, i, h, s, c, a, int(x[2] > 0),
                              *(REASONS.get(reason, "other") for reason in (x[12], x[9], y[9])),
                              category])

    require(set(review) == eligible_review, "The review missed a selected record")
    require(reasons == data["replay"]["changes"], "SQL change reasons disagree")
    require(entered == data["replay"]["recovered"] and
            exited == [r[:2] for r in data["replay"]["lost"]], "SQL membership mismatch")
    return decisions, fields


def historical_segments(data):
    """Export just the three sets of original gate records, using surrogate prompt numbers."""
    groups = {(x["run"], int(x["nominal_batch"]), int(x["prompt_index"])): x
              for x in data["group_audit"]}
    margins = {x["segment"]: x for x in data["gate_audit"]}
    require(len(groups) == len(data["group_audit"]) == 824, "Grouped archive")
    spans = {"A": (1, 65), "B": (56, 132), "C": (121, 184)}
    require(len(data["logged"]) == sum(b-a+1 for a, b in spans.values()), "Segment size")
    require(all(x in data["provenance"] for x in (
        "pi-v8-fields-step15-grpo-full-20261217-01", "pi-v8-fields-step15-grpo-resume50-20261218-01",
        "pi-v8-fields-step15-grpo-resume110-20261221-01")), "Restart lineage")
    # This pre-budget implementation returns U before field and evidence checks.
    require('if timed_out or runtime_error or not log_present:' in data["runtime"]
            and 'StateDecision(JudgeState.UNKNOWN, "trajectory_log_or_runtime_incomplete")'
            in data["runtime"], "Incompleteness rule in the historical runtime helper")
    rows, ids, total = [], {}, Counter()
    for tag, (start, end) in spans.items():
        batches = sorted([b for b in data["logged"] if b["tag"] == tag], key=lambda b: b["n"])
        require([b["n"] for b in batches] == list(range(start, end+1)), "Historical batch span")
        counts = Counter()
        for relative, batch in enumerate(batches, 1):
            require(len(batch["groups"]) == 4, "Number of original prompts")
            gate = Counter(total_groups=4)
            for position, (key, items) in enumerate(batch["groups"].items(), 1):
                prompt = ids.setdefault(key, len(ids) + 1)
                require(len(items) == 8 and all(len(r) == 10 for r in items), "Segment slots")
                passed, failed, unresolved = (sum(r[0] == decision for r in items)
                                               for decision in ("PASS", "FAIL", "UNKNOWN"))
                empty = sum(not r[5] for r in items)
                active = {r[0] for r in items} == {"PASS", "FAIL"}
                g = groups[tag, batch["n"], position]
                require((passed, failed, empty, unresolved-empty, 8*active) ==
                        tuple(int(g[k]) for k in ("pass", "fail", "empty_incomplete",
                                                  "other_unknown", "active_now")),
                        "Slot counts disagree with pre-existing group file")
                counts.update(groups=1, active_groups=int(active), empty_samples=empty,
                              empty_groups=int(empty > 0))
                gate["effective_samples" if active else "skipped_samples"] += 8
                if unresolved:
                    gate["skipped_hard_gate_groups"] += 1
                elif active:
                    gate["strict_mixed_groups"] += 1
                else:
                    gate["skipped_uniform_groups"] += 1
                    gate["skipped_all_correct_groups" if passed else "skipped_all_wrong_groups"] += 1
                for slot, r in enumerate(items, 1):
                    require(r[2] == (r[0] != "UNKNOWN") and r[3] == r[4] == (r[0] == "PASS")
                            and r[8] == r[9] and (r[7] > 0) == (r[8] != 0) == active,
                            "Historical gate, per-slot reward and advantage")
                    require(r[5] in (0, 1) and bool(r[5]) == (r[6] > 0)
                            and type(r[6]) is int and type(r[7]) is int and r[6] >= r[7] >= 0,
                            "Output flag, length and active count")
                    incomplete = int(r[1] == "trajectory_log_or_runtime_incomplete")
                    require(incomplete == 1-r[5] and (not incomplete or r[0] == "UNKNOWN"),
                            "Absent output did not block the group")
                    rows.append([tag, relative, position, slot, prompt, r[5], r[6], CODES[r[0]],
                                 incomplete, r[7], repr(r[8])])
            require(gate == Counter(batch["gate"]), "Training gate crosswalk")
            counts["updates"] += int(gate["effective_samples"] > 0)
        require(all(int(margins[tag][k]) == v for k, v in counts.items()), "Per-segment totals")
        total.update(counts)
    require(all(int(margins["ABC"][k]) == v for k, v in total.items()), "All-segment totals")
    require(len(rows) == 6592 and len(ids) == 736, "Coverage and number of prompt codes")
    return csv_text("segment,batch,position,slot,prompt_code,output_present,total_positions,"
                    "verdict,incomplete,active_positions,advantage_mean", rows)


def historical(data):
    """Crosswalk the separate pre-revision training export by batch and prompt digest."""
    records = [b for b in data["logged"] if b["tag"] == "C"]
    batches = {b["n"]: b for b in records}
    require(len(records) == 64 and set(batches) == set(range(121, 185)), "Historical batch list")
    prior = dict(data["prior_lengths"])
    require(len(data["prior_lengths"]) == 64 and prior.keys() == batches.keys(), "Earlier counts")
    hs = group_map(data["hs"])
    rows = []
    for step, batch in sorted(batches.items()):
        require(list(batch["groups"]) == [hs[step, j]["k"] for j in range(1, 5)],
                "Historical prompt list")
        require(prior[step].keys() == batch["groups"].keys(), "Earlier prompt alignment")
        gate = batch["gate"]
        count = Counter()
        for j in range(1, 5):
            g = hs[step, j]
            recorded = batch["groups"][g["k"]]
            require(len(recorded) == 8, "Historical group size")
            old_counts = prior[step][g["k"]]
            require(len(old_counts) == 8, "Earlier group size")
            labels = {r[0] for r in recorded}
            category = ("skipped_hard_gate_groups" if "UNKNOWN" in labels else
                        "strict_mixed_groups" if len(labels) == 2 else
                        "skipped_all_correct_groups" if "PASS" in labels else "skipped_all_wrong_groups")
            count[category] += 1
            for slot, (r, other) in enumerate(zip(recorded, g["rows"], strict=True), 1):
                earlier = old_counts[slot-1]
                require(len(earlier) == 5 and earlier[:2] == [r[7], r[0]]
                        and type(earlier[2]) is int and 0 <= earlier[2] <= r[6]
                        and bool(earlier[2]) == bool(r[5]), "Earlier length record alignment")
                require(len(r) == 10 and (r[0], r[1], r[7]) == (other[0], other[12], other[2]),
                        "Historical verdict, reason or active count mismatch")
                require(r[2] == (r[0] != "UNKNOWN") and r[3] == r[4] == (r[0] == "PASS"),
                        "Logged trainability, success or outcome mismatch")
                require((r[7] > 0) == (r[8] != 0) and r[8] == r[9],
                        "Logged active positions, mean advantage and return disagree")
                require(r[5] in (0, 1) and r[6] >= r[7] >= 0
                        and bool(r[5]) == (r[6] > 0) == (r[1] != "trajectory_log_or_runtime_incomplete"),
                        "Output flag, total positions or incomplete-record reason mismatch")
                require(type(r[6]) is int and type(other[3]) is int and 0 <= other[3] <= r[6]
                        and bool(other[3]) == bool(r[5]), "Archived length or response flag mismatch")
                group = 4 * (step - 121) + j
                rows.append([group, slot, CODES[r[0]], int(r[2]), int(r[4]), r[7], repr(r[8]),
                             int(r[5]), int(r[6] > 0), r[6], other[3], earlier[2]])
        count["total_groups"] = 4
        count["skipped_uniform_groups"] = count["skipped_all_correct_groups"] + count["skipped_all_wrong_groups"]
        count["effective_samples"] = 8 * count["strict_mixed_groups"]
        count["skipped_samples"] = 32 - count["effective_samples"]
        require(count == Counter(gate) and gate["skipped_bad_group_size_groups"] == 0
                and gate["skipped_stale_policy_groups"] == 0, "Historical gate disagreement")
    return csv_text("group,slot,verdict,trainable,reward,active_positions,advantage_mean,"
                    "output_present,total_positions_positive,total_positions,recoded_positions,"
                    "earlier_estimate", rows)


def free_form(data):
    """Read existing scenario totals. No new decision is assigned to any response."""
    def group_key(row):
        return int(row["批次"]), row["题号"]

    tasks = {"含百分位": "percentile", "多指标": "multi", "缺数据判断": "audit",
             "只读库修改请求": "write", "跨环节排名": "winner", "两日差值": "delta",
             "单指标": "single", "日期排名": "top_day"}
    original = {group_key(r): r for r in data["free_groups"]}
    margins = {group_key(r): r for r in data["free_margins"]}
    linked = {}
    for record in data["free_rows"]:
        linked.setdefault(group_key(record), []).append(record)
    require(len(data["free_groups"]) == len(data["free_margins"]) == len(margins) == 260 and
            len({key[1] for key in margins}) == 260 and linked.keys() == original.keys() == margins.keys(),
            "Free-form prompt crosswalk")
    require(Counter(b for b, _ in margins) == Counter({b: 4 for b in range(1, 66)}),
            "Free-form batch coverage")
    require(len(data["free_rows"]) == 2080 and
            {(int(r["批次"]), int(r["批内原文件行号"])) for r in data["free_rows"]}
            == set(product(range(1, 66), range(1, 33))), "Free-form original row numbers")
    rows = []
    for i, (key, scenario) in enumerate(margins.items(), 1):
        require(key[0] == (i - 1) // 4 + 1, "Free-form batch boundary")
        raw = original[key]
        trajectories = sorted(linked[key], key=lambda r: int(r["批内原文件行号"]))
        require(len(trajectories) == 8 and raw["题面"] == scenario["题面"] and
                all(r["题型"] == raw["题型"] == scenario["题型"] for r in trajectories),
                "Free-form prompt metadata")
        labels = "".join(CODES[r["原始判分"]] for r in trajectories)
        signs = Counter(r["组内优势"] for r in trajectories)
        active = set(labels) == set("PF")
        require(all(r["组内优势"] == ({"P": "正", "F": "负"}.get(x) if active else "零")
                    for x, r in zip(labels, trajectories, strict=True)), "Free-form historical signs")
        require((signs["正"], signs["负"]) == (int(raw["正优势"]), int(raw["负优势"])),
                "Free-form sign counts")
        totals = []
        for prefix in ("原判", "模拟A_理解表述", "模拟B_再核验两项计数"):
            p, f, u = (int(scenario[prefix + word + "数"]) for word in ("正确", "失败", "未知"))
            category = "未知" if u else "有效" if p * f else "全对" if p else "全错"
            require(p + f + u == 8 and min(p, f, u) >= 0 and category == scenario[prefix + "分组"],
                    "Free-form group margins")
            totals.append((p, f, u))
        old, first, second = totals
        require(tuple(labels.count(c) for c in "PFU") == old ==
                tuple(int(raw[k]) for k in ("PASS", "FAIL", "UNKNOWN")), "Free-form old verdicts")
        ambiguous = sum(r["原因代码"] == "ambiguous_presentation" for r in trajectories)
        extra = int(scenario["模拟B额外采信的计数证据条数"])
        require(first[2] == second[2] and 0 <= old[2] - first[2] <= ambiguous <= old[2]
                and 0 <= second[0] - first[0] == extra and first[1] - second[1] == extra
                and all(t[0] >= old[0] and t[1] >= old[1] for t in [first, second]),
                "Saved margins are incompatible with an unresolved-only review")
        flags = [raw["已判有对错但整组屏蔽"], raw["至少6条可判且仅表述不确定的新增候选"]]
        require(set(flags) <= {"是", "否"}, "Original diagnostic flags")
        both, six = [int(flag == "是") for flag in flags]
        require(both == (min(old) > 0) and six == (both and old[2] == ambiguous <= 2),
                "Free-text diagnostic flags disagree with archived counts")
        rows.append([i, tasks[raw["题型"]], labels, *old, ambiguous, signs["正"], signs["负"],
                     *first, *second, extra, both, six])
    return csv_text("group,category,original_order,old_P,old_F,old_U,ambiguous_U,positive,negative,"
                    "first_P,first_F,first_U,second_P,second_F,second_U,extra_count_evidence,"
                    "mixed_masked,six_decided", rows)


def free_reviews(data):
    """Extract existing U-slot diagnostics. Never assign a revised verdict."""
    columns = ("表述复核（仅供排查）", "查询证据复核（不含解释）", "缺数据双计数复核")
    tags = {"ambiguous_presentation": "presentation", "unsupported_sql": "unsupported",
            "trajectory_log_or_runtime_incomplete": "incomplete"}
    windows = {}
    for r in data["free_rows"]:
        windows.setdefault((r["批次"], r["题号"]), []).append(r)
    rows = []
    for gid, group in enumerate(data["free_margins"], 1):
        original = windows[group["批次"], group["题号"]]
        for slot, row in enumerate(sorted(original, key=lambda x: int(x["批内原文件行号"])), 1):
            values = [row[k] for k in columns]
            require(any(values) == (row["原因代码"] == "ambiguous_presentation"),
                    "Unexpected historical review scope")
            if row["原始判分"] != "UNKNOWN":
                require(not any(values), "Judged response has an ambiguity review")
                continue
            code = tags[row["原因代码"]]
            rows.append([gid, slot, code, *values])
            if (gid, slot) == (214, 6):
                require(row["批次"] == "54" and row["批内原文件行号"] == "30" and
                        row["题型"] == "缺数据判断" and code == "presentation" and
                        values == ["主要结论与参考值一致", "未通过反例测试", "多列中两项计数通过"],
                        "Completion witness alignment")
    require(len(rows) == 366 and len({tuple(r[:2]) for r in rows}) == 366,
            "Earlier U-slot coverage")
    return csv_text("group,slot,reason,conclusion_review,query_review,count_review", rows)


def calibration(data):
    rows = []
    shared = set(data["early_t06"]["base"]["by_task"])
    require(len(shared) == 32, "Earlier question count")
    for t, temp in (("t06", "0.6"), ("t10", "1.0")):
        for source, model in (("base", "base"), ("step15", "sft")):
            after = data["early"][t][source]
            before = after["old"]
            reference = data["early_" + t][source]
            tasks = reference["by_task"]
            require(set(tasks) == shared and all(r["n"] == 8 for r in tasks.values()),
                    "Earlier prompt set or response count differs between panels")
            for key in ("correct", "unknown", "timeouts"):
                require(sum(r[key] for r in tasks.values()) == reference[key] == before[key],
                        "Earlier by-question totals disagree with the replay baseline")
            category_counts = Counter(
                "masked" if r["unknown"] else "all_right" if r["correct"] == 8 else
                "all_wrong" if r["correct"] == 0 else "mixed" for r in tasks.values()
            )
            require(category_counts == Counter(before["by_size"]["8"]["counts"]),
                    "Earlier by-question group categories disagree with the baseline")
            transitions = Counter()
            for label, n in after["transitions"].items():
                a, b = label.split("->")
                transitions[CODES[a] + CODES[b]] += n
            require(transitions.total() == before["n"] == after["n"] == 256, "Early panel size")
            counts = []
            for position, arm in enumerate([before, after]):
                by_state = Counter()
                for pair, n in transitions.items():
                    by_state[pair[position]] += n
                require(by_state["P"] == arm["correct"] and by_state["U"] == arm["unknown"],
                        "Early panel margins disagree")
                groups = arm["by_size"]["8"]["counts"]
                require(sum(groups.values()) == 32, "Early group count")
                counts.extend([groups["mixed"], groups["masked"],
                               groups.get("all_right", 0), groups.get("all_wrong", 0)])
            old_u = Counter(r["unknown"] for r in tasks.values())
            rows.append([temp, model, *counts,
                         *(transitions[x + y] for x, y in product("PFU", repeat=2)),
                         *(old_u[i] for i in range(9))])
    return csv_text("temperature,model,mixed_before,masked_before,all_P_before,all_F_before,"
                    "mixed_after,masked_after,all_P_after,all_F_after,"
                    "PP,PF,PU,FP,FF,FU,UP,UF,UU,"
                    "old_U0,old_U1,old_U2,old_U3,old_U4,old_U5,old_U6,old_U7,old_U8", rows)


def field_keys(data, decisions):
    """Recover all 26 sets of field keys. Do not copy answers, values, IDs or SQL."""
    reviews = {row["轨迹"]: row for row in data["review"]}
    diagnostics = {row["id"]: row for row in data["diagnostics"]}
    peers = {row["id"]: row for row in data["peers"]}
    runs = group_map(data["hc"])
    slots = {(r[0], r[1]): r for r in decisions}
    out = []
    seen = set()
    for contract in data["field_scope"]:
        name = contract["id"]
        step, pos = map(int, name.split("/"))
        group = 4 * (step - 121) + pos
        current = runs[step, pos]
        block = peers[name]
        required = contract["required"]
        keys, reasons, condensed = {}, {}, []
        for k, raw in contract["keys"]:
            uid = f"{name}/{k}"
            source = diagnostics[uid]
            require(k not in keys and uid not in seen and source["required"] == required
                    and slots[group, k][4] == "F", "Reviewed key alignment")
            if source["form"] == "wrong_unit":
                # The prior archive summarized 11 identifier-bearing keys together.
                require(len(raw) == 11 and source["rawkeys"] == ["编号·最长用时 × 11"],
                        "Check coarsened keys")
                condensed.append(k)
            else:
                require(list(raw) == source["rawkeys"], "Review key spelling or order")
            keys[k] = source["rawkeys"]
            reasons[k] = reviews[uid]["原因"]
            seen.add(uid)
        for peer in block["peers"]:
            k = peer["num"]
            record = current["rows"][k - 1]
            require(k not in keys and slots[group, k][4] == "P" and
                    peer["evidence"] == "PASS" and peer["original"] == record[0] and
                    peer["active"] == record[2], "Peer key and logged outcome")
            keys[k] = peer["keys"]
        require(set(keys) == set(range(1, 9)), "Missing keys")
        out.append({
            "group": group,
            "stages": contract["domains"],
            "required": required,
            "keys_by_slot": [keys[i] for i in range(1, 9)],
            "review_reason_by_slot": dict(sorted(reasons.items())),
            "condensed_slots": condensed,
        })
    require(len({entry["group"] for entry in out}) == len(out) == len(peers) == 26
            and seen == set(reviews) == set(diagnostics), "Field contract coverage")
    return json.dumps(sorted(out, key=lambda g: g["group"]), ensure_ascii=False, indent=2) + "\n"


def archived_loss(data):
    """Link two diagnostic exports by historical batch, retaining reported precision."""
    require(all(item in data["loss_record"] for item in (
        "每批 4 组 × 8 条", "token-mean", "min(r, 1.2) / N", "min(max(r, 0.8), 3) / N",
        "批 121–184", "| 123 | 4 | +0.16143 | +0.18757 |", "每个微批 1 条",
        "正优势 r>1.2 或负优势 r<0.8", "统计负优势 r>3",
        "优化器另有梯度范数裁剪阈值 1.0", "裁剪前范数", "这一步作用于合并梯度",
        "每次更新只有一个 32 条的 mini-batch", "关闭奖励 KL 和 actor KL 损失，熵系数 0",
    )), "Archived loss definition or batch record changed")
    require(all(item in data["late_record"] for item in (
        "名义批 152–184", "排除未更新的 162、163、183", "分母 N 为全部生效组",
        "沿用[第 19 问的实现核验]", "日志只给整批梯度范数",
        "先在单条微批内取均值，再对 32 条求平均，空掩码计零", "min(max(r, 0.8), 3)",
    )), "Late interval and aggregation conventions")
    selection = [r for r in data["batch_log"] if 121 <= int(r["batch"]) <= 184]
    first = {int(r["batch"]): r for r in selection}
    late = {int(r["batch"]): r for r in data["late_log"]}
    require(len(first) == len(selection) == 5 and set(first) == {123, 128, 166, 170, 174}
            and len(late) == len(data["late_log"]) == 30
            and set(late) == set(range(152, 185)) - {162, 163, 183}, "Batch log coverage")
    skipped = [162, 163, 183]
    require([int(late[i]["step_after"]) for i in sorted(late)] == list(range(141, 171)),
            "Consecutive actual optimizer updates")
    require("这一批没有调用优化器，梯度范数为 0，优化器停在第 169 步。" in data["provenance"],
            "Documented stop at batch 183")
    window = {"first_batch": 32, "last_batch": 64, "documented_skips": [n-120 for n in skipped],
              "step_after_update": [int(late[i]["step_after"]) if i in late else None
                                    for i in range(152, 185)]}
    for i in first.keys() & late.keys():
        for a, b in (("step_after", "step_after"), ("batch_active", "N"), ("batch_mixed", "mixed"),
                     ("batch_pg_loss", "pg_loss"), ("batch_clip", "clip"), ("batch_dual_clip", "dual"),
                     ("batch_grad_norm", "grad_norm")):
            require(abs(float(first[i][a]) - float(late[i][b])) < 1e-9, "Overlapping logs disagree")
    batches = {b["n"]: b for b in data["logged"] if b["tag"] == "C"}
    require([i for i in range(152, 185) if not batches[i]["gate"]["strict_mixed_groups"]] == skipped,
            "Update window and stored original gate counters")
    rows = []
    for batch in sorted(first.keys() | late.keys()):
        raw = batches[batch]
        positions = sum(x[7] for g in raw["groups"].values() for x in g)
        mixed = raw["gate"]["strict_mixed_groups"]
        if batch in late:
            record = late[batch]
            cols = ("N", "mixed", "pg_loss", "clip", "dual")
        else:
            record = first[batch]
            cols = ("batch_active", "batch_mixed", "batch_pg_loss", "batch_clip", "batch_dual_clip")
        n, m, loss, clip, dual = [record[c] for c in cols]
        require(mixed == int(m) and positions == int(n), "Training batch does not align with logs")
        rows.append({"first_group": 4 * (batch - 121) + 1, "mixed": mixed, "positions": positions,
                     "pg_loss": loss, "clip": clip, "dual": dual,
                     "grad_norm": record["grad_norm" if batch in late else "batch_grad_norm"]})
    used = [{k: v for k, v in u.items() if k != "grad_norm"}
            for u in rows if u["first_group"] in (9, 189)]
    require(len(rows) == 32 and used == [
        {"first_group": 9, "mixed": 4, "positions": 19806,
         "pg_loss": "0.187574237", "clip": "0.112807696", "dual": "3.6464e-05"},
        {"first_group": 189, "mixed": 2, "positions": 7971,
         "pg_loss": "0.0416909996", "clip": "0.0610928925", "dual": "0.0000649688"},
    ], "Reported inputs for two batches with spacing edits")
    return {"groups_per_batch": 4, "mean": "active_positions", "pass_cap": 1.2,
            "fail_floor": 0.8, "fail_cap": 3, "clip_mean": "responses_empty_as_zero",
            "global_norm_cap": 1.0, "update_window": window, "updates": rows}


def cross_checks(data, decisions, fields):
    """Release selected labels, control counts and two worked examples."""
    original = data["baseline"]
    replay = data["replay"]
    gate_phrases = {"70": "标为异常的有多少条？其中多少条填了用时？",
                    "72": "标为异常的有多少条？其中多少条填了用时？",
                    "226": "填了用时的记录数、累计用时、经手人员数", "227": "最长用时分别是多少"}
    for group, fragment in gate_phrases.items():
        item = data["free_margins"][int(group) - 1]
        require(int(item["批次"]) == (int(group)-1)//4+1 and fragment in item["题面"], "Gate example wording")
    completeness = [(j, row) for j, row in enumerate(data["free_margins"], 1)
                    if row["题型"] == "缺数据判断"]
    instruction = "没填全就报缺数据，填全了就给均值。"
    require(len(completeness) == len({v["题面"] for _, v in completeness}) == 29
            and all(instruction in row["题面"] and "有多少条？其中多少条填了用时？" in row["题面"]
                    for _, row in completeness),
            "Common completeness instruction, distinct questions")
    family = {"shared_fragment": instruction, "groups": [i for i, _ in completeness],
              "expected_branch": expected_branches(data, completeness)}
    example = data["free_margins"][213]
    excerpts = ["标为异常的有多少条？其中多少条填了用时？", "没填全就报缺数据，填全了就给均值。"]
    require(example["批次"] == "54" and example["题型"] == "缺数据判断" and
            all(phrase in example["题面"] for phrase in excerpts), "Free-form prompt excerpts")
    require(not original["changes"] and not original["recovered"] and not original["lost"],
            "The historical SQL baseline does not match")
    require(sum(replay["retained"].values()) == 262, "Upstream retention mismatch")
    for name, j in (("history", 2), ("initial", 4), ("simple", 5)):
        counts = data["fields"][name]
        require(sum(row[j] == "P" for row in decisions) == counts["pass_n"], "Field pass mismatch")
        blocks = [decisions[i:i + 8] for i in range(0, len(decisions), 8)]
        mixed = [block for block in blocks if {r[j] for r in block} == {"P", "F"}]
        require(len(mixed) == counts["valid"] and
                sum(r[j] == "P" for group in mixed for r in group) == counts["active_pass"],
                "Cross-archive group count mismatch")
    require(sum(row[5] for row in fields) == 9 and
            sum(row[5] and row[4] == "PASS" for row in fields) == 8, "Alias scope")
    peer = next(g for g in data["peers"] if g["id"] == "129/4")
    reference = next(p for p in peer["peers"] if p["num"] == 1)
    candidate = next(c for c in data["diagnostics"] if c["id"] == "129/4/6")
    require(reference["keys"] == ["签收填了用时的记录数差值"] and reference["evidence"] == "PASS"
            and candidate["rawkeys"] == ["签收的填了用时的记录数差值"]
            and candidate["sql"] == "PASS" and candidate["form"] == "particle",
            "Language example not matched to archived records")
    chk = data["checks"]
    source = next(row for row in data["field_scope"] if row["id"] == "129/4")
    require(all(term in source["inputs"] for term in (
        "晨班", "签收的填了用时的记录数", "减少就记负数", "status", "result"))
        and source["required"] == ["填了用时的记录数差值"], "Unexpected opening question")
    examples = {v["id"]: v for v in data["diagnostics"]}
    require(examples["139/3/6"]["rawkeys"] == ["用时"]
            and examples["139/3/6"]["required"] == ["用时的第70百分位数"]
            and "用时的第 65 百分位数" in examples["168/3/8"]["rawkeys"]
            and "用时的第65百分位数" in examples["168/3/8"]["required"],
            "Percentile examples do not match")
    keys = {r["num"]: r["keys"][0] for r in peer["peers"] if len(r["keys"]) == 1}
    keys[6] = candidate["rawkeys"][0]
    require(set(keys) == set(range(1, 9)) and set(keys.values()) == {
        "签收的填了用时的记录数差值", "签收·填了用时的记录数差值",
        "签收填了用时的记录数差值", "填了用时的记录数差值"
    }, "Unexpected worked example keys")
    second = next(row for row in data["field_scope"] if row["id"] == "140/4")
    missing = examples["140/4/8"]
    require(second["domains"] == source["domains"] == ["签收"] and
            "签收的记录数" in second["inputs"] and "减少就记负数" in second["inputs"] and
            second["required"] == missing["required"] == ["记录数差值"] and
            missing["rawkeys"] == ["签收差值"] and missing["form"] == "missing_metric",
            "Contrast question mismatch")
    second_peers = next(row for row in data["peers"] if row["id"] == "140/4")
    second_keys = {r["num"]: r["keys"][0] for r in second_peers["peers"] if len(r["keys"]) == 1}
    require(set(second_keys) == set(range(1, 8)) and
            Counter(second_keys.values()) == {"签收记录数差值": 6, "签收·记录数差值": 1},
            "Contrast peer keys")
    second_keys[8] = missing["rawkeys"][0]
    for i, slot, admitted in [(36, 6, True), (80, 8, False)]:
        r = next(r for r in fields if r[:2] == [i, slot])
        require(r[3:] == [1, "PASS", int(admitted), 0], "Contrast field decision")
        for row in (x for x in decisions if x[0] == i):
            require(row[-1] == "delta" and row[6] == 0, "Contrast kind or mask")
            if row[1] == slot:
                require(row[2:6] == ["F", "F", "F", "P" if admitted else "F"],
                        "Unexpected verdict history for contrasting keys")
    early = data["early_review"]["review"]
    dispositions = data["early"]["t06"]["review42"]
    require(early["n"] == 42 and early["verdict"]["miss"] == 38
            and early["categories"]["delta"] == 16 and early["categories"]["spaced_dates"] == 5,
            "Flagged case counts disagree")
    require(sum(dispositions.values()) == early["n"] and
            sum(n for k, n in dispositions.items() if k.endswith("->PASS")) == 38 and
            dispositions["delta->PASS"] == 16 and dispositions["spaced_dates->PASS"] == 5,
            "Earlier review decisions diverge from the replay")
    require(data["fields"]["primary"]["valid"] == 125, "Broader field review count")
    require(chk["t136"]["nzero"] == [0, 0] and chk["t136"]["metric"] == ["p95"] * 2
            and chk["t176"]["metric"] == ["p75"] * 3, "Boundary diagnostics disagree")
    require(any(r.get("contains_exclusion") for r in chk["t136"]["diagnostic"])
            and any(r.get("listcomp") for r in chk["t176"]["diagnostic"]),
            "Mismatch in boundary examples")
    gate_totals = Counter()
    for batch in data["logged"]:
        if batch["tag"] == "C":
            gate_totals.update(batch["gate"])
    return json.dumps({
        "baseline_verdict_edits": sum(original["changes"].values()),
        "upstream_verdicts_preserved": sum(replay["retained"].values()),
        "read_only_refusals_retained": replay["retained"]["read_only_refusal"],
        "altered_answer_checks": replay["totals"]["wrong_answer_checks"],
        "altered_evidence_checks": replay["totals"]["negative_checks"],
        "worked_group": 36,
        "request_fragment": "签收的填了用时的记录数",
        "required_key": source["required"][0],
        "submitted_fields_in_slot_order": [keys[i] for i in range(1, 9)],
        "accepted_peer": {"slot": 1, "field": reference["keys"][0]},
        "reviewed_answer": {"slot": 6, "field": candidate["rawkeys"][0]},
        "contract_contrast": {
            "group": 80,
            "slot": 8,
            "request_fragment": "签收的记录数",
            "required_key": second["required"][0],
            "submitted_fields_in_slot_order": [second_keys[i] for i in range(1, 9)],
        },
        "exclusion_recorded": [64, 7],
        "percentile_recorded": [223, 4],
        "original_zero_counts": chk["t136"]["nzero"],
        "percentiles": [chk["t136"]["metric"], chk["t176"]["metric"]],
        "early_flagged": [early["n"], early["verdict"]["miss"], early["categories"]["delta"],
                          early["categories"]["spaced_dates"]],
        "early_flagged_outcomes": dispositions,
        "early_shared_prompts": len(data["early_t06"]["base"]["by_task"]),
        "broader_field_review_eligible": data["fields"]["primary"]["valid"],
        "logged_gate": dict(gate_totals),
        "training_loss": archived_loss(data),
        "archived_excerpts": control_flow(data),
        "rule_notes": rule_notes(data),
        "free_gate": free_gate(data) | {"request_fragments": gate_phrases},
        "prior_validation": prior_validation(data),
        "matched_contracts": matched_contracts(data),
        "short_updates": short_updates(data),
        "text_review_record": archived_text_record(data),
        "completeness_family": family,
        "free_form_example": {"group": 214, "slot": 6, "request_fragments": excerpts},
    }, ensure_ascii=False, indent=2) + "\n"


def archived_text_record(data):
    """A manual transcription from the December 17 archive, indexed in ledger.md.

    The raw session is outside Git. Only the published suffixes and the historical
    exception indices are transcribed. Conditions below cross-check the actual
    CSV annotations. No new classification or extraction from generated text.
    """
    partial = [0, 6, 14, 15, 20, 23, 28, 31, 33, 37, 38, 40, 41, 46, 48, 49, 55,
               60, 64, 65, 76, 90, 101, 103, 109, 110, 114, 115, 116, 119, 120]
    phrases = [
        (1, 13, "未填全，报缺数据，不能给均值。"),
        (2, 14, "缺数据。有效用时均值 [数值] 小时。"),
        (4, 15, "未填全，报缺数据；已填 [数值] 条的用时均值 [数值] 小时。"),
    ]
    groups = {i for i, g in enumerate(data["free_margins"], 1) if g["题型"] == "缺数据判断"}
    reviewed = list(csv.DictReader(io.StringIO(free_reviews(data))))
    subset = sorted((r for r in reviewed if int(r["group"]) in groups and r["reason"] == "presentation"),
                    key=lambda r: (int(r["group"]), int(r["slot"])))
    require(len(subset) == 122 and [i for i, r in enumerate(subset)
            if r["conclusion_review"] == "缺数据时仍附局部均值"] == partial
            and sum(r["conclusion_review"] == "主要结论与参考值一致" for r in subset) == 91,
            "Archived exception list and original review order")
    for slot, idx, suffix in phrases:
        r = subset[idx]
        require((r["group"], r["slot"]) == ("70", str(slot))
                and r["count_review"] == "多列中两项计数通过"
                and r["query_review"] == "未通过反例测试"
                and not any(c.isdigit() for c in suffix), "Transcribed text index and redaction")
    return {"partial_mean_indices_zero_based": partial,
            "count_challenges": 16, "at_least_one_source_wider_than_two": True,
            "same_query_required_for_both_counts": False, "group": 70,
            "suffixes": [{"slot": s, "index": i, "text": tail} for s, i, tail in phrases]}


def short_updates(data):
    """Link the four optimizer records to the audited keys on one repeated prompt."""
    note = data["short_note"]
    logs = data["short_metrics"]
    require("Qwen3.6-27B" in note and "SFT Step 15" in note and "Actor KL 0.001" in note
            and "每题 Fastest-K 12 取 8" in note and "第 1 批两组均无长度扣分" in note
            and logs["strict"]["digest"] == logs["relative"]["digest"]
            and logs["strict"]["inputs"] == logs["relative"]["inputs"], "Separate run setup")
    result = {"actor_kl": 0.001, "selected": 8, "candidates": 12}
    for arm, run in logs.items():
        steps = run["updates"]
        require(set(steps) == {"1", "2"}, "Both update logs")
        result[arm] = []
        for step in ("1", "2"):
            log = steps[step]
            raw = data["short_raw"][arm]["rollouts"][step]
            require(log["optimizer_step"] == int(step) and log["grad_norm"] > 0
                    and log["update_skipped_no_strict_mixed"] == 0
                    and all(r["step"] == int(step) and r["pi_v8_behavior_valid"]
                            and r["pi_v8_behavior_version"] == int(step)-1 for r in raw),
                    "Short run behavior versions and optimizer records")
            panel = data["short_checks"][arm + "_rollouts_" + step]
            changes = sum(r["pi_eff_applied"] != r["success"] for r in raw)
            require(changes == int(arm == "relative" and step == "2")
                    and all(r["success"] == (r["judge_state"] == "PASS") for r in raw),
                    "First updates used the binary scores")
            result[arm].append({"step": int(log["optimizer_step"]), "grad_norm": str(log["grad_norm"]),
                                "policy_loss": str(log["pg_loss"]), "nonbinary": changes,
                                "skipped": int(log["update_skipped_no_strict_mixed"]),
                                "passes": panel["pass"][:2], "active_groups": panel["mixed"][:2]})
    found = [g for g in data["short_fields"].values() if g["split"] == "rollouts"
             and any("派送的最长用时差值" in r["raw_keys"] for r in g["rows"])]
    require(len(found) == 1 and found[0]["spec"]["required"] == ["最长用时差值"]
            and found[0]["spec"]["domains"] == ["派送"] and found[0]["spec"]["op"] == "delta",
            "Shared short-run question")
    entries, prompts = [], set()
    for r in found[0]["rows"]:
        arm, batch, pos = r["a"], r["s"], r["n"]
        raw = data["short_raw"][arm]["rollouts"][str(batch)][pos-1]
        prompts.add(raw["prompt"])
        require(batch == 1 and r["reason"] == raw["judge_reason"]
                and r["active"] == raw["trajectory_active_response_tokens"] > 0
                and r["content"] == {"最长用时差值": True}
                and r["fix"] == r["evidence"] == "PASS" and r["status"] == "已完成"
                and len(r["raw_keys"]) == 1, "Shared prompt and archived field checks")
        key = next(iter(r["raw_keys"]))
        require(key in {"最长用时差值", "派送最长用时差值", "派送的最长用时差值"}, "Key release")
        # "extra" can list the *only* submitted key with a null marker, even on a pass.
        # Preserve this diagnostic verbatim instead of interpreting it as the answer width.
        require(r["extra"] == ({key: None} if key == "派送最长用时差值" else {}),
                "Single-key diagnostics")
        entries.append({"arm": arm, "row": pos, "key": key, "value_match": True,
                        "status": r["status"], "evidence": r["evidence"],
                        "key_count": len(r["raw_keys"]), "extra_diagnostic": r["extra"]})
    require(len(entries) == 16 and len(prompts) == 1, "Two samples of eight on a common question")
    result["required_key"] = found[0]["spec"]["required"][0]
    result["keys_in_first_batch"] = entries
    return result


def short_run(data):
    """Link the archived linguistic decisions to logged outcomes in a separate run."""
    named = {}
    for question in data["short_fields"].values():
        if question["split"] != "rollouts":
            continue
        for r in question["rows"]:
            key = (r["a"], str(r["s"]), r["n"])  # 1-based within the whole batch
            require(key not in named, "Repeated short-run field review")
            named[key] = r

    groups, affected, rows = {}, set(), []
    for arm in ("strict", "relative"):
        for step in ("1", "2"):
            block = data["short_raw"][arm]["rollouts"][step]
            require(len(block) == 32 and set(Counter(r["prompt"] for r in block).values()) == {8},
                    "Missing short-run group")
            panel = data["short_checks"][arm + "_rollouts_" + step]
            aliases = 0
            observed, relaxed = {}, {}
            for index, row in enumerate(block, 1):
                group = groups.setdefault(row["prompt"], len(groups) + 1)
                tokens = row["trajectory_active_response_tokens"]
                mean = row["trajectory_advantage_mean"]
                label = CODES[row["judge_state"]]
                sign = (mean > 0) - (mean < 0)
                require(isinstance(tokens, int) and tokens >= 0 and (sign != 0) == (tokens > 0),
                        "Unexpected active position count or sign")
                alias = 0
                if row["judge_reason"] == "format_fields":
                    check = named[arm, step, index]
                    require(check["reason"] == row["judge_reason"] and check["active"] == tokens,
                            "Short run and archived field review disagree")
                    if check["fix"] == "PASS" and not check["extra"]:
                        require(set(check["raw_keys"]) == {"派送的最长用时差值"}
                                and check["content"] == {"最长用时差值": True}
                                and check["evidence"] == "PASS" and label == "F",
                                "Unexpected alias resolution")
                        alias = 1
                        aliases += 1
                        affected.add(group)
                observed.setdefault(group, []).append(label)
                relaxed.setdefault(group, []).append("P" if alias else label)
                rows.append([arm, step, index, group, label, tokens, sign, alias,
                             f"{mean:.6f}" if alias else ""])
            require(aliases == panel.get("pure_alias", 0), "Short-run alias count mismatch")
            for i, d in enumerate((observed, relaxed)):
                require(sum(x.count("P") for x in d.values()) == panel["pass"][i]
                        and sum(set(x) == {"P", "F"} for x in d.values()) == panel["mixed"][i],
                        "Short-run original/alias margins disagree")
    require(len(groups) == 8 and len(affected) == 1, "Unmatched prompts across arms")
    return csv_text("arm,batch,row,group,label,active_tokens,advantage_sign,particle_alias,"
                    "alias_mean_advantage", rows)


def archive_views(data, decisions, headers):
    """Reconcile literal-answer classes with older, independent exports of the same training decisions."""
    archive = data["archive"]
    views, logs = archive["observations"], archive["logs"]
    manifest = archive["files"]
    require(len(manifest) == 293 and sum(f.endswith(".jsonl") for f in manifest) == 275
            and sum(f.endswith(".log") for f in manifest) == 6
            and sum(f.endswith(".py") for f in manifest) == 12,
            "Expected 275 original rollout files, six logs and twelve code files")
    sources = []
    for name, (n, sha) in sorted(manifest.items()):
        require(name.startswith("pi-v8-") and ".." not in name and n > 0 and len(sha) == 64, "Archive file")
        if name.endswith(".py"):
            keys = [k for k, pair in CONTROL.items() if name.endswith("/" + pair[0] + ".py")]
            require(len(keys) == 1 and CONTROL[keys[0]][1] == sha, "Deployed code and Git object differ")
        sources.append([name, n, sha])
    require(all(sum(name.endswith("/" + CONTROL[key][0] + ".py") for name in manifest) == 3
                for key in ("gate", "verifier", "named_literal", "tie_sql")), "Archived programs")
    require("1–55" in data["loss_record"] and "56–120" in data["loss_record"]
            and "121–184" in data["loss_record"] and "50、60、60" in data["loss_record"], "Restart chain")
    blocks = {(v["tag"], v["n"]): v["groups"] for v in data["logged"]}
    free = {(int(row["批次"]), int(row["批内原文件行号"])): row for row in data["free_rows"]}
    scope = {"A": (1, 65, 55), "B": (56, 132, 120), "C": (121, 184, 184),
             "F": (1, 65, 65), "S": (1, 2, 2), "R": (1, 2, 2)}
    ids, cells, logged, public_text, live, used = {}, [], [], [], {}, set()
    for run, (start, stop, end) in scope.items():
        records = views[run]
        require(len(records) == (stop-start+1)*4, "Incomplete historical interval")
        for i, group in enumerate(records, 1):
            b, code, state, ans, call, exch, output, lines, positions, reasons, display, counts = group
            path = ("retained" if b <= end else "tail") if run in "ABC" else ("text" if run == "F" else "short")
            local = (i-1) % 4 + 1
            uid = ids.setdefault(code, len(ids)+1)
            require(b == start+(i-1)//4 and len(state) == 8 and lines == sorted(lines)
                    and len(set(lines)) == 8 and set(state) <= set("PFU")
                    and all(len(v) == 8 for v in (ans, call, exch, output, positions, reasons, counts)),
                    "Invalid view record")
            require(all(n == int(c != "0") for n, c in zip(counts, ans, strict=True)),
                    "A classified answer lacks a single closing marker in the last turn")
            require(all((n > 0) == (set(state) == set("PF")) for n in positions), "Historical activity")
            used.update((run, b, line) for line in lines)
            live[run, b] = live.get((run, b), 0) + sum(positions)
            if run in "ABC":
                original = blocks[run, b]
                require(list(original)[local-1] == code, "Different prompt or group order")
                records_old = original[code]
                require([(CODES[row[0]], row[1], row[7]) for row in records_old]
                        == list(zip(state, reasons, positions, strict=True)), "Old training export differs")
                if run == "C":
                    require(all(decisions[(i-1)*8+j][:3] == [i, j+1, v] for j, v in enumerate(state)),
                            "Structured primary labels versus checked group table")
            elif run == "F":
                matches = [free[b, line] for line in lines]
                require(len({r["题号"] for r in matches}) == 1
                        and all((CODES[r["原始判分"]], r["原因代码"]) == (state[j], reasons[j])
                                and (positions[j] > 0) == (r["组内优势"] != "零") for j, r in enumerate(matches)),
                        "Original free-text verdicts, reasons or positions")
            else:
                study = "strict" if run == "S" else "relative"
                short = data["short_raw"][study]["rollouts"][str(b)]
                require(all((state[j], positions[j]) ==
                            (CODES[short[line-1]["judge_state"]], short[line-1]["trajectory_active_response_tokens"])
                            for j, line in enumerate(lines)), "Original selected short-run rows")
            if path == "retained":
                require(len(display) == 8 and len({v for v in display if v is not None}) == len(set(ans)-{"0"}),
                        "Public terminal counts do not match")
                number = {}
                mask = "".join(str(number.setdefault(t, len(number)+1)) if t else "0" for t in display)
                require(mask == ans, "Terminal anonymization changes the equality relation")
                public_text.append(json.dumps([run, i, display], ensure_ascii=False, separators=(",", ":")))
            else:
                require(not display, "Terminal text outside main path")
            cells.append([run, b, i, local, path, uid, state, ans, call, exch, output, " ".join(map(str, lines)),
                          " ".join(map(str, positions)), " ".join(reasons), "".join(map(str, counts))])
        if run in "ABCF":
            # Logs for the discarded tails can be incomplete. Publish only the full retained chain and F.
            kept = [row for row in logs[run] if start <= row[0] <= end]
            require([r[0] for r in kept] == list(range(start, end+1)), "Missing historical update row")
            for b, step, moved, loss, norm, clip, lower in kept:
                require(bool(moved) == bool(live[run, b]) == bool(loss) == bool(clip) == bool(lower),
                        "Move and position mismatch")
                logged.append([run, b, step, moved, live[run, b], loss, norm, clip, lower])
    require(used == {(run, b, line) for run, (first, last, end) in scope.items()
                     for b in range(first, last+1) for line in range(1, 33)}, "Batch line crosswalk")
    require(len(cells) == 1100 and len(public_text) == 736 and len(logged) == 249, "Export coverage")
    require([x[2] for x in logged if x[0] != "F" and x[3]] == list(range(1, 171))
            and [x[2] for x in logged if x[0] == "F" and x[3]] == list(range(1, 52)),
            "Optimizer steps must be consecutive")
    for arm in ("strict", "relative"):
        require(float(archive["short"][arm]["log"]["pg_loss"]) ==
                data["short_metrics"][arm]["updates"]["1"]["pg_loss"], "Original short-run loss")
    ranking = data["tie_sql"].splitlines()[214:229]
    require(ranking[0] == "def ranking_rule(sql):" and 'return "missing_tie_rule"' in ranking[-1],
            "Archived definition of a missing tie rule")
    release = {
        "structured_controls": {k: headers[k] for k in ("gate", "training_notes")},
        "ordering_check": ranking,
        "observed_order_fragments_A5": archive["order"],
        "examples_by_run_and_batch": archive["samples"],
        "short": archive["short"],
        "short_info": short_updates(data),
    }
    return {
        PAPER / "audit" / "archive_files.csv": csv_text("relative_to_runs,bytes,sha256", sources),
        EVIDENCE / "views.csv": csv_text(
            "run,batch,group,within_batch,scope,prompt,labels,answer,calls,exchange,output,source_rows,"
            "positions,reasons,closing_tags", cells),
        EVIDENCE / "steps.csv": csv_text(
            "run,batch,step,advanced,positions,pg_loss,grad_norm,clip,dual", logged),
        EVIDENCE / "terminal.jsonl": "\n".join(public_text)+"\n",
        EVIDENCE / "views.json": json.dumps(release, ensure_ascii=False, indent=2)+"\n",
    }


def task_family(goal):
    if goal["op"] != "stats":
        return goal["op"]
    metrics = goal["metrics"]
    require(metrics, "Missing list of requested statistics")
    if any(m.startswith("p") and m[1:].isdigit() for m in metrics):
        return "percentile"
    return "multi" if len(metrics) > 1 else "single"


def paired_exports(data):
    """Join the two recorded task manifests. Never infer an identity from the answer."""
    old = data["archive"]
    free = data["free_signals"]
    require(len(free["files"]) == 65 and len(free["groups"]) == 260, "Free-text archive")
    for b in range(1, 66):
        name = "pi-v8-step15-grpo-full-20261216-01/output/r2/rollouts/"+str(b)+".jsonl"
        require(free["files"][str(b)] == old["files"][name][1], "Free-text source bytes")

    def roster(name):
        items = {}
        for row in data[name]:
            truth = row["reward_model"]["ground_truth"]
            x = json.loads(truth["payload_json"])
            original = row["prompt"][-1]
            require(original["role"] == "user" and x["task_id"] == truth["task_id"]
                    and x["task_id"] not in items
                    and digest(original["content"].encode()) == x["instruction_sha256"]
                    and digest(truth["payload_json"].encode()) == truth["payload_sha256"],
                    "Instruction or task metadata")
            items[x["task_id"]] = x, original["content"]
        return items

    a, b = roster("free_plan_train"), roster("named_train")
    require(a.keys() == b.keys() and len(a) == 800, "Training inventory")
    hashes = {}
    for task, (x, _) in a.items():
        y, _ = b[task]
        require(all(x[k] == y[k] for k in ("task_id", "environment_id", "goal", "expected")),
                "The same ID refers to different tasks")
        files = x["files"]
        require(files.keys() == y["files"].keys() and len(files) == 3
                and all(re.fullmatch(r"[a-f0-9]{64}", v) for v in files.values())
                and all((val == y["files"][k]) == (k != "schema_dictionary.md") for k, val in files.items())
                and "schema_dictionary.md" in files and "logistics.sqlite" in files
                and any(k.startswith("documents/") for k in files)
                and x["instruction_sha256"] != y["instruction_sha256"], "Cross-record file identities")
        hashes[y["instruction_sha256"]] = task
    require(len(hashes) == 800, "Distinct structured instructions")
    selected = {hashes[q[0]]: key for key, (_, q) in data["recorded_inputs"]["users"].items()}
    require(len(selected) == 736, "Unique retained tasks")
    lines = {(int(r["批次"]), int(r["批内原文件行号"])): r for r in data["free_rows"]}
    questions = {row["题号"]: row["题面"] for row in data["free_margins"]}
    labels = {"日期排名": "top_day", "只读库修改请求": "write", "含百分位": "percentile",
              "单指标": "single", "多指标": "multi", "缺数据判断": "audit",
              "两日差值": "delta", "跨环节排名": "winner"}
    db, unique, prefix, paired, signals = {}, set(), set(), [], []
    for i, row in enumerate(free["groups"], 1):
        batch, raw_id, full, ix, values, text, before, body, length = row
        orig = old["observations"]["F"][i-1]
        require([batch, raw_id] == orig[:2] and ix == orig[7] and len(values) == len(text) == 8,
                "Earlier batch, prompt or row order")
        records = [lines[batch, j] for j in ix]
        task, = {r["题号"] for r in records}
        x, source = a[task]
        question = questions[task]
        prefix.add(before)
        require(task not in unique and source.endswith("任务："+question) and length == 229
                and full != x["instruction_sha256"] and digest(question.encode()) == body,
                "The recorded instruction has a different prefix but must match the task body")
        unique.add(task)
        kind = task_family(x["goal"])
        require(all(labels[r["题型"]] == kind for r in records), "Earlier category mismatch")
        sha = x["files"]["logistics.sqlite"]
        key = "F"+str(i)
        paired.append([key, selected.get(task, ""), kind, db.setdefault(sha, len(db)+1)])
        ids = {}
        require("".join(str(ids.setdefault(t, len(ids)+1)) if t is not None else "0" for t in text)
                == orig[3], "Earlier unmasked equality classes")
        require(all(t is None or not re.sub(r"v[0-9]+|[ \t\r\n,.:!?，。、：！？；（）“”]", "", t) for t in text),
                "Unexpected character in a free-text mask")
        for j, (adv, ret, total, success, mask) in enumerate(values):
            require(adv == ret and total >= orig[8][j] and success == int(orig[2][j] == "P")
                    and mask == int(orig[2][j] != "U")
                    and records[j]["组内优势"] == ("正" if adv > 0 else "负" if adv < 0 else "零"),
                    "Logged reward, mask, return or advantage")
        signals.append(json.dumps([key, values, text], ensure_ascii=False, separators=(",", ":")))
    require(len(prefix) == 1 and len(db) == 5 and unique == questions.keys() and
            sum(bool(r[1]) for r in paired) == 237, "Task join totals")
    return {
        EVIDENCE / "paired.csv": csv_text("free,retained,task,database", paired),
        EVIDENCE / "free_signals.jsonl": "\n".join(signals)+"\n",
    }


def layout_exports(data, decisions):
    """Join all repeated inputs, starting with the byte identities of the original batches."""
    layout, inputs = data["lexemes"], data["recorded_inputs"]
    raw = data["archive"]
    spans = {"A": (1, 55, 65), "B": (56, 120, 132), "C": (121, 184, 184)}
    names = {}
    for tag in "ABC":
        folders = {name.split("/")[0] for name in raw["files"] if "/work/" in name}
        key = {"A": "-full-", "B": "-resume50-", "C": "-resume110-"}[tag]
        names[tag], = (d for d in folders if key in d)
    require(len(layout["files"]) == 206 and len(inputs["files"]) == 184, "Original batch coverage")
    for tag, (first, last, stop) in spans.items():
        for b in range(first, stop+1):
            k = tag+str(b)
            filename = names[tag]+"/output/"+("r2" if tag == "B" else "r1")+"/rollouts/"+str(b)+".jsonl"
            sha = raw["files"][filename][1]
            require(sha == layout["files"][k] and (b > last or sha == inputs["files"][k]),
                    "Different original bytes in an additional table")
    old = data["named_train"]
    require(len(old) == data["named_manifest"]["counts"]["train"] == 800, "Question manifest")
    tasks = {}
    for row in old:
        truth = row["reward_model"]["ground_truth"]
        item = json.loads(truth["payload_json"])
        question = row["prompt"][-1]
        code = digest(question["content"].encode("utf-8"))
        require(question["role"] == "user" and item["instruction_sha256"] == code and code not in tasks,
                "Training question identification")
        tasks[code] = task_family(item["goal"])
    labels, chosen, task_by_prompt = {}, set(), {}
    for key, (old_id, instruction) in inputs["users"].items():
        tag, i = key[0], int(key[1:])
        b, match = raw["observations"][tag][i-1][:2]
        require(b <= spans[tag][1] and old_id == match and len(instruction) == 1
                and instruction[0] not in chosen, "Exact retained input match")
        chosen.add(instruction[0])
        kind = tasks[instruction[0]]
        if tag == "C":
            require(all(r[-1] == kind for r in decisions[8*(i-1):8*i]), "Historical task crosswalk")
        task_by_prompt[old_id] = kind
    require(len(task_by_prompt) == len(chosen) == 736, "One-to-one archival match")
    rows, retained, tails = [], set(), set()
    for tag, (_, last, _) in spans.items():
        for i, g in enumerate(raw["observations"][tag], 1):
            key = tag+str(i)
            (retained if g[0] <= last else tails).add(key)
            original, tokens = layout["groups"][key]
            require(len(tokens) == 8 and "".join(map(str, original)) == g[3], "Byte classes disagree")
            for a, x in zip(original, tokens, strict=True):
                require(a or not x, "A missing string acquired a token class")
            labels[key] = g, original, tokens
            rows.append([tag, i, "".join(map(str, tokens)), task_by_prompt[g[1]]])
    require(len(labels) == len(layout["groups"]) == 824, "Layout coverage")

    def local(seq):
        seen = {}
        return [seen.setdefault(v, len(seen)+1) if v else 0 for v in seq]

    joint, paired = [], set()
    for earlier, later, a, b in layout["joint"]:
        require(earlier in tails and later in retained and earlier not in paired
                and labels[earlier][0][:2] == labels[later][0][:2], "Restart alignment")
        paired.add(earlier)
        for col, values in enumerate((a, b), 1):
            require(len(values) == 16 and local(values) == values
                    and local(values[:8]) == labels[earlier][col] and local(values[8:]) == labels[later][col],
                    "Local and joint classes disagree")
        joint.append([earlier, later, " ".join(map(str, a)), " ".join(map(str, b))])
    require(paired == tails and len(paired) == 88, "No unmatched restart")
    expected = {"A17", "C13", "C27", "C38", "C97", "C122", "C146", "C148", "C180", "C182", "C238"}
    require(layout["orders"].keys() == expected and all(len(v) == 8 for v in layout["orders"].values()),
            "Archived examples")
    require([[s for call in slot for s in call] for slot in layout["orders"]["A17"]] == raw["order"],
            "Two exports from batch 5")

    # Same bytes in three structured working directories and the older source archive.
    with tarfile.open(fileobj=io.BytesIO(data["free_code"]), mode="r:gz") as tar:
        path = "scripts/patch_verl_grpo_strict_variance_gate.py"
        item = tar.getmember(path)
        require(item.isfile() and item.size < 30000, "Trainer member")
        patch = tar.extractfile(item).read()
    lines = []
    for tag in "ABC":
        filename = names[tag]+"/work/"+path
        count, sha = inputs["script"][filename]
        require(len(patch) == count and sha == digest(patch)
                == "1196274aa90b59b89d1345111837cb977380f4472fd6849704994fe6ea757b27",
                "Trainer switch implementation")
        lines.append([filename, count, sha])
    require(len(inputs["script"]) == 3, "Trainer code coverage")
    gate = free_gate(data)
    original_check = data["verifier"].splitlines()
    require("unexpected_action_on_readonly_request" in original_check[224]
            and "read_only_refusal" in original_check[225], "Refusal branch")
    control = {
        "strict_gate": gate["gate_source"],
        "optimizer_switch": gate["trainer_patch"],
        "refusal": [[i, original_check[i-1]] for i in (209, 210, *range(215, 227))],
        "review_description": rule_notes(data),
        "masked_order_fragments": layout["orders"],
    }
    return {
        PAPER / "audit" / "control_files.csv": csv_text("relative_to_runs,bytes,sha256", lines),
        EVIDENCE / "layout.csv": csv_text("run,group,lexemes,task", rows),
        EVIDENCE / "overlap.csv": csv_text("earlier,retained,answer,lexemes", joint),
        EVIDENCE / "control.json": json.dumps(control, ensure_ascii=False, indent=2)+"\n",
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true", help="Regenerate the redacted exports")
    data, fingerprints = read_sources()
    decisions, fields = verdicts(data)
    outputs = {
        EVIDENCE / "responses.csv": csv_text(
            "group,slot,H,S,C,A,active_H,reason_H,reason_S,reason_C,category", decisions),
        EVIDENCE / "fields.csv": csv_text(
            "group,slot,form,target_matches,sql_check,proposed,active_tokens_H", fields),
        EVIDENCE / "field_keys.json": field_keys(data, decisions),
        EVIDENCE / "calibration.csv": calibration(data),
        EVIDENCE / "historical.csv": historical(data),
        EVIDENCE / "segments.csv": historical_segments(data),
        EVIDENCE / "free_form.csv": free_form(data),
        EVIDENCE / "free_reviews.csv": free_reviews(data),
        EVIDENCE / "short_run.csv": short_run(data),
        EVIDENCE / "checks.json": cross_checks(data, decisions, fields),
        PAPER / "audit" / "sources.csv": fingerprints,
    }
    outputs.update(archive_views(data, decisions, headers=control_flow(data)))
    outputs.update(layout_exports(data, decisions))
    outputs.update(paired_exports(data))
    if cli.parse_args().write:
        for path, content in outputs.items():
            path.write_text(content, encoding="utf-8", newline="\n")
    for path, content in outputs.items():
        require(path.read_text(encoding="utf-8") == content, f"Check {path.name}")
    print(f"Verified {len(data)} exports, 6592 segment records, {len(decisions)} aligned responses, "
          f"{len(fields)} field decisions, {len(data['free_rows'])} earlier free-form slots, "
          "four calibration panels, two short runs and the archive projection covering 296 original files, 736 retained tasks and 237 links across archives.")


if __name__ == "__main__":
    main()
