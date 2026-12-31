"""Build an isolated PI dataset from frozen v8 question shards, never teacher outputs."""
from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path
import random
import shutil
import sqlite3
import sys
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llin_verl.pi_v8_reward import CONTRACT, file_digest, sha
from llin_verl.pi_v8_sql import TABLES, STATUS, real_records, reference, restrict, query

SFT = ROOT / "data/step100-120-short-sft-seed/reasoning_reorganization/train_reasoning_trajectory_sft.parquet"
SFT_DIGEST = "a5d8742891e024e19845e5edbf5414049ec97e67f40beb8f5c3faf0a4fea929e"
TOOL_NAMES = ["bash", "read", "edit", "write"]
PLAN = "c072b36182b579b8cb7d1b27aa7a4232ebe663894aed479c5e700b51cd15de3f"
GOLD = "75892875f022a3df8d26ddd012e5b2090dd3c9cdde8e1e34b2c10100719b777e"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def lines(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def write_text(path, value):
    path.write_text(value, encoding="utf-8", newline="\n")


def original_pi(path, out):
    require(file_digest(path) == SFT_DIGEST, "SFT file changed")
    rows = pq.read_table(path, columns=["messages", "tools"]).to_pylist()
    prefixes = set()
    for row in rows:
        system, user = json.loads(row["messages"])[:2]
        require([system["role"], user["role"]] == ["system", "user"], "SFT roles")
        before, marker, _ = user["content"].partition("任务：")
        require(marker, "SFT layout missing")
        prefixes.add((system["content"], before + marker, row["tools"]))
    require(len(rows) == 60 and len(prefixes) == 1, "SFT input does not have a single common PI prefix")
    system, layout, schema = prefixes.pop()
    tools = json.loads(schema)
    config = yaml.safe_load((ROOT / "configs/pi_workspace_tools.yaml").read_text(encoding="utf-8"))
    require([t["function"]["name"] for t in tools] == TOOL_NAMES, "unexpected SFT tools")
    for tool, definition in zip(config["tools"], tools, strict=True):
        require(tool["config"]["operation"] == definition["function"]["name"], "tool mismatch")
        tool["tool_schema"] = definition
    write_text(out / "pi_workspace_tools.yaml", yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
    write_text(out / "pi_tool_schema.json", schema + "\n")
    return system, layout


def read_questions(source):
    # Only the frozen question-stage files. No runs, delivery, review or teacher settings.
    ready = json.loads((source / "ready.json").read_text(encoding="utf-8"))
    plan, gold = source / "plan.json", source / "gold.private.jsonl"
    require(file_digest(plan) == ready["plan_sha256"] == PLAN, "unexpected plan")
    require(file_digest(gold) == ready["gold_sha256"] == GOLD, "unexpected reference")
    spec = json.loads(plan.read_text(encoding="utf-8"))
    answers = {x["task_id"]: x for x in lines(gold)}
    questions = {}
    for name, shard in ready["shards"].items():
        path = source / name
        require(path.parent == source and file_digest(path) == shard["sha256"], "question shard changed")
        for row in lines(path):
            tid = row["task_id"]
            require(tid not in questions and sha(dump(row)) == answers[tid]["actor_sha256"], "question drift")
            require(row["database_sha256"] == ready["source_databases"][shard["db"]], "wrong snapshot")
            questions[tid] = (shard["db"], row["instruction"])
    require(len(questions) == len(answers) == len(spec["items"]) == 1000, "incomplete question set")
    return ready["source_databases"], spec, questions, answers


def stage_environment(db, dest, documents):
    doc_dir = dest / "documents"
    doc_dir.mkdir(parents=True)
    shutil.copyfile(db, dest / "logistics.sqlite")
    shift = ["# 班次日报规范", "", "仅题面指明班次时使用。按记录时间统计，含起点、不含终点。"]
    for name, clock in documents.items():
        shift.append(f"- {name}日报从标注日 {clock} 到次日 {clock} 前。")
    write_text(doc_dir / "班次日报规范.md", "\n".join(shift) + "\n")
    dictionary = [
        "# 数据字典", "", "## 运营统计口径",
        "- 日期默认 2026 年，使用环节记录时间 timestamp。默认按自然日，日期区间含首尾。",
        "- 指定班次的业务日请查阅 /workspace/documents/班次日报规范.md。",
        "- 每行是一条记录。duration_hours 单位为小时，通常忽略空值。要求覆盖全部记录时，未填全应说明缺数据。",
        "- operator_id 和 location 分别按非空不同值统计人数和地点数。",
        "- 百分位数取有效用时升序第 ceil(百分比 × 有效条数) 个值。",
        "- 排名先比较未舍入值。并列优先最早日期或题面靠前环节，排序时显式处理并列。",
        "- 最终数值四舍五入到两位小数，可省略末尾的零。多项结果按题面顺序简明列出。",
        "- 状态 " + "，".join(f"{k}={v}" for k, v in STATUS.items()), "",
        "## 表和字段", "",
    ]
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
        names = {v: k for k, v in TABLES.items()}
        tables = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")
        for (name,) in tables:
            fields = conn.execute("SELECT name, type FROM pragma_table_info(?)", (name,))
            dictionary.append(f"- {name}（{names.get(name, '其他业务表')}） "
                              + "，".join(f"{col} {kind}" for col, kind in fields))
    write_text(dest / "schema_dictionary.md", "\n".join(dictionary) + "\n")
    return {p.relative_to(dest).as_posix(): file_digest(p) for p in dest.rglob("*") if p.is_file()}


def record(item, question, values, files, system, layout, index, *, custom_goal=None):
    tid = item["task_id"]
    env = "sft/" + item["db"]
    user = layout + question
    goal = custom_goal if custom_goal is not None else {k: item["goal"][k] for k in ("op", "domains", "days", "metrics", "clock", "status", "doc")}
    payload = dump(dict(task_id=tid, environment_id=env, instruction_sha256=sha(user),
                        goal=goal, expected=values, files=files))
    truth = dict(contract=CONTRACT, task_id=tid, environment_id=env,
                 payload_json=payload, payload_sha256=sha(payload))
    extra = dict(index=index, task_id=tid, split=item["split"], environment_id=env,
                 instruction_sha256=sha(user), need_tools_kwargs=True, tool_selection=TOOL_NAMES,
                 tools_kwargs={k: {"create_kwargs": {"environment_id": env}} for k in TOOL_NAMES})
    return dict(data_source=CONTRACT, ability="full_pi_dwh", agent_name="pi_agent",
                prompt=[dict(role="system", content=system), dict(role="user", content=user)],
                reward_model=dict(style="rule", ground_truth=truth), extra_info=extra)


def build(source, snapshots, sft, out):
    system, layout = original_pi(sft, out)
    hashes, plan, questions, answers = read_questions(source)
    docs = plan["config"]["documents"]
    files, values = {}, {}
    for key, digest in hashes.items():
        database = snapshots / key / "logistics.sqlite"
        require(file_digest(database) == digest, "snapshot hash mismatch")
        files[key] = stage_environment(database, out / "sandbox/sft" / key, docs)
        require(files[key]["logistics.sqlite"] == digest, "copy failed")
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
            data = real_records(conn, TABLES)
            restrict(conn)
            for item in plan["items"]:
                if item["db"] != key:
                    continue
                tid = item["task_id"]
                goal, gold = item["goal"], answers[tid]
                require(questions[tid][0] == key and docs.get(goal["doc"], "00:00") == goal["clock"], tid)
                expected, _ = reference(goal, data)
                require(expected == gold["values"], "row-level reference disagrees: " + tid)
                if goal["op"] != "write":
                    columns, rows = query(conn, gold["sql"])
                    require(columns == gold["columns"] and rows == [tuple(expected)], "SQL disagrees: " + tid)
                values[tid] = expected
    splits = {"train": [], "validation": []}
    texts, lineages = set(), set()
    for item in plan["items"]:
        tid, split = item["task_id"], item["split"]
        _, question = questions[tid]
        require(question not in texts and item["lineage"] not in lineages, "duplicate: " + tid)
        texts.add(question)
        lineages.add(item["lineage"])
        splits[split].append(record(item, question, values[tid], files[item["db"]],
                                    system, layout, len(splits[split])))
    require([len(splits[k]) for k in ("train", "validation")] == [800, 200], "split drift")
    random.Random(plan["config"]["seed"]).shuffle(splits["train"])
    for split, rows in splits.items():
        path = out / f"{split}.parquet"
        pq.write_table(pa.Table.from_pylist(rows), path)
        require(pq.read_table(path).to_pylist() == rows, "parquet round-trip changed input")
        write_text(out / f"{split}.prompts.jsonl", "".join(
            dump(dict(task_id=r["extra_info"]["task_id"], prompt=r["prompt"])) + "\n" for r in rows))
    manifest = dict(contract=CONTRACT, source_plan=PLAN, source_gold=GOLD, sft=SFT_DIGEST,
                    environments=files, counts={s: len(r) for s, r in splits.items()},
                    files={p.name: file_digest(p) for p in out.iterdir() if p.is_file()})
    write_text(out / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--snapshots", type=Path, required=True)
    parser.add_argument("--sft", type=Path, default=SFT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    require(not out.exists(), "choose an unused output directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staging = Path(tmp) / "bundle"
        staging.mkdir()
        build(args.source.resolve(), args.snapshots.resolve(), args.sft, staging)
        staging.rename(out)
    print(f"Prepared PI GRPO train=800 validation=200 at {out}")


if __name__ == "__main__":
    main()
