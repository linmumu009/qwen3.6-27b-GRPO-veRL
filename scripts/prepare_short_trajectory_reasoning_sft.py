#!/usr/bin/env python3
"""Attach reorganized reasoning to the curated short trajectories and replay edits."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterator
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
import shlex
import sqlite3
from typing import Any

from prepare_short_trajectory_sft import convert


DYNAMIC_DAYS = {
    47: ("fact_pod", "timestamp"),
    66: ("fact_delivery", "timestamp"),
    89: ("fact_cost_record", "occurred_at"),
    107: ("fact_warehouse", "updated_at"),
    115: ("fact_cost_record", "occurred_at"),
    138: ("fact_delivery", "timestamp"),
    186: ("fact_cost_record", "occurred_at"),
    198: ("dim_cross_department_interface", "created_at"),
    241: ("fact_cost_record", "occurred_at"),
    260: ("fact_warehouse", "updated_at"),
    294: ("fact_pickup", "timestamp"),
    298: ("fact_cost_record", "occurred_at"),
}
SQLITE_COMMAND = ["sqlite3", "-header", "-csv", "/workspace/logistics.sqlite"]
THOUGHT = re.compile(r"<think>(.*?)</think>", re.S)
REPORT_DAY = "date(created_at)=(SELECT MAX(date(created_at)) FROM dim_cost_analysis)"


def rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def dump_rows(path: Path, items: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for item in items:
            file.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")


def extract_thoughts(rollout: dict[str, Any]) -> list[str]:
    output = rollout["output"]
    if rollout["input"].rstrip().endswith("<think>") and not output.lstrip().startswith("<think>"):
        output = "<think>\n" + output
    return [text.strip() for text in THOUGHT.findall(output) if text.strip()]


def archive_for_train(
    pack: Path, manifest: dict[str, Any], refs: list[dict[str, Any]]
) -> dict[tuple[str, int], dict[str, Any]]:
    wanted = {(ref["rollout_file"], ref["line"]) for ref in refs}
    output = {}
    for shard in manifest["rollout_files"]:
        name = shard["file"]
        raw = (pack / "historical_rollouts" / name).read_bytes()
        if sha256(raw).hexdigest() != shard["sha256"]:
            raise ValueError(f"archived rollout changed: {name}")
        for line, text in enumerate(raw.splitlines(), 1):
            if (name, line) in wanted:
                output[(name, line)] = json.loads(text)
    if set(output) != wanted:
        raise ValueError("training rollout references are incomplete")
    return output


def dynamic_sql(task: int, sql: str) -> str:
    if task in DYNAMIC_DAYS:
        table, column = DYNAMIC_DAYS[task]
        day = f"date({column})"
        newest = f"(SELECT MAX({day}) FROM {table})"
        previous = f"(SELECT MAX({day}) FROM {table} WHERE {day} < {newest})"
        sql = sql.replace("'2026-06-28'", newest).replace("'2026-06-27'", previous)
        if task == 198:
            dept_query = f"SELECT dim_department_id FROM {table} WHERE {day} IN ({newest}, {previous})"
            sql = sql.replace("'DEP000003','DEP000030'", dept_query)
    if task in {105, 236}:
        value = (
            f"(SELECT energy_cost_ratio FROM dim_cost_analysis WHERE {REPORT_DAY} "
            "ORDER BY created_at DESC, report_id LIMIT 1)"
        )
        sql = sql.replace("2323.0", value)
    if task == 211 and "'REP000017'" in sql:
        reports = f"(SELECT report_id FROM dim_cost_analysis WHERE {REPORT_DAY})"
        sql = sql.replace("='REP000017'", f" IN {reports}")
    return sql


def rewrite_call(db: sqlite3.Connection, task: int, call: dict[str, Any]) -> dict[str, Any] | None:
    fn = call["function"]
    if fn["name"] != "bash":
        return None
    args = json.loads(fn["arguments"])
    command = shlex.split(args["command"])
    if command[:-1] != SQLITE_COMMAND:
        raise ValueError(f"unexpected SQL call in task {task}")
    original = command[-1]
    updated = dynamic_sql(task, original)
    if updated == original:
        return None
    if not original.lstrip().upper().startswith("SELECT "):
        raise ValueError(f"expected read-only SQL in task {task}")
    first = db.execute(original)
    second = db.execute(updated)
    original_rows, updated_rows = first.fetchall(), second.fetchall()
    if first.description != second.description or original_rows != updated_rows:
        raise ValueError(f"SQL replay differs for task {task}, call {call['id']}")
    args["command"] = shlex.join([*SQLITE_COMMAND, updated])
    fn["arguments"] = json.dumps(args, ensure_ascii=False, separators=(",", ":"))
    return {"tool_call_id": call["id"], "same_rows_and_columns": True, "rows": len(updated_rows)}


def tool_groups(
    calls: list[dict[str, Any]], tool_results: list[dict[str, Any]]
) -> Iterator[tuple[list[dict[str, Any]], list[dict[str, Any]]]]:
    pairs = list(zip(calls, tool_results, strict=True))
    if any(call["id"] != result["tool_call_id"] for call, result in pairs):
        raise ValueError("tool results are out of order")
    reads = [pair for pair in pairs if pair[0]["function"]["name"] != "write"]
    writes = [pair for pair in pairs if pair[0]["function"]["name"] == "write"]
    for batch in (reads, writes):
        if batch:
            yield [call for call, _ in batch], [reply for _, reply in batch]


def reorganize(
    episode: dict[str, Any], notes: list[str], db: sqlite3.Connection
) -> tuple[dict[str, Any], dict[str, Any]]:
    updated = deepcopy(episode)
    task = int(updated["task_id"].removeprefix("task_"))
    messages = updated["messages"]
    rebuilt = messages[:2]
    annotations = iter(notes)
    repairs = []
    split_rounds = 0
    i = 2
    while i < len(messages):
        message = messages[i]
        if message["role"] != "assistant":
            raise ValueError("expected the assistant after all results")
        message["reasoning_content"] = next(annotations)
        calls = message.get("tool_calls", [])
        results = messages[i + 1 : i + 1 + len(calls)]
        if calls:
            for call in calls:
                repair = rewrite_call(db, task, call)
                if repair:
                    repairs.append(repair)
            for idx, (group, returns) in enumerate(tool_groups(calls, results)):
                assistant = {**message, "tool_calls": group}
                if idx:
                    split_rounds += 1
                    assistant["reasoning_content"] = "补查的结果已经返回。将核对过的数值及其适用范围写入报告，然后读回文件确认交付。"
                rebuilt.extend([assistant, *returns])
        else:
            rebuilt.append(message)
        i += 1 + len(calls)
    if next(annotations, None) is not None:
        raise ValueError(f"too many reasoning turns for {updated['task_id']}")
    updated["messages"] = rebuilt
    return updated, {"sql_replays": repairs, "dependent_write_rounds": split_rounds}


def prepare(pack: Path, notes_file: Path, output: Path) -> None:
    manifest = json.loads((pack / "manifest.json").read_text(encoding="utf-8"))
    seed = {row["task_id"]: row for row in rows(pack / "train_tasks.jsonl")}
    val = set(manifest["validation_task_ids"])
    accepted = rows(pack / "accepted_train_sft.jsonl")
    task_ids = {row["task_id"] for row in accepted}
    if len(accepted) != 60 or len(task_ids) != len(accepted) or task_ids & val or not task_ids <= set(seed):
        raise ValueError("expected the filtered 60 training tasks")
    notes = {}
    for line in notes_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        num, *turns = line.split("|")
        task = f"task_{int(num):06d}"
        if task in notes or any(not note.strip() for note in turns):
            raise ValueError(f"invalid turn notes for {task}")
        notes[task] = turns
    if set(notes) != task_ids:
        raise ValueError("reasoning notes and accepted training tasks do not match")
    refs = {
        row["task_id"]: row["archived_rollouts"]
        for row in rows(pack / "audit_legacy_and_rollout_index.jsonl")
        if row["task_id"] in task_ids
    }
    archive = archive_for_train(pack, manifest, [ref for task_refs in refs.values() for ref in task_refs])
    db_path = pack / manifest["sandbox"]["relative_root"] / "logistics.sqlite"
    if sha256(db_path.read_bytes()).hexdigest() != manifest["database_sha256"]:
        raise ValueError("sandbox database fingerprint does not match the source pack")
    db = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    allow = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
    db.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in allow else sqlite3.SQLITE_DENY)
    new_rows, audit = [], []
    for ep in accepted:
        task = ep["task_id"]
        if ep["messages"][:2] != seed[task]["prompt"]:
            raise ValueError(f"original user and system prompts changed for {task}")
        ref_items = []
        first_thoughts = []
        for ref in refs[task]:
            key = (ref["rollout_file"], ref["line"])
            thoughts = extract_thoughts(archive[key])
            if not thoughts:
                raise ValueError(f"original reasoning is unavailable for {task}: {key}")
            ref_items.append({"file": key[0], "line": key[1], "reasoning_blocks": len(thoughts)})
            first_thoughts.append((ref, thoughts[0]))
        rebuilt, repairs = reorganize(ep, notes[task], db)
        rounds = sum(bool(m.get("tool_calls")) for m in rebuilt["messages"])
        if rounds > 6:
            raise ValueError(f"new trajectory exceeded six tool rounds: {task}")
        new_rows.append(rebuilt)
        source, opening = max(first_thoughts, key=lambda item: item[0]["legacy_reward"])
        audit.append({
            "task_id": task,
            "original_rollouts": ref_items,
            "original_opening_excerpt": {
                "file": source["rollout_file"],
                "line": source["line"],
                "text": opening[:350],
            },
            "tool_rounds": rounds,
            **repairs,
        })
    output.mkdir(parents=True, exist_ok=True)
    jsonl, parquet = output / "train_reasoning_trajectory_sft.jsonl", output / "train_reasoning_trajectory_sft.parquet"
    dump_rows(jsonl, new_rows)
    convert(jsonl, parquet)
    dump_rows(output / "source_and_replay_audit.jsonl", audit)
    report = {
        "rows": len(new_rows),
        "historical_sources": len(archive),
        "assistant_reasoning_turns": sum("reasoning_content" in m for row in new_rows for m in row["messages"]),
        "tool_round_distribution": dict(sorted(Counter(row["tool_rounds"] for row in audit).items())),
        "sql_replays": sum(len(row["sql_replays"]) for row in audit),
        "dependent_write_rounds": sum(row["dependent_write_rounds"] for row in audit),
        "parquet_sha256": sha256(parquet.read_bytes()).hexdigest(),
    }
    (output / "build_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--notes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.pack, args.notes, args.output)


if __name__ == "__main__":
    main()
