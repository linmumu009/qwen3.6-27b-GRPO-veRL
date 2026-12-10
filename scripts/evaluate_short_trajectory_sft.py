#!/usr/bin/env python3
"""Run a matched, held-out PI-tool comparison against local vLLM endpoints."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import contextlib
import csv
import io
import json
from pathlib import Path
import re
import shlex
import shutil
import sqlite3
import statistics
import subprocess
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from llin_verl.pi_sqlite_cli import _connect, _execute, parse_args
from llin_verl.pi_workspace_tools import resolve_workspace_path, truncate_tool_text


def short_text(text: str, *, keep_tail: bool = False) -> str:
    result, truncated = truncate_tool_text(text, 50 * 1024, 2000, keep_tail=keep_tail)
    return result + ("\n[output truncated]" if truncated else "")


def sql_authorizer(action: int, name: str | None, detail: str | None, *_: str) -> int:
    allowed = action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_RECURSIVE)
    if action == sqlite3.SQLITE_FUNCTION:
        allowed = (detail or "").lower() not in {"load_extension", "readfile", "writefile"}
    if action == sqlite3.SQLITE_PRAGMA:
        allowed = (name or "").lower() in {"table_info", "table_xinfo", "foreign_key_list", "index_list", "index_info"}
    return sqlite3.SQLITE_OK if allowed else sqlite3.SQLITE_DENY


def safe_sqlite(workspace: Path, arguments: list[str], timeout: int) -> str:
    # Keep the CLI's existing options and output formats. Capture stdout locally
    # instead of redirecting process-global streams from concurrent tool calls.
    try:
        args = parse_args(arguments)
    except SystemExit as exc:
        raise ValueError("unsupported read-only sqlite3 command or flags") from exc
    database = resolve_workspace_path(workspace, args.database)
    if database != workspace / "logistics.sqlite" or not args.command:
        raise ValueError("sqlite3 needs /workspace/logistics.sqlite and a query argument")
    with contextlib.closing(_connect(str(database))) as db:
        deadline = time.monotonic() + timeout
        db.set_authorizer(sql_authorizer)
        db.set_progress_handler(lambda: int(time.monotonic() > deadline), 20_000)
        columns, rows = _execute(db, args.command)
    if args.json:
        return json.dumps([dict(zip(columns, row)) for row in rows], ensure_ascii=False, default=str) + "\n"
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter="," if args.csv else args.separator, lineterminator="\n")
    if args.header and columns:
        writer.writerow(columns)
    writer.writerows(rows)
    return buffer.getvalue()


def path_text(workspace: Path, expression: str) -> str:
    return resolve_workspace_path(workspace, expression).read_text(encoding="utf-8", errors="replace")


def safe_bash(workspace: Path, args: dict[str, Any]) -> str:
    command = args["command"]
    lexer = shlex.shlex(command, posix=True, punctuation_chars="|<>;&")
    lexer.whitespace_split = True
    lexer.commenters = ""
    tokens = list(lexer)
    timeout = max(1, min(int(args.get("timeout", 30)), 60))
    if not tokens or any(t in {";", "&&", "||", "&", ">", ">>", "<", "<<", "<<<"} for t in tokens):
        raise ValueError("use a single workspace command with an optional head/tail pipe")
    filters: list[str] = []
    if "|" in tokens:
        pipe = tokens.index("|")
        tokens, filters = tokens[:pipe], tokens[pipe + 1 :]
        if not filters or filters[0] not in {"head", "tail", "wc"} or "|" in filters:
            raise ValueError("only head, tail, and wc are supported after a pipe")
    name, *parameters = tokens
    if name == "sqlite3":
        out = safe_sqlite(workspace, parameters, timeout)
    elif name == "pwd" and not parameters:
        out = "/workspace\n"
    elif name == "ls":
        if any(arg.startswith("-") and not re.fullmatch(r"-[alh1]+", arg) for arg in parameters):
            raise ValueError("unsupported ls option")
        paths = [arg for arg in parameters if not arg.startswith("-")] or ["/workspace"]
        out = ""
        for value in paths:
            path = resolve_workspace_path(workspace, value)
            files = sorted(path.iterdir()) if path.is_dir() else [path]
            out += "".join(f"{file.name}\n" for file in files if file.exists())
    elif name == "cat":
        out = "".join(path_text(workspace, path) for path in parameters)
    elif name in {"head", "tail", "wc"}:
        options, paths = parameters[:-1], parameters[-1:]
        out = filter_lines(name, options, "".join(path_text(workspace, path) for path in paths))
    elif name in {"grep", "rg"}:
        # Disallow arbitrary subprocess flags and pass only verified local paths.
        options = []
        while parameters and parameters[0].startswith("-"):
            flag = parameters.pop(0)
            if re.fullmatch(r"-[inEFcH]+", flag):
                options.append(flag)
            elif flag in {"-A", "-B", "-C", "-m"} and parameters and parameters[0].isdigit():
                options.extend([flag, parameters.pop(0)])
            elif flag == "--":
                break
            else:
                raise ValueError("unsupported grep option")
        if len(parameters) < 2:
            raise ValueError("grep needs a pattern and workspace file")
        pattern, *paths = parameters
        options = [flag for flag in options if flag != "-n"] + ["-n"]
        process = subprocess.run(
            ["grep", *options, "--", pattern, *(str(resolve_workspace_path(workspace, path)) for path in paths)],
            capture_output=True, timeout=timeout, text=True, encoding="utf-8", errors="replace",
        )
        if process.returncode not in {0, 1}:
            raise ValueError(process.stderr.strip() or "grep failed")
        out = process.stdout.replace(str(workspace), "/workspace")
    else:
        raise ValueError("unsupported bash command; use read or read-only sqlite3 in /workspace")
    if filters:
        out = filter_lines(filters[0], filters[1:], out)
    return short_text(out, keep_tail=True)


def filter_lines(command: str, options: list[str], text: str) -> str:
    if command == "wc":
        if options != ["-l"]:
            raise ValueError("only wc -l is supported")
        return str(text.count("\n")) + "\n"
    n = 10
    if options:
        if len(options) == 2 and options[0] == "-n" and options[1].isdigit():
            n = int(options[1])
        elif len(options) == 1 and options[0].startswith("-") and options[0][1:].isdigit():
            n = int(options[0][1:])
        else:
            raise ValueError("unsupported head/tail/wc options")
    lines = text.splitlines(keepends=True)
    return "".join(lines[:n] if command == "head" else (lines[-n:] if n else []))


def do_tool(workspace: Path, call: dict[str, Any]) -> tuple[str, bool]:
    try:
        function = call["function"]
        args = json.loads(function["arguments"])
        name = function["name"]
        if name == "bash":
            return safe_bash(workspace, args), True
        path = resolve_workspace_path(workspace, args["path"])
        if name == "read":
            lines = path_text(workspace, args["path"]).splitlines(keepends=True)
            first = max(int(args.get("offset", 1)) - 1, 0)
            count = min(max(int(args.get("limit", 2000)), 1), 2000)
            text = "".join(lines[first : first + count])
            visible, truncated = truncate_tool_text(text, 50 * 1024, 2000, keep_tail=False)
            if truncated or first + count < len(lines):
                visible += f"\n[output truncated; continue with offset={first + visible.count(chr(10)) + 1}]"
            return visible, True
        if name not in {"write", "edit"} or path == workspace / "logistics.sqlite":
            raise ValueError("tool or write target is unavailable")
        if name == "write":
            text = args["content"]
        else:
            text = path.read_text(encoding="utf-8")
            for edit in args["edits"]:
                old = edit["oldText"]
                if not old or text.count(old) != 1:
                    raise ValueError("oldText must match exactly once")
                text = text.replace(old, edit["newText"], 1)
        size = len(text.encode("utf-8"))
        if size > 2_000_000:
            raise ValueError("file exceeds 2 MB")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return f"Wrote {size} bytes to /workspace/{path.relative_to(workspace)}.", True
    except (KeyError, TypeError, ValueError, OSError, sqlite3.Error, subprocess.SubprocessError) as exc:
        return f"{type(exc).__name__}: {exc}".replace(str(workspace), "/workspace"), False


def request_json(endpoint: str, payload: dict[str, Any] | None = None, timeout: int = 210) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode() if payload is not None else None
    request = Request(endpoint, data=body, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code}: {exc.read(1500).decode(errors='replace')}") from exc


def run_case(
    label: str, endpoint: str, task: dict[str, Any], tools: list[dict[str, Any]], workspace: Path,
    sandbox: Path, executor: ThreadPoolExecutor, max_rounds: int, max_tokens: int,
) -> dict[str, Any]:
    start = time.monotonic()
    shutil.copytree(sandbox, workspace)
    history = list(task["prompt"])
    records = []
    stats: Counter = Counter()
    answer = ""
    status = "round_limit"
    error = ""
    try:
        for _ in range(max_rounds + 1):
            reply = request_json(endpoint + "/chat/completions", {
                "model": label,
                "messages": history,
                "tools": tools,
                "tool_choice": "auto",
                "parallel_tool_calls": True,
                "temperature": 0,
                "seed": 1024,
                "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True},
            })
            choice = reply["choices"][0]
            message = choice["message"]
            calls = message.get("tool_calls") or []
            thought = message.get("reasoning_content") or message.get("reasoning") or ""
            content = message.get("content") or ""
            stats["assistant_turns"] += 1
            stats["completion_tokens"] += reply.get("usage", {}).get("completion_tokens", 0)
            stats["thinking_turns"] += bool(thought.strip())
            assistant = {"role": "assistant", "content": content}
            if thought:
                assistant["reasoning_content"] = thought
            if calls:
                assistant["tool_calls"] = calls
            history.append(assistant)
            if not calls:
                answer = content
                if choice["finish_reason"] == "length":
                    status = "output_limit"
                elif "<tool_call>" in content:
                    status = "unparsed_tool_call"
                else:
                    status = "completed" if content.strip() else "empty_answer"
                break
            if stats["tool_rounds"] == max_rounds:
                break
            stats["tool_rounds"] += 1
            stats["tool_calls"] += len(calls)
            stats["parallel_rounds"] += len(calls) > 1
            # A write/edit affects mutable workspace state, so only independent
            # read-only calls within an emitted batch execute concurrently.
            batch_start = time.monotonic()
            if any(call["function"]["name"] in {"write", "edit"} for call in calls):
                results = [do_tool(workspace, call) for call in calls]
            else:
                futures = [executor.submit(do_tool, workspace, call) for call in calls]
                results = [future.result() for future in futures]
            records.append({
                "round": stats["tool_rounds"], "tool_seconds": round(time.monotonic() - batch_start, 3),
                "calls": [
                    {"id": call["id"], "name": call["function"]["name"], "ok": ok}
                    for call, (_, ok) in zip(calls, results, strict=True)
                ],
            })
            for call, (output, ok) in zip(calls, results, strict=True):
                history.append({"role": "tool", "tool_call_id": call["id"], "content": output})
                stats["tool_errors"] += not ok
    except (RuntimeError, URLError, TimeoutError, KeyError, ValueError) as exc:
        status, error = "request_error", str(exc)
    result = {
        "task_id": task["task_id"], "model": label, "status": status, "error": error,
        "seconds": round(time.monotonic() - start, 3), "final_answer": answer, "rounds": records,
        "messages": history, "workspace": str(workspace),
    }
    return {**result, **{k: stats[k] for k in ("tool_rounds", "tool_calls", "parallel_rounds",
        "tool_errors", "assistant_turns", "completion_tokens", "thinking_turns")}}


def model_batch(
    label: str, endpoint: str, tasks: list[dict[str, Any]], tools: list[dict[str, Any]], args: argparse.Namespace,
) -> dict[str, Any]:
    start = time.monotonic()
    done = []
    with (args.output / f"{label}.jsonl").open("x", encoding="utf-8", buffering=1) as file:
        with ThreadPoolExecutor(max_workers=args.concurrency) as cases, ThreadPoolExecutor(max_workers=16) as tools_pool:
            pool = [cases.submit(run_case, label, endpoint, task, tools,
                args.output / "workspaces" / label / task["task_id"], args.sandbox, tools_pool,
                args.max_rounds, args.max_tokens) for task in tasks]
            for future in as_completed(pool):
                row = future.result()
                done.append(row)
                file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                print(label, row["task_id"], row["status"], row["tool_rounds"], row["tool_calls"], row["seconds"],
                    flush=True)
    data = {
        "tasks":len(done), "status":dict(Counter(r["status"] for r in done)),
        "batch_seconds":round(time.monotonic() - start, 3),
        "median_seconds":statistics.median(r["seconds"] for r in done),
        "median_tool_rounds":statistics.median(r["tool_rounds"] for r in done),
        "median_tool_calls":statistics.median(r["tool_calls"] for r in done),
        "total_tool_calls":sum(r["tool_calls"] for r in done),
        "total_tool_errors":sum(r["tool_errors"] for r in done),
        "completion_tokens":sum(r["completion_tokens"] for r in done),
    }
    (args.output / f"{label}.summary.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--tools", type=Path, required=True)
    parser.add_argument("--sandbox", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=None, help="run one model on this local port")
    parser.add_argument("--model", choices=("base", "sft"))
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-rounds", type=int, default=12)
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--ids", nargs="+")
    args = parser.parse_args()
    if bool(args.model) != bool(args.port):
        parser.error("--model and --port must be used together")
    tools = json.loads(args.tools.read_text(encoding="utf-8"))
    tasks = [json.loads(line) for line in args.tasks.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(tasks) != 16 or any(row["split"] != "validation" for row in tasks):
        raise ValueError("expected the 16 held-out validation tasks")
    if args.ids:
        tasks = [row for row in tasks if row["task_id"] in set(args.ids)]
        if len(tasks) != len(set(args.ids)):
            raise ValueError("unknown validation task ID")
    args.output = args.output.resolve()
    args.sandbox = args.sandbox.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    endpoints = {args.model: args.port} if args.model else {"base":18764, "sft":18765}
    for label, port in endpoints.items():
        response = request_json(f"http://127.0.0.1:{port}/v1/models", timeout=20)
        if label not in {item["id"] for item in response["data"]}:
            raise ValueError(f"wrong model on port {port}")
    with ThreadPoolExecutor(max_workers=len(endpoints)) as batches:
        results = {label:batches.submit(model_batch, label, f"http://127.0.0.1:{port}/v1", tasks, tools, args)
            for label, port in endpoints.items()}
        for label, future in results.items():
            print(label, json.dumps(future.result()), flush=True)


if __name__ == "__main__":
    main()
