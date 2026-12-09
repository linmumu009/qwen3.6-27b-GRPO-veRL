#!/usr/bin/env python3
"""Convert accepted tool trajectories to lossless Qwen/veRL SFT Parquet."""

from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq


def convert_row(row: dict[str, Any]) -> dict[str, str]:
    task_id, sample_id = row["task_id"], row["sample_id"]
    messages, tools = row["messages"], row["tools"]
    if not isinstance(task_id, str) or not task_id or not isinstance(sample_id, str) or not sample_id:
        raise ValueError("task_id and sample_id must be nonempty strings")
    if len(messages) < 3 or [message["role"] for message in messages[:2]] != ["system", "user"]:
        raise ValueError("trajectory must start with the original system and user messages")
    final = messages[-1]
    if final["role"] != "assistant" or final.get("tool_calls") or not final["content"].strip():
        raise ValueError("trajectory must end with a final assistant answer")

    allowed = {tool["function"]["name"] for tool in tools}
    used_ids: set[str] = set()
    pending: deque[str] = deque()
    for message in messages[2:-1]:
        if pending:
            if message["role"] != "tool" or message["tool_call_id"] != pending.popleft():
                raise ValueError("tool results must follow their calls in the same order")
            continue
        if message["role"] != "assistant" or not message.get("tool_calls"):
            raise ValueError("expected a batch of assistant tool calls")
        for call in message["tool_calls"]:
            call_id, function = call["id"], call["function"]
            if not call_id or call_id in used_ids or function["name"] not in allowed:
                raise ValueError("duplicate or missing call ID, or unknown tool")
            arguments = function["arguments"]
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            if not isinstance(arguments, dict):
                raise ValueError("function.arguments must decode to an object")
            function["arguments"] = arguments
            used_ids.add(call_id)
            pending.append(call_id)
    if pending:
        raise ValueError("trajectory ends before all tool results arrive")

    # Struct columns would add absent parameters as null and reorder schema keys.
    return {
        "task_id": task_id,
        "sample_id": sample_id,
        "messages": json.dumps(messages, ensure_ascii=False, separators=(",", ":")),
        "tools": json.dumps(tools, ensure_ascii=False, separators=(",", ":")),
    }


def convert(source: Path, output: Path) -> int:
    if source.resolve() == output.resolve():
        raise ValueError("output must differ from input")
    if output.suffix != ".parquet":
        raise ValueError("output must have a .parquet suffix")

    rows = []
    seen: set[tuple[str, str]] = set()
    with source.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = convert_row(json.loads(line))
                key = (row["task_id"], row["sample_id"])
                if key in seen:
                    raise ValueError("duplicate trajectory")
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{source}:{line_number}: {exc}") from exc
            seen.add(key)
            rows.append(row)
    if not rows:
        raise ValueError("input contains no trajectories")

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, prefix=f".{output.stem}-", suffix=".tmp", delete=False) as file:
        temporary_path = Path(file.name)
    try:
        pq.write_table(pa.Table.from_pylist(rows), temporary_path, compression="zstd")
        temporary_path.replace(output)
    finally:
        temporary_path.unlink(missing_ok=True)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    count = convert(args.input, args.output)
    print(json.dumps({"rows": count, "parquet": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
