#!/usr/bin/env python3
"""Benchmark one or both logistics models through their HTTPS APIs."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from getpass import getpass
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
from statistics import median
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener


@dataclass(frozen=True)
class Endpoint:
    model: str
    key_env: str

    @property
    def base_url(self) -> str:
        return f"https://{self.model}.my.zspt.myzsjd.com/v1"


ENDPOINTS = (
    Endpoint("logistics-llm", "LOGISTICS_4CARD_API_KEY"),
    Endpoint("logistics-llm-2", "LOGISTICS_8CARD_API_KEY"),
)
MODEL_ALIASES = {"logistics-llm-step120-8npu": "logistics-llm-2"}
PROMPTS = (
    "解释运输时效、派送时效与签收时效的差异，并给出例子。",
    "为包裹首次派送失败设计核查与重新派送流程，说明各环节责任。",
    "写出仓库入库异常的处理清单，分别讨论件数差异和包装破损。",
    "说明如何按天分析物流妥投率下降，列出应该检查的维度和原因。",
    "写一份给客服的末端站点积压处理指南，并给出升级条件。",
    "给出跨城市干线车辆临时取消后的运输调度方案，说明先后顺序。",
)
MIN_DECODE_SPAN_S = 0.05
PROGRESS_INTERVAL_S = 60


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Authorization is scoped to the named endpoint, including on errors.
        return None


HTTP = build_opener(NoRedirect())


class InvalidSample(ValueError):
    pass


@dataclass(frozen=True)
class Measurement:
    prompt_tokens: int
    completion_tokens: int
    ttft_s: float
    total_s: float
    stream_span_s: float
    e2e_tps: float
    decode_tps: float | None


def request_json(endpoint: Endpoint, route: str, key: str, payload=None, timeout=30):
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    data = None
    if payload is not None:
        headers.update({"Content-Type": "application/json", "Accept": "text/event-stream"})
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return HTTP.open(Request(endpoint.base_url + route, data, headers), timeout=timeout)


def sse_events(response):
    event = []
    for raw_line in response:
        line = raw_line.decode("utf-8").rstrip("\r\n")
        if line.startswith("data:"):
            event.append(line[5:].removeprefix(" "))
        elif not line and event:
            yield "\n".join(event)
            event.clear()
    if event:
        yield "\n".join(event)


def measure(endpoint, key, prompt, max_tokens, timeout, *, progress=False):
    payload = {
        "model": endpoint.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "min_tokens": max_tokens,
        "ignore_eos": True,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    started = time.perf_counter()
    first = last = finished = None
    usage = None
    observed_chunks = 0
    next_progress = started + PROGRESS_INTERVAL_S
    with request_json(endpoint, "/chat/completions", key, payload, timeout) as response:
        if response.headers.get_content_type() != "text/event-stream":
            raise InvalidSample("expected an SSE response")
        for event in sse_events(response):
            now = time.perf_counter()
            if event == "[DONE]":
                finished = now
                break
            try:
                chunk = json.loads(event)
            except json.JSONDecodeError as exc:
                raise InvalidSample("invalid SSE JSON") from exc
            if "error" in chunk:
                raise InvalidSample("stream reported an API error")
            if chunk.get("usage") is not None:
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                    if first is None:
                        first = now
                    last = now
                    observed_chunks += 1
            if progress and now >= next_progress:
                print(f"{endpoint.model}: {now - started:.0f} s elapsed, "
                      f"{observed_chunks} output chunks received", flush=True)
                next_progress = now + PROGRESS_INTERVAL_S

    if first is None or last is None or finished is None or usage is None:
        raise InvalidSample("incomplete stream, output, or token usage")
    completion_tokens = usage.get("completion_tokens")
    prompt_tokens = usage.get("prompt_tokens")
    if type(completion_tokens) is not int or completion_tokens != max_tokens:
        observed = completion_tokens if type(completion_tokens) is int else "n/a"
        raise InvalidSample(f"expected {max_tokens} completion tokens; got {observed}")
    if type(prompt_tokens) is not int or prompt_tokens < 1:
        raise InvalidSample("prompt usage was not reported")

    decode_time = last - first
    total_time = finished - started
    return Measurement(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        ttft_s=first - started,
        total_s=total_time,
        stream_span_s=decode_time,
        e2e_tps=completion_tokens / total_time,
        decode_tps=(completion_tokens - 1) / decode_time if decode_time >= MIN_DECODE_SPAN_S else None,
    )


def problem(exc):
    if isinstance(exc, HTTPError):
        exc.close()
        return f"HTTP {exc.code}"
    if isinstance(exc, InvalidSample):
        return str(exc)
    if isinstance(exc, URLError):
        return type(exc.reason).__name__
    return type(exc).__name__


def model_check(endpoint, key, timeout):
    with request_json(endpoint, "/models", key, timeout=timeout) as response:
        models = json.load(response).get("data", [])
    if endpoint.model not in {model.get("id") for model in models}:
        raise InvalidSample("expected model ID is missing from /models")


def run_sample(endpoint, key, prompt, round_number, max_tokens, timeout):
    row = {"round": round_number, "model": endpoint.model}
    print(f"{round_number:02d} {endpoint.model}: starting {max_tokens} output tokens", flush=True)
    try:
        result = measure(endpoint, key, prompt, max_tokens, timeout, progress=True)
        row.update(status="ok", **asdict(result))
        rate = "n/a" if result.decode_tps is None else f"{result.decode_tps:.2f}"
        print(f"{round_number:02d} {endpoint.model}: first output {result.ttft_s:.3f} s, "
              f"total {result.total_s:.3f} s, end-to-end {result.e2e_tps:.2f} tok/s, "
              f"decode {rate} tok/s", flush=True)
    except (URLError, OSError, ValueError, HTTPException) as exc:
        row.update(status="error", error=problem(exc))
        print(f"{round_number:02d} {endpoint.model}: {row['error']}", flush=True)
    return row


def summarize(rows, endpoints=ENDPOINTS):
    complete_rounds = {
        round_number
        for round_number in {row["round"] for row in rows}
        if sum(row["round"] == round_number and row["status"] == "ok" for row in rows) == len(endpoints)
    }
    summary = {}
    count_label = "pairs" if len(endpoints) == 2 else "samples"
    for endpoint in endpoints:
        samples = [
            row for row in rows
            if row["model"] == endpoint.model and row["round"] in complete_rounds
        ]
        medians = {}
        for metric in ("ttft_s", "total_s", "e2e_tps", "decode_tps"):
            values = [row[metric] for row in samples if row[metric] is not None]
            medians[metric] = median(values) if values else None
        summary[endpoint.model] = {
            count_label: len(samples),
            "batched_streams": sum(row["decode_tps"] is None for row in samples),
            **medians,
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=6, help="Measured requests per endpoint (default: 6)")
    parser.add_argument(
        "--model",
        choices=tuple(endpoint.model for endpoint in ENDPOINTS) + tuple(MODEL_ALIASES),
        help="Benchmark only one endpoint",
    )
    parser.add_argument("--prompt-tag", help="Reuse the same generated prompts across server configurations")
    parser.add_argument("--max-tokens", type=int, default=128, help="Fixed output tokens per request")
    parser.add_argument("--timeout", type=float, default=60, help="Connection and read timeout in seconds")
    parser.add_argument("--parallel-pair", action="store_true", help="Start both endpoints together within each round")
    parser.add_argument("--check", action="store_true", help="Check the selected /models endpoints without keys")
    parser.add_argument("--output", type=Path, help="Write timing and token counts to a new JSON file")
    args = parser.parse_args()
    if args.rounds < 1 or args.max_tokens < 2 or args.timeout <= 0:
        parser.error("require at least one round, at least two output tokens, and a positive timeout")
    if args.output and args.output.exists():
        parser.error("--output must name a new file")
    if args.model and args.parallel_pair:
        parser.error("--parallel-pair requires both endpoints")
    if args.prompt_tag and not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", args.prompt_tag):
        parser.error("--prompt-tag must contain 1–48 ASCII letters, digits, underscores, or hyphens")
    selected_model = MODEL_ALIASES.get(args.model, args.model)
    endpoints = tuple(
        endpoint for endpoint in ENDPOINTS if not selected_model or selected_model == endpoint.model
    )

    if args.check:
        for endpoint in endpoints:
            try:
                model_check(endpoint, "", args.timeout)
                status = "HTTP 200, expected model listed"
            except (URLError, OSError, ValueError, HTTPException) as exc:
                status = problem(exc)
            print(f"{endpoint.model}: {status}")
        return 0

    keys = {}
    for endpoint in endpoints:
        key = os.environ.get(endpoint.key_env)
        if not key and sys.stdin.isatty():
            key = getpass(f"API Key for {endpoint.model}: ")
        if not key or not key.strip():
            parser.error(f"missing API Key for {endpoint.model}; set {endpoint.key_env}")
        keys[endpoint.model] = key.strip()

    for endpoint in endpoints:
        try:
            model_check(endpoint, keys[endpoint.model], args.timeout)
            measure(endpoint, keys[endpoint.model], "预热：解释物流签收的基本流程。", min(128, args.max_tokens), args.timeout)
        except (URLError, OSError, ValueError, HTTPException) as exc:
            print(f"{endpoint.model} warmup failed: {problem(exc)}", file=sys.stderr)
            return 1

    started_at = datetime.now(timezone.utc)
    run_label = args.prompt_tag or started_at.strftime("%Y%m%dT%H%M%S%f")
    rows = []
    for round_number in range(1, args.rounds + 1):
        order = endpoints if round_number % 2 else endpoints[::-1]
        scenario = PROMPTS[(round_number - 1) % len(PROMPTS)]
        prompt = f"批次 {run_label}，演练案例 {round_number:02d}。请用中文分点回答：{scenario}"
        jobs = [
            (endpoint, keys[endpoint.model], prompt, round_number, args.max_tokens, args.timeout)
            for endpoint in order
        ]
        if args.parallel_pair:
            with ThreadPoolExecutor(max_workers=len(jobs)) as executor:
                futures = [executor.submit(run_sample, *job) for job in jobs]
                rows.extend(future.result() for future in futures)
        else:
            rows.extend(run_sample(*job) for job in jobs)

    summary = summarize(rows, endpoints)
    report = {
        "started_at_utc": started_at.isoformat(),
        "prompt_tag": run_label,
        "output_tokens": args.max_tokens,
        "rounds": args.rounds,
        "parallel_pair": args.parallel_pair,
        "summary": summary,
        "samples": rows,
    }
    print(json.dumps(summary, indent=2))
    if args.output:
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(report, output, indent=2)
            output.write("\n")
    return 0 if all(row["status"] == "ok" for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
