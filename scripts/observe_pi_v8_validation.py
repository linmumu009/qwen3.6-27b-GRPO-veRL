"""Observe a running single-engine PI job via local vLLM metrics and Ray log markers.

No Ray client, model calls, process attachment, or access to validation answers.
These are engine totals. Even one active request need not be the same across polls.
"""
from __future__ import annotations

import argparse
import http.client
import json
import math
import os
from pathlib import Path
import re
import time


GAUGES = {
    "num_requests_running": "running",
    "num_requests_waiting": "waiting",
    "kv_cache_usage_perc": "kv_fraction",
}
COUNTERS = {
    "generation_tokens_total": "generated",
    "prompt_tokens_total": "prompt",
    "num_preemptions_total": "preemptions",
    "time_to_first_token_seconds_count": "first_tokens",
    "time_to_first_token_seconds_sum": "ttft_seconds",
    "request_queue_time_seconds_sum": "queue_seconds",
    "request_generation_tokens_count": "finished",
    "request_generation_tokens_sum": "finished_tokens",
    "iteration_tokens_total_count": "iterations",
}
START = re.compile(rb"""test_gen_batch meta info: .*?['"]global_steps['"]:\s*(\d+)""")
FINISH = re.compile(rb"Dumped generations to .*/validation/(\d+)\.jsonl")


def metrics(text):
    values = {}
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        name = line[5:].split("{", 1)[0].split(" ", 1)[0]
        key = GAUGES.get(name) or COUNTERS.get(name)
        if name == "request_success_total":
            reason = re.search(r'finished_reason="(stop|length|abort|error|repetition)"', line)
            if reason:
                key = "end_" + reason[1]
        if key:
            value = float(line.rsplit(" ", 1)[1])
            if key in values or not math.isfinite(value):
                raise ValueError("expected finite single-engine counters")
            values[key] = value if key.endswith(("_fraction", "_seconds")) else int(value)
    if not {"running", "waiting", "generated", "first_tokens", "finished"} <= values.keys():
        raise ValueError("missing vLLM metrics")
    return values


def scrape(port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        conn.request("GET", "/metrics")
        response = conn.getresponse()
        if response.status != 200:
            raise OSError("metrics unavailable")
        return metrics(response.read(2**21).decode())
    finally:
        conn.close()


class Markers:
    def __init__(self):
        self.step = None
        self.batch = 0
        self.active = False

    def parse(self, line):
        match = START.search(line)
        if match:
            step = int(match[1])
            self.batch = self.batch + 1 if self.step == step else 1
            self.step = step
            self.active = True
            return "start"
        if b"validation generation end" in line and self.active:
            self.active = False
            return "end"
        if FINISH.search(line):
            self.step, self.batch, self.active = None, 0, False
            return "dump"

    def follow(self, stream):
        events = []
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line.endswith(b"\n"):
                stream.seek(offset)
                return events
            step, batch = self.step, self.batch
            event = self.parse(line)
            if event:
                events.append([event, step if event == "dump" else self.step, self.batch or batch])


def observe(log, port, out, *, once=False):
    import fcntl

    phase = Markers()
    with log.open("rb") as stream, out.open("a", encoding="utf-8") as dest:
        fcntl.flock(dest, fcntl.LOCK_EX | fcntl.LOCK_NB)
        phase.follow(stream)  # Recover a validation already in progress without replaying events.
        last = -math.inf
        failures = 0
        while not out.with_suffix(".stop").exists() and dest.tell() < 128 * 2**20:
            if not os.path.samestat(os.fstat(stream.fileno()), log.stat()) or log.stat().st_size < stream.tell():
                raise RuntimeError("rollouter log changed, recheck run identity")
            events = phase.follow(stream)
            now = time.monotonic()
            if events or now - last >= (5 if phase.active else 60):
                record = dict(ts_ns=time.time_ns(), monotonic_s=round(now, 4), pid=os.getpid(),
                              step=phase.step, batch=phase.batch, active=phase.active, events=events)
                try:
                    record.update(scrape(port))
                    failures = 0
                except (http.client.HTTPException, OSError, ValueError) as exc:
                    record["unavailable"] = type(exc).__name__
                    failures += 1
                record["scrape_ms"] = round((time.monotonic() - now) * 1000, 2)
                dest.write(json.dumps(record, separators=(",", ":")) + "\n")
                dest.flush()
                if failures >= 10 or (once and failures):
                    raise RuntimeError("vLLM counters unavailable")
                last = now
            if once:
                return
            time.sleep(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouter-log", required=True, type=Path)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    os.nice(10)
    observe(args.rollouter_log, args.port, args.output, once=args.once)
