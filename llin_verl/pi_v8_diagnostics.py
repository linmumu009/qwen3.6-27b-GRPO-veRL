"""Content-free, per-attempt traces for single-host PI validation and optional training."""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
import json
import logging
import os
from pathlib import Path
import time


_current = ContextVar("pi_validation_request", default=None)
_warned = False


def _warn():
    global _warned
    if not _warned:
        _warned = True
        logging.getLogger(__name__).warning("PI validation diagnostic unavailable in pid %d", os.getpid())


def _emit(meta, event, **values):
    """One append per event, no locks between actors. Never fail a rollout for diagnostics."""
    try:
        folder = Path(meta["directory"])
        pid = os.getpid()
        row = {key: value for key, value in meta.items() if key != "directory"}
        row.update(event=event, ts_ns=time.time_ns(), pid=pid, **values)
        line = (json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode()
        fd = os.open(folder / f"requests-{pid}.jsonl", os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
        try:
            if os.write(fd, line) != len(line):
                _warn()
        finally:
            os.close(fd)
    except Exception:
        _warn()


@contextmanager
def validation_scope(trajectory, kwargs, directory, *, train_directory=None):
    meta = None
    train = not trajectory["validate"]
    if not train or train_directory:
        try:
            meta = dict(directory=train_directory if train else directory,
                        step=int(trajectory["step"]), split="train" if train else "validation",
                        task_id=str((kwargs.get("extra_info") or {}).get("task_id", "")),
                        request_id=str(kwargs["__llin_request_id"]), attempt=0)
            _emit(meta, "trajectory_start")
        except Exception:
            _warn()
    token = _current.set(meta)
    try:
        yield
    except BaseException as exc:
        if train and meta is not None:
            _emit(meta, "trajectory_exit", error_type=type(exc).__name__)
        raise
    else:
        if train and meta is not None:
            _emit(meta, "trajectory_exit", error_type=None)
    finally:
        _current.reset(token)


def dispatch(logical_id, physical_id):
    """Link physical retries without changing either ID or the sampling parameters."""
    current = _current.get()
    if current is None or current["request_id"] != str(logical_id):
        return None
    current["attempt"] += 1
    meta = dict(current, physical_id=physical_id, sent_ns=time.time_ns())
    _emit(meta, "dispatch")
    return meta


def received(meta):
    if meta is not None:
        _emit(meta, "client_received")


class _Progress:
    def __init__(self, meta, kind, version):
        self.meta = dict(meta, server_step=version, output_kind=kind, received_ns=time.time_ns())
        self.count = 0
        self.first = self.last = self.stats = self.reason = None
        self.tail = None
        self.timer = None

    def update(self, output):
        try:
            if not output.outputs:
                return
            piece = output.outputs[0]
            self.reason = piece.finish_reason
            self.stats = getattr(output, "metrics", None) or self.stats
            ids = piece.token_ids
            count = len(ids)
            if self.meta["output_kind"] == "DELTA":
                count += self.count
            if count <= self.count:
                return
            self.count = count
            self.last = time.time_ns()
            # Keep only a reference to the current chunk. Never serialize token IDs or text.
            self.tail = ids
            if self.first is None:
                self.first = self.last
                self.record("first_output")
        except Exception:
            _warn()

    def record(self, event, **extra):
        try:
            # RequestStateStats timestamps share the engine's monotonic clock.
            # Do not subtract them from our wall-clock nanosecond timestamps.
            stamps = {key: getattr(self.stats, key, None) or None for key in
                      ("queued_ts", "scheduled_ts", "first_token_ts", "last_token_ts")}
            repeat = None
            if self.tail is not None and len(self.tail) >= 128:
                tail = self.tail[-128:]
                repeat = round(1 - len(set(zip(tail, tail[1:], tail[2:], tail[3:]))) / 125, 4)
            _emit(self.meta, event, tokens=self.count, first_output_ns=self.first,
                  last_output_ns=self.last, engine_monotonic_s=stamps,
                  repeated_4gram_fraction_128=repeat, finish_reason=self.reason, **extra)
        except Exception:
            _warn()

    def tick(self):
        self.record("progress")
        self.timer = asyncio.get_running_loop().call_later(10, self.tick)


@contextmanager
def track_stream(meta, params, version):
    if meta is None:
        yield None
        return
    kind = getattr(getattr(params, "output_kind", None), "name", "UNKNOWN")
    progress = _Progress(meta, kind, version)
    progress.record("server_start")
    progress.timer = asyncio.get_running_loop().call_later(10, progress.tick)
    try:
        yield progress
    except BaseException as exc:
        progress.record("server_exception", error_type=type(exc).__name__)
        raise
    else:
        progress.record("server_end")
    finally:
        progress.timer.cancel()
