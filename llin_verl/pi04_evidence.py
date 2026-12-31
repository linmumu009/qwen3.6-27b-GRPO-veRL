"""PI 04. Use the delivered one-cell JSON contract and replay only bounded read-only SQL."""
from __future__ import annotations

from contextlib import closing
from random import Random
from datetime import date, datetime, timedelta
from decimal import Decimal
import hashlib
import re
import sqlite3

from llin_verl.pi_v8_named import strict_json
from llin_verl.pi_v8_sql import TABLES, STATUS, displayed, query, restrict, sqlite_call, _reverse_ties

CONTRACT06 = "pi06_work_orders_v1"
CONTRACT = "pi04-evidence-v12-ac"


def expected(fields, columns, values):
    if not fields:
        if values != ["超范围"]:
            raise ValueError("invalid refusal reference")
        return {"status": "超范围", "result": {}}
    by_col = dict(zip(columns, values, strict=True))
    if set(by_col) != {v["source_column"] for v in fields.values()} or len(by_col) != len(fields):
        raise ValueError("invalid SQL binding")
    missing = values == ["缺数据"]
    if missing and not all(v.get("nullable") for v in fields.values()):
        raise ValueError("unexpected missing value")
    return dict(status="信息不足" if missing else "已完成",
                result={k: None if missing else by_col[v["source_column"]] for k, v in fields.items()})


def answer_error(text, target):
    try:
        if "\n" in text or "\r" in text:
            return "format_multiline"
        obj = strict_json(text, decimal=True)
    except (ValueError, RecursionError, TypeError, ArithmeticError):
        return "format_invalid_json"
    if not isinstance(obj, dict) or set(obj) != {"status", "result"}:
        return "format_top_level"
    result = obj["result"]
    if not isinstance(result, dict) or result.keys() != target["result"].keys():
        return "format_fields"
    if obj["status"] != target["status"]:
        return "wrong_status"
    for key, want in target["result"].items():
        value = result[key]
        if type(want) in (int, float, Decimal):
            if type(value) is not Decimal or not value.is_finite():
                return "format_type"
            want = Decimal(str(want))
        if value != want:
            return "incorrect_value"
    return ""


def parsed(command):
    # Parse literal CLI arguments only. Neither the workspace nor the verifier runs a shell.
    call = sqlite_call(command)
    if not call or not re.match(r"(?i)^(select|with)\b", call[0]):
        raise ValueError("use sqlite3 /workspace/logistics.sqlite with one SELECT or WITH statement")
    return call


def run_query(db, call):
    with closing(sqlite3.connect(db.resolve(strict=True).as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
        restrict(conn)
        sql, flags, sep = call
        names, rows = query(conn, sql)
        output = displayed(names, rows, flags, sep)
        if len(output.encode()) > 50_000:
            raise ValueError("PI SQL result too large")
        return output + "\n", rows


def read_only_bash(workspace, command):
    if not isinstance(command, str) or len(command) > 100_000:
        raise ValueError("invalid PI command")
    return run_query(workspace / "logistics.sqlite", parsed(command))[0], True


def _world(g, seed):
    """Small deterministic fixtures with changed answers, nulls, tied/zero groups and time boundaries."""
    days = g["days"]
    start = datetime.fromisoformat(days[0] if days else "2026-05-01")
    start += timedelta(hours=int((g.get("clock") or "00:00")[:2]))
    count = (datetime.fromisoformat(days[-1]).date() - start.date()).days + 1 if days else 1
    rows = {d: [] for d in TABLES}
    domains = g["domains"]

    def add(domain, when, waybill, state, hours=80, who=1, site=1):
        rows[domain].append((waybill, str(when), who, site, hours, state))

    if g["op"] == "join":
        a, b = domains
        sign = 1 if g["order"] == "after" else -1
        lo, hi = g.get("min_hours", 0) * 3600, g["gap_hours"] * 3600
        for j, gap in enumerate((lo, hi, lo - 1, hi + 1, -hi, (lo + hi)//2, hi, hi, hi, hi)):
            at = start + timedelta(seconds={6: -1, 7: count*86400, 8: count*86400-1}.get(j, 0))
            tag = f"W{j}"
            add(a, at, tag, STATUS[g["status"]] if j != 9 else "pending_other")
            for _ in range(2):
                add(b, at + timedelta(seconds=sign * gap), tag, STATUS[g["other"]])
            if seed and j <= seed:
                add(a, at, tag + "x", STATUS[g["status"]])
                add(b, at + timedelta(seconds=sign * hi), tag + "x", STATUS[g["other"]])
            add(a, at, tag + "y", STATUS[g["status"]])
            add(b, at + timedelta(seconds=sign * hi), tag + "y", "pending_other")
        return rows
    threshold = int(g["metrics"][0][4:]) if g["metrics"][0].startswith("over") else 72
    for j, d in enumerate(domains):
        for i in range(-1, count + 1):
            group = j if len(domains) > 1 else i // g.get("span", 1)
            when = start + timedelta(days=i)
            if seed == 0:
                n = 3  # ties
            elif seed == 1:
                n = (i * i + 3 * j + i + 2) % 13 + 1
            elif seed == 2:
                n = 1 if group == 0 else (i % 3 + 1) * 5
            elif seed == 5:
                n = 10 if i % g.get("span", 2) == 0 else 1
            else:
                n = (i * 17 + group * 7 + seed * 3 + i * group) % 19 + 1
            if i in (-1, count):
                n = 21
            for k in range(n):
                state = STATUS.get(g.get("scope_status"), "completed")
                hours = threshold + 1
                if seed and (k % 5 == 1 or (seed == 2 and group == 0)):
                    state = "failed" if state == "completed" else "completed"
                    hours = threshold
                if seed and k % 4 == 2:
                    state = "pending" if seed % 2 else "exception"
                uid, loc = (k + i*2) % 13, (k + i*3) % 17
                if seed == 3 and i == 0 and k == 0 and g.get("guard"):
                    uid = loc = hours = None
                if seed == 4 and i == -1 and k == 0:
                    uid = loc = hours = None
                if seed and not g.get("guard") and k == 3:
                    hours = None
                offset = [0, 1, 86399, 36000, 72000][k % 5]
                add(d, when + timedelta(seconds=offset), f"W{i}-{k}", state, hours, uid, loc)
    return rows


def _orders(g, seed):
    """PI 06 release fixtures, preserving its random draws and SQL column order."""
    rng = Random(seed)
    data = {d: [] for d in TABLES}
    panel = g["cards"] or [[g["domain"], "2026-05-01", "2026-05-26", 8, g["code"], g["limit"], 0]]
    for j, (d, a, b, h, s, limit, _) in enumerate(panel):
        if seed == 0 or seed % 5 == 1 and j % 3 == 1:
            continue
        for i in range(rng.randint(45, 98) if seed > 9 else rng.randint(4, 15)):
            key = f"W{j%3}-{i}"
            dt = rng.choice(
                [
                    a,
                    str(date.fromisoformat(a) + timedelta(days=1)),
                    b,
                    str(date.fromisoformat(b) + timedelta(days=1)),
                ]
            )
            t = f"{dt} {rng.choice([h-1,h,h+1]):02d}:00:00"
            val = rng.choice([None, limit, limit + 1, limit + 1, limit + 120])
            code = rng.choice([STATUS[s], STATUS[s], None, "completed"])
            data[d].append((t, val, code, None, rng.choice([None, "X", "Y", str(i // 2)]), key))
            if g["op"] in ("bridge", "ahead") and rng.randrange(3) == 0:
                sign = 1 if g["op"] == "bridge" else -1
                seconds = rng.choice(
                    [
                        g["lo"] * 3600 - 1,
                        g["lo"] * 3600,
                        g["hi"] * 3600,
                        g["hi"] * 3600 + 1,
                        -g["hi"] * 3600,
                    ]
                )
                at = str(datetime.fromisoformat(t) + timedelta(seconds=seconds * sign))
                data[g["peer"]].append((at, None, STATUS[g["code"]], None, None, key))
    return {d: [(w, t, u, loc, hours, st) for t, hours, st, u, loc, w in rows] for d, rows in data.items()}


def _challenge(g, seed):
    db = sqlite3.connect(":memory:")
    for d, records in (_orders if "cards" in g else _world)(g, seed).items():
        table = TABLES[d]
        db.execute(f"CREATE TABLE {table}({table[5:]}_id TEXT PRIMARY KEY,waybill_no TEXT,"
                   "timestamp TEXT,operator_id TEXT,location TEXT,duration_hours REAL,status TEXT,remark TEXT)")
        db.executemany(f"INSERT INTO {table} VALUES(?,?,?,?,?,?,?,NULL)",
                       [(str(n), *row) for n, row in enumerate(records)])
    restrict(db)
    return db


def _one(rows):
    if len(rows) == 1 and len(rows[0]) == 1 and isinstance(rows[0][0], str):
        return rows[0][0]
    return ""


def counterexamples(task, sql):
    goal = task["goal"]
    check_ties = goal["op"] == "rank" and "cards" not in goal
    reverse = _reverse_ties(sql) if check_ties else None
    for seed in range(20 if "cards" in goal else 6):
        with closing(_challenge(goal, seed)) as db:
            names, gold = query(db, task["gold_sql"])
            if "cards" in goal and gold == [(None,)] and task["delivery"].get("legacy_missing"):
                gold = [("缺数据",)]
            if len(gold) != 1 or None in gold[0]:
                return "UNKNOWN", "fixture_inconclusive"
            target = expected(task["delivery"]["fields"], names, list(gold[0]))
            if answer_error(_one(query(db, sql)[1]), target):
                return "FAIL", "sql_counterexample"
            if seed == 0 and reverse:
                # A useless secondary key may look correct due to SQLite's incidental order.
                changed = _one(query(db, reverse)[1])
                if changed and not answer_error(changed, target):
                    return "UNKNOWN", "tie_rule_unverified"
            if seed == 0 and check_ties and not reverse:
                return "UNKNOWN", "tie_rule_unverified"
    return "PASS", "correct_with_business_evidence"


def judge(text, task, folder, events):
    error = answer_error(text, task["expected"])
    if error:
        return "FAIL", error
    if task["goal"]["op"] == "write":
        return ("FAIL", "tool_on_refusal") if events else ("PASS", "read_only_refusal")
    dag = task["evidence"]
    seen = {}
    if any(type(e.get("assistant_turn_index")) is not int or e["assistant_turn_index"] < 1 for e in events):
        return "UNKNOWN", "invalid_tool_turn"
    ordered = sorted(events, key=lambda e: e["assistant_turn_index"])
    for event in ordered:
        if event["name"] in ("write", "edit"):
            return "FAIL", "unexpected_write"
        if event["name"] != "read" or not event["ok"]:
            continue
        path = event["arguments"]["path"].strip().removeprefix("/workspace/").removeprefix("./")
        turn = event["assistant_turn_index"]
        if path in dag and all(seen.get(parent, turn) < turn for parent in dag[path]):
            if hashlib.sha256(event["response_preview"].encode()).hexdigest() == task["files"][path]:
                seen.setdefault(path, turn)
    if not dag or seen.keys() != dag.keys():
        return "FAIL", "missing_or_out_of_order_documents"
    calls = [e for e in ordered if e["name"] == "bash" and e["ok"]
             and e["assistant_turn_index"] > max(seen.values())]
    if not calls:
        return "FAIL", "missing_sql_after_read"
    event = calls[-1]
    call = parsed(event["arguments"]["command"])
    output, rows = run_query(folder / "logistics.sqlite", call)
    if event.get("response_truncated") or output != event["response_preview"]:
        return "UNKNOWN", "unverified_output"
    if answer_error(_one(rows), task["expected"]):
        return "FAIL", "sql_delivery_mismatch"
    referenced = set(re.findall(r"\bfact_[a-z]+\b", call[0].lower()))
    if not {TABLES[d] for d in task["goal"]["domains"]} <= referenced:
        return "FAIL", "missing_required_table"
    return counterexamples(task, call[0])
