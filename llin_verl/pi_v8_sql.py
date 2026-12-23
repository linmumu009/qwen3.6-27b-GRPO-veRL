"""PI v8 evidence checks. Replay SQL, never a model-authored shell command."""
from __future__ import annotations

import csv
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
import io
import json
import math
from pathlib import Path
import random
import re
import shlex
import sqlite3

TABLES = dict(揽收="fact_pickup", 分拣="fact_sorting", 干线="fact_transit",
              派送="fact_delivery", 签收="fact_pod")
STATUS = dict(已完成="completed", 待处理="pending", 异常="exception", 失败="failed")
FIELDS = "timestamp,duration_hours,status,operator_id,location"
RANK = {"winner", "top_day"}
WORLDS = 16


def rounded(value):
    return float(Decimal(str(value)).quantize(Decimal(".01"), rounding=ROUND_HALF_UP))


def aggregate(metric, rows):
    if metric == "n":
        return len(rows)
    if metric in ("sites", "operators"):
        i = 4 if metric == "sites" else 3
        return len({r[i] for r in rows if r[i] is not None})
    times = sorted(Decimal(str(r[1])) for r in rows if r[1] is not None)
    if metric == "filled":
        return len(times)
    if metric == "avg":
        return sum(times) / len(times)
    if metric == "total":
        return sum(times)
    if metric == "low":
        return times[0]
    if metric == "peak":
        return times[-1]
    if re.fullmatch(r"p\d+", metric):
        return times[(len(times) * int(metric[1:]) + 99) // 100 - 1]
    raise ValueError(metric)


def reference(goal, records):
    """Independent row calculation. Return both final values and unrounded operands."""
    op, domains, days = goal["op"], goal["domains"], goal["days"]
    if op == "write":
        return ["超范围"], []
    offset = timedelta(hours=int(goal["clock"][:2]))
    groups = {}
    for domain in domains:
        for row in records[domain]:
            if goal["status"] and row[2] != STATUS[goal["status"]]:
                continue
            day = (datetime.fromisoformat(row[0]) - offset).date().isoformat() if days else ""
            groups.setdefault((domain, day), []).append(row)
    if op == "top_day":
        labels = sorted(d for _, d in groups if days[0] <= d <= days[1])
        parts = [aggregate(goal["metrics"][0], groups[domains[0], d]) for d in labels]
    else:
        labels = domains
        parts = []
        for i, metric in enumerate(goal["metrics"]):
            day = days[i if op == "delta" else 0] if days else ""
            key = domains[i % len(domains)], day
            rows = groups.get(key, []) if op == "audit" else groups[key]
            parts.append(aggregate(metric, rows))
    if op in RANK:
        result = [labels[parts.index(max(parts))]]
    elif op == "delta":
        result = [rounded(parts[1] - parts[0])]
    elif op == "audit":
        result = parts + ["缺数据" if not parts[0] or parts[0] != parts[1] else rounded(aggregate("avg", rows))]
    else:
        result = [rounded(x) for x in parts]
    return result, parts


def real_records(conn, domains):
    return {d: conn.execute(f"SELECT {FIELDS} FROM {TABLES[d]}").fetchall() for d in set(domains)}


def challenge(goal, seed):
    """Vary dates, NULLs, effective shift boundaries, branch wins, near ties and ties."""
    rng = random.Random(9827 + seed)
    op = goal["op"]
    dates = goal["days"] or ["2026-05-01"]
    first, last = date.fromisoformat(dates[0]), date.fromisoformat(dates[-1])
    span = (last - first).days + 1
    offset = int(goal["clock"][:2])
    result = {}
    for k, name in enumerate(dict.fromkeys(goal["domains"])):
        data = []
        for i in range(-1, span + 1):
            midnight = datetime.combine(first + timedelta(days=i), datetime.min.time())
            start = midnight + timedelta(hours=offset)
            branch = k if op == "winner" else i
            # An exact tie must pick the first, a tiny lead must pick the second.
            edge = op in RANK and seed < 4 and 0 <= i < span
            n = 6 if edge else rng.randrange(5, 23)
            for j in range(n):
                stamp = start + timedelta(minutes=[0, 1439, 500][j % 3])
                code = rng.choice(list(STATUS.values()))
                # Represent individual durations exactly in SQLite.
                duration = rng.randrange(1, 1600) / 8
                if edge:
                    duration = 10.0
                    if seed in (1, 2) and branch == 1 and j == 0:
                        duration += .003 if seed == 1 else .01
                    if seed == 3 and branch == 0:
                        duration = 1.0
                elif op == "audit":
                    code = STATUS[goal["status"]] if j != 2 else "other"
                    if seed % 2 and (j == 0 or seed == 15):
                        duration = None
                elif j > 0 and rng.random() < .25:
                    duration = None
                data.append((stamp.isoformat(" "), duration, code, str(rng.randrange(6)), str(rng.randrange(8))))
        rng.shuffle(data)
        result[name] = data
    return result


def fixture(conn, records):
    for domain, rows in records.items():
        table = TABLES[domain]
        conn.execute(f"CREATE TABLE {table}({table[5:]}_id TEXT PRIMARY KEY,waybill_no TEXT,"
                     "timestamp TEXT,operator_id TEXT,location TEXT,duration_hours REAL,status TEXT,remark TEXT)")
        conn.executemany(f"INSERT INTO {table} VALUES(?,?,?,?,?,?,?,?)",
                         [(f"I{i}", f"W{i}", t, who, where, hours, status, None)
                          for i, (t, hours, status, who, where) in enumerate(rows)])


def restrict(conn):
    def allowed(code, name, detail, db, _trigger):
        if code in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
            return sqlite3.SQLITE_OK
        if code == sqlite3.SQLITE_READ and (name in TABLES.values() or (db is None and detail == "")):
            return sqlite3.SQLITE_OK
        if code == sqlite3.SQLITE_FUNCTION and (detail or "").lower() not in {
            "load_extension", "readfile", "writefile", "random", "randomblob", "zeroblob",
        }:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    conn.execute("PRAGMA query_only=ON")
    if hasattr(conn, "setlimit"):
        conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 512_000)
        conn.setlimit(sqlite3.SQLITE_LIMIT_COLUMN, 100)
    conn.set_authorizer(allowed)


def query(conn, sql):
    if not re.match(r"(?i)^\s*(SELECT|WITH)\b", sql) or len(sql) > 32000:
        raise ValueError("not a bounded query")
    budget = iter(range(3000))
    conn.set_progress_handler(lambda: int(next(budget, None) is None), 1000)
    cur = conn.execute(sql)
    names = [c[0] for c in cur.description]
    rows = cur.fetchmany(202)
    if len(rows) > 201:
        raise ValueError("not a summary")
    return names, rows


def sqlite_call(command):
    """Parse only stand-alone PI sqlite3 calls. Do not evaluate substitutions or pipelines."""
    here = re.fullmatch(r"([^<>\n]+?)\s*<<\s*'?(\w+)'?\s*\n(.*?)\n\2\s*", command, re.S)
    args = shlex.split(here[1] if here else command)
    if not args or args.pop(0) != "sqlite3":
        return None
    flags = set()
    sep = "|"
    while args and args[0].startswith("-"):
        flag = args.pop(0)
        if flag == "-separator" and args and len(args[0]) == 1:
            sep = args.pop(0)
        elif flag not in ("-header", "-csv", "-json", "-readonly"):
            return None
        flags.add(flag)
    if here:
        args.append(here[3])
    if len(args) != 2 or args[0] not in {"logistics.sqlite", "./logistics.sqlite", "/workspace/logistics.sqlite"}:
        return None
    return args[1].strip(), flags, "," if "-csv" in flags else sep


def displayed(names, rows, flags, sep):
    if "-json" in flags:
        return json.dumps([dict(zip(names, r)) for r in rows], ensure_ascii=False)
    output = io.StringIO()
    writer = csv.writer(output, delimiter=sep, lineterminator="\n")
    if "-header" in flags:
        writer.writerow(names)
    writer.writerows(rows)
    return output.getvalue().rstrip("\n")


def output_matches(preview, expected):
    # PiWorkspaceTool appends a newline and stderr. An Ascend login shell
    # with no devices emits exactly this diagnostic even on a successful query.
    actual = preview.rstrip("\r\n")
    return actual in (expected, expected + "\n\ncan not use command: npu-smi info")


# Only literal, quoted one-statement invocations. A separator inside SQL is
# data. Do not tokenize arbitrary shell, expand substitutions or run commands.
_SQLITE_PART = re.compile(
    r"""sqlite3[ \t]+(?P<flags>(?:-(?:readonly|json|header|csv)[ \t]+)*)"""
    r"""(?:\./|/workspace/)?logistics\.sqlite[ \t]+"""
    r"""(?P<arg>"[^"\\$\x60]*"|'[^']*')(?:[ \t]+2(?:>/dev/null|>&1))?""")
_JOIN = re.compile(r"[ \t]*(?:&&|;|\r?\n)\s*")
_PIPE = re.compile(r"""[ \t]*\|[ \t]*python3[ \t]+-c[ \t]+(?:"([^"\\$\x60]*)"|'([^']*)')""")
_SORTED_HOURS = re.compile(
    r"SELECT\s+(?P<cols>\w+(?:\s*,\s*\w+)*)\s+FROM\s+(?P<table>fact_\w+)\s+"
    r"WHERE\s+duration_hours\s+IS\s+NOT\s+NULL\s+ORDER\s+BY\s+duration_hours(?:\s+ASC)?\s*;?",
    re.I)


def _percentile_print(script, p):
    """Recognize one fixed JSON -> nearest-rank print. Never evaluate the AST."""
    import ast

    if len(script) > 1024:
        return None
    try:
        body = ast.parse(script.strip()).body
        if len(body) not in (6, 7) or not isinstance(body[0], ast.Import):
            return None
        modules = body[0].names
        if (len(modules) != 3 or {m.name for m in modules} != {"math", "sys", "json"}
                or any(m.asname for m in modules)):
            return None
        assignments = body[1:5]
        if not all(isinstance(a, ast.Assign) and len(a.targets) == 1 and isinstance(a.targets[0], ast.Name)
                   for a in assignments):
            return None
        names = [a.targets[0].id for a in assignments]
        if len(set(names)) != 4 or set(names) & {"json", "sys", "math", "len", "print"}:
            return None
        load, second, third, fourth = (ast.unparse(a.value) for a in assignments)
        if load != "json.load(sys.stdin)":
            return None
        projection = assignments[1].value
        if isinstance(projection, ast.ListComp):
            # Only a one-to-one projection. Filtering, reordering or mapping a
            # different column invalidates both the sample size and the rank.
            raw, data, size, rank = names
            if len(projection.generators) != 1 or not isinstance(projection.generators[0].target, ast.Name):
                return None
            item = projection.generators[0].target.id
            if second != f"[{item}['duration_hours'] for {item} in {raw}]":
                return None
            count, position, value = third, fourth, f"{data}[{rank} - 1]"
        else:
            data, size, rank, value = names
            count, position = second, third
            if fourth != f"{data}[{rank} - 1]['duration_hours']":
                return None
        if (count != f"len({data})"
                or position not in (f"math.ceil({size} * {p / 100})", f"math.ceil({p / 100} * {size})")):
            return None
        pieces, fields = [], []
        for stmt in body[5:]:
            if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
                return None
            call = stmt.value
            if not (isinstance(call.func, ast.Name) and call.func.id == "print"
                    and len(call.args) == 1 and not call.keywords and isinstance(call.args[0], ast.JoinedStr)):
                return None
            if pieces:
                pieces.append("\n")
            before = len(fields)
            for part in call.args[0].values:
                if isinstance(part, ast.Constant) and re.fullmatch(r"[\w :：.,，%()=-]+", part.value):
                    pieces.append(part.value)
                elif isinstance(part, ast.FormattedValue) and part.conversion == -1 and part.format_spec is None:
                    fields.append(ast.unparse(part.value))
                    pieces.append(len(fields) - 1)
                else:
                    return None
            if len(fields) == before:
                return None
        return pieces if fields == [size, rank, value] else None
    except (SyntaxError, ValueError, RecursionError):
        return None


def _percentile_query(conn, sql, script, percentiles):
    source = _SORTED_HOURS.fullmatch(sql)
    if not source or source["table"].lower() not in percentiles:
        raise ValueError("unrecognized percentile source")
    table = source["table"].lower()
    columns = re.split(r"\s*,\s*", source["cols"])
    if (columns.count("duration_hours") != 1 or len(set(columns)) != len(columns)
            or not set(columns) <= set(FIELDS.split(",")) | {"waybill_no", "remark", table[5:] + "_id"}):
        raise ValueError("unrecognized projection")
    _, _, p = percentiles[table]
    pieces = _percentile_print(script, p)
    if not pieces:
        raise ValueError("unsupported transformation")
    # Recompute the model's dynamic offset inside every challenge database.
    # Materialize only the count and the one selected value, never a raw dump.
    source_sql = sql.removesuffix(";")
    count = f"SELECT COUNT(*) FROM ({source_sql})"
    size = query(conn, count)[1][0][0]
    rank = math.ceil(size * (p / 100))
    offset = f"CAST(CEIL(({count}) * {p / 100}) AS INTEGER) - 1"
    bound = f"SELECT duration_hours FROM ({source_sql} LIMIT 1 OFFSET ({offset}))"
    _, rows = query(conn, bound)
    if not rows or not size:
        raise ValueError("empty percentile")
    values = (size, rank, rows[0][0])
    shown = "".join(str(values[x]) if type(x) is int else x for x in pieces)
    return [(bound, rows)], shown


def _batch_output(conn, command, percentiles):
    """All segments must succeed and their combined stdout must be observed."""
    text = command.strip()
    if len(text) > 32000:
        raise ValueError("oversized command")
    pos, queries, outputs = 0, [], []
    while len(queries) < 4:
        part = _SQLITE_PART.match(text, pos)
        if not part:
            break
        flags = set(part["flags"].split())
        sql = part["arg"][1:-1].strip()
        pipe = _PIPE.fullmatch(text, part.end())
        if pipe and not queries and flags == {"-json"} and percentiles:
            return _percentile_query(conn, sql, pipe[1] or pipe[2] or "", percentiles)
        names, rows = query(conn, sql)
        if not rows or len(rows) + sum(len(r) for _, r in queries) > 201:
            raise ValueError("not a bounded nonempty summary")
        queries.append((sql, rows))
        outputs.append(displayed(names, rows, flags, "," if "-csv" in flags else "|"))
        if part.end() == len(text):
            return queries, "\n".join(outputs)
        join = _JOIN.match(text, part.end())
        if not join:
            break
        pos = join.end()
    raise ValueError("unsupported command sequence")


def _observed_queries(conn, cmd, preview, named, percentiles):
    call = sqlite_call(cmd)
    if call is not None:
        sql, flags, sep = call
        if not re.match(r"(?i)^(SELECT|WITH)\b", sql):
            return [], ""
        names, rows = query(conn, sql)
        queries, shown = [(sql, rows)], displayed(names, rows, flags, sep)
    elif not re.search(r"(?i)\bsqlite3\b", cmd):
        return [], ""
    elif named:
        queries, shown = _batch_output(conn, cmd, percentiles)
    else:
        return [], "unsupported_sql"
    return (queries, "") if output_matches(preview, shown) else ([], "unverified_output")


_ORDER_TOKEN = re.compile(
    r"""--[^\n]*|/\*.*?\*/|'(?:''|[^'])*'|"(?:[^"]|"")*"|\[(?:[^\]])*\]|"""
    r"\x60[^\x60]*\x60|\w+|[^\s]", re.S)


def _reverse_ties(sql):
    """Reverse only non-primary ORDER BY terms for an in-memory tie probe."""
    tokens = [m for m in _ORDER_TOKEN.finditer(sql) if not m[0].startswith(("--", "/*"))]
    words = [m[0].lower() for m in tokens]
    changes = {}
    for i, word in enumerate(words):
        if word != "order" or words[i+1:i+2] != ["by"]:
            continue
        depth, start = 0, i + 2
        for j in range(start, len(words) + 1):
            token = words[j] if j < len(words) else ";"
            if not depth and token in {",", "limit", "offset", ")", ";", "union", "rows", "range", "groups"}:
                if start > i + 2 and j > start:
                    end = j - 2 if words[j-2:j] in (["nulls", "first"], ["nulls", "last"]) else j
                    last = tokens[end - 1]
                    direction = words[end - 1]
                    if direction in ("desc", "asc"):
                        changes[last.start()] = (last.end(), "ASC" if direction == "desc" else "DESC")
                    else:
                        changes[last.end()] = (last.end(), " DESC")
                if token != ",":
                    break
                start = j + 1
            depth += int(token == "(") - int(token == ")")
    for pos in sorted(changes, reverse=True):
        end, replacement = changes[pos]
        sql = sql[:pos] + replacement + sql[end:]
    return sql if changes else None


def ranking_rule(sql):
    source = re.sub(r"'(?:''|[^'])*'|--[^\n]*|/\*.*?\*/", " ", sql, flags=re.S)
    source = re.sub(r'["\x60\[\]]', "", source.lower())
    if re.search(r"\b(round|printf|trunc|format)\s*\(", source):
        return "premature_rounding"
    return "" if _reverse_ties(sql) else "missing_tie_rule"


def _tie_hits(conn, sql, hits, goal, parts):
    # SQLite may happen to emit the earliest day / first UNION branch even
    # with a constant key. Reversal must pick the last tied label in the
    # *same* cell. Complete tables and operand evidence need no such test.
    tied = [i for i, x in enumerate(parts) if x == max(parts)]
    if len(tied) < 2 or not any(kind == "answer" for kind, _, _ in hits):
        return hits
    if goal["op"] == "winner":
        last = goal["domains"][tied[-1]]
    else:
        last = (date.fromisoformat(goal["days"][0]) + timedelta(days=tied[-1])).isoformat()
    reversed_sql = _reverse_ties(sql)
    rows = query(conn, reversed_sql)[1] if reversed_sql else []
    return {hit for hit in hits if hit[0] != "answer" or rows and rows[0][hit[1]] == last}


def equal(actual, expected, exact=False):
    if isinstance(expected, str):
        return actual == expected
    if type(actual) not in (float, int) or not math.isfinite(actual):
        return False
    if math.isclose(actual, float(expected), abs_tol=1e-8, rel_tol=1e-12):
        return True
    return not exact and rounded(actual) == rounded(expected)


def _date_key(value, days, clock):
    """Bind an unambiguous printed calendar label to one requested day."""
    if not isinstance(value, str):
        return None
    value = re.sub(r"\s+", "", value)
    shift = {"06:00": "晨班", "08:00": "早班", "12:00": "午班"}.get(clock)
    if shift:
        value = re.sub(rf"(?<=日)(?:{shift}(?:日报|业务日)?|业务日|日报)$", "", value)
    match = re.fullmatch(r"(?:(\d{4})[-年/])?(\d{1,2})[-月/](\d{1,2})日?", value)
    if not match:
        return None
    suffix = f"-{int(match[2]):02}-{int(match[3]):02}"
    found = [day for day in days if day.endswith(suffix) and (not match[1] or day[:4] == match[1])]
    return found[0] if len(found) == 1 else None


def _ordered_days(sql, days):
    """A single numeric column needs explicit date order plus replay in every world."""
    code = re.sub(r"""--[^\n]*|/\*.*?\*/|'(?:''|[^'])*'|"(?:""|[^"])*"|\x60[^\x60]*\x60|\[[^\]]*\]""",
                  " ", sql, flags=re.S)
    if re.search(r"\bGROUP\s+BY\b", code, re.I):
        order = re.search(r"\bORDER\s+BY\s+((?:date|substr|strftime)\s*\([^;]*?\)|timestamp)"
                          r"\s*(ASC|DESC)?\s*;?\s*$", code, re.I)
        if order and re.search(r"\btimestamp\b", order[1], re.I):
            return (1, 0) if (order[2] or "").upper() == "DESC" else (0, 1)
    if (len(re.findall(r"\bUNION\s+ALL\b", code, re.I)) != 1
            or re.search(r"\b(?:ORDER|GROUP)\s+BY\b|--|/\*", sql, re.I)):
        return None
    branches = re.split(r"\bUNION\s+ALL\b", sql, flags=re.I)
    if len(branches) != 2:
        return None
    # An interval may also mention the next day as its exclusive end.
    starts = []
    for branch in branches:
        where = re.split(r"\bWHERE\b", branch, maxsplit=1, flags=re.I)
        if len(where) != 2:
            return None
        stamp = re.search(r"""['"](\d{4}-\d\d-\d\d)(?=[ T'"])""", where[1])
        if not stamp or stamp[1] not in days:
            return None
        starts.append(days.index(stamp[1]))
    return tuple(starts) if sorted(starts) == [0, 1] else None


def _daily_table_hits(sql, rows, goal, expected, parts):
    """An exhaustive calendar-ordered table is not a top-1 ranking query."""
    if (goal["op"] != "top_day" or len(rows) != len(parts) or len(rows) < 2
            or any(len(row) != 2 for row in rows)
            or re.search(r"\b(?:LIMIT|OFFSET|UNION|INTERSECT|EXCEPT|ROUND|PRINTF|TRUNC|FORMAT)\b|--|/\*", sql, re.I)
            or not re.fullmatch(
                r"SELECT\s+DATE\s*\([^()]+\)\s+(?:AS\s+)?(\w+)\s*,\s*"
                r"(?:MAX|MIN|SUM|AVG|COUNT)\s*\([^)]+\)(?:\s+(?:AS\s+)?\w+)?\s+FROM\b"
                r".+?\bGROUP\s+BY\b.+?\bORDER\s+BY\s+\1(?:\s+ASC)?\s*;?\s*", sql, re.I | re.S)):
        return set()
    start = date.fromisoformat(goal["days"][0])
    if not all(day == (start + timedelta(days=i)).isoformat() and equal(value, parts[i], exact=True)
               for i, (day, value) in enumerate(rows)):
        return set()
    # max returns the first occurrence. Check the explicit priority on ties
    # in each world as well as every date and unrounded metric above.
    return {("grouped", "chronological", 0)} if max(rows, key=lambda r: r[1])[0] == expected[0] else set()


def _matches(rows, goal, expected, parts, *, grouped=False, sql="", named=False):
    """Track the same result cell through every world. Parallel branches can supply different cells."""
    hits = set()
    op = goal["op"]
    if not rows:
        return hits
    if op in RANK:
        for j, cell in enumerate(rows[0]):
            if cell == expected[0]:
                hits.add(("answer", j, 0))
    # A complete table is also a proof. For example, a model can query both
    # daily totals together, then report their difference in the final turn.
    if grouped and op in {"winner", "top_day", "delta"} and len(rows) == len(parts):
        keys = goal["domains"] if op == "winner" else goal["days"]
        if op == "top_day":
            start = date.fromisoformat(keys[0])
            keys = [(start + timedelta(days=i)).isoformat() for i in range(len(parts))]
        for i in range(len(rows[0])):
            mapping = {(_date_key(row[i], keys, goal["clock"]) if op == "delta" else row[i]): row for row in rows}
            if set(mapping) != set(keys):
                continue
            for j in range(len(rows[0])):
                if all(equal(mapping[key][j], part, exact=True) for key, part in zip(keys, parts)):
                    hits.add(("grouped", (i, j), 0))
        if op == "delta" and len(rows[0]) == 1:
            order = _ordered_days(sql, keys)
            if order and all(equal(row[0], parts[i], exact=True) for row, i in zip(rows, order)):
                hits.add(("grouped", ("ordered", order), 0))
    if len(rows) == 1 or op == "stats" and len(rows) == len(expected):
        for i, row in enumerate(rows):
            for j, cell in enumerate(row):
                if op not in RANK:
                    for idx, value in enumerate(expected):
                        if equal(cell, value):
                            hits.add(("answer", (i, j), idx))
                if op in ("delta", "winner") and len(rows) == 1:
                    for idx, value in enumerate(parts):
                        if equal(cell, value, exact=True):
                            hits.add(("operand", (i, j), idx))
                # The assistant can infer incompleteness from verified counts
                # alone. A SQL status column, if supplied, must itself generalize.
                if op != "audit":
                    continue
                # In a named response the model must explicitly give both counts and
                # a null mean when incomplete. Allow a query to also return a partial
                # AVG, but never infer the result from a literal text status column.
                numeric = (all(v is None or type(v) in (float, int) for v in row) if named
                           else len(row) <= 2 and all(type(v) in (float, int) for v in row))
                if numeric:
                    for idx, value in enumerate(parts):
                        if equal(cell, value, exact=True):
                            hits.add(("operand", (i, j), idx))
                    if named and (expected[2] == "缺数据" or equal(cell, expected[2])):
                        # A mean is needed only on complete data. The same cell
                        # must supply the correct value in every complete world.
                        hits.add(("conditional_mean", (i, j), 2))
    return hits


def _complete(hits, goal, expected):
    indices = {idx for kind, _, idx in hits if kind == "answer"}
    operands = {idx for kind, _, idx in hits if kind == "operand"}
    return (any(kind == "grouped" for kind, _, _ in hits)
            or indices >= set(range(len(expected)))
            or goal["op"] == "audit" and operands >= {0, 1}
            and (expected[-1] == "缺数据" or any(kind == "conditional_mean" for kind, _, _ in hits))
            or goal["op"] in ("delta", "winner") and operands >= set(range(len(goal["metrics"]))))


@lru_cache(maxsize=1024)
def _challenge_data(goal_json, seed):
    goal = json.loads(goal_json)
    if seed == WORLDS:
        # A distinct world for nearest-rank queries. The original worlds
        # contain NULLs but no legitimate zero. Keep all of them, including
        # their original sample sizes, and add a zero-heavy population.
        records = {}
        for k, name in enumerate(dict.fromkeys(goal["domains"])):
            values = [None] * 3 + [0] * 37 + list(range(1 + 100 * k, 64 + 100 * k))
            random.Random(9827 + k).shuffle(values)
            records[name] = [("2026-05-01 12:00:00", x, "completed", "1", "1") for x in values]
        return records, reference(goal, records)
    for attempt in range(12):
        records = challenge(goal, seed + WORLDS * attempt)
        expected, parts = reference(goal, records)
        # SQLite builds vary on exact decimal half cents after AVG. Vary
        # only the synthetic input, never the accepted answer or tolerance.
        if goal["op"] == "audit" and parts[0] == parts[1]:
            avg_goal = dict(goal, op="stats", metrics=["avg"])
            _, checks = reference(avg_goal, records)
        else:
            checks = parts if goal["op"] == "stats" else []
        if not any(Decimal(x) * 100 % 1 == Decimal(".5") and float(x) * 8 % 1 for x in checks):
            return records, (expected, parts)
    raise RuntimeError("ambiguous rounding fixtures")


_OFFSET = re.compile(
    r"SELECT\s+duration_hours(?:\s+AS\s+\w+)?\s+FROM\s+(?P<table>fact_\w+)\s+"
    r"WHERE\s+duration_hours\s+IS\s+NOT\s+NULL(?:\s+AND\s+duration_hours\s*(?:!=|<>)\s*'')?\s+"
    r"ORDER\s+BY\s+(?:duration_hours|CAST\s*\(\s*duration_hours\s+AS\s+REAL\s*\))"
    r"(?:\s+ASC)?\s+LIMIT\s+1\s+OFFSET\s+(?P<offset>\d+)\s*;?", re.I)


def _counted_offset(sql, goal, turn, counts):
    """Recognize a count in an earlier observation followed by a rank lookup.

    Only a literal offset in a narrowly defined all-records percentile lookup
    can be rebound. The count cell must track non-null rows in every world.
    """
    if goal["op"] != "stats" or goal["days"] or goal["status"]:
        return None
    match = _OFFSET.fullmatch(sql)
    if not match:
        return None
    table = match["table"].lower()
    for i, metric in enumerate(goal["metrics"]):
        domain = goal["domains"][i % len(goal["domains"])]
        if TABLES[domain] != table or not re.fullmatch(r"p\d+", metric):
            continue
        p = int(metric[1:])
        for when, source, col, count in counts:
            if when >= turn or (count * p + 99) // 100 - 1 != int(match["offset"]):
                continue
            if re.search(rf"\bFROM\s+{table}\b", source, re.I):
                return source, col, domain, p, match.start("offset"), match.end("offset")
    return None


def _rebind(conn, sql, binding, records):
    if not binding:
        return sql
    source, col, domain, p, start, end = binding
    _, totals = query(conn, source)
    count = sum(r[1] is not None for r in records[domain])
    if len(totals) != 1 or totals[0][col] != count:
        raise ValueError("earlier count does not generalize")
    return sql[:start] + str((count * p + 99) // 100 - 1) + sql[end:]


# Named results: bind only an observed percentile position, never a whole
# expression or an arbitrary result cell. Keep the literal contract unchanged.
_ALIAS = r"(?:\s+(?:AS\s+)?\w+)?"
_VALUE = r"(?:duration_hours|ROUND\s*\(\s*duration_hours\s*,\s*2\s*\))" + _ALIAS
_LABEL = r"'(?P<label>\w+)'" + _ALIAS + r"\s*,\s*"
_SOURCE = (r"\s+FROM\s+(?P<table>fact_\w+)\s+WHERE\s+duration_hours\s+IS\s+NOT\s+NULL"
           r"(?:\s+AND\s+duration_hours\s*(?:!=|<>)\s*'')?")
_SORT = (r"ORDER\s+BY\s+(?:duration_hours|CAST\s*\(\s*duration_hours\s+AS\s+REAL\s*\))"
         r"(?:\s+ASC)?(?:\s*,\s*timestamp(?:\s+(?:ASC|DESC))?)?")
_AT_OFFSET = re.compile(
    r"SELECT\s+(?:" + _LABEL + r")?" + _VALUE + _SOURCE + r"\s+" + _SORT
    + r"\s+LIMIT\s+(?P<limit>[1-9][0-9]{0,2})\s+OFFSET\s+(?P<offset>[0-9]{1,12})", re.I)
_AT_ROW = re.compile(
    r"SELECT\s+" + _VALUE + r"\s+FROM\s*\(\s*SELECT\s+duration_hours\s*,\s*"
    r"ROW_NUMBER\s*\(\s*\)\s+OVER\s*\(\s*" + _SORT + r"\s*\)\s+(?:AS\s+)?(?P<rn>\w+)"
    r"(?:\s*,\s*COUNT\s*\(\s*\*\s*\)\s+OVER\s*\(\s*\)" + _ALIAS + r")?"
    + _SOURCE + r"\s*\)" + _ALIAS + r"\s+WHERE\s+(?P=rn)\s*=\s*"
    r"(?:(?P<rank>[0-9]{1,12})|CEIL\s*\(\s*(?P<ratio>0?\.[0-9]{1,12})\s*\*\s*"
    r"(?P<count>[0-9]{1,12})\s*\))", re.I)
_UNION_ITEM = re.compile(
    r"SELECT\s+" + _LABEL + r"(?:duration_hours\s+FROM\s+)?"
    r"\(\s*(?P<lookup>SELECT\s+[^;]+)\s*\)" + _ALIAS, re.I)


@dataclass(frozen=True)
class _Position:
    index: int
    domain: str
    percentile: int
    kind: str
    span: tuple[int, int]
    cell: tuple[int, int]

    def literal(self, records):
        n = sum(r[1] is not None for r in records[self.domain])
        if self.kind == "count":
            return n
        return (n * self.percentile + 99) // 100 - int(self.kind == "offset")


def _positions(sql, percentiles):
    """Recognize direct lookups or one single-row lookup per UNION ALL arm."""
    if not percentiles:
        return ()
    arms = re.split(r"\s+UNION\s+ALL\s+", sql.removesuffix(";").strip(), flags=re.I)
    if len(arms) > len(percentiles):
        return ()
    positions = []
    start = 0
    for row, arm in enumerate(arms):
        start = sql.index(arm, start)
        wrapper = _UNION_ITEM.fullmatch(arm) if len(arms) > 1 else None
        if len(arms) > 1 and not wrapper:
            return ()
        lookup = wrapper["lookup"] if wrapper else arm
        match = _AT_OFFSET.fullmatch(lookup) or _AT_ROW.fullmatch(lookup)
        if not match:
            return ()
        fields = match.groupdict()
        if wrapper and (fields.get("limit") != "1" or fields.get("label")):
            return ()
        table = match["table"].lower()
        if table not in percentiles:
            return ()
        idx, domain, p = percentiles[table]
        label = wrapper["label"] if wrapper else fields.get("label")
        if label and label.lower() not in (domain, table, table[5:]):
            return ()
        if fields.get("ratio") and Decimal(fields["ratio"]) * 100 != p:
            return ()
        kind = next(k for k in ("offset", "rank", "count") if fields.get(k))
        base = start + (wrapper.start("lookup") if wrapper else 0)
        span = (base + match.start(kind), base + match.end(kind))
        positions.append(_Position(idx, domain, p, kind, span, (row, int(bool(label)))))
        start += len(arm)
    return tuple(positions)


def _position_sql(sql, positions, records):
    # Replace digits from right to left so all spans stay relative to the
    # original SQL, even when the challenge has a different number of rows.
    for pos in reversed(positions):
        start, end = pos.span
        sql = sql[:start] + str(pos.literal(records)) + sql[end:]
    return sql


def _position_hits(positions, rows, expected):
    # Multi-row LIMIT is evidence only for the first value at the exact offset.
    hits = set()
    for pos in positions:
        i, j = pos.cell
        if i < len(rows) and j < len(rows[i]) and equal(rows[i][j], expected[pos.index]):
            hits.add(("lookup_" + pos.kind, pos.cell, pos.index))
    return hits


def _observed_sizes(sql, rows, percentiles, records):
    """Keep all plausible cells until the same cell survives every challenge."""
    if not percentiles or len(rows) > len(percentiles) or not re.search(r"\b(?:COUNT|SUM)\s*\(", sql, re.I):
        return set()
    hits = set()
    has_ceil = re.search(r"\bCEIL\s*\(", sql, re.I)
    for table, (idx, domain, p) in percentiles.items():
        if not re.search(rf"\bFROM\s+{table}\b", sql, re.I):
            continue
        count = sum(r[1] is not None for r in records[domain])
        rank = (count * p + 99) // 100
        for i, row in enumerate(rows):
            for j, cell in enumerate(row):
                if cell == count:
                    hits.add(("size", (i, j), idx))
                if cell == rank and has_ceil:
                    hits.add(("rank", (i, j), idx))
    return hits


def _supported_hits(candidates):
    # Candidates stay in turn order. A parallel sibling cannot supply the
    # count for a lookup. A CEIL(ratio * n) literal needs n, not just a rank.
    first = {}
    hits = set()
    for _, evidence, _, turn in candidates:
        for kind, cell, idx in evidence:
            if kind in ("size", "rank"):
                if type(turn) is int and turn > 0:
                    first.setdefault((kind, idx), turn)
            elif kind.startswith("lookup_"):
                if type(turn) is not int or turn < 1:
                    continue
                has_size = first.get(("size", idx), turn) < turn
                has_rank = first.get(("rank", idx), turn) < turn
                if has_size or (kind != "lookup_count" and has_rank):
                    hits.add(("answer", cell, idx))
            else:
                hits.add((kind, cell, idx))
    return hits


def verify_evidence(database: Path, goal, expected, events, *, claims=(), named=False):
    """Check observed output on the frozen DB plus independent row-calculated worlds."""
    candidates = []
    percentiles = {}
    if named and goal["op"] == "stats" and not goal["days"] and not goal["status"]:
        for i, metric in enumerate(goal["metrics"]):
            if re.fullmatch(r"p\d+", metric):
                domain = goal["domains"][i % len(goal["domains"])]
                if TABLES[domain] in percentiles:
                    # A bare lookup cannot identify which percentile is meant.
                    percentiles.clear()
                    break
                percentiles[TABLES[domain]] = (i, domain, int(metric[1:]))
    error = "missing_sql"
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
        real = real_records(conn, goal["domains"])
        actual, parts = reference(goal, real)
        if actual != expected:
            raise RuntimeError("gold_drift")
        for kind, idx, value in claims:
            if kind == "operand":
                target = parts[idx]
            else:
                domain = goal["domains"][idx % len(goal["domains"])]
                n = sum(r[1] is not None for r in real[domain])
                if kind == "rank":
                    target = (n * int(goal["metrics"][idx][1:]) + 99) // 100
                elif kind == "valid":
                    target = n
                elif kind == "missing":
                    target = len(real[domain]) - n
                else:
                    raise ValueError("unknown explanation claim")
            if not equal(value, target, exact=True):
                return "inconsistent_explanation"
        restrict(conn)
        counts = []
        for event in sorted(events, key=lambda e: e.get("assistant_turn_index", 0)):
            if event["name"] != "bash" or not event.get("ok") or event.get("response_truncated"):
                continue
            cmd = event["arguments"].get("command", "")
            try:
                queries, problem = _observed_queries(conn, cmd, event["response_preview"], named, percentiles)
                if problem:
                    error = problem
                    continue
                for sql, rows in queries:
                    turn = event.get("assistant_turn_index", 0)
                    if (not percentiles and turn and len(rows) == 1 and re.search(r"\bCOUNT\s*\(", sql, re.I)
                            and goal["op"] == "stats"):
                        for j, cell in enumerate(rows[0]):
                            if type(cell) is int and cell > 0:
                                counts.append((turn, sql, j, cell))
                    ordered = re.search(r"\border\s+by\b", sql, re.I)
                    if goal["op"] in RANK:
                        if ordered or len(rows) == 1 and expected[0] in rows[0]:
                            problem = ranking_rule(sql)
                            if problem:
                                daily = _daily_table_hits(sql, rows, goal, expected, parts) if named else set()
                                if daily:
                                    candidates.append((sql, daily, (), turn))
                                else:
                                    error = problem
                                continue
                    positions = _positions(sql, percentiles)
                    if positions:
                        if _position_sql(sql, positions, real) != sql:
                            error = "wrong_query_result"
                            continue
                        hits = _position_hits(positions, rows, expected)
                    else:
                        hits = _matches(rows, goal, expected, parts, grouped=not ordered or goal["op"] == "delta",
                                        sql=sql, named=named)
                    if not hits:
                        error = "wrong_query_result"
                    if percentiles and not positions:
                        hits.update(_observed_sizes(sql, rows, percentiles, real))
                    if not hits:
                        continue
                    binding = positions if percentiles else _counted_offset(sql, goal, turn, counts)
                    if not percentiles and binding and _rebind(conn, sql, binding, real) != sql:
                        continue
                    candidates.append((sql, hits, binding, turn))
            except (ValueError, sqlite3.Error, csv.Error, OverflowError):
                error = "unsupported_sql"
    # A count alone must not convert an unsupported lookup (UNKNOWN) to a
    # failed counterexample. Only answer candidates warrant challenge replay.
    if not any(kind not in ("size", "rank") for _, hits, _, _ in candidates for kind, _, _ in hits):
        return error
    goal_json = json.dumps(goal, ensure_ascii=False, sort_keys=True)
    zero_probe = (goal["op"] == "stats" and not goal["days"] and not goal["status"]
                  and any(re.fullmatch(r"p\d+", m) for m in goal["metrics"]))
    for seed in range(WORLDS + int(zero_probe)):
        records, (target, operands) = _challenge_data(goal_json, seed)
        survivors = []
        with closing(sqlite3.connect(":memory:")) as conn:
            fixture(conn, records)
            restrict(conn)
            for sql, hits, binding, turn in candidates:
                try:
                    if ("grouped", "chronological", 0) in hits:
                        _, rows = query(conn, sql)
                        common = hits & _daily_table_hits(sql, rows, goal, target, operands)
                    elif percentiles and binding:
                        _, rows = query(conn, _position_sql(sql, binding, records))
                        common = hits & _position_hits(binding, rows, target)
                    else:
                        _, rows = query(conn, _rebind(conn, sql, binding, records))
                        checked = _matches(rows, goal, target, operands, grouped=True, sql=sql, named=named)
                        checked.update(_observed_sizes(sql, rows, percentiles, records))
                        common = hits & checked
                        if seed == 0 and goal["op"] in RANK:
                            common = _tie_hits(conn, sql, common, goal, operands)
                    if common:
                        survivors.append((sql, common, binding, turn))
                except (ValueError, sqlite3.Error, OverflowError):
                    continue
        candidates = survivors
        if not _complete(_supported_hits(candidates), goal, expected):
            return "counterexample"
    return ""
