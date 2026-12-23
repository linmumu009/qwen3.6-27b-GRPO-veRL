"""Bounded SQL batch, templated percentile and daily table regressions."""
from contextlib import closing
import sqlite3

import pytest

from llin_verl.pi_v8_sql import displayed, fixture, query, reference, verify_evidence
from scripts.audit_pi_v8_sql_groups import observations


@pytest.fixture
def sample(tmp_path):
    # Two equal maxima exercise the earliest day rule. Enough rows that a
    # percentile needs a summary query rather than a dump of the source table.
    records = [(f"2026-05-0{day} 00:00:00", value, "completed", "op", "site")
               for day in (1, 2, 3) for value in [None, *range(1, 101)]]
    domain = {"揽收": records}
    db = tmp_path / "logistics.sqlite"
    with closing(sqlite3.connect(db)) as conn:
        fixture(conn, domain)
        conn.commit()

        def shell(cmd, text, turn=1):
            return dict(name="bash", ok=True, assistant_turn_index=turn,
                        arguments={"command": cmd}, response_preview=text)

        def cmd(q, tail="", turn=1):
            cols, rows = query(conn, q)
            return shell(f'sqlite3 -json logistics.sqlite "{q}"' + tail,
                         displayed(cols, rows, {"-json"}, "|"), turn)

        def check(*events, named=True, metrics=("n", "filled"), days=()):
            goal = dict(op="top_day" if days else "stats", days=list(days), status="", clock="00:00",
                        domains=["揽收"], metrics=list(metrics))
            return verify_evidence(db, goal, reference(goal, domain)[0], events, named=named)

        yield cmd, shell, check


COUNT = "SELECT COUNT(*) AS n FROM fact_pickup"
FILLED = "SELECT COUNT(duration_hours) AS filled FROM fact_pickup"


@pytest.mark.parametrize("sep", [" && ", "; ", "\n"])
def test_ordered_combined_output_is_atomic(sample, sep):
    cmd, shell, check = sample
    a, b = cmd(COUNT, " 2>&1"), cmd(FILLED, " 2>/dev/null")
    command = a["arguments"]["command"] + sep + b["arguments"]["command"]
    first, last = a["response_preview"], b["response_preview"]
    evt = shell(command, first + "\n" + last)
    assert not check(evt)
    assert check(evt, named=False)
    assert check(dict(evt, ok=False))
    assert check(dict(evt, response_truncated=True))
    for wrong in (first, last, last + "\n" + first, first + "\n" + last + "#"):
        assert check(shell(command, wrong)) == "unverified_output"
    # Same numeric result in this fixture, different semantics in the worlds.
    assert check(a, cmd("SELECT COUNT(*)-3 FROM fact_pickup", " 2>&1")) == "counterexample"


@pytest.mark.parametrize("tail", [" > out", " | cat", " && true", "; echo ok", " || true",
                                  " 2>&1; sqlite3 other.sqlite 'SELECT 1'", " 2> /tmp/log",
                                  ' && sqlite3 logistics.sqlite "SELECT $(id)"'])
def test_no_shell_expansion_or_partial_credit(sample, tail):
    cmd, _, check = sample
    assert check(cmd(COUNT, tail), metrics=("n",))
    assert check(cmd("SELECT 303", " 2>&1"), metrics=("n",)) == "counterexample"
    assert not check(cmd("SELECT COUNT(*) AS 'n; && x' FROM fact_pickup", " 2>&1"), metrics=("n",))


def test_percentage_needs_a_previous_turn_when_position_is_literal(sample):
    cmd, shell, check = sample
    a = cmd(FILLED)
    b = cmd("SELECT duration_hours FROM fact_pickup WHERE duration_hours IS NOT NULL "
            "ORDER BY duration_hours LIMIT 1 OFFSET 284", " 2>&1", turn=2)
    assert not check(a, b, metrics=("p95",))
    together = shell(a["arguments"]["command"] + " && " + b["arguments"]["command"],
                     a["response_preview"] + "\n" + b["response_preview"])
    assert check(together, metrics=("p95",))


PIPE = """sqlite3 -json logistics.sqlite "SELECT timestamp, duration_hours FROM fact_pickup WHERE duration_hours IS NOT NULL ORDER BY duration_hours" 2>/dev/null | python3 -c "
import json, sys, math
items = json.load(sys.stdin)
n = len(items)
k = math.ceil(n * 0.95)
v = items[k - 1]['duration_hours']
print(f'n={n} rank={k} hours={v}')
\""""


def test_percentile_only_exact_read_only_formula(sample):
    _, shell, check = sample
    text = "n=300 rank=285 hours=95.0"
    assert not check(shell(PIPE, text), metrics=("p95",))
    assert check(shell(PIPE, text), metrics=("p95",), named=False)
    assert check(shell(PIPE, text + "0"), metrics=("p95",))
    for source, replacement in [("0.95", "0.94"), ("k - 1", "k"), ("k - 1", "284"),
                                ("items[k - 1]['duration_hours']", "95.0"),
                                ("json.load(sys.stdin)", "json.load(sys.stdin)[:300]"),
                                ("n = len", "extra = 1\nn = len"),
                                ("n = len", "print = len"), ("{v}", "{v+0}"),
                                ("{k}", "{n}"), ("math.ceil", "math.floor"),
                                ("ORDER BY", "AND duration_hours > 0 ORDER BY"),
                                ("duration_hours\"", "duration_hours DESC\""),
                                ("timestamp,", "duration_hours,")]:
        assert source in PIPE
        assert check(shell(PIPE.replace(source, replacement), text), metrics=("p95",))


def test_chronological_proof_requires_every_day_and_correct_ties(sample):
    cmd, _, check = sample
    q = ("SELECT date(timestamp) AS d, MAX(duration_hours) AS value FROM fact_pickup "
         "WHERE date(timestamp) BETWEEN '2026-05-01' AND '2026-05-03' GROUP BY d ORDER BY d")
    options = dict(metrics=("peak",), days=("2026-05-01", "2026-05-03"))
    assert not check(cmd(q, " 2>/dev/null"), **options)
    assert not check(cmd(q), **options)
    assert check(cmd(q), named=False, **options)
    for bad in (q + " DESC", q + " LIMIT 3", q.replace("ORDER BY d", "ORDER BY value DESC LIMIT 1"),
                q.replace("05-03", "05-02"), q.replace("MAX(duration_hours)", "ROUND(MAX(duration_hours),2)"),
                q.replace("MAX(duration_hours)", "MAX(100)")):
        assert check(cmd(bad, " 2>&1"), **options)


def test_offline_call_alignment():
    call = "<tool_call><function=bash><parameter=command>sqlite3</parameter></function></tool_call>"
    result = "<tool_response>\n1\n</tool_response>"
    trace = observations(call * 2 + result * 2 + call + result)
    assert [e["assistant_turn_index"] for e in trace] == [1, 1, 2]
    with pytest.raises(ValueError):
        observations(call)
    with pytest.raises(ValueError):
        observations(result)


def test_projected_percentile_bound_to_both_output_lines(sample):
    _, shell, check = sample
    pipe = PIPE.split("n = len")[0] + """values = [x['duration_hours'] for x in items]
n = len(values)
k = math.ceil(0.85 * n)
print(f'n={n} rank={k}')
print(f'P85={values[k - 1]}')
\""""
    text = "n=300 rank=255\nP85=85.0"
    assert not check(shell(pipe, text), metrics=("p85",))
    for bad in (text.splitlines()[1], text.replace("255", "254"), text.replace("85.0", "84.0")):
        assert check(shell(pipe, bad), metrics=("p85",)) == "unverified_output"
    for source, replacement in [("in items]", "in items if x['duration_hours']]"),
                                ("in items]", "in items[::-1]]"), ("x['duration_hours']", "x['timestamp']"),
                                ("0.85", "0.84"), ("k - 1", "254"), ("k - 1", "k"),
                                ("print(f'P85", "print('noise');print(f'P85"),
                                ("{n}", "{k}"), ("{k}", "{n}"), ("len(values)", "len(items)"),
                                ("math.ceil", "math.floor"), ("P85=", "P85={eval('1')}"),
                                ("n = len", "items = len")]:
        assert source in pipe
        assert check(shell(pipe.replace(source, replacement), text), metrics=("p85",)) == "unsupported_sql"


@pytest.mark.parametrize("p", [60, 85, 95])
def test_zero_is_a_valid_duration_even_when_absent_from_source(sample, p):
    cmd, _, check = sample
    sql = ("SELECT duration_hours FROM fact_pickup WHERE duration_hours IS NOT NULL "
           "ORDER BY duration_hours LIMIT 1 OFFSET (SELECT CAST(CEIL(COUNT(*) * "
           f"{p / 100}) AS INTEGER)-1 FROM fact_pickup WHERE duration_hours IS NOT NULL)")
    correct = cmd(sql)
    wrong = cmd(sql.replace("IS NOT NULL", "> 0"))
    assert correct["response_preview"] == wrong["response_preview"]
    assert not check(correct, metrics=(f"p{p}",))
    assert check(wrong, metrics=(f"p{p}",)) == "counterexample"


def test_effective_tie_key_required_for_top_day(sample):
    cmd, _, check = sample
    sql = ("SELECT date(timestamp) d, MAX(duration_hours) v FROM fact_pickup "
           "WHERE date(timestamp) BETWEEN '2026-05-01' AND '2026-05-03' GROUP BY d "
           "ORDER BY v DESC, {} LIMIT 1")
    options = dict(metrics=("peak",), days=("2026-05-01", "2026-05-03"))
    for key in ("d", "1", "d ASC NULLS LAST", "coalesce(d, 'x,y') /* hi,there */", "[d]"):
        assert not check(cmd(sql.format(key)), **options)
    for key in ("v DESC", "0+1", "length(d)", "v /* ,d */", "'d ASC'"):
        assert check(cmd(sql.format(key)), **options) == "counterexample"


def test_union_order_cannot_establish_priority(tmp_path):
    goal = dict(op="winner", days=["2026-05-01"], status="", clock="00:00",
                domains=["揽收", "签收"], metrics=["n", "n"])
    row = ("2026-05-01 00:00:00", 1, "completed", "op", "site")
    db = tmp_path / "logistics.sqlite"
    sql = ("SELECT lab FROM (SELECT '揽收' lab,count(*) v,1 p FROM fact_pickup "
           "WHERE date(timestamp)='2026-05-01' UNION ALL SELECT '签收',count(*),2 FROM fact_pod "
           "WHERE date(timestamp)='2026-05-01') ORDER BY v DESC, {} LIMIT 1")
    with closing(sqlite3.connect(db)) as conn:
        fixture(conn, {"揽收": [row] * 5, "签收": [row] * 2})
        conn.commit()
    for key in ("p", "v DESC", "0+1", "length(lab)"):
        event = dict(name="bash", ok=True, arguments={"command": f'sqlite3 logistics.sqlite "{sql.format(key)}"'},
                     response_preview="揽收")
        assert verify_evidence(db, goal, ["揽收"], [event], named=True) == ("" if key == "p" else "counterexample")
