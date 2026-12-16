import json

import pytest

from scripts.audit_pi_v8_parallel import EMPTY, classify, kind, read_run, summarize


DATES = dict(op="delta", domains=["签收"], days=["2026-04-24", "2026-04-25"])
CROSS = dict(op="stats", domains=["揽收", "分拣", "干线"], days=[])
A, B, C = [f"SELECT COUNT(DISTINCT location) FROM fact_{name}" for name in ("pickup", "sorting", "transit")]


def sql(statement, ok=True):
    return dict(name="bash", arguments=dict(command=f'sqlite3 db "{statement}"'), ok=ok)


def test_three_independent_tables_can_be_requested_in_different_ways():
    assert classify([[sql(C), sql(A), sql(B)]], CROSS) == "parallel"
    assert classify([[sql(" UNION ALL ".join([A, B, C]))]], CROSS) == "one_sql"
    assert classify([[sql("; ".join([A, B, C]))]], CROSS) == "bundle"
    assert classify([[sql(A)], [sql(B)], [sql(C)]], CROSS) == "partial"
    assert classify([[sql(A), sql(A), sql(C)]], CROSS) == "partial"
    assert classify([[sql("SELECT COUNT(*) FROM fact_delivery")]], CROSS) == "none"


def test_same_day_upper_bound_does_not_count_as_independent_work():
    q = "SELECT COUNT(*) FROM fact_pod WHERE timestamp >= '2026-04-24 06:00' AND timestamp < '2026-04-25 06:00'"
    next_day = q.replace("25 ", "26 ").replace("24 ", "25 ")
    assert classify([[sql(q)]], DATES) == "partial"
    assert classify([[sql(q), sql(next_day)]], DATES) == "parallel"
    assert classify([[sql(q.replace("25 ", "26 ") + " GROUP BY date(timestamp)")]], DATES) == "one_sql"
    assert classify([[sql(q.replace("2026-", "2025-"))]], DATES) == "none"


def test_initial_attempt_is_separate_from_tool_success_and_answer_success():
    turns = [[sql(f"{A}; {B}; {C}", False)], [sql(A), sql(B), sql(C)]]
    r = summarize({("J01", 0): ({"success": 0}, turns, CROSS)})
    assert r["groups"]["cross"]["bundle"] == r["groups"]["cross"]["first_ok_parallel"] == 1
    assert r["groups"]["cross"]["pass_bundle"] == 0
    assert r["single_errors"]["failed"] == 1


def test_percentile_dependency_and_empty_dictionary():
    read = dict(name="read", arguments=dict(path="/workspace/schema_dictionary.md"), ok=True, response_sha256=EMPTY)
    count = sql("SELECT COUNT(duration_hours) FROM fact_pod")
    value = sql("SELECT duration_hours FROM fact_pod ORDER BY duration_hours LIMIT 1 OFFSET 439")
    g = dict(op="stats", domains=["签收"], metrics=["p45"])
    r = summarize({("J01", 0): ({"success": 1}, [[read], [count], [value]], g)})
    assert r["single_errors"]["empty_dict"] == 1 and r["width"][1] == 3
    assert r["groups"]["percentile"]["count_then_offset"] == 1 and not r["tasks"]
    assert kind(dict(g, metrics=["total", "n"])) == "multi"


def test_read_run_checks_completeness_and_round_accounting(tmp_path):
    events = [dict(sql(q), assistant_turn_index=1) for q in [A, B, C]]
    stats = dict(task_id="J01", sample=0, rounds=1, calls=3)
    path = tmp_path / "J01-0.json"
    path.write_text(json.dumps(dict(stats=stats, trace=dict(events=events))))
    data = read_run(tmp_path, {"J01": CROSS}, 1, 1)
    assert len(data["J01", 0][1]) == 1
    with pytest.raises(ValueError, match="incomplete"):
        read_run(tmp_path, {"J01": CROSS}, 1, 2)
    stats["rounds"] = 3
    path.write_text(json.dumps(dict(stats=stats, trace=dict(events=events))))
    with pytest.raises(ValueError, match="inconsistent"):
        read_run(tmp_path, {"J01": CROSS}, 1, 1)
