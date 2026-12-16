import sqlite3

import pytest

from scripts.audit_pi_v8_heldout import DICTIONARY, behavior, count_pair, sha


def read(turn, offset, text=""):
    return dict(name="read", arguments=dict(path=DICTIONARY, offset=offset), assistant_turn_index=turn,
                ok=True, response_preview=text, response_sha256=sha(text))


def test_repeat_ignores_parallel_arrival_order_and_counts_whole_turns():
    events = [read(1, 80), read(1, 90), read(2, 90), read(2, 80),
              read(3, 80), read(4, 80), read(4, 90)]
    r = behavior(events, 73)
    assert (r["repeat"], r["second_repeat"], r["repeated_calls"]) == (2, 4, 5)
    assert r["start"] == "empty" and not r["recovered"] and r["empty"] == 7
    assert behavior([], 73)["start"] == "other"


def test_recovery_and_responses_are_observed_not_inferred():
    events = [read(1, 81), read(2, 1, "first"), read(3, 1, "changed")]
    r = behavior(events, 73)
    assert r["start"] == "empty" and r["recovered"] and r["repeat"] == 0
    with pytest.raises(ValueError, match="unexpected dictionary"):
        behavior([read(1, 2)], 73)
    events[0]["response_preview"] = "changed"
    with pytest.raises(ValueError, match="response mismatch"):
        behavior(events, 73)


def test_count_probe_checks_same_columns_across_worlds_and_output(tmp_path):
    db = tmp_path / "logistics.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE fact_pickup(timestamp TEXT, duration_hours REAL, status TEXT)")
        conn.execute("INSERT INTO fact_pickup VALUES ('2026-05-01 01:00:00',1,'completed'),"
                     "('2026-05-01 02:00:00',NULL,'completed')")
    conn.close()
    goal = dict(op="audit", days=["2026-05-01"], domains=["揽收"], clock="00:00",
                status="已完成", metrics=["n", "filled"])
    expected = [2, 1, "缺数据"]

    def check(q, preview="2|1|1"):
        event = dict(name="bash", arguments=dict(command=f'sqlite3 logistics.sqlite "{q}"'),
                     ok=True, response_preview=preview)
        return count_pair(db, goal, expected, [event])

    query = ("SELECT COUNT(*),COUNT(duration_hours),COUNT(*)-COUNT(duration_hours) FROM fact_pickup "
             "WHERE date(timestamp)='2026-05-01' AND status='completed'")
    assert check(query)
    assert not check(query, "2|1|2")
    assert not check("SELECT 2,1,1")
    assert not check("SELECT COUNT(*),COUNT(duration_hours),1 FROM fact_pickup")
