"""Public fixtures for named percentile evidence. No model or private data needed."""
from contextlib import closing
import shlex
import sqlite3

import pytest

from llin_verl.pi_v8_sql import displayed, fixture, query, reference, verify_evidence


COUNT = "SELECT COUNT(duration_hours) FROM fact_pickup"
OFFSET = ("SELECT duration_hours FROM fact_pickup WHERE duration_hours IS NOT NULL "
          "ORDER BY duration_hours ASC LIMIT 6 OFFSET 5")
WINDOW = ("SELECT duration_hours FROM (SELECT duration_hours, "
          "ROW_NUMBER() OVER (ORDER BY duration_hours ASC) AS rn "
          "FROM fact_pickup WHERE duration_hours IS NOT NULL) WHERE rn=")


@pytest.fixture
def sample(tmp_path):
    # Adjacent identical values make an off-by-one answer look correct on this DB.
    # COUNT(location) and COUNT(duration_hours) also coincide only on this DB.
    def records(scale):
        return [("2026-05-01 00:00:00", scale * v if v is not None else None,
                 "completed", "op", "site" if j else None)
                for j, v in enumerate([None, 1, 2, 3, 4, 5, 6, 6, 8, 9, 10])]

    data = {"揽收": records(1), "签收": records(2)}
    db = tmp_path / "logistics.sqlite"
    with closing(sqlite3.connect(db)) as conn:
        fixture(conn, data)
        conn.commit()

        def event(sql, turn):
            cols, rows = query(conn, sql)
            return dict(name="bash", ok=True, assistant_turn_index=turn,
                        arguments={"command": "sqlite3 -header -csv logistics.sqlite " + shlex.quote(sql)},
                        response_preview=displayed(cols, rows, {"-header", "-csv"}, ","))

        def check(*events, named=True, domains=("揽收",)):
            goal = dict(op="stats", days=[], status="", clock="00:00", domains=list(domains),
                        metrics=["p60"] * len(domains))
            return verify_evidence(db, goal, reference(goal, data)[0], events, named=named)

        yield event, check


@pytest.mark.parametrize("lookup", [
    OFFSET,
    OFFSET.replace(" ASC LIMIT 6", " ASC, timestamp ASC LIMIT 1"),
    OFFSET.replace("SELECT duration_hours", "SELECT ROUND(duration_hours, 2) p60"),
    WINDOW + "6",
    WINDOW + "CEIL(0.60 * 10)",
    (WINDOW + "6").replace("AS rn", "AS rn, COUNT(*) OVER() cnt")
                  .replace("SELECT duration_hours FROM", "SELECT ROUND(duration_hours,2) p60 FROM"),
])
def test_named_rank_binds_observed_count_and_first_value(sample, lookup):
    event, check = sample
    count, value = event(COUNT, 1), event(lookup, 2)
    assert check(value, count) == ""
    assert check(count, value, named=False)
    for bad in (dict(count, assistant_turn_index=2), dict(count, assistant_turn_index=3),
                dict(count, response_truncated=True), dict(count, ok=False),
                dict(count, response_preview="10"), event("SELECT COUNT(*) FROM fact_pickup", 1),
                event("SELECT COUNT(location) FROM fact_pickup", 1),
                event("SELECT COUNT(*)*0+10 FROM fact_pickup", 1),
                event(COUNT.replace("pickup", "pod"), 1)):
        assert check(bad, value)
    assert check(value)
    assert check(count, dict(value, response_preview=value["response_preview"] + "6.0"))
    assert check(count, dict(value, response_truncated=True))
    assert check(count, dict(value, ok=False))


@pytest.mark.parametrize("lookup", [
    OFFSET.replace("OFFSET 5", "OFFSET 4"),  # Correct value appears only later.
    OFFSET.replace("OFFSET 5", "OFFSET 6"),  # Same first value, wrong position.
    OFFSET.replace("ASC", "DESC"),
    OFFSET.replace("IS NOT NULL", "IS NOT NULL AND status='completed'"),
    OFFSET.replace("LIMIT 6 OFFSET 5", "LIMIT 10"),
    WINDOW + "7",
    WINDOW + "CEIL(0.59 * 10)",
    WINDOW + "CEIL(0.60 * 9)",
    "SELECT 6",
])
def test_matching_number_cannot_repair_wrong_lookup(sample, lookup):
    event, check = sample
    assert check(event(COUNT, 1), event(lookup, 2))


def test_stable_count_cell_and_rank_provenance(sample):
    event, check = sample
    value = event(OFFSET, 2)
    colliding = event("SELECT COUNT(location), COUNT(duration_hours) FROM fact_pickup", 1)
    assert not check(colliding, value)
    assert not check(event("SELECT ROUND(SUM(duration_hours IS NOT NULL),0) FROM fact_pickup", 1), value)
    rank = event("SELECT CAST(CEIL(0.60*COUNT(duration_hours)) AS INTEGER) FROM fact_pickup", 1)
    assert not check(rank, value)
    assert check(rank, event(WINDOW + "CEIL(0.60 * 10)", 2))
    # One column or the other has the count in every world, but never consistently.
    switch = event("SELECT CASE WHEN n%2=0 THEN n ELSE 0 END, CASE WHEN n%2=1 THEN n ELSE 0 END "
                   "FROM (SELECT COUNT(duration_hours) n FROM fact_pickup)", 1)
    assert check(switch, value)


@pytest.mark.parametrize("arm", [
    "SELECT '{label}' AS stage, duration_hours FROM ({lookup})",
    "SELECT '{label}' AS stage, ({lookup}) AS p60",
])
def test_union_lookups_keep_their_own_domain_and_cell(sample, arm):
    event, check = sample
    domains = ("揽收", "签收")
    count = event(COUNT + " UNION ALL " + COUNT.replace("pickup", "pod"), 1)
    sql = " UNION ALL ".join(arm.format(label=d, lookup=OFFSET.replace("6 OFFSET", "1 OFFSET")
                                        .replace("pickup", table))
                             for d, table in zip(domains, ["pickup", "pod"]))
    assert not check(count, event(sql, 2), domains=domains)
    assert check(count, event(sql.replace("OFFSET 5", "OFFSET 6", 1), 2), domains=domains)
    assert check(event(COUNT, 1), event(sql, 2), domains=domains)
    assert check(count, event(sql.replace("签收", "揽收"), 2), domains=domains)


def test_no_credit_for_unobserved_csv_pipeline(sample):
    event, check = sample
    count = event(COUNT, 1)
    output = dict(count, arguments={"command": "sqlite3 -csv logistics.sqlite "
                  "'SELECT duration_hours FROM fact_pickup ORDER BY duration_hours' > /tmp/x.csv"},
                  response_preview="Command completed with exit code 0.")
    pick = dict(count, assistant_turn_index=2, arguments={"command": "head -n 6 /tmp/x.csv | tail -n 1"},
                response_preview="6.0")
    assert check(count, output, pick) == "unsupported_sql"
