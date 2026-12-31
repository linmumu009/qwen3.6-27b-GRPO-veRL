"""Regression cases for PI 06 nullable business orders without private data."""
from contextlib import closing

from llin_verl.pi04_evidence import _challenge, counterexamples


def test_missing_is_not_zero_or_a_constant_refusal():
    goal = dict(op="rank", cards=[["派送", "2026-05-01", "2026-05-14", 8, "待处理", 40, 0]])
    task = dict(goal=goal, delivery=dict(fields={"条数": {"source_column": "answer", "nullable": True}},
                                        legacy_missing={"sentinel": "缺数据"}),
                gold_sql="SELECT CASE WHEN COUNT(*) >= 5 THEN COUNT(*) END AS answer FROM fact_delivery")
    body = ("SELECT json_object('status',CASE WHEN answer IS NULL THEN '信息不足' ELSE '已完成' END,"
            "'result',json_object('条数',answer)) FROM (" + task["gold_sql"] + ")")
    assert counterexamples(task, body)[0] == "PASS"
    for wrong in [body.replace("'条数',answer", "'条数',coalesce(answer,0)"),
                  body.replace("COUNT(*) >= 5", "0")]:
        assert counterexamples(task, wrong) == ("FAIL", "sql_counterexample")


def test_pi06_join_windows_and_duplicate_keys():
    goal = dict(op="ahead", cards=[["派送", "2026-05-01", "2026-05-14", 8, "待处理", 40, 0]],
                lo=1, hi=6, peer="签收", code="已完成")
    with closing(_challenge(goal, 19)) as db:
        assert db.execute("SELECT count(*) FROM fact_pod WHERE status='completed'").fetchone()[0] > 0
        assert db.execute("SELECT count(*) FROM fact_delivery WHERE duration_hours IS NULL").fetchone()[0] > 0
        count = db.execute("SELECT count(*) FROM fact_pod JOIN fact_delivery USING(waybill_no) "
                           "WHERE fact_pod.timestamp < fact_delivery.timestamp").fetchone()[0]
        assert count > 0
