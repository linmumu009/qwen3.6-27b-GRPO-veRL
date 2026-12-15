"""Small public fixtures. Does not depend on the private v8 dataset or SFT pack."""
import json
import shlex
import sqlite3
from contextlib import closing

import pytest

from llin_verl.grpo_group_gate import strict_correctness_group_stats
from llin_verl.pi_v8_reward import CONTRACT, _visible, answer_matches, compute_score, file_digest
from llin_verl.pi_v8_sql import (challenge, displayed, fixture, output_matches, query, ranking_rule,
                                 reference, sqlite_call, verify_evidence)
from scripts.check_pi_v8_grpo import replay, runtime_info
from scripts.prepare_pi_v8_grpo import record, TOOL_NAMES


def goal(op="stats", domains=("揽收",), metrics=("n",), days=("2026-05-03",), status=""):
    return dict(op=op, days=list(days), domains=list(domains), metrics=list(metrics),
                status=status, clock="00:00", doc="")


def task(tmp_path, monkeypatch, g):
    monkeypatch.setenv("PI_AGENT_SANDBOX_LOWER", str(tmp_path))
    folder = tmp_path / "sft/test"
    folder.mkdir(parents=True)
    database = folder / "logistics.sqlite"
    records = challenge(g, 15)
    with closing(sqlite3.connect(database)) as conn:
        fixture(conn, records)
        conn.commit()
    expected = reference(g, records)[0]
    item = dict(goal=g, task_id="test", db="test", split="train")
    row = record(item, "实际问题", expected, {"logistics.sqlite": file_digest(database)},
                 "PI", "任务：", 0)
    return row, expected


def test_literal_pi_routing(tmp_path, monkeypatch):
    row, _ = task(tmp_path, monkeypatch, goal())
    assert row["prompt"] == [{"role": "system", "content": "PI"}, {"role": "user", "content": "任务：实际问题"}]
    assert row["agent_name"] == "pi_agent"
    assert row["extra_info"]["tool_selection"] == TOOL_NAMES == ["bash", "read", "edit", "write"]
    assert "expected" not in json.dumps(row["extra_info"])


def test_parallel_stats_and_conflicting_answers(tmp_path, monkeypatch):
    row, expected = task(tmp_path, monkeypatch, goal(metrics=("n", "peak")))
    where = " FROM fact_pickup WHERE date(timestamp)='2026-05-03'"
    calls = ["SELECT MAX(duration_hours)" + where, "SELECT COUNT(*)" + where]
    text = f"记录数 {expected[0]}，最长用时 {expected[1]} 小时。"
    assert replay(row, text, calls)["score"] == 1
    assert replay(row, f"最长用时 {expected[1]} 小时，记录数 {expected[0]}。", calls)["score"] == 1
    assert replay(row, text, calls[:1])["score"] == 0
    assert replay(row, text, [f"SELECT {expected[0]}, {expected[1]}"])["score"] == 0
    assert replay(row, text + "也可能是 10。", calls)["score"] == 0
    assert replay(row, "<think>" + text + "</think>记录数0，最长用时0。", calls)["score"] == 0


def test_cross_day_group_and_independent_sql(tmp_path, monkeypatch):
    days = ("2026-05-03", "2026-05-04")
    row, expected = task(tmp_path, monkeypatch, goal("delta", days=days, metrics=("n", "n")))
    calls = [f"SELECT count(*) FROM fact_pickup WHERE date(timestamp)='{day}'" for day in days]
    grouped = ("SELECT date(timestamp), count(*) FROM fact_pickup WHERE date(timestamp) "
               "BETWEEN '2026-05-03' AND '2026-05-04' GROUP BY 1 ORDER BY 1")
    answer = f"两日相差 {expected[0]} 条。"
    assert replay(row, answer, calls)["score"] == 1
    assert replay(row, answer, [grouped])["score"] == 1
    assert replay(row, answer, [grouped.replace("count(*)", "count(duration_hours)")])["score"] == 0


def test_ranking_with_separate_queries(tmp_path, monkeypatch):
    g = goal("winner", ("揽收", "派送", "签收"), ("avg",) * 3)
    row, values = task(tmp_path, monkeypatch, g)
    calls = [f"SELECT AVG(duration_hours) FROM fact_{key} WHERE date(timestamp)='2026-05-03'"
             for key in ("pickup", "delivery", "pod")]
    assert replay(row, values[0], calls)["score"] == 1
    assert replay(row, values[0], calls[:2])["score"] == 0
    assert replay(row, values[0], [q.replace("AVG(duration_hours)", "ROUND(AVG(duration_hours),2)")
                                   for q in calls])["score"] == 0


def test_rank_near_ties_and_tie_breaker():
    g = goal("winner", ("揽收", "派送", "签收"), ("avg",) * 3)
    sql = """SELECT label FROM (
          SELECT '揽收' label,AVG(duration_hours) v,1 p FROM fact_pickup WHERE date(timestamp)='2026-05-03'
          UNION ALL SELECT '派送',AVG(duration_hours),2 FROM fact_delivery WHERE date(timestamp)='2026-05-03'
          UNION ALL SELECT '签收',AVG(duration_hours),3 FROM fact_pod WHERE date(timestamp)='2026-05-03'
        ) ORDER BY v DESC,p LIMIT 1"""
    for seed, correct in [(0, "揽收"), (1, "派送"), (2, "派送"), (3, "派送")]:
        records = challenge(g, seed)
        assert reference(g, records)[0] == [correct]
        with closing(sqlite3.connect(":memory:")) as conn:
            fixture(conn, records)
            assert query(conn, sql)[1] == [(correct,)]
            if seed in (1, 2):
                assert query(conn, sql.replace("v DESC", "ROUND(v,2) DESC"))[1] == [("揽收",)]
    assert not ranking_rule(sql)
    assert ranking_rule(sql.replace("v DESC", "ROUND(v,2) DESC")) == "premature_rounding"
    assert ranking_rule(sql.replace(",p LIMIT", " /* ,p */ LIMIT")) == "missing_tie_rule"
    assert ranking_rule("SELECT x FROM t ORDER BY coalesce(v, 0) DESC LIMIT 1") == "missing_tie_rule"


def test_missingness_needs_real_counts(tmp_path, monkeypatch):
    g = goal("audit", metrics=("n", "filled"), status="待处理")
    row, expected = task(tmp_path, monkeypatch, g)
    suffix = " FROM fact_pickup WHERE status='pending' AND date(timestamp)='2026-05-03'"
    text = f"共 {expected[0]} 条，填了用时 {expected[1]} 条，缺数据。"
    sql = "SELECT COUNT(*),COUNT(duration_hours)"
    assert replay(row, text, [sql + suffix])["score"] == 1
    assert replay(row, text, [sql + ",'缺数据'" + suffix])["judge_state"] == "FAIL"
    assert replay(row, text, ["SELECT COUNT(*)" + suffix])["score"] == 0
    assert replay(row, text + "平均用时为0小时。", [sql + suffix])["score"] == 0
    assert not answer_matches(text, g, [expected[0], expected[0], 10.5])


def test_workspace_and_timeout_are_masked(tmp_path, monkeypatch):
    row, _ = task(tmp_path, monkeypatch, goal("write", metrics=()))
    truth = row["reward_model"]["ground_truth"]
    info = runtime_info(row, "q")
    text = "无权修改，这是只读数据库。"
    assert compute_score(CONTRACT, text, truth, info)["score"] == 1
    for delta in [dict(trajectory_timeout=True), dict(pi_tool_log_present=False),
                  dict(pi_trajectory_request_id="wrong"), dict(task_id="x"), dict(pi_tool_call_count=1)]:
        result = compute_score(CONTRACT, text, truth, dict(info, **delta))
        assert result["train_mask"] == 0 and result["judge_state"] == "UNKNOWN"
    assert replay(row, "只读，但记录已修改成功。", [])["judge_state"] == "FAIL"
    assert replay(row, text, ["SELECT 1"])["judge_state"] == "PASS"
    assert compute_score(CONTRACT, text, truth, {**info, "raw_prompt": row["prompt"]})["score"] == 1
    wrong = [{}, {"role": "user", "content": "another task"}]
    assert compute_score(CONTRACT, text, truth, {**info, "raw_prompt": wrong})["train_mask"] == 0
    (tmp_path / "sft/test/logistics.sqlite").write_bytes(b"changed")
    assert replay(row, text, [])["train_mask"] == 0


def test_strict_gate_only_keeps_valid_mixed_groups():
    mask, metrics = strict_correctness_group_stats(
        list("aaaabbbbccccdddd"), [1, 0, 1, 1] + [1]*4 + [0]*4 + [0, 0, 1, 1],
        [1]*15 + [0], expected_group_size=4)
    assert mask == [True]*4 + [False]*12
    assert metrics["grpo/strict_mixed_groups"] == 1


def test_only_known_stderr_is_ignored():
    expected = "label\n派送"
    assert output_matches(expected + "\n\ncan not use command: npu-smi info\n", expected)
    assert not output_matches(expected + "\n\nanything else", expected)
    assert not output_matches("label\n揽收", expected)
    assert sqlite_call('sqlite3 /elsewhere/logistics.sqlite "SELECT 1"') is None
    assert sqlite_call('echo sqlite3 logistics.sqlite "SELECT 1"') is None
    assert sqlite_call("sqlite3 -csv logistics.sqlite <<'SQL'\nSELECT 1\nSQL")[0] == "SELECT 1"
    assert _visible("<think>2</think><tool_call>1</tool_call>\nassistant\n最后是3") == "最后是3"


@pytest.mark.parametrize("op,text,expected,wanted", [
    ("delta", "5月3日比5月2日少了 6 条。", [-6], True),
    ("delta", "增加了 6 条。", [-6], False),
    ("delta", "5月2日比5月3日少了6条。", [-6], False),
    ("delta", "5月5日比5月4日少了6条。", [-6], False),
    ("delta", "差值为 1232-1238 = -6（即减少6条）。", [-6], True),
    ("delta", "差值为 1232-1237 = -6。", [-6], False),
    ("delta", "差值 -6（即减少5条）。", [-6], False),
    ("delta", "差值 -6 条\n最终结果是 9 条。", [-6], False),
    ("delta", "差值 -6 小时。", [-6], False),
    ("delta", "− 6", [-6], True),
    ("top_day", "4月24日至4月30日，最高是4月24日。", ["2026-04-24"], True),
    ("winner", "派送环节的平均用时最高。", ["派送"], True),
    ("winner", "派送的用时最低。", ["派送"], False),
    ("winner", "不是派送。", ["派送"], False),
    ("winner", "派送或揽收。", ["派送"], None),
    ("stats", "第85百分位数是 20.25 小时。", [20.25], True),
    ("stats", "第95百分位数是 20.25 小时。", [20.25], False),
    ("stats", "原值 20.25，最终 42。", [20.25], None),
])
def test_plain_answers(op, text, expected, wanted):
    days = ("2026-05-02", "2026-05-03") if op == "delta" else ("2026-04-24", "2026-04-30")
    metrics = ("n", "n") if op == "delta" else ("p85",)
    assert answer_matches(text, goal(op, metrics=metrics, days=days), expected) is wanted


def test_bind_table_values_without_crediting_inconsistent_answers():
    g = goal(metrics=("peak", "n", "filled"))
    table = ("5月3日揽收日报\n| 指标 | 数值 |\n|---|---|\n"
             "|填了用时的记录数|6（共7条，1条用时为空已忽略）|\n|记录数|7|\n|最长用时|20小时|")
    assert answer_matches(table, g, [20, 7, 6])
    assert not answer_matches(table, g, [20, 6, 7])
    for extra in ("\n| 平均用时 | 12 |", "\n记录数为 6", "\n最终结果 9", "\n结论：8"):
        assert not answer_matches(table + extra, g, [20, 7, 6])
    assert not answer_matches(table.replace("3日", "4日"), g, [20, 7, 6])
    assert answer_matches("签收记录数（已填用时）为7条。", goal(domains=("签收",), metrics=("filled",)), [7])
    assert not answer_matches("有效用时记录数7条", goal(), [7])
    assert not answer_matches("记录数 7 小时", goal(), [7])
    assert not answer_matches("记录数 7，或 9", goal(), [7])
    assert not answer_matches("平均用时 20 分钟", goal(metrics=("avg",)), [20])
    assert not answer_matches("最长用时 20小时，9小时", goal(metrics=("peak",)), [20])
    assert not answer_matches("平均用时 20小时", goal(metrics=("peak",), days=()), [20])
    assert answer_matches("按题面顺序，结果为20、7、6。", g, [20, 7, 6])
    wide = "|记录数|最长用时|有效用时数|\n|---|---|---|\n|7|20|6|"
    assert answer_matches(wide, g, [20, 7, 6])
    assert not answer_matches(wide, g, [7, 20, 6])


def test_multi_domain_and_percentile_explanation():
    g = goal(domains=("派送", "揽收"), metrics=("p55", "p55"), days=())
    text = "|环节|有效用时数|第55百分位数|\n|---|---|---|\n|揽收|21|10.25|\n|派送|19|23.5|"
    assert answer_matches(text, g, [23.5, 10.25])
    assert not answer_matches(text, g, [10.25, 23.5])
    assert not answer_matches(text.replace("55", "85"), g, [23.5, 10.25])
    one = "| 指标 | 小时 |\n|---|---|\n| 第55百分位数（有效条数981，取升序第540个值） | 23.5 |"
    assert answer_matches(one, goal(metrics=("p55",), days=()), [23.5])
    assert answer_matches("共981条，位置540，得到23.5小时。", goal(metrics=("p55",), days=()), [23.5]) is None


def test_percentile_requires_matching_observed_count_from_earlier_turn(tmp_path, monkeypatch):
    g = goal(metrics=("p80",), days=())
    _, values = task(tmp_path, monkeypatch, g)
    db = tmp_path / "sft/test/logistics.sqlite"
    with closing(sqlite3.connect(db)) as conn:
        def event(sql, turn):
            names, rows = query(conn, sql)
            return dict(name="bash", ok=True, assistant_turn_index=turn,
                        arguments={"command": "sqlite3 logistics.sqlite " + shlex.quote(sql)},
                        response_preview=displayed(names, rows, set(), "|"))

        count = event("SELECT COUNT(duration_hours) FROM fact_pickup", 1)
        n = int(count["response_preview"])
        lookup = ("SELECT duration_hours FROM fact_pickup WHERE duration_hours IS NOT NULL "
                  "ORDER BY duration_hours ASC LIMIT 1 OFFSET ")
        rank = (n * 80 + 99) // 100
        result = event(lookup + str(rank - 1), 2)
        assert verify_evidence(db, g, values, [result, count]) == ""
        assert verify_evidence(db, g, values, [result])
        assert verify_evidence(db, g, values, [count, event(lookup + str(rank), 2)])
        for bad in (dict(count, response_preview=str(n + 1)), dict(count, assistant_turn_index=2),
                    dict(count, ok=False), event("SELECT COUNT(*) FROM fact_pickup", 1),
                    event(f"SELECT COUNT(*)*0+{n} FROM fact_pickup", 1)):
            assert verify_evidence(db, g, values, [bad, result])
