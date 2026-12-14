"""Small public fixtures. Does not depend on the private v8 dataset or SFT pack."""
import json
import sqlite3
from contextlib import closing

import pytest

from llin_verl.grpo_group_gate import strict_correctness_group_stats
from llin_verl.pi_v8_reward import CONTRACT, _visible, answer_matches, compute_score, file_digest
from llin_verl.pi_v8_sql import challenge, fixture, output_matches, query, ranking_rule, reference, sqlite_call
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
    assert answer_matches(text, goal(op, metrics=("p85",), days=("2026-04-24", "2026-04-30")), expected) is wanted
