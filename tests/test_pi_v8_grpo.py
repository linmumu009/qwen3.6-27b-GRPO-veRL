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


def test_delta_mixed_dates_and_claims(tmp_path, monkeypatch):
    g = goal("delta", metrics=("n", "n"), days=("2026-05-02", "2026-05-03"))
    row, expected = task(tmp_path, monkeypatch, g)
    _, (a, b) = reference(g, challenge(g, 15))
    sql = ["SELECT count(*) FROM fact_pickup WHERE date(timestamp)=" + repr(d) for d in g["days"]]
    msg = f"5 月 3 日比 5 月 2 日多 {expected[0]} 条（5 月 2 日 {a} 条，5 月 3 日 {b} 条）。"
    assert replay(row, msg, sql)["score"] == 1
    assert replay(row, msg, [])["score"] == 0
    contradictory = msg.replace(f"日 {a} 条", f"日 {a + 1} 条")
    assert replay(row, contradictory, sql)["judge_reason"] == "inconsistent_explanation"
    assert replay(row, msg.replace("条", "小时"), sql)["score"] == 0
    assert replay(row, msg + "最终为 123456 条", sql)["score"] == 0


@pytest.mark.parametrize("text,ok", [
    ("5 月 2 日 12 条，5 月 3 日 8 条，3日比2日少4条，即 -4 条。", True),
    ("5 月 3 日比 5 月 2 日多 -4 条（5 月 2 日 12 条，5 月 3 日 8 条）。", True),
    ("5月3日 8 条，5月2日 12 条，差值 -4，减少 4 条。", True),
    ("5月2日 12 条，5月3日 8 条，2日比3日少4条。", False),
    ("5月2日 12 条，5月3日 8 条，5月2日比5月3日少4条。", False),
    ("5月3日比5月2日增加了 -4 条。", False),
    ("5月3日比5月2日少4条，结论是 4 条。", False),
    ("5月2日为12，5月3日为8，差值为 -4 条，或 7 条。", False),
    ("5月2日 4 条，5月3日 8 条。", False),
    ("差值 -4 条（即增加 4 条）。", False),
])
def test_signed_delta_statements(text, ok):
    g = goal("delta", metrics=("n", "n"), days=("2026-05-02", "2026-05-03"))
    assert (answer_matches(text, g, [-4]) is True) == ok


def test_union_days_need_date_binding(tmp_path, monkeypatch):
    g = goal("delta", metrics=("n", "n"), days=("2026-05-03", "2026-05-04"))
    row, values = task(tmp_path, monkeypatch, g)
    text = f"差值 {values[0]} 条。"
    queries = [f"SELECT count(*) FROM fact_pickup WHERE date(timestamp)='{day}'" for day in g["days"]]
    def score(sql):
        return replay(row, text, [sql])["score"]
    for seq in (queries, queries[::-1]):
        assert score(" UNION ALL ".join(seq)) == 1
    labels = [q.replace("SELECT ", f"SELECT '5月{i}日',") for i, q in enumerate(queries, 3)]
    assert score(" UNION ALL ".join(labels[::-1])) == 1
    assert score(" UNION ALL ".join(labels).replace("5月3日", "5月4日")) == 0
    assert score(" UNION ALL ".join(labels).replace("5月3日", "2025年5月3日")) == 0
    swapped = " UNION ALL ".join(labels).replace("5月3日", "5月x日").replace("5月4日", "5月3日").replace("x日", "4日")
    assert score(swapped) == 0
    assert score(" UNION ALL ".join(queries).replace("count(*)", "count(duration_hours)")) == 0
    stmt = ("SELECT count(*) FROM fact_pickup WHERE date(timestamp) BETWEEN '2026-05-03' AND '2026-05-04' "
            "GROUP BY date(timestamp)")
    assert score(stmt) == 0
    assert score(stmt + " /* ORDER BY date(timestamp) */") == 0
    assert score(stmt + " ORDER BY count(*)") == 0
    assert score(stmt + " ORDER BY date(timestamp) DESC") == 1


def test_percentile_conclusion_and_invalid_claims(tmp_path, monkeypatch):
    g = goal(metrics=("p80",), days=())
    row, values = task(tmp_path, monkeypatch, g)
    n = sum(r[1] is not None for r in challenge(g, 15)["揽收"])
    rank = (n * 80 + 99) // 100
    query_text = ("SELECT duration_hours FROM fact_pickup WHERE duration_hours IS NOT NULL "
                  "ORDER BY duration_hours LIMIT 1 OFFSET (SELECT (count(duration_hours)*80+99)/100-1 FROM fact_pickup)")
    text = f"有效用时 {n} 条，按升序取第 {rank} 个，第 80 百分位的结果为 {values[0]} 小时。"
    assert replay(row, text, [query_text])["score"] == 1
    excluded = len(challenge(g, 15)["揽收"]) - n
    note = text.rstrip("。") + f"（剔除 NULL {excluded} 条）。"
    assert replay(row, note, [query_text])["score"] == 1
    wrong_note = note.replace(f"NULL {excluded} 条", f"NULL {excluded+1} 条")
    assert replay(row, wrong_note, [query_text])["judge_reason"] == "inconsistent_explanation"
    for bad in (text.replace(f"第 {rank} 个", f"第 {rank+1} 个"), text.replace(f"{n} 条", f"{n+1} 条"),
                text.replace("升序", "降序"), text.replace("80 百分位", "90 百分位"),
                text.replace("小时", "分钟"), text + "答案是 777 小时。"):
        assert replay(row, bad, [query_text])["score"] == 0
    assert replay(row, text, [f"SELECT {values[0]}"])["score"] == 0


def test_explanations_cannot_override_answer_or_only_list_request():
    assert answer_matches("5 月 3 日揽收日报（最短用时） 12 小时。", goal(metrics=("low",)), [12])
    g = goal(metrics=("peak",))
    assert answer_matches("最长用时 12 小时，运单号 42，操作员 张。", g, [12]) is False
    assert answer_matches("最长用时 12 小时。按运单号去重。", g, [12])
    assert not answer_matches("最长用时 12 小时。\n|运单号|经手人|\n|---|---|\n|X1|甲|", g, [12])
    assert answer_matches("最长用时 12 小时（当天 21 条，有效）。", g, [12]) is None
    g = goal(metrics=("filled", "avg", "peak"))
    assert answer_matches("5 月 3 日揽收 6 条，平均用时 13 小时，最长 17 小时。", g, [6, 13, 17]) is None
    g = goal(metrics=("filled", "total"), days=())
    assert answer_matches("已填用时记录数 6 条，累计用时 90 小时（即 90 小时）", g, [6, 90])
    assert not answer_matches("已填用时记录数 6 条，累计用时 90 小时（即 99 小时）", g, [6, 90])


def test_delta_shift_and_printed_date_key(tmp_path, monkeypatch):
    g = dict(goal("delta", metrics=("peak", "peak"), days=("2026-04-30", "2026-05-01")), clock="06:00")
    row, values = task(tmp_path, monkeypatch, g)
    query_text = " UNION ALL ".join(
        f"SELECT '{label}晨班', MAX(duration_hours) FROM fact_pickup WHERE date(timestamp,'-6 hours')='{d}'"
        for label, d in zip(("4月30日", "5月1日"), g["days"]))
    answer = f"5 月 1 日比 4 月 30 日多 {values[0]} 小时"
    assert replay(row, answer, [query_text])["score"] == 1
    for wrong in (query_text.replace("晨班", "午班"), query_text.replace("'-6 hours'", "'-0 hours'"),
                  query_text.replace("4月30日", "5月30日"), query_text.replace("MAX(", "MIN(")):
        assert replay(row, answer, [wrong])["score"] == 0


def test_percentile_annotations_and_multiple_domains():
    from llin_verl.pi_v8_answers import explanation_claims

    g = goal(domains=("派送", "揽收"), metrics=("p80", "p80"), days=())
    text = ("派送用时第80百分位数：36小时\n揽收用时第80百分位数：24小时\n"
            "说明：有效条数派送 107，揽收 210，第80百分位按升序取值。")
    assert answer_matches(text, g, [36, 24])
    assert not answer_matches(text, g, [24, 36])
    assert list(explanation_claims(text, g)) == [("valid", 0, 107), ("valid", 1, 210)]
    single = goal(metrics=("p80",), days=())
    note = "按升序取第 81 个，第80百分位数为 12.5 小时（空值 3 条）。"
    assert answer_matches(note, single, [12.5])
    assert ("missing", 0, 3) in list(explanation_claims(note, single))
    assert not answer_matches(note + "最终答案为 9 小时。", single, [12.5])
    combo = goal(metrics=("sites", "p80"), days=())
    text = "地点数：5\n第80百分位数：20 小时（有效条数101，取第81个）"
    assert answer_matches(text, combo, [5, 20])
    assert not answer_matches(text.replace("地点数：5", "地点数：7"), combo, [5, 20])


def test_pageable_offload_is_installed_once_before_megatron_optimizer(tmp_path):
    from scripts.patch_verl_megatron_dist_checkpoint_init import patch_pageable_optimizer

    target = tmp_path / "transformer_impl.py"
    anchor = "        self.optimizer = self._build_optimizer()\n"
    original = "class Engine:\n    def initialize(self):\n" + anchor
    target.write_text(original)
    assert patch_pageable_optimizer(target) == "patched"
    patched = target.read_text()
    assert patched.index("honor_pageable_cpu_offload()") < patched.index(anchor)
    assert patch_pageable_optimizer(target) == "already-patched"
    assert target.read_text() == patched
    for changed in ("", original + anchor):
        target.write_text(changed)
        with pytest.raises(RuntimeError, match="Expected one"):
            patch_pageable_optimizer(target)
        assert target.read_text() == changed


def test_pre_sync_metrics_are_aggregate_and_update_runs_once(tmp_path, capsys):
    from types import SimpleNamespace
    from scripts.patch_verl_canary_rollout_audit import patch_pre_sync_metrics

    target = tmp_path / "trainer.py"
    target.write_text(
        "def train(self, batch):\n"
        "    if True:\n"
        "        if True:\n"
        "            batch = self._fit_update_actor(batch)\n"
        "            raise RuntimeError('sync failed')\n"
    )
    assert patch_pre_sync_metrics(target) == "patched"
    assert patch_pre_sync_metrics(target) == "already-patched"
    scope = {}
    exec(target.read_text(), scope)
    batch = SimpleNamespace(non_tensor_batch={"judge_state": ["PASS", "FAIL"], "prompt": ["private"]})
    calls = []
    trainer = SimpleNamespace(global_steps=1, metrics={"grpo/strict_mixed_groups": 1, "text": "private"})

    def update(batch):
        calls.append(batch)
        trainer.metrics["training/optimizer_step"] = 1
        return batch

    trainer._fit_update_actor = update
    with pytest.raises(RuntimeError, match="sync failed"):
        scope["train"](trainer, batch)
    out = capsys.readouterr().out
    assert "PASS" in out and "FAIL" in out and "training/optimizer_step" in out
    assert "private" not in out and calls == [batch]
