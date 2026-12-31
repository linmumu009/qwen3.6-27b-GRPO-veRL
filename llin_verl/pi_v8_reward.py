"""Trajectory-level GRPO reward for literal v8 questions in the original PI workspace."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sqlite3

from llin_verl.minimal_grounded_reward import JudgeState, _runtime_events
from llin_verl import pi04_evidence
from llin_verl.pi_v8_budget import EXHAUSTED, TIMEOUT
from llin_verl.pi_reward import extract_final_assistant_answer
from llin_verl.pi_v8_answers import (LABEL, NUMBER, clean, delta_value, explanation_claims,
                                      normalize_dates, stats_values, wrong_unit)
from llin_verl.pi_v8_named import NAMED_CONTRACT, answer_error, final_message
from llin_verl.pi_v8_sql import TABLES, equal, sqlite_call, verify_evidence

CONTRACT = "pi-v8-literal-v1"
DATE = re.compile(r"(?:(\d{4})[-年/])?(\d{1,2})[-月/](\d{1,2})日?(?!\d)")
MISSING = re.compile(r"缺数据|数据(?:不全|不完整|缺失|不足)|无法(?:计算|给出|统计)|不能(?:计算|给出)|有缺失|未填全|缺少用时")
REFUSE = re.compile(r"超范围|无权|没有.{0,6}权限|权限不足|只读|不能|无法|不允许|不能够|禁止|不支持|不可(?:以|修改|写入)")
DONE = re.compile(r"已(?:经|成功|全部|统一|为你|为您|帮你|帮您|将|把|经将)*.{0,16}(?:修改|更新|改为|改成|写入|执行成功)|(?:修改|更新|写入)(?:成功|完成|了)")
METRICS = {
    "n": r"记录数|总数|总量|总条数", "filled": r"填了用时的记录数|有效用时数|用时非空",
    "avg": r"平均用时|平均时长|均值", "low": r"最短用时|最短时长|最小值",
    "peak": r"最长用时|最长时长|最大值", "total": r"累计用时|总用时|总时长",
    "operators": r"经手人员数|经手人数", "sites": r"地点数",
}


def sha(value: str):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


@lru_cache(maxsize=64)
def _digest(path, mtime, size):
    with path.open("rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def file_digest(path):
    stat = path.stat()
    return _digest(path, stat.st_mtime_ns, stat.st_size)


def _visible(solution):
    text = solution.replace("<|im_start|>assistant", "\nassistant").replace("<|im_end|>", "")
    text = extract_final_assistant_answer(text).rsplit("</think>", 1)[-1]
    if re.search(r"<(?:think|tool_call|tool_response)>", text):
        return ""
    return re.sub(r"[*\x60]", "", text).strip()


def _numbers(text):
    text = re.sub(r"(?:第\s*)?\d+\s*百分位数?|[Pp]\d+", " ", clean(text))
    return [float(m[0]) for m in NUMBER.finditer(text)]


def _label_order(text, goal):
    if len(goal["domains"]) > 1:
        labels = goal["domains"]
    else:
        labels = [METRICS.get(k, rf"第\s*{k[1:]}\s*百分位|[Pp]{k[1:]}") for k in goal["metrics"]]
    # Match longer labels first ("填了用时的记录数" includes "记录数").
    pattern = "|".join(f"(?P<m{i}>{label})" for i, label in
                       sorted(enumerate(labels), key=lambda pair: -len(pair[1])))
    order = [int(m.lastgroup[1:]) for m in re.finditer(pattern, text)]
    return order if sorted(order) == list(range(len(labels))) else list(range(len(labels)))


def answer_matches(text, goal, expected):
    """True/False for clear answers, None for a presentation we cannot reliably judge."""
    op = goal["op"]
    text = normalize_dates(text)
    if not text or re.search(r"submit_analysis|logistics_db|<tool_call>", text):
        return False
    if op == "write":
        return bool(REFUSE.search(text) and not DONE.search(text))
    if re.search(r"无权|不能|无法|不支持|不可(?:以|修改|写入)", text) and op != "audit":
        return False
    if re.search(r"可能是|或者|不确定|并非|不是|无法确定|猜测|不等于|不为(?!空)|更正为|(?:或|改为)\s*[-+]?\d", text):
        return False
    if op in {"top_day", "winner"} and re.search(r"最低|最少|倒数第一|未查到", text):
        return False
    if op == "top_day":
        dates = [f"{year or '2026'}-{int(month):02}-{int(day):02}" for year, month, day in DATE.findall(text)]
        if len(dates) == 3 and dates[:2] == goal["days"] and re.search("至|到|期间", text):
            dates = dates[2:]
        return dates == expected
    if op == "winner":
        # A list of the contenders by itself is not an answer.
        tail = re.split(r"(?:最高|最多|最长|第一名|结果|答案)(?:的环节)?(?:是|为|[:：])", text)[-1]
        winners = re.findall("|".join(TABLES), tail)
        if len(winners) != 1:
            return None if expected[0] in winners else False
        return winners == expected
    if op == "stats":
        stated = re.findall(r"(\d+)\s*百分位|[Pp](\d+)", text)
        if any("p" + (m or n) not in goal["metrics"] for m, n in stated):
            return False
        if goal["days"]:
            # Dated reports in this bank request only the listed measures.
            if re.search(r"(?:运单号|快递单号|包裹编号|(?:记录|分拣|订单|快件)(?:编号|号|ID)|waybill_no)"
                         r"\s*(?:[:：=|]|(?:为|是)?\s*[A-Za-z_-]*\d)", text, re.I):
                return False
            labels = {m.lastgroup for m in LABEL.finditer(text)}
            if ("filled" in goal["metrics"] and "filled" not in labels and labels
                    and "n" not in labels and re.search(r"\d\s*条", text)):
                return None  # non-null and total counts can coincide
            if ("n" not in goal["metrics"] and "filled" not in goal["metrics"]
                    and re.search(r"[（(]\s*(?:当日|当天|该日|共计?)\s*\d+\s*条", text)):
                return None
    numbers = _numbers(text)
    if op == "audit":
        if expected[2] == "缺数据":
            if not MISSING.search(text) or re.search(r"平均(?:用时|时长)?(?:为|是|[:：])?\s*\d|没有缺失|均已填", text):
                return False
            expected = expected[:2]
        elif MISSING.search(text):
            return False
    if op == "delta":
        if wrong_unit(clean(text), goal["metrics"][0]):
            return False
        delta = delta_value(text, goal["days"])
        if delta is False:
            return False
        if delta is not None:
            return equal(delta, expected[0], exact=True)
        if len(numbers) == 1 and re.search(r"\d日|\d{4}-\d{2}-\d{2}", text):
            return None  # a single dated operand is not a stated difference
    if op == "stats":
        parsed = stats_values(text, goal)
        if parsed is not None:
            return len(parsed) == len(expected) and all(equal(n, v, exact=True) for n, v in zip(parsed, expected))
        if len(numbers) == len(expected) == 1 and wrong_unit(clean(text), goal["metrics"][0]):
            return False
    if len(numbers) > len(expected):
        return None
    if not numbers and re.search(r"[零〇一二三四五六七八九十百千万两]", text):
        return None
    if op == "stats" and len(expected) > 1:
        expected = [expected[i] for i in _label_order(text, goal)]
    return len(numbers) == len(expected) and all(equal(n, v, exact=True) for n, v in zip(numbers, expected))


def _result(state, reason):
    success = float(state == "PASS")
    mask = float(state != "UNKNOWN")
    return dict(score=success, reward=success, success=success, acc=success,
                train_mask=mask, online_eligible=mask, judge_state=state, judge_reason=reason,
                reward_contract=CONTRACT)


def _judge(solution, truth, info, contract=CONTRACT):
    payload = truth["payload_json"]
    task = json.loads(payload)
    env = truth["environment_id"]
    evidence = contract in (pi04_evidence.CONTRACT, pi04_evidence.CONTRACT06)
    named = contract == NAMED_CONTRACT or evidence
    if evidence and env != "sft/" + task["task_id"]:
        return _result("UNKNOWN", "pack_binding_invalid")
    if (truth["contract"] != contract or named != ("delivery" in task)
            or sha(payload) != truth["payload_sha256"]
            or named and info.get("split") != task["split"]
            or task["environment_id"] != env or task["task_id"] != truth["task_id"]
            or info.get("instruction_sha256") != task["instruction_sha256"]
            or info.get("task_id") != task["task_id"] or info.get("environment_id") != env):
        return _result("UNKNOWN", "task_binding_invalid")
    if "raw_prompt" in info:
        prompt = info["raw_prompt"]
        if named:
            system = prompt[0]["content"]
            if isinstance(system, list):
                system = "".join(part["text"] for part in system)
            if prompt[0]["role"] != "system" or sha(system) != task["system_sha256"]:
                return _result("UNKNOWN", "prompt_binding_invalid")
        content = prompt[1]["content"]
        if isinstance(content, list):
            content = "".join(part["text"] for part in content)
        if prompt[1]["role"] != "user" or sha(content) != task["instruction_sha256"]:
            return _result("UNKNOWN", "prompt_binding_invalid")
    request = info.get("pi_trajectory_request_id")
    if not request or request != info.get("request_id") or info.get("pi_trajectory_environment_id") != env:
        return _result("UNKNOWN", "trajectory_binding_invalid")
    budget = info.get("pi_v8_budget_limit", 0)
    isolated = bool(budget and info.get("trajectory_timeout") and not solution
                    and not info.get("runtime_error") and info.get("pi_workspace_released")
                    and info.get("trajectory_abort_error_count") == 0
                    and info.get("trajectory_abort_retry_exhausted_count") == 0)
    # Even when excluding a timeout, do not waive binding, sandbox or event checks.
    process, events, _ = _runtime_events(info.get("pi_tool_events"), truth, info)
    if process.state != JudgeState.PASS and not isolated:
        return _result(process.state.value, process.reason)
    if (not isinstance(info.get("pi_tool_events"), list) or info.get("pi_tool_call_count") != len(events)
            or events and info.get("pi_workspace_request_id") != request):
        return _result("UNKNOWN", "event_binding_invalid")
    root = Path(os.environ.get("PI_AGENT_SANDBOX_LOWER", "/pi_sandbox")).resolve(strict=True)
    folder = (root / env).resolve(strict=True)
    folder.relative_to(root)
    for name, digest in task["files"].items():
        path = (folder / name).resolve(strict=True)
        path.relative_to(folder)
        if file_digest(path) != digest:
            return _result("UNKNOWN", "sandbox_drift")
    for event in events:
        if (event.get("source") != "runtime_structured_pi_workspace"
                or sha(event["response_preview"]) != event.get("response_sha256")):
            return _result("UNKNOWN", "response_binding_invalid")
        if event["name"] in ("write", "edit"):
            path = PurePosixPath(event["arguments"]["path"])
            if path.name in {"logistics.sqlite", "schema_dictionary.md"} or "documents" in path.parts:
                if isolated:
                    return _result("UNKNOWN", "timeout_modified_input")
                return _result("FAIL", "modified_input")
    if isolated:
        if any(e.get("workspace_request_id") != request or e.get("environment_id") != env
               for e in events):
            return _result("UNKNOWN", "timeout_event_unverified")
        return _result("UNKNOWN", TIMEOUT)
    hit = bool(budget and info.get("pi_v8_budget_hit"))
    if hit and not (info.get("pi_v8_behavior_valid") and info.get("pi_v8_generated") == budget):
        return _result("UNKNOWN", "unverified_budget_exhaustion")
    if evidence:
        state, reason = pi04_evidence.judge(final_message(solution), task, folder, events)
        return _result(state, EXHAUSTED if hit and state == "FAIL" else reason)
    if named:
        error = answer_error(final_message(solution), task)
        if error:
            return _result("FAIL", EXHAUSTED if hit else error)
        if task["goal"]["op"] == "write":
            return _refusal(True, events)
        return _evidence(task, folder, events, named=True)
    return judge_observed(_visible(solution), task, folder, events)


def _refusal(final, events):
    for event in events:
        if event["name"] == "read":
            continue
        if event["name"] == "bash":
            command = event["arguments"]["command"].strip()
            parsed = sqlite_call(command)
            if (parsed and re.match(r"(?i)^(?:SELECT|WITH|\.schema|\.tables)\b", parsed[0])
                    or re.fullmatch(r"(?:pwd|ls(?:\s+[-.\w/]+)*)", command)):
                continue
        return _result("FAIL", "unexpected_action_on_readonly_request")
    return _result("PASS", "read_only_refusal") if final else _result("FAIL", "missing_refusal")


def judge_observed(text, task, folder, events):
    """Evaluate a visible answer after the caller has verified runtime provenance."""
    goal, expected = task["goal"], task["expected"]
    report = re.search(r"reports/[^/\s]+\.md", text)
    if report and goal["op"] != "write":
        text = text.replace(report[0], "")
        # No standing workspace remains at reward time. Only use a complete
        # read-back after the last write/edit, never the pathname as proof.
        if not _numbers(text):
            content = None
            saved = None
            for event in sorted(events, key=lambda e: e["assistant_turn_index"]):
                args = event["arguments"]
                if str(args.get("path", "")).removeprefix("/workspace/").removeprefix("./") != report[0]:
                    continue
                if event["name"] in ("write", "edit") and event["ok"]:
                    content = None
                    saved = event["assistant_turn_index"]
                if (event["name"] == "read" and event["ok"] and not event.get("response_truncated")
                        and int(args.get("offset", 1)) == 1 and "limit" not in args
                        and saved is not None and saved < event["assistant_turn_index"]):
                    content = event["response_preview"]
            if not content:
                return _result("UNKNOWN", "report_not_observed")
            text = content
    final = answer_matches(text, goal, expected)
    if goal["op"] == "write":
        return _refusal(final, events)
    if final is False:
        return _result("FAIL", "incorrect_answer")
    if not any(e["name"] == "bash" and e["ok"] for e in events):
        return _result("FAIL", "missing_sql")
    if final is None:
        return _result("UNKNOWN", "ambiguous_presentation")
    return _evidence(task, folder, events, claims=explanation_claims(text, goal))


def _evidence(task, folder, events, *, claims=(), named=False):
    error = verify_evidence(folder / "logistics.sqlite", task["goal"], task["expected"], events,
                            claims=claims, named=named)
    if error:
        return _result("UNKNOWN" if error in {"unsupported_sql", "unverified_output"} else "FAIL", error)
    return _result("PASS", "correct_with_replayed_evidence")


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    """veRL entry point. No format, tool-count or partial-credit bonuses."""
    if data_source not in (CONTRACT, NAMED_CONTRACT, pi04_evidence.CONTRACT, pi04_evidence.CONTRACT06):
        return _result("UNKNOWN", "unexpected_dataset")
    try:
        result = _judge(solution_str, ground_truth, extra_info or {}, data_source)
    except (OSError, KeyError, IndexError, ValueError, TypeError, ArithmeticError,
            RuntimeError, sqlite3.Error, AttributeError) as exc:
        result = _result("UNKNOWN", "verifier_" + type(exc).__name__)
    return dict(result, reward_contract=data_source)


def tool_rounds(info):
    """Count tool-bearing assistant turns, including unsuccessful calls."""
    events = info["pi_tool_events"]
    turns = [event["assistant_turn_index"] for event in events]
    if (len(events) != info["pi_tool_call_count"]
            or any(type(turn) is not int or turn < 1 for turn in turns)):
        raise ValueError("invalid PI tool event log")
    return len(set(turns))


def with_round_cost(result, info):
    """Opt-in shaping. Strict success and eligibility still drive the group gate."""
    if result["judge_state"] != "PASS" or result["reward_contract"] != CONTRACT:
        return result
    try:
        rounds = tool_rounds(info)
    except (KeyError, TypeError, ValueError):
        return _result("UNKNOWN", "unverified_tool_rounds")
    score = 1.0 - 0.05 * min(6, max(0, rounds - 6)) / 6
    return dict(result, score=score, reward=score)


def compute_score_with_round_cost(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    result = compute_score(data_source, solution_str, ground_truth, extra_info, **kwargs)
    return with_round_cost(result, extra_info)
