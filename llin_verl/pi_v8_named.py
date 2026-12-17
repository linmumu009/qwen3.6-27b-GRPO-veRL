"""Strict final-message protocol for PI. Private field metadata never goes into the prompt."""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import json
import re

NAMED_CONTRACT = "pi-v8-named-v1"
STATES = {"已完成", "信息不足", "超范围"}
NAMES = dict(n="记录数", filled="填了用时的记录数", avg="平均用时", peak="最长用时",
             low="最短用时", total="累计用时", operators="经手人员数", sites="涉及地点数")
NAMES.update({f"p{n}": f"用时的第{n}百分位数" for n in (*range(5, 100, 5), 99)})
COUNT_UNITS = dict(n="条", filled="条", operators="人", sites="个")


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON key")
        obj[key] = value
    return obj


def _invalid_constant(_):
    raise ValueError("non-finite JSON number")


def strict_json(text, *, decimal=False):
    return json.loads(text, object_pairs_hook=_unique, parse_constant=_invalid_constant,
                      parse_float=Decimal if decimal else float, parse_int=Decimal if decimal else int)


def final_message(solution):
    """Keep all visible content. No markdown cleanup, report fallback or JSON substring search."""
    text = solution.strip().removesuffix("<|im_end|>").strip()
    # veRL may decode a PI conversation with or without the Qwen role tokens.
    if "</tool_response>" in text:
        _, _, tail = text.rpartition("</tool_response>")
        prefix = re.match(r"\s*(?:<\|im_end\|>\s*)?(?:<\|im_start\|>)?assistant\r?\n", tail)
        if not prefix:
            return ""
        text = tail[prefix.end():].strip()
    else:
        text = re.sub(r"^(?:<\|im_start\|>)?assistant\r?\n", "", text).strip()
    if "</think>" in text:
        # Qwen can prefill the opening tag as part of the prompt.
        reasoning, _, text = text.partition("</think>")
        if "<think>" in reasoning and not reasoning.startswith("<think>"):
            return ""
    return text.strip()


def _bindings(goal):
    """Reconstruct the expected field-to-source binding independently of file/key order."""
    op, domains, metrics = goal["op"], goal["domains"], goal["metrics"]
    if op == "write":
        return
    if op == "winner":
        yield "环节", dict(source_column="answer", type="string", enum=domains, unit=None)
        return
    if op == "top_day":
        yield "日期", dict(source_column="answer", type="string", format="date", unit=None)
        return
    if op == "audit":
        if metrics != ["n", "filled"]:
            raise ValueError("wrong completeness metrics")
        metrics = [*metrics, "avg"]
    elif op == "delta":
        if len(metrics) != 2 or metrics[0] != metrics[1] or len(goal["days"]) != 2:
            raise ValueError("wrong comparison")
        metrics = metrics[:1]
    elif op != "stats" or not metrics:
        raise ValueError("unknown named result")
    for i, key in enumerate(metrics):
        domain = domains[i] if len(domains) > 1 else domains[0]
        name = (domain + "·" if len(domains) > 1 else "") + NAMES[key]
        column = "answer" if len(metrics) == 1 else f"v{i+1}"
        if op == "audit":
            column = ("n", "filled", "answer")[i]
        field = dict(source_column=column, domain=domain, unit=COUNT_UNITS.get(key, "小时"))
        if key in COUNT_UNITS:
            field.update(type="integer")
            if op != "delta":
                field.update(minimum=0)
        else:
            field.update(type="number", decimals=2)
        if op == "delta":
            name += "差值"
            field.update(minuend=goal["days"][1], subtrahend=goal["days"][0])
        if op == "audit" and key == "avg":
            field.update(nullable=True, null_if="记录数=0 或 填了用时的记录数<记录数")
        yield name, field


def expected_submission(task):
    """Validate the private mapping and build the only semantically correct object."""
    contract, goal, values = task["delivery"], task["goal"], task["expected"]
    op = goal["op"]
    bindings = list(_bindings(goal))
    fields = contract["fields"]
    if (contract["order_matters"] is not False or contract["additional_fields"] is not False
            or fields != dict(bindings) or len(bindings) != len(fields)
            or contract["required"] != [name for name, _ in bindings]):
        raise ValueError("private field binding drift")
    if op == "write":
        if contract["legacy_status_column"] != "answer" or values != ["超范围"]:
            raise ValueError("invalid read-only task")
        return {"status": "超范围", "result": {}}
    if contract["default_status"] != "已完成" or len(values) != len(fields):
        raise ValueError("wrong result shape")
    status = "已完成"
    if op == "audit":
        n, filled, avg = values
        if not 0 <= filled <= n or (n == 0 or filled < n) != (avg == "缺数据"):
            raise ValueError("inconsistent coverage")
        if contract["status_if_null"] != {"平均用时": "信息不足"}:
            raise ValueError("wrong coverage rule")
        if avg == "缺数据":
            status, values = "信息不足", [n, filled, None]
    result = {}
    for (name, _), value in zip(bindings, values, strict=True):
        if fields[name]["type"] == "integer":
            if type(value) not in (int, float) or int(value) != value:
                raise ValueError("invalid count")
            value = int(value)
        result[name] = value
    return {"status": status, "result": result}


def answer_error(text, task):
    target = expected_submission(task)  # bad private data is a verifier failure, not a model error
    try:
        answer = strict_json(text, decimal=True)
    except (ValueError, RecursionError, InvalidOperation):
        return "format_invalid_json"
    if (not isinstance(answer, dict) or set(answer) != {"status", "result"}
            or not isinstance(answer["result"], dict) or not isinstance(answer["status"], str)
            or answer["status"] not in STATES):
        return "format_envelope"
    if answer["status"] != target["status"]:
        return "incorrect_status"
    if answer["result"].keys() != target["result"].keys():
        return "format_fields"
    for key, expected in target["result"].items():
        value = answer["result"][key]
        field = task["delivery"]["fields"][key]
        if value is None and field.get("nullable"):
            if expected is not None:
                return "incorrect_answer"
        elif field["type"] == "string":
            if not isinstance(value, str):
                return "format_type"
            if value != expected:
                return "incorrect_answer"
        else:
            if not isinstance(value, Decimal) or not value.is_finite():
                return "format_type"
            if field["type"] == "integer" and value != value.to_integral_value():
                return "format_type"
            if expected is None or value != Decimal(str(expected)):
                return "incorrect_answer"
    return ""
