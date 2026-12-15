"""Bind result values to metric labels, independently of reference numbers."""

from __future__ import annotations

import re

from llin_verl.pi_v8_sql import TABLES

# Order matters: an explicit non-null count must never become a total row count.
LABELS = {
    "missing": r"未填(?:写)?用时|缺失用时|无用时",
    "filled": (r"(?:记录数\s*[（(]\s*)?(?:已?填(?:了|写|报)?用时|有效用时|用时非空|有用时)"
               r"的?(?:揽收|干线|派送|分拣|签收)?(?:记录数|条数|数)?[）)]?"),
    "avg": r"平均(?:用时|时长)|均值",
    "low": r"最短(?:用时|时长)|最小值",
    "peak": r"最长(?:用时|时长)|最大值",
    "total": r"累计(?:用时|时长)|总用时|总时长",
    "operators": r"经手人员数|经手人数|操作员数",
    "sites": r"地点数|地点总数",
    "percent": r"(?:第\s*)?[0-9]+\s*百分位数?|[Pp]\d+",
    "n": r"(?:总)?记录(?:总)?数|总数|总量|总条数",
}
LABEL = re.compile("|".join(f"(?P<{k}>{v})" for k, v in LABELS.items()))
DOMAIN = re.compile("|".join(TABLES))
DATE_TEXT = re.compile(r"(?<!\d)(?:(20\d\d)[年/-])?(\d{1,2})[月/-](\d{1,2})日?(?!\d)")
NUMBER = re.compile(r"(?<![a-zA-Z0-9_])[-+]?\d+(?:\.\d+)?")
FINAL = re.compile(r"(?:结论|答案|最终(?:结果)?|更正|实际(?:结果)?)(?:是|为|[:：]|\s+(?=[-+\d]))")
NOTE = re.compile(r"[（(]\s*(?:共|有效条数|有效记录|样本数|未填|缺失|约\s*\d+\s*天)[^（）()]*[）)]")
DELTA_NOTE = re.compile(r"[（(](?:即|也就是)?(减少|下降|少|增加|多|上升)(?:了)?\s*"
                        r"(\d+(?:\.\d+)?)\s*(?:条|小时)?[）)]")


def dates_in(text):
    return [f"{y or '2026'}-{int(m):02}-{int(d):02}" for y, m, d in DATE_TEXT.findall(text)]


def clean(text):
    text = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text.replace("−", "-"))
    text = re.sub(r"\d{1,2}:\d{2}(?::\d{2})?", " ", text)
    text = re.sub(r"20\d\d年|\d{1,2}月\d{1,2}日|20\d\d[-/]\d\d?[-/]\d\d?|\d{1,2}/\d{1,2}", " ", text)
    text = re.sub(r"(?m)^\s*(?:\d+[.、]|[-•](?!\s*\d))\s+", "", text)
    return re.sub(r"(^|[\s：:])([+-])\s+(?=\d)", r"\1\2", text)


def metric(match):
    if match.lastgroup == "percent":
        return "p" + re.search(r"\d+", match[0])[0]
    return match.lastgroup


def wrong_unit(text, key):
    count = key in ("n", "filled", "operators", "sites")
    return bool(re.search(r"\d\s*(?:万|亿|%|分钟|秒|天)", text) or
                re.search(r"\d\s*小时" if count else r"\d\s*(?:条|个|人)", text))


def _table_values(lines, by_domain):
    header = []
    for line in lines:
        if line.count("|") < 2:
            header = []
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if all(re.fullmatch("[-: ]*", c) for c in cells):
            continue
        if not header:
            header = cells
            if not any(NUMBER.search(LABEL.sub("", cell)) for cell in cells):
                continue
        if len(cells) != len(header) or len(cells) < 2:
            continue
        if by_domain:
            domain = DOMAIN.search(cells[0])
            if domain:
                indices = [i for i, h in enumerate(header) if LABEL.search(h)
                           and not re.search(r"排名|位置|序号", h)]
                for i in indices or [len(cells) - 1]:
                    label = LABEL.search(header[i])
                    yield domain[0], metric(label) if label else None, cells[i]
        else:
            title = NOTE.sub("", cells[0])
            label = LABEL.search(title)
            if label and not NUMBER.search(LABEL.sub("", title)):
                yield metric(label), metric(label), cells[1]
            elif cells != header:
                for h, value in zip(header, cells):
                    if label := LABEL.search(h):
                        yield metric(label), metric(label), value


def stats_values(text, goal):
    """Return ordered extracted values, [] for contradiction, None for unresolved."""
    multi = len(goal["domains"]) > 1
    keys = goal["domains"] if multi else goal["metrics"]
    values = {}
    if re.search(r"(?:或|更正为|改为)\s*[-+]?\d", text):
        return []
    if goal["days"] and (dates := dates_in(text)) and goal["days"][0] not in dates:
        return []
    lines = clean(text).splitlines()
    table = list(_table_values(lines, multi))
    fields = table.copy()
    for line in lines:
        if "|" in line:
            continue
        # In an explanation, the rank and sample count are not the answer.
        for part in re.split(r"[，；。;]", NOTE.sub("", line)):
            match = (DOMAIN if multi else LABEL).search(part)
            if not match:
                continue
            label = LABEL.search(part) if multi else match
            key = match[0] if multi else metric(match)
            tail = LABEL.sub("", part[match.end():]).strip()
            tail = re.sub(r"^[（(][^()（）\d]*[）)]", "", tail)
            value = re.match(r"^(?:的|记录|用时|时长|环节|是|为|约|共|计|[:：=\s])*([-+]?\d+(?:\.\d+)?)(?![\d.])", tail)
            if value and not re.search(r"排名|位置|ceil", part, re.I):
                fields.append((key, metric(label) if label else None, tail[value.start(1):]))
    for index, (key, label, cell) in enumerate(fields):
        if key not in keys:
            # All dated stats tasks in this frozen bank explicitly request only
            # the named indicators. A second metric row is not an explanatory note.
            if goal["days"] and NUMBER.search(cell) and (index < len(table) or not table):
                return []
            if len(keys) == len(fields) == 1 and len(NUMBER.findall(LABEL.sub("", clean(text)))) == 1:
                return []
            continue
        if multi and label and label != goal["metrics"][keys.index(key)]:
            if label in ("n", "filled") and any(m.startswith("p") and m != "peak" for m in goal["metrics"]):
                continue
            return []
        cell = NOTE.sub("", cell)
        nums = NUMBER.findall(cell)
        if len(nums) != 1:
            return None
        if wrong_unit(cell, goal["metrics"][keys.index(key)] if multi else key):
            return []
        val = float(nums[0])
        if key in values and values[key] != val:
            return []
        values[key] = val
    if not all(k in values for k in keys):
        return None
    ordered = [values[k] for k in keys]
    for line in lines:
        if re.search(r"(?:^|[，；。;])\s*[-+]?\d+(?:\.\d+)?\s*(?:条|小时|个|人)?[。.]?\s*$", line):
            return None
        if FINAL.search(line):
            extra = NUMBER.findall(LABEL.sub("", FINAL.split(line)[-1]))
            if extra and list(map(float, extra)) != ordered:
                return None
    return ordered


def delta_value(text, days):
    """Use the stated comparison, not incidental operand values in a table."""
    candidates = []
    for raw in text.splitlines():
        line = clean(raw).strip()
        if not re.search(r"比|差值|相差|差额|增加|减少|少了|多了|下降|上升|降低|结论|答案|最终", line):
            continue
        if "比" in raw:
            dates = dates_in(raw)
            if len(dates) == 2 and dates != list(reversed(days)):
                return False
        tail = re.split(r"比|差值|相差|差额|结论|答案|最终", line)[-1]
        for direction, number in DELTA_NOTE.findall(tail):
            candidates.append(float(number) * (-1 if direction in ("减少", "下降", "少") else 1))
        tail = DELTA_NOTE.sub("", tail)
        nums = NUMBER.findall(tail)
        if "=" in tail or "＝" in tail:
            left, right = re.split("[=＝]", tail)[-2:]
            expr = re.search(r"(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)\s*$", left)
            nums = NUMBER.findall(right)
            if expr and len(nums) == 1 and abs(float(expr[1])-float(expr[2])-float(nums[0])) > 1e-6:
                return False
        if len(nums) == 1:
            val = float(nums[0])
            if re.search(r"减少|下降|少了|降低|少\s*[:：]?\s*\d", tail):
                val = -abs(val)
            elif val < 0 and re.search("增加|上升|多了", tail):
                return False
            candidates.append(val)
    if len(set(candidates)) > 1:
        return False
    return candidates[0] if candidates else None
