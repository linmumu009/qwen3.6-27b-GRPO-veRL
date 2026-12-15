"""Bind result values to metric labels, independently of reference numbers."""

from __future__ import annotations

import re

from llin_verl.pi_v8_sql import TABLES

# Order matters: an explicit non-null count must never become a total row count.
LABELS = {
    "missing": r"未填(?:写)?用时|缺失用时|无用时",
    "filled": (r"(?:记录数\s*[（(]\s*)?(?:已?填(?:了|写|报)?用时|有效用时|用时非空|有用时|非空用时)"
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
DAY_LABEL = re.compile(r"(?<!\d)(?:(?:20\d\d年)?\d{1,2}月)?\d{1,2}日|20\d\d[-/]\d\d?[-/]\d\d?")
PCT = re.compile(LABELS["percent"])
RANK = re.compile(r"第\s*(\d+)\s*(?:个|位|条)(?!百分位)|(?:排名|位置|位次|序号)\s*[为是:：=]?\s*(\d+)")
VALID_COUNT = re.compile(r"(?:有效(?:用时|记录|样本|条数|数)*|(?:已填|填了|填写了?|非空|有)用时(?:的记录数)?|用时非空)"
                         r"\s*(?:为|共|有|是|计|[:：=])?\s*(\d+)(?![\d.])")
NULL_COUNT = re.compile(r"(?<!非)(?:空值|为空|未填用时|缺失值|缺失用时)\s*(?:记录|共|有|计|为|[:：=])?\s*(\d+)\s*条")
EXCLUDED_NOTE = re.compile(
    r"[（(](?=[^）)\n]*(?:缺|无用时|无效|漏填|为空|空值|未|NULL|None|排除|排掉|不计|剔除|过滤|去除|除去|忽略|跳过|舍弃))"
    r"[^）)\d\n]*(\d+)\s*条[^）)\d\n]*[）)]", re.I)


def _domain_counts(line):
    """Recognize a separate effective-count note covering several domains."""
    if ("小时" in line or "|" in line or not re.search(r"有效|非空|已填", line)
            or not re.search(r"升序|排序|从小到大|向上取整|ceil", line, re.I)):
        return []
    counts = re.findall(rf"({DOMAIN.pattern})\s*[:：=]?\s*(\d+)(?![\d.])", line)
    return counts if len(set(key for key, _ in counts)) > 1 else []


def normalize_dates(text):
    # Never join two lines or remove a separator between two numbers.
    return re.sub(r"(?<=\d)[ \t\u3000]+(?=[年月日号])|(?<=[年月])[ \t\u3000]+(?=\d)", "", text)


def dates_in(text):
    return [f"{y or '2026'}-{int(m):02}-{int(d):02}" for y, m, d in DATE_TEXT.findall(text)]


def clean(text):
    text = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", normalize_dates(text).replace("−", "-"))
    text = re.sub(r"\d{1,2}:\d{2}(?::\d{2})?", " ", text)
    text = DAY_LABEL.sub(" ", text)
    text = re.sub(r"20\d\d年|\d{1,2}/\d{1,2}", " ", text)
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


def _day_index(label, days):
    if full := dates_in(label):
        return days.index(full[0]) if full[0] in days else None
    matches = [i for i, day in enumerate(days) if int(day[-2:]) == int(label[:-1])]
    return matches[0] if len(matches) == 1 else None


def explanation_claims(text, goal):
    """Extract explicit supporting claims for independent checks on the frozen DB."""
    text = normalize_dates(text)
    if goal["op"] == "delta":
        for clause in re.split(r"[，；。;（）()\n]", text):
            labels = list(DAY_LABEL.finditer(clause))
            if len(labels) != 1 or re.search(r"比|差值|少|多|增加|减少|下降|上升|:\d\d", clause):
                continue
            i = _day_index(labels[0][0], goal["days"])
            nums = NUMBER.findall(clean(clause[labels[0].end():]))
            if i is not None and len(nums) == 1:
                yield "operand", i, float(nums[0])
        return
    if goal["op"] != "stats" or goal["days"]:
        return
    indices = [i for i, key in enumerate(goal["metrics"]) if re.fullmatch("p[0-9]+", key)]
    if not indices:
        return
    for line in clean(text).splitlines():
        for domain, n in _domain_counts(line):
            for i in indices:
                if goal["domains"][i % len(goal["domains"])] == domain:
                    yield "valid", i, int(n)
        domains = set(DOMAIN.findall(line))
        eligible = [i for i in indices if not domains or goal["domains"][i % len(goal["domains"])] in domains]
        if len(eligible) != 1 or len(domains) > 1:
            continue
        for n in VALID_COUNT.findall(line):
            yield "valid", eligible[0], int(n)
        for n in set(NULL_COUNT.findall(line) + EXCLUDED_NOTE.findall(line)):
            yield "missing", eligible[0], int(n)
        for rank in RANK.finditer(PCT.sub(" ", line)):
            yield "rank", eligible[0], int(rank[1] or rank[2])


def _percentile_result(text):
    """A named percentile can be explained by sample size, rank and then a result."""
    if not PCT.search(text) or "|" in text:
        return None
    # Only an actual hour result qualifies. A count or an ordinal cannot fill this slot.
    durations = list(re.finditer(r"([-+]?\d+(?:\.\d+)?)\s*小时", text))
    if not durations or not (RANK.search(text) or re.search(r"升序|排序|从小到大|向上取整|ceil", text, re.I)):
        return None
    if any(m.lastgroup not in ("percent", "filled", "missing", "n") for m in LABEL.finditer(text)):
        return None
    values = {float(m[1]) for m in durations}
    if len(values) != 1:
        return []
    # Do not let an unrelated hour value override a different explicit answer.
    for label in PCT.finditer(text):
        stated = re.match(r"\s*(?:为|是|[:：=])\s*([-+]?\d+(?:\.\d+)?)", text[label.end():])
        if stated and float(stated[1]) not in values:
            return []
    suffix = text[durations[-1].end():]
    if NUMBER.search(EXCLUDED_NOTE.sub("", NOTE.sub("", suffix))):
        return None
    return list(values)


_CALCULATION = re.compile(r"(?:(?<=小时)|(?<=条))[ \t]*[（(](?:[^()（）\n]|[(（][^()（）\n]*[)）])*[）)]")


def _calculation_notes(line):
    """Remove a count/rank note only after a result. Keep conflicting claims visible."""
    def replace(m):
        note = m[0]
        if not re.search(r"有效|填|空值|为空|非空|升序|排序|第\s*\d+\s*(?:个|位|条)|位置|ceil", note, re.I):
            return note
        if re.search(r"小时|分钟|结果|答案|结论|更正|实际|改为|最终|降序|第\s*\d+\s*百分位", note):
            return note
        return ""
    return _CALCULATION.sub(replace, line)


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
    percent = any(re.fullmatch(r"p\d+", k) for k in goal["metrics"])
    if percent and re.search(r"降序|从大到小|从高到低|向下取整", text):
        return []
    if percent and len(keys) == 1:
        result = _percentile_result(clean(text))
        if result is not None:
            return result
    lines = clean(text).splitlines()
    table = list(_table_values(lines, multi))
    fields = table.copy()
    for line in lines:
        if "|" in line:
            continue
        # In an explanation, the rank and sample count are not the answer.
        if percent:
            if multi and _domain_counts(line):
                continue
            line = _calculation_notes(line)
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
        if (len(nums) == 2 and re.fullmatch(r"[-+.\d]+\s*小时\s*[（(](?:即|也就是|合计|共|约|为|等于|折合|\s)*"
                                            r"[-+.\d]+\s*小时[）)]\s*", cell)):
            if float(nums[0]) != float(nums[1]):
                return []
            nums = nums[:1]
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


_CHANGE = re.compile(
    r"(减少|下降|降低|缩短|(?<!多)少|(?<!最)多(?!少)|增加|上升|延长|高出|差值|相差|差额|差距|差量|差异|变化|差)"
    r"(?:了|出|为|是|约|达到|用时|数量|小时|[()（）:：= \t])*([+\-]?\s*\d+(?:\.\d+)?)")


def delta_value(text, days):
    """Use the stated comparison, not incidental operand values in a table."""
    candidates = []
    for raw in text.splitlines():
        line = clean(raw).strip()
        if not re.search(r"比|差|变化|增加|减少|多|少|下降|上升|降低|结论|答案|最终", line):
            continue
        for comparison in re.finditer("比", raw):
            before = DAY_LABEL.findall(raw[:comparison.start()])
            after = DAY_LABEL.findall(raw[comparison.end():])
            if before and after and (_day_index(before[-1], days), _day_index(after[0], days)) != (1, 0):
                return False
        # Explicitly bind the change, including a second statement inside a note.
        # A signed "多 -N" answers the question "多多少，减少记负数".
        direct = []
        for m in _CHANGE.finditer(line):
            value = float(re.sub(r"\s+", "", m[2]))
            if re.match(r"\s*[-–+*/×÷]\s*\d", line[m.end():]):
                continue  # first operand of an expression
            if m[1] in ("减少", "下降", "少", "降低", "缩短"):
                if m[2].strip().startswith("+"):
                    return False
                value = -abs(value)
            elif value < 0 and m[1] in ("增加", "上升", "延长", "高出"):
                return False
            direct.append(value)
        if direct:
            candidates.extend(direct)
            for m in re.finditer(r"(?:最终(?:结果)?|答案|结论|结果|即)(?:为|是|[:：=]|\s)*([-+]?\d+(?:\.\d+)?)", line):
                candidates.append(float(m[1]))
            if not re.search(r"\d\s*[-–]\s*\d+(?:\.\d+)?\s*[=＝]", line):
                continue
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
