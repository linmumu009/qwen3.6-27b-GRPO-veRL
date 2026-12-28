"""Read fixed old logs from the training project's runs/ directory.

This private exporter uses only the Python standard library, opens the named
archives read-only and prints a single JSON object. No scoring, inference,
database access, connection management, training or model imports.
"""

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

FREE = Path("pi-v8-step15-grpo-full-20261216-01")
SHORT = Path("pi-v8-strict-c-20261223-01")
STRUCTURED = Path("pi-v8-fields-step15-grpo-resume110-20261221-01")
files = {}


def load(path):
    data = path.read_bytes()
    files[path.as_posix()] = [len(data), hashlib.sha256(data).hexdigest()]
    return data


def rows(path):
    return [json.loads(line) for line in load(path).splitlines() if line.strip()]


def require(ok, name):
    if not ok:
        raise ValueError(name)


def terminal(text):
    return text.rsplit("</think>", 1)[-1]


def calls(text):
    return re.findall(r"<tool_call>.*?</tool_call>", text, re.S)


def short_runs():
    """Use exact string equality, including punctuation, spacing and formatting."""
    particle = "派送的最长用时差值"
    plain = "派送最长用时差值"
    updates = {}
    for arm in ("strict", "relative"):
        source = SHORT / arm / "rollouts/1.jsonl"
        logged = rows(source)
        prompt = logged[7]["input"]
        group = {j: r["output"] for j, r in enumerate(logged, 1) if r["input"] == prompt}
        require(len(group) == 8 and all("</think>" in out for out in group.values()), "One prompt")
        failures = [i for i, out in group.items() if particle in terminal(out)]
        passes = [i for i, out in group.items() if plain in terminal(out)]
        matches = []
        for i in failures:
            x = group[i]
            require(terminal(x).count(particle) == 1 and logged[i-1]["judge_state"] == "FAIL",
                    "Particle on a failed answer")
            for j in passes:
                y = group[j]
                require(terminal(y).count(plain) == 1 and logged[j-1]["judge_state"] == "PASS",
                        "No particle on a passed answer")
                require(bool(calls(x)) and bool(calls(y)), "Nonempty calls")
                matches.append([i, j, terminal(x).replace(particle, plain) == terminal(y),
                                calls(x) == calls(y),
                                x.rsplit("</think>", 1)[0] == y.rsplit("</think>", 1)[0]])
        controls = {}
        text = load(SHORT / (arm + ".log")).decode("utf8", errors="replace")
        for name in ("clip_ratio_high", "clip_ratio_low", "clip_ratio_c", "loss_agg_mode", "ppo_mini_batch_size",
                     "ppo_epochs", "use_dynamic_bsz", "use_kl_loss", "rollout_is", "rollout_rs", "bypass_mode"):
            pat = r"(?<![a-z0-9_])" + name + r"""['"]?\s*[:=]\s*['"]?([a-zA-Z0-9.\-+_()]+)"""
            controls[name] = sorted(set(re.findall(pat, text)))
        log = {}
        for name in ("pg_clipfrac", "pg_clipfrac_lower", "pg_loss", "grad_norm"):
            log[name] = re.findall(r"actor/" + name + r":([+eE.0-9\-]+)", text)[0]
        updates[arm] = dict(controls=controls, log=log, comparisons=matches,
                            calls=[[i, len(calls(t))] for i, t in group.items()])
    return updates


FIRST = Path("pi-v8-fields-step15-grpo-full-20261217-01")
SECOND = Path("pi-v8-fields-step15-grpo-resume50-20261218-01")
SPANS = {
    "A": (FIRST, "r1", 1, 65), "B": (SECOND, "r2", 56, 132), "C": (STRUCTURED, "r1", 121, 184),
    "F": (FREE, "r2", 1, 65), "S": (SHORT, "strict", 1, 2), "R": (SHORT, "relative", 1, 2),
}


def final_part(out):
    """An exact, nonempty suffix. An empty or still-tool-calling turn has no visible answer class."""
    if "</think>" in out:
        tail = terminal(out)
        if tail.strip() and "<tool_" not in tail and "<think>" not in tail and "</tool_" not in tail:
            return tail
    return None


def dialogue(out):
    blocks = re.findall(r"<(tool_call|tool_response)>(.*?)</\1>", out, re.S)
    if not blocks:
        return None
    for tag in ("tool_call", "tool_response"):
        n = sum(name == tag for name, text in blocks)
        if not n or n != out.count("<" + tag + ">") or n != out.count("</" + tag + ">"):
            return None
    return tuple(blocks)


def partition(values):
    lookup = {}
    return "".join(str(lookup.setdefault(x, len(lookup)+1)) if x else "0" for x in values)


def render_for_release(suffixes):
    """Rename private atoms within one prompt, preserving spacing and the exact equality partition."""
    items = {}
    allowed = {"status", "result", "日期", "已完成", "超范围", "信息不足", "最长用时差值",
               "派送最长用时差值", "派送的最长用时差值"}

    def hide(match):
        text = match[0]
        return text if text in allowed else "v" + str(items.setdefault(text, len(items) + 1))

    def render(body):
        if body is None:
            return None
        return re.sub(r'[^ \t\r\n",:{}\[\]]+', hide, body)

    shown = list(map(render, suffixes))
    require(partition(shown) == partition(suffixes), "Masking must preserve the equality partition")
    return shown


def endings(out):
    """Diagnostic only. Check the delimiter count in the last turn without reading response contents."""
    if not final_part(out):
        return 0
    return out.rsplit("</tool_response>", 1)[-1].count("</think>")


def observation(g, release):
    texts = [r["output"] for line, r in g]
    states = "".join(r["judge_state"][0] for line, r in g)
    reason = [r["judge_reason"] for line, r in g]
    original = [line for line, r in g]
    positions = [r["trajectory_active_response_tokens"] for line, r in g]
    answer = partition(final_part(t) for t in texts)
    request = partition(tuple(calls(t)) for t in texts)
    exchange = partition(dialogue(t) for t in texts)
    full = partition(texts)
    # Keep only the renamed terminals used in the primary on-path analyses.
    shapes = render_for_release([final_part(t) for t in texts]) if release else []
    return [states, answer, request, exchange, full, original, positions, reason,
            shapes, [endings(t) for t in texts]]


def archive_observations():
    all_groups = {}
    for run, (base, folder, start, end) in SPANS.items():
        path = base / "output" / folder if run in "ABCF" else base / folder
        groups = []
        for batch in range(start, end+1):
            table = rows(path / "rollouts" / (str(batch) + ".jsonl"))
            block = defaultdict(list)
            for line, row in enumerate(table, 1):
                block[row["input"]].append((line, row))
            require(len(block) == 4 and all(len(g) == 8 for g in block.values()), "Four groups of eight")
            for q, g in block.items():
                code = hashlib.sha256(q.encode()).hexdigest()[:16]
                release = run in "ABC" and batch <= {"A": 55, "B": 120, "C": 184}[run]
                groups.append([batch, code] + observation(g, release))
        all_groups[run] = groups
    return all_groups


def log_rows():
    found = {}
    for run, (base, folder, start, end) in SPANS.items():
        source = base / (folder + ".log")
        text = load(source).decode("utf-8", errors="replace")
        updates = []
        for line in text.splitlines():
            if "training/optimizer_step:" not in line or "training/nominal_group_step:" not in line:
                continue

            def value(x):
                match = re.search(r"(?<![a-z_])" + re.escape(x) + r":([0-9.eE+\-]+)", line)
                return match.group(1) if match else ""

            batch = int(float(value("training/nominal_group_step")))
            if start <= batch <= end:
                updates.append([batch, int(float(value("training/optimizer_step"))),
                                int(float(value("training/policy_version_advanced"))),
                                value("actor/pg_loss"), value("actor/grad_norm"), value("actor/pg_clipfrac"),
                                value("actor/pg_clipfrac_lower")])
        found[run] = updates
    return found


def illustration():
    out = {}
    for name, batch, target in [("A", 5, 1), ("B", 76, 2), ("A", 6, 1)]:
        base, folder, _, _ = SPANS[name]
        block = defaultdict(list)
        for row in rows(base / "output" / folder / "rollouts" / (str(batch) + ".jsonl")):
            block[row["input"]].append(row)
        _, g = list(block.items())[target-1]

        def clean(text):
            text = re.sub(r'[0-9０-９]+(?:[\.,][0-9０-９]+)*', "[数值]", text)
            text = re.sub(r'[a-zA-Z_]+', lambda m: m[0] if m[0] in ("status", "result") else "[文字]", text)
            require(not re.search(r'[0-9０-９@\\/]', text), "Restricted format")
            return text

        answers = [clean(terminal(r["output"])) for r in g]
        require(max(map(len, answers)) < 180, "Long answer")
        out[name+str(batch)] = dict(display=list(dict.fromkeys(answers)),
                                    calls=[len(calls(r["output"])) for r in g],
                                    space_classes=partition(terminal(r["output"]).replace(" ", "") for r in g),
                                    whitespace_classes=partition("".join(terminal(r["output"]).split()) for r in g))
    return out


def syntax_a5():
    """Keep only SQL order-clause keywords, separators and opaque word placeholders. Do not execute queries."""
    logs = rows(FIRST / "output/r1/rollouts/5.jsonl")
    group = [r for r in logs if r["input"] == logs[0]["input"]]
    keep = {"ORDER", "BY", "ASC", "DESC", "LIMIT", "OFFSET", "SELECT", "FROM", "GROUP",
            "MAX", "MIN", "AVG", "COUNT", "SUM", "NULLS", "LAST", "FIRST", "OVER"}
    seen = []
    for r in group:
        items = []
        for call in calls(r["output"]):
            for clause in re.findall(r"(?i)\border\s+by\b[^<;]{0,110}", call):
                tokens = re.findall(r"(?u)\w+|[(),]", clause)
                items.append(" ".join(t.upper() if t.upper() in keep or t in "()," else "?" for t in tokens))
        seen.append(items)
    return seen


def implementation():
    """These files are fingerprinted as bytes, never imported."""
    for run in (FIRST, SECOND, STRUCTURED):
        for name in ("pi_v8_named.py", "pi_v8_sql.py", "pi_v8_reward.py", "grpo_group_gate.py"):
            load(run / "work" / "llin_verl" / name)


def main():
    implementation()
    data = dict(observations=archive_observations(), logs=log_rows(), short=short_runs(),
                samples=illustration(), order=syntax_a5(), files=files)
    print(json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
