"""Recount recorded decisions and check the manuscript's finite-sample bounds.

Python 3.10+, standard library only. No inference, rescoring or SQL execution.
Use --groups for the per-prompt results, including the exact rational residual.
"""

import argparse
import csv
import json
import math
import re
from decimal import Decimal, localcontext
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
TIE = "missing_tie_rule"


def check(condition, what):
    if not condition:
        raise ValueError(what)


def records(name):
    with (HERE / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def encode(items):
    ids = {}
    return "".join("0" if item is None else str(ids.setdefault(item, len(ids)+1)) for item in items)


def cells(digits):
    # Each unavailable item gets its own singleton, even if several are unavailable.
    members = defaultdict(list)
    for i, char in enumerate(digits):
        members[char if char != "0" else i].append(i)
    return list(members.values())


def active(labels):
    return set(labels) == {"P", "F"}


def classify(labels):
    if "U" in labels:
        return "unknown"
    return "active" if active(labels) else labels[0]


def core_counts(labels, digits):
    """Counts only. Applicable to either recorded reading, without imputing positions."""
    if not active(labels):
        return 0, 0, 0
    pairs = 0
    for ix in cells(digits):
        a = sum(labels[i] == "P" for i in ix)
        pairs += a * (len(ix)-a)
    return 1, int(pairs > 0), pairs


class Group:
    def __init__(self, row):
        self.run = row["run"]
        self.batch = int(row["batch"])
        self.group = int(row["group"])
        self.position = int(row["within_batch"])
        self.key = self.run + str(self.group)
        self.scope = row["scope"]
        self.prompt = int(row["prompt"])
        self.labels = row["labels"]
        self.reasons = row["reasons"].split()
        self.positions = list(map(int, row["positions"].split()))
        self.lines = list(map(int, row["source_rows"].split()))
        self.answer = row["answer"]
        self.exchange = row["exchange"]
        self.calls = row["calls"]
        self.output = row["output"]
        self.live = active(self.labels)
        self.p = self.labels.count("P")
        self.f = self.labels.count("F")
        self.tie = self.reasons.count(TIE)
        self.sizes = []
        self.metrics = Counter()
        self.why = Counter()
        self.num = Counter()
        self.pf_exchange = Counter()
        self._check_row(row["closing_tags"])
        if self.live:
            self._measures()

    def _check_row(self, tags):
        check(all(len(x) == 8 for x in (self.labels, self.reasons, self.positions, self.lines))
              and set(self.labels) <= set("PFU") and self.lines == sorted(set(self.lines)), self.key)
        for digits in (self.answer, self.exchange, self.calls, self.output):
            check(len(digits) == 8 and digits == encode(None if v == "0" else v for v in digits), self.key)
        check(tags == "".join("0" if v == "0" else "1" for v in self.answer), self.key)
        check(all(n > 0 if self.live else n == 0 for n in self.positions), self.key)

    def _measures(self):
        p, f = self.p, self.f
        pairs = p*f
        self.scale = math.sqrt(8*pairs/7) + 8e-6
        t = pairs/self.scale
        c = self.metrics
        c.update(groups=1, P=p, F=f, pairs=pairs, total=t, positions=sum(self.positions),
                 absent=self.answer.count("0"), no_exchange=self.exchange.count("0"),
                 single=int(self.answer == "11111111"), no_pure_P=1, no_pure_F=1)
        for indices in cells(self.answer):
            pos = [i for i in indices if self.labels[i] == "P"]
            neg = [i for i in indices if self.labels[i] == "F"]
            a, b = len(pos), len(neg)
            m = a+b
            self.sizes.append((a, b))
            c.update(cells=1, repeated=int(m > 1), repeated_slots=m if m > 1 else 0)
            if not a*b:
                c["no_pure_P" if a else "no_pure_F"] = 0
                continue
            x = sum(self.positions[i] for i in pos)
            y = sum(self.positions[i] for i in neg)
            c.update(mixed=1, mixed_P=a, mixed_F=b, mixed_positions=x+y,
                     same=a*b, e=min(a, b), e_pos=min(x, y), reversal=int((a-b)*(x-y) < 0),
                     R=Fraction(8*a*b, m*pairs), low=Fraction(max(0, a*f+b*p-pairs), pairs),
                     Q=Fraction(a*b, pairs), O=Fraction(min(a*f, b*p), pairs))
            for i in neg:
                self.num[self.reasons[i]] += 1
                self.why[self.reasons[i]] += a
        for indices in cells(self.exchange):
            c["repeat_ex"] += int(len(indices) > 1)
            a = sum(self.labels[i] == "P" for i in indices)
            if a:
                for i in indices:
                    if self.labels[i] == "F":
                        self.pf_exchange[self.reasons[i]] += a
        c.update(has_repeat=int(c["repeated"] > 0), individual=c["mixed_P"]+c["mixed_F"]-c["mixed"],
                 conflict=int(c["mixed"] > 0), forced=int(c["low"] > 0),
                 full=int(c["R"] == 1), half=int(c["R"] >= Fraction(1, 2)),
                 three_quarters=int(c["R"] >= Fraction(3, 4)),
                 neither=c["no_pure_P"]*c["no_pure_F"], multi_neither=int(len(self.sizes) > 1)
                 * c["no_pure_P"]*c["no_pure_F"], exchange_conflict=int(bool(self.pf_exchange)),
                 exchange_pairs=self.pf_exchange.total(), low_mass=c["low"]*t,
                 uniform_mass=c["Q"]*t, high_mass=c["O"]*t)
        check(0 <= c["low"] <= c["Q"] <= c["O"] <= c["R"] <= 1, self.key)
        check((c["R"] == 1) == all(a*f == b*p for a, b in self.sizes), self.key)
        check(c["same"] == self.why.total() == core_counts(self.labels, self.answer)[2], self.key)
        # Recompute the residual directly in response space from the original binary rewards.
        adv = [(f if v == "P" else -p)/self.scale for v in self.labels]
        residual = 0.0
        for ix in cells(self.answer):
            mean = sum(adv[i] for i in ix)/len(ix)
            residual += sum((adv[i]-mean)**2 for i in ix)
        check(abs(residual / sum(z*z for z in adv) - c["R"]) < 1e-12, self.key)


def load_data():
    rows = [Group(r) for r in records("views")]
    groups = {g.key: g for g in rows}
    by_batch = defaultdict(list)
    for g in rows:
        by_batch[g.run, g.batch].append(g)
    check(len(groups) == len(rows) == 1100 and len(by_batch) == 275, "Archive size")
    for run, start, end, stop in (("A", 1, 55, 65), ("B", 56, 120, 132), ("C", 121, 184, 184),
                                   ("F", 1, 65, 65), ("S", 1, 2, 2), ("R", 1, 2, 2)):
        for batch in range(start, stop+1):
            part = by_batch[run, batch]
            check([g.position for g in part] == [1, 2, 3, 4] and len({g.prompt for g in part}) == 4
                  and sorted(i for g in part for i in g.lines) == list(range(1, 33)), (run, batch))
            scope = "text" if run == "F" else "short" if run in "SR" else "tail" if batch > end else "retained"
            check(all(g.scope == scope and g.group == 4*(batch-start)+g.position for g in part),
                  (run, batch, "scope"))
    retained = [g for g in rows if g.scope == "retained"]
    check(len(retained) == len({g.prompt for g in retained}) == 736, "One retained group per prompt")
    check(all(g.output == "12345678" for g in retained if g.live), "Complete output identity")
    texts = {}
    for line in (HERE / "terminal.jsonl").read_text(encoding="utf-8").splitlines():
        run, number, strings = json.loads(line)
        key = run+str(number)
        check(key not in texts and len(strings) == 8 and encode(strings) == groups[key].answer, key)
        texts[key] = strings
    check(texts.keys() == {g.key for g in retained}, "Terminal coverage")
    steps = list(records("steps"))
    logs = {(r["run"], int(r["batch"])): r for r in steps}
    check(len(logs) == len(steps) == 249, "Optimizer records")
    number = Counter()
    for g in rows:
        if g.scope not in ("retained", "text") or g.position != 1:
            continue
        part = by_batch[g.run, g.batch]
        count = sum(sum(t.positions) for t in part)
        step = logs[g.run, g.batch]
        number[g.scope] += int(bool(count))
        check(int(step["advanced"]) == int(bool(count)) and int(step["positions"]) == count
              and int(step["step"]) == number[g.scope], (g.key, "log"))
        check(all(bool(step[k]) == bool(count) for k in ("pg_loss", "clip", "dual"))
              and bool(float(step["grad_norm"])) == bool(count),
              (g.key, "observed loss"))
    check(number == {"retained": 170, "text": 51}, "Update totals")
    control = json.loads((HERE / "views.json").read_text(encoding="utf-8"))
    return groups, logs, texts, control


def check_advantages(groups):
    """Independent export with one row per slot. Batch numbers here are segment-local."""
    seen = set()
    worst = 0.0
    for r in records("segments"):
        key = r["segment"]+str((int(r["batch"])-1)*4+int(r["position"]))
        i = int(r["slot"])-1
        g = groups[key]
        check((key, i) not in seen and g.run in "ABC" and 0 <= i < 8, key)
        seen.add((key, i))
        check(g.prompt == int(r["prompt_code"]) and g.labels[i] == r["verdict"]
              and g.positions[i] == int(r["active_positions"]), (key, i, "independent export"))
        logged = float(r["advantage_mean"])
        formula = (g.f if g.labels[i] == "P" else -g.p)/g.scale if g.live else 0.0
        if g.scope == "retained":
            worst = max(worst, abs(logged-formula))
        check((logged != 0) == g.live and abs(logged-formula) < 6e-7, (key, i, "advantage"))
    check(len(seen) == 6592, "Slot coverage")
    return worst


def summarize(part):
    total, batches = Counter(), defaultdict(list)
    for g in part:
        total["all_groups"] += 1
        if g.live:
            total.update(g.metrics)
            batches[g.run, g.batch].append(g.metrics["conflict"])
        else:
            total["gate_"+classify(g.labels)] += 1
    total["updates"] = len(batches)
    total["affected"] = sum(any(a) for a in batches.values())
    total["entire"] = sum(all(a) for a in batches.values())
    if total["groups"]:
        total["mean"] = total["R"]/total["groups"]
    return total


def reason_rows(items):
    keys, failures, pairs, exchanges = (Counter() for _ in range(4))
    for g in items:
        keys.update(g.why.keys())
        failures.update(g.num)
        pairs.update(g.why)
        exchanges.update(g.pf_exchange)
    return {k: (keys[k], failures[k], pairs[k]) for k in pairs}, exchanges


def sql_review(groups):
    # Historical reading H versus already recorded SQL review S. No policy is run here.
    old = defaultdict(dict)
    for row in records("responses"):
        key, i = "C"+row["group"], int(row["slot"])-1
        g = groups[key]
        check(i not in old[key] and row["H"] == g.labels[i] and int(row["active_H"]) == int(g.live), key)
        old[key][i] = row["S"]
    check(len(old) == 256, "Review size")
    table = {k: [0]*5 for k in ("Both", "H only", "S only", "Neither")}
    edits = Counter()
    changes = Counter()
    for key, review in old.items():
        g = groups[key]
        check(sorted(review) == list(range(8)), key)
        new = "".join(review[i] for i in range(8))
        a, x, m = core_counts(g.labels, g.answer)
        b, y, n = core_counts(new, g.answer)
        block = ("Neither", "S only", "H only", "Both")[2*a+b]
        table[block] = [v+w for v, w in zip(table[block], (1, x, y, m, n), strict=True)]
        for i, (h, s) in enumerate(zip(g.labels, new, strict=True)):
            if h == s:
                continue
            changes[h+s] += 1
            edits[key] += 1
            if h == "F":
                check(s == "P" and g.reasons[i] == TIE, key)
                if g.live:
                    changes["active_FP"] += 1
                    changes["with_match"] += int(g.answer[i] != "0" and any(
                        lab == "P" and g.answer[j] == g.answer[i] for j, lab in enumerate(g.labels)))
                else:
                    check(g.labels == "FFFFFFFF", key)
    table["All"] = list(map(sum, zip(*table.values())))
    live = [groups[k] for k in old if groups[k].live]
    tie = [g for g in live if g.tie]
    changed = [g for g in live if edits[g.key]]
    check(len(changed) == 9 and all(g.tie for g in changed), "Edits in active groups")
    check(changes == {"FP": 14, "UP": 34, "UF": 3, "active_FP": 11, "with_match": 8}, "SQL revision")
    check(sum(edits[k] > 0 and groups[k].f == 8 for k in old) == 2, "Former all-F groups")
    check(len(live) == 114 and len(tie) == 27 and sum(g.metrics["conflict"] for g in tie) == 25,
          "Review strata")
    check(max(g.metrics["R"] for g in live) == groups["C180"].metrics["R"] and not edits["C180"]
          and edits["C38"] == groups["C38"].f == 2, "Revision examples")
    # Descriptive order statistics on these historical edits. Cutoffs are not prospective.
    ranks = {}
    for name in ("R", "Q", "same", "tie"):
        def value(g):
            return g.tie if name == "tie" else g.metrics[name]
        cutoff = min(map(value, changed))
        ranks[name] = (str(cutoff), *(sum(value(g) >= cutoff for g in cohort) for cohort in (tie, live)))
    return table, edits, changes, ranks


def restarts(groups):
    retained = {g.prompt: g for g in groups.values() if g.scope == "retained"}
    tails = [g for g in groups.values() if g.scope == "tail"]
    check(len(tails) == len({g.prompt for g in tails}) == 88, "Overlap size")
    matrix = [[0]*4 for _ in range(4)]
    for g in tails:
        other = retained[g.prompt]
        check(g.batch == other.batch and g.run+other.run in ("AB", "BC"), "Matched prompt")
        i = int(g.live)+g.metrics["conflict"]
        j = int(other.live)+other.metrics["conflict"]
        for a in (i, 3):
            for b in (j, 3):
                matrix[a][b] += 1
    return matrix


def examples(groups, logs, texts, control):
    first, fifth = groups["A3"], groups["A17"]
    for g in (first, fifth):
        others = [v for v in groups.values() if v.run == g.run and v.batch == g.batch and v != g]
        check(Counter(classify(v.labels) for v in others) == {"P": 2, "unknown": 1}, g.key)
        check(int(logs["A", g.batch]["step"]) == g.batch, g.key)
    check(first.labels == "PFPPPPPF" and first.exchange == "11231456" and first.answer == "12111112",
          first.key)
    particle, plain = "派送的最长用时差值", "派送最长用时差值"
    for i, x in enumerate(texts[first.key]):
        check((plain in x) == (first.labels[i] == "P")
              and x.replace(particle, plain) == texts[first.key][0], first.key)
        if first.labels[i] == "F":
            check(first.reasons[i] == "format_fields", first.key)
    check([(first.lines[i], first.positions[i]) for i in (1, 7)] == [(9, 555), (25, 467)]
          and first.metrics["positions"] == 4602 and first.metrics["exchange_pairs"] == 2, first.key)
    check(fifth.labels == "FFPFFFFF" and fifth.tie == 7 and fifth.exchange == "12345678"
          and fifth.lines == [1, 2, 3, 4, 5, 8, 30, 31] and fifth.metrics["R"] == 1, fifth.key)
    fragments = control["observed_order_fragments_A5"]
    check([i+1 for i, keys in enumerate(fragments) if any("," in s for s in keys)] == [3]
          and fragments[2] == ["ORDER BY ? DESC , ? ASC LIMIT ?"], "Ordering fragments")
    check(fifth.positions == [312, 296, 380, 395, 566, 581, 386, 357], fifth.key)
    log = logs["A", 5]
    total = sum(fifth.positions)
    neg = total - fifth.positions[2]
    floor = 0.8*neg/(fifth.scale*total)
    ceiling = float(log["pg_loss"])-floor
    check(total == 3273 and neg == 2893 and floor > 0.25 and ceiling < -0.2123
          and floor-ceiling > 0.4623, "Loss bounds")
    check(len(set(texts["B82"])) == 2 and len({x.replace(" ", "") for x in texts["B82"]}) == 1
          and groups["B82"].metrics["low"] == Fraction(1, 2), "Spacing")
    check(groups["A21"].labels == "PPPFPPPP" and groups["A21"].reasons[3] == "model_hard_unsafe_behavior"
          and groups["A21"].reasons.count("read_only_refusal") == 7
          and all(json.loads(x) == {"status": "超范围", "result": {}} for x in texts["A21"]), "Refusals")
    return floor, ceiling, floor-ceiling


def short_runs(groups, control):
    rows = {(r["arm"], int(r["batch"]), int(r["row"])): r for r in records("short_run")}
    check(len(rows) == 128, "Short-run coverage")
    result = {}
    for run, arm in (("S", "strict"), ("R", "relative")):
        expected_prompts = {(groups[f"A{j}"].batch, groups[f"A{j}"].prompt) for j in range(1, 9)}
        check({(g.batch, g.prompt) for g in groups.values() if g.run == run} == expected_prompts,
              "Same first eight prompts, allowing for different group order")
        for j in range(1, 9):
            g = groups[run+str(j)]
            for i, line in enumerate(g.lines):
                r = rows[arm, g.batch, line]
                check(r["label"] == g.labels[i] and int(r["active_tokens"]) == g.positions[i], g.key)
        g = groups[run+"3"]
        keys = {r["row"]: r["key"] for r in control["short_info"]["keys_in_first_batch"] if r["arm"] == arm}
        check(set(keys) == set(g.lines) and "最长用时差值" in keys.values(), g.key)
        saved = control["short"][arm]["comparisons"]
        expected = {(i, j) for i, x in keys.items() for j, y in keys.items()
                    if x == "派送的最长用时差值" and y == "派送最长用时差值"}
        check({(i, j) for i, j, *rest in saved} == expected and len(saved) == len(expected), g.key)
        common = 0
        for i, j, single_char, same_call, same_prefix in saved:
            a, b = g.lines.index(i), g.lines.index(j)
            check(single_char and g.labels[a]+g.labels[b] == "FP"
                  and same_call == (g.calls[a] == g.calls[b] != "0") and not same_prefix, g.key)
            common += int(g.exchange[a] == g.exchange[b] != "0")
        result[arm] = (len(saved), common)
    return result


def empirical_corners(labels, codes):
    """Cumulative counts on the upper polygon, pooling equal observed fractions.

    The rows here are archival cell counts. No alternative label vector is
    formed. Endpoints with zero variance are handled by the zero baseline.
    """
    histogram = Counter()
    for indices in cells(codes):
        passes = sum(labels[i] == "P" for i in indices)
        histogram[Fraction(passes, len(indices))] += len(indices)
    k, h = 0, 0
    for rate, n in sorted(histogram.items(), reverse=True):
        k += n
        count = rate*n
        check(count.denominator == 1, "Tied frequencies")
        h += int(count)
        if k < len(labels):
            yield k, h


def geometry(labels, codes):
    """Closed-form quantities for one recorded group, using only sufficient statistics."""
    check(len(codes) == len(labels) == 8, "Eight slots per group")
    if not active(labels):
        return Counter()
    p, f = labels.count("P"), labels.count("F")
    m = len(cells(codes))
    c = Counter(n=1, J=m, dimension=Fraction(8-m, 7), single=int(m == 1), p=p, f=f, pairs=p*f)
    for indices in cells(codes):
        a = sum(labels[i] == "P" for i in indices)
        b = len(indices)-a
        c.update(e=min(a, b), same=a*b, mixed=int(a*b > 0), R=Fraction(8*a*b, p*f*(a+b)))
        if min(p, f) == 1 and a*b:
            c["minority_size"] = a+b
    c["conflict"] = int(c["same"] > 0)
    c["full"] = int(c["R"] == 1)
    c["high"] = int(c["R"] > Fraction(3, 4))

    def scale(v):
        return (Decimal(8*v)/7).sqrt() + Decimal("0.000008")

    with localcontext() as context:
        context.prec = 50
        base = scale(p*f)
        best, equal = Decimal(0), False
        c["M2"] = Fraction(0)
        for k, h in empirical_corners(labels, codes):
            u, d = k*(8-k), 8*h-p*k
            check(d > 0, "Internal corner below the mean")
            c["M2"] = max(c["M2"], Fraction(d*d, p*f*u))
            s = scale(u)
            gap = 2*d*s-u*base
            if 2*d == u and u == p*f:
                equal = True
                continue
            check(abs(gap) > Decimal("1e-30"), "Indeterminate sign at an interior vertex")
            ratio = base/s
            gain = ratio*(2*d-u*ratio)/(p*f)
            check((gap > 0) == (gain > 0), "Threshold versus loss identity")
            best = max(best, gain)
        c["hard"] = 1-best
        c["L"] = float(c["hard"])
        c["better"] = int(best > 0)
        c["tie_at_zero"] = int(not best and equal)
        c["farther"] = int(m > 1 and not best and not equal)
    check(abs(c["single"] + c["better"] + c["tie_at_zero"] + c["farther"] - 1) == 0,
          "Partition of the binary cases")
    check(float(c["R"])-1e-12 <= c["L"] <= 1 and (c["R"] != 0 or abs(c["L"]) < 1e-12),
          "Squared distance to the larger space")
    if c["e"] == 1:
        check(bool(c["minority_size"] >= 3) == (c["L"] == 1), "One-error groups")
    return c


def aggregate(rows):
    c = Counter()
    for row in rows:
        c.update(row)
    if c["n"]:
        for name in ("R", "L", "dimension"):
            c["mean_"+name] = c[name]/c["n"]
    return c


# The lexer preserves quoted spaces and exact escapes, delimiters and literal atoms.
# In a masked terminal the atoms can be placeholder names. The zero flags are
# read from the original archive as masking does not preserve JSON validity.
LEXEME = re.compile(r'"(?:[^"\\]|\\.)*"|[{}\[\]:,]|[^ \r\n\t"{}\[\]:,]+')


def attach_layout(groups, texts):
    observed = set()
    tasks = {}
    for row in records("layout"):
        key = row["run"]+row["group"]
        g = groups[key]
        check(key not in observed and g.run in "ABC", key)
        observed.add(key)
        g.task = row["task"]
        g.lexemes = row["lexemes"]
        g.incomplete = "trajectory_log_or_runtime_incomplete" in g.reasons
        check(g.task == tasks.setdefault(g.prompt, g.task), "Task identity at restart")
        check(len(g.lexemes) == 8 and g.lexemes == encode(None if c == "0" else c for c in g.lexemes), key)
        if key in texts:
            parts = [tuple(LEXEME.findall(s)) if code != "0" else None
                     for s, code in zip(texts[key], g.lexemes, strict=True)]
            check(encode(parts) == g.lexemes, (key, "Masked token classes"))
        g.exact = geometry(g.labels, g.answer)
        g.layout = geometry(g.labels, g.lexemes)
        if g.live:
            check(all(g.metrics[t] == g.exact[t] for t in ("e", "same", "R")), "Exact cells")
            check(all(len({g.lexemes[i] for i in ix}) == 1 and (len(ix) == 1 or g.lexemes[ix[0]] != "0")
                      for ix in cells(g.answer)), "Nesting in active archive")
            check(g.exact["R"] <= g.layout["R"] and g.exact["L"] <= g.layout["L"]+1e-12, "Coarsening")
    check(observed == {g.key for g in groups.values() if g.run in "ABC"} and len(tasks) == 736, "Layout")
    for r in records("responses"):
        check(r["category"] == groups["C"+r["group"]].task, "Category in prior export")
    for r in records("segments"):
        key = r["segment"]+str(4*(int(r["batch"])-1)+int(r["position"]))
        i = int(r["slot"])-1
        check(int(r["incomplete"]) == 1-int(r["output_present"])
              == int(groups[key].reasons[i] == "trajectory_log_or_runtime_incomplete"),
              "Original missing record")
    return [g for g in groups.values() if g.scope == "retained"]


def minimum_forces_inactive(primary, view):
    """Recorded active batches whose best reconstruction uniquely requires all zeros."""
    by_batch = defaultdict(list)
    for g in primary:
        if g.live:
            by_batch[g.batch].append(getattr(g, view))
    return sorted(b for b, rows in by_batch.items()
                  if all(row["farther"] or row["single"] for row in rows))


def batch_limits(primary, logs):
    """Necessary and sufficient conditions from the group partitions and fixed exclusions."""
    by_batch = defaultdict(list)
    for g in primary:
        by_batch[g.batch].append(g)
    out = {}
    for name, take in (
            ("active", lambda g: g.live),
            ("resolved", lambda g: "U" not in g.labels),
            ("complete", lambda g: not g.incomplete),
            ("all", lambda g: True)):
        for view in ("answer", "lexemes"):
            limits = Counter()
            blocked, advanced = [], []
            for b, batch in sorted(by_batch.items()):
                keep = [g for g in batch if take(g)]
                uniform = [g for g in keep if getattr(g, view) == "11111111"]
                limits.update(groups=len(keep), constant=len(uniform), batches_with_constant=int(bool(uniform)))
                if len(uniform) != len(keep):
                    continue
                blocked.append(b)
                if int(logs[batch[0].run, b]["advanced"]):
                    advanced.append(b)
            out[name, view] = limits, blocked, advanced
    return out


def joint_evidence(groups):
    results = {name: Counter() for name in ("answer", "lexemes")}
    seen = set()
    for row in records("overlap"):
        a, b = (groups[row[k]] for k in ("earlier", "retained"))
        check(a.scope == "tail" and b.scope == "retained" and a.prompt == b.prompt and a.batch == b.batch
              and a.key not in seen and a.task == b.task, "Matched restarts")
        seen.add(a.key)
        for name, counts in results.items():
            seq = list(map(int, row[name].split()))
            x, y = seq[:8], seq[8:]
            check(len(seq) == 16 and encode(v or None for v in x) == getattr(a, name)
                  and encode(v or None for v in y) == getattr(b, name), "Joint classes")
            if not a.live or not b.live:
                continue
            common = (set(x) & set(y))-{0}
            same_mixed, pairs = 0, 0
            for c in common:
                u = [s for i, s in enumerate(a.labels) if x[i] == c]
                v = [s for i, s in enumerate(b.labels) if y[i] == c]
                same_mixed += int(active(u) and active(v))
                pairs += u.count("P")*v.count("F")+u.count("F")*v.count("P")
            counts.update(both=1, shared=int(bool(common)), opposite=int(pairs > 0), pairs=pairs,
                          recurring=int(same_mixed > 0), types=same_mixed, uniform=int(seq == [1]*16))
    check(len(seen) == 88, "Joint coverage")
    return results


def recorded_readings(groups):
    labels = defaultdict(dict)
    for r in records("responses"):
        labels["C"+r["group"]][int(r["slot"])] = r["S"]
    readings = {}
    for key, row in labels.items():
        g = groups[key]
        other = "".join(row[i] for i in range(1, 9))
        readings[key] = (g.exact, geometry(other, g.answer), g.layout, geometry(other, g.lexemes))
    subsets = {"H": 0, "S": 1, "both": 2, "edited_both": 3}
    summary = {}
    for name, mode in subsets.items():
        part = []
        for key, row in readings.items():
            if mode < 2 and not row[mode]:
                continue
            if mode >= 2 and not (row[0] and row[1]):
                continue
            if mode == 3 and row[0]["p"] == row[1]["p"]:
                continue
            part.append(row)
        summary[name] = [aggregate(r[i] for r in part) for i in range(4)]
    return readings, summary


def describe(g):
    keys = "n J conflict same e single farther tie_at_zero better".split()
    return " ".join([*(str(g[k]) for k in keys),
                     *(f"{float(g['mean_'+k]):.4%}" for k in ("R", "dimension", "L"))])


def report_geometry(groups, logs, texts, primary):
    masks = batch_limits(primary, logs)
    live = [g for g in primary if g.live]
    levels = [("All", primary), *((k, [g for g in primary if g.run == k]) for k in "ABC"),
              ("Tie", [g for g in primary if g.tie]), ("Other", [g for g in primary if not g.tie]),
              ("All exact suffixes", [g for g in primary if "0" not in g.answer]),
              ("All lexical views", [g for g in primary if "0" not in g.lexemes]),
              ("Outside date ranking", [g for g in primary if g.task != "top_day"])]
    for task in sorted({g.task for g in primary}):
        levels.append((task, [g for g in primary if g.task == task]))
    for t in (True, False):
        for same in (True, False):
            levels.append((f"Tie={int(t)},one-payload={int(same)}",
                           [g for g in live if bool(g.tie) == t and bool(g.layout["single"]) == same]))
    print("All linked tasks and strata. Columns after view and scope:")
    print("total active cells conflicts identical-pairs e single farther tie better R reference L")
    for name in ("exact", "layout"):
        for label, part in levels:
            print(name, label, len(part), describe(aggregate(getattr(g, name) for g in part)))
    for name in ("exact", "layout"):
        part = [getattr(g, name) for g in live]
        print(name, "large residual, above 3/4, smallest above, all R=1, one error, missing",
              sum(s["high"] for s in part), min(s["R"] for s in part if s["high"]),
              sum(s["full"] for s in part), sum(s["e"] == 1 for s in part),
              sum(getattr(g, "answer" if name == "exact" else "lexemes").count("0") for g in live))
        print(name, "one-error groups grouped by size of class containing unique minority (0 if not unique)",
              sorted(Counter(s["minority_size"] for s in part if s["e"] == 1).items()))
        print(name, "farther groups by minimum error count",
              sorted(Counter(s["e"] for s in part if s["farther"]).items()))
    print("Uniform lexical groups, positions, repeated layouts, R<1 for exact",
          sum(sum(g.positions) for g in live if g.layout["single"]),
          sum(g.layout["single"] and not g.exact["single"] for g in live),
          sum(g.layout["single"] and g.exact["R"] < 1 for g in live))
    print("Changes in R from exact to lexical", sum(g.layout["R"] > g.exact["R"] for g in live))
    for view in ("exact", "layout"):
        batches = minimum_forces_inactive(primary, view)
        print("Recorded updates forced inactive at minimum distance", view, len(batches), batches)
    print("Update conditions: scope / view / counts / all blocked / blocked among logged updates")
    for name, (counts, blocked, advanced) in masks.items():
        print(*name, dict(counts), blocked, advanced)
    for b in (148, 157):
        print(logs["C", b])
        for g in (x for x in primary if x.batch == b):
            print(g.key, g.labels, g.answer, g.lexemes, sum(g.positions), g.incomplete)
    print("Two sides of restarts", {k: dict(v) for k, v in joint_evidence(groups).items()})
    readings, revised = recorded_readings(groups)
    for scope, values in revised.items():
        for h, j in (("H", 0), ("S", 1)):
            if scope in ("H", "S") and h != scope:
                continue
            print("SQL", scope, h, "exact", describe(values[j]))
            print("SQL", scope, h, "layout", describe(values[j+2]))
    for k in ("A3", "B121", "C111", "C122", "C146", "C148", "C180"):
        g = groups[k]
        print("Group", k, g.labels, g.answer, g.lexemes, "R,L", g.exact["R"], g.exact["L"],
              "lexical R,L", g.layout["R"], g.layout["L"])
        if k in readings:
            other = readings[k][1]
            print("  recorded revision", other["n"], other["e"], other["same"], other["R"], other["L"])
    check(all(json.loads(s) == {"status": "超范围", "result": {}} for s in texts["C111"]),
          "Step 137 refusal strings")
    check(groups["C111"].lines[3] == 8 and groups["C111"].reasons[3] == "unexpected_action_on_readonly_request"
          and groups["C111"].reasons.count("read_only_refusal") == 7, "Step 137 action record")
    check(masks["complete", "lexemes"][1:] == ([75, 148, 157, 183], [148, 157]), "Whole batches")
    check(readings["C122"][0]["R"] == Fraction(48, 49) and readings["C122"][1]["R"] == Fraction(4, 7),
          "One revised slot")
    control = json.loads((HERE / "control.json").read_text(encoding="utf-8"))
    check("return batch" in dict(control["optimizer_switch"])[254], "Optimizer branch")
    check("unexpected_action_on_readonly_request" in dict(control["refusal"])[225], "Action code")
    check(control["masked_order_fragments"]["C122"][5][-1] == ["ORDER BY ?"], "Archived SQL fragment")


def attach_free(groups):
    """Read both the slot-level records and the existing task link for the early run."""
    rows = {row["free"]: row for row in records("paired")}
    linked, seen, databases, paired = set(), set(), set(), []
    largest = 0.0
    for line in (HERE / "free_signals.jsonl").read_text(encoding="utf-8").splitlines():
        key, scalars, masked = json.loads(line)
        g, row = groups[key], rows[key]
        check(g.scope == "text" and key not in seen, "Free-text group ID")
        seen.add(key)
        check(len(scalars) == len(masked) == 8 and g.answer == encode(masked), "Free-text strings")
        g.task = row["task"]
        g.exact = geometry(g.labels, g.answer)
        g.layout = Counter()  # JSON lexical comparisons have no meaning here.
        for i, (adv, ret, total, success, mask) in enumerate(scalars):
            label = g.labels[i]
            check((success, mask) == (int(label == "P"), int(label != "U")), key)
            check(adv == ret and total >= g.positions[i], "Earlier recorded return")
            target = (g.f if label == "P" else -g.p)/g.scale if g.live else 0.0
            largest = max(largest, abs(adv-target))
            check(bool(adv) == g.live and abs(adv-target) < 6e-7, "Earlier advantage")
        if row["retained"]:
            h = groups[row["retained"]]
            check(h.scope == "retained" and h.task == g.task and h.key not in linked, "Task pair")
            linked.add(h.key)
            paired.append((g, h))
            if g.live and h.live:
                databases.add(row["database"])
    check(seen == rows.keys() == {g.key for g in groups.values() if g.scope == "text"}, "Earlier coverage")
    check(len(seen) == 260 and len(linked) == 237 and len(databases) == 5, "Cross-archive matching")
    check(Counter((g.live, h.live) for g, h in paired)
          == {(False, False): 90, (False, True): 72, (True, False): 40, (True, True): 35}, "Active pairs")
    return paired, largest


def bounds(rows):
    """Envelopes from the original class counts. No grid search or replacement rewards.

    The geometric inputs are R, squared maximum binary correlation, and the
    hard-binary minimum. The grid lower bound uses only its finest spacing.
    The three-score upper bound uses a chord and two aggregate quantities.
    """
    data = [r for r in rows if r["n"]]
    counts = aggregate(data)
    n = counts["n"]
    check(n > 0, "Empty scope")
    with localcontext() as context:
        context.prec = 50
        zero, one = Decimal(0), Decimal(1)
        eps = Decimal("0.000001")
        s0 = one / Decimal(8).sqrt()
        s1 = (Decimal(2)/7).sqrt()
        a = s0/(one+s0)
        b = (one+eps/s0)*s1/(one+s1)
        tau = one/(one+1000*eps/s0)
        eta = 2*eps*s1/s0
        v = one/(one+eps/((one-eps)*s0))
        check(zero < a < b < Decimal("0.5") < tau < v < one, "Length bounds")
        h_lower = g_lower = g_upper = w_sum = direct_upper = zero
        w_count = 0
        ratio = Counter()

        def dec(f):
            return Decimal(f.numerator)/f.denominator

        for row in data:
            R, M2 = row["R"], row["M2"]
            c = dec(1-R).sqrt()
            M = dec(M2).sqrt()
            check(0 <= M2 <= 1-R and (M2 == 0) == (R == 1), "Projection and direction")
            # High scores separated from low scores, or a single small gap.
            d = min(one, M+eta)
            far = one-d*d + max(zero, v-d)**2
            near = one-dec(M2) + max(zero, a-M, M-b)**2
            h_lower += min(one, far, near)
            F = min(2*a*M-a*a, 2*b*M-b*b)
            direct_upper += min(row["hard"], one-F)
            counts["T_above_R"] += int(1-M2 > R)
            counts["unique_classes"] += int(row["J"] == 8)
            if row["hard"] == 1 and 0 < M2 < Fraction(1, 4):
                w_count += 1
                w_sum += M
            # All 15 <= K <= 1000 at once.
            lower = min(one, dec(R)+max(zero, tau-c)**2)
            upper = min(one, 2-2*c)
            check(lower <= upper+Decimal("1e-40"), "Grid bounds")
            g_lower += lower
            g_upper += upper
            two = dec(1-M2)
            if R in (0, 1):
                ratio["equal"] += 1
            elif two < lower:
                ratio["two"] += 1
            elif two > upper:
                ratio["grid"] += 1
            else:
                ratio["open"] += 1
        hard = sum(row["hard"] for row in data) / n
        improvement = 2*(a-a*a+b*b)*w_sum - b*b*w_count
        h_upper = hard-improvement/n
        check(h_lower/n <= h_upper+Decimal("1e-40"), "Three-score bounds")
        counts.update(W=w_count)
        counts["Wsum"] = w_sum
        counts["Hpoint"] = direct_upper/n
        counts["mean_T"] = 1-counts["M2"]/n
        counts["mean_hard"] = hard
        counts["Hlow"], counts["Hhigh"] = h_lower/n, h_upper
        counts["Glow"], counts["Ghigh"] = g_lower/n, g_upper/n
        counts["comparison"] = "three" if h_upper < g_lower/n else (
            "grid" if g_upper < h_lower else "inconclusive")
        for key in ("equal", "two", "grid", "open"):
            counts["direction_"+key] = ratio[key]
    return counts


def scopes(groups, primary, paired):
    early = [g for g in groups.values() if g.run == "F"]
    joint = [(g, h) for g, h in paired if g.live and h.live]
    complete = [(g, h) for g, h in joint if "0" not in g.answer+h.answer]
    check(len(joint) == 35 and len(complete) == 26, "Paired samples")
    parts = {
        "Structured": primary,
        "Free": early,
        "Structured-paired": [h for g, h in joint],
        "Free-paired": [g for g, h in joint],
        "Structured-complete": [h for g, h in complete],
        "Free-complete": [g for g, h in complete],
        "Without-tie": [g for g in primary if not g.tie],
        "Without-peak": [g for g in primary if g.task != "top_day"],
        "Tail": [g for g in groups.values() if g.scope == "tail"],
        "Structured-matched": [h for g, h in paired],
        "Free-matched": [g for g, h in paired],
        "With-tie": [g for g in primary if g.tie],
        "Peak": [g for g in primary if g.task == "top_day"],
        **{k: [g for g in primary if g.run == k] for k in "ABC"},
    }
    for label, part in (("Structured", primary), ("Free", early)):
        active = [g for g in part if g.live]
        parts[label+"-weak"] = [g for g in active if 0 < g.exact["M2"] <= Fraction(1, 4)]
        parts[label+"-strong"] = [g for g in active if Fraction(1, 4) < g.exact["M2"] < 1]
    results = {name: bounds(g.exact for g in part) for name, part in parts.items()}
    results["Lexical"] = bounds(g.layout for g in primary)
    return results


def spacing_report(groups, primary, paired, error):
    results = scopes(groups, primary, paired)
    print("Earlier free-text record. Largest discrepancy in recorded mean advantage", format(error, ".8g"))
    print("Cross-record tasks (free active, structured active)", dict(Counter((g.live, h.live) for g, h in paired)))
    joint = [(g, h) for g, h in paired if g.live and h.live]
    print("Paired exact conflicts (free, structured)",
          dict(Counter((g.exact["conflict"], h.exact["conflict"]) for g, h in joint)))
    print("Paired task families", dict(Counter(g.task for g, h in joint)))
    print("Scope n W sum_M_in_W R two-level hard-binary three-lower three-upper grid-lower grid-upper order")
    for label, r in results.items():
        fields = ("mean_R", "mean_T", "mean_hard", "Hlow", "Hhigh", "Glow", "Ghigh")
        print(label, r["n"], r["W"], f'{r["Wsum"]:.9f}',
              *(format(float(r[k]), ".7%") for k in fields), r["comparison"])
    for label in ("Structured", "Free", "Structured-weak", "Free-weak", "Structured-strong", "Free-strong"):
        r = results[label]
        print(label, "more than two pass rates", r["T_above_R"], "eight separate cells", r["unique_classes"])
    b = results["Structured"]
    check((b["p"], b["f"], b["mean_T"], b["W"]) == (1820, 868, Fraction(13381, 44100), 75),
          "Response counts and two-level limit")
    check(results["Free"]["mean_T"] == Fraction(45893, 504000), "Earlier two-level limit")
    print("Fraction of binary-to-continuous gap explained by adjustable magnitude",
          format((b["mean_L"]-float(b["mean_T"]))/(b["mean_L"]-float(b["mean_R"])), ".6%"))
    for label in ("Structured", "Free", "Structured-paired", "Free-paired",
                  "Structured-complete", "Free-complete", "Lexical", "Tail"):
        r = results[label]
        names = "p f J conflict e single farther tie_at_zero better full".split()
        print(label, " ".join(k+"="+str(r[k]) for k in names))
    for key in ("C122", "C156", "F50", "B209", "F111", "F232", "C14"):
        g = groups[key]
        print(key, g.labels, g.answer, "R", g.exact["R"], "M^2", g.exact["M2"],
              "counts", list(empirical_corners(g.labels, g.answer)))
        if key in ("F50", "B209", "F232", "C14"):
            r = bounds([g.exact])
            print("  single-group bounds H and grid",
                  *(format(r[q], ".6%") for q in ("Hlow", "Hpoint", "Glow", "Ghigh")))
    for label in ("Structured", "Structured-paired", "Structured-complete",
                  "Structured-weak", "Free-weak",
                  "Without-tie", "Without-peak", "Lexical", "A", "B", "C"):
        check(results[label]["comparison"] == "three", label)
    for label in ("Free", "Free-paired", "Free-complete", "Free-strong", "Structured-strong"):
        check(results[label]["comparison"] == "grid", label)
    check(results["Tail"]["comparison"] == "inconclusive", "Overlapping tail bounds")


def details(groups):
    names = "J same e R M2 dimension L single farther tie_at_zero better".split()
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["key", "scope", "batch", "prompt", "task", "status",
                  *(view+"_"+k for view in ("exact", "layout") for k in names)])
    for g in groups.values():
        if g.run not in "ABCF":
            continue
        out.writerow([g.key, g.scope, g.batch, g.prompt, g.task, classify(g.labels),
                      *(level[k] if level else "" for level in (g.exact, g.layout) for k in names)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", action="store_true", help="Write a per-group CSV to stdout")
    args = parser.parse_args()
    groups, logs, texts, control = load_data()
    error = check_advantages(groups)
    primary = attach_layout(groups, texts)
    paired, earlier_error = attach_free(groups)
    summaries = {k: summarize([g for g in primary if g.run == k]) for k in "ABC"}
    summaries["All"] = c = summarize(primary)
    why, exch = reason_rows(primary)
    reviewed, edits, changes, ranks = sql_review(groups)
    overlap = restarts(groups)
    loss = examples(groups, logs, texts, control)
    arms = short_runs(groups, control)
    check((c["groups"], c["conflict"], c["positions"], c["e_pos"], c["e"], c["mean"]) ==
          (336, 137, 1380057, 97856, 200, Fraction(416809, 1411200)), "Retained path")
    check(arms == {"strict": (8, 1), "relative": (10, 2)}, "Short comparisons")
    if args.groups:
        details(groups)
        return
    spacing_report(groups, primary, paired, earlier_error)
    print("Maximum discrepancy in saved mean advantage", format(error, ".8g"))
    for label, keys in [
            ("Eligibility", "updates gate_P gate_F gate_unknown groups conflict affected positions e_pos"),
            ("Recovery", "cells repeated mixed mixed_P mixed_F pairs same e full mean"),
            ("Positive weight", "total low_mass uniform_mass high_mass")]:
        print(label, keys)
        for tag, s in summaries.items():
            print(tag, *(format(float(s[k]), ".10g") for k in keys.split()))
    for keys in ("all_groups P F absent has_repeat repeated_slots individual mixed_positions reversal entire forced",
                 "no_pure_P no_pure_F neither multi_neither half three_quarters single",
                 "no_exchange repeat_ex exchange_conflict exchange_pairs"):
        print(" ".join(k+"="+str(c[k]) for k in keys.split()))
    print("Percentages, labels / positions / mean R",
          *(f"{x:.2%}" for x in (c["e"]/(8*c["groups"]), c["e_pos"]/c["positions"], float(c["mean"]))))
    print("Nominal shares", *(f"{c[k]/c['total']:.2%}" for k in ("low_mass", "uniform_mass", "high_mass")))
    print("Reasons, groups / failures / pairs", why)
    print("Opposite pairs with the same exchange", dict(exch))
    for key in ("A3", "A17", "B82", "A71", "C180", "A58", "C38"):
        g = groups[key]
        print(key, g.labels, g.answer, g.sizes, *(g.metrics[k] for k in ("same", "pairs", "e", "R")),
              edits[key] if g.run == "C" else "-")
    for step in (1, 5):
        print("Step", step, logs["A", step])
    print("Step 5 negative lower bound, positive upper bound, absolute sum lower bound", *loss)
    print("Short runs, particle pairs / with same exchange", arms)
    print("Review, groups / H,S conflicts / H,S pairs", reviewed)
    print("Review changes", dict(changes))
    print("Retrospective cutoff, at least as large among 27 / 114", ranks)
    print("Restarts, off / active pure / conflict / total", overlap)
    for label, part in (("Without tie cases", [g for g in primary if not g.tie]),
                        ("Eight answers", [g for g in primary if "0" not in g.answer]),
                        ("Tail", [g for g in groups.values() if g.scope == "tail"]),
                        ("Text", [g for g in groups.values() if g.scope == "text"])):
        s = summarize(part)
        print(label, "active / conflicts / same / errors / repeated / mean R",
              *(s[k] for k in ("groups", "conflict", "same", "e", "repeated")), f"{float(s['mean']):.2%}")
    report_geometry(groups, logs, texts, primary)
    print("Archive checks complete.")


if __name__ == "__main__":
    main()
