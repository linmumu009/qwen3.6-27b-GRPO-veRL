"""Check every displayed row against the redacted records, without running LaTeX."""

import json
import re
import runpy
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from collections import Counter
from fractions import Fraction
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
TEX = (PAPER / "manuscript" / "main.tex").read_text(encoding="utf-8")
READ = runpy.run_path(str(PAPER / "evidence" / "views.py"))


def equal(value, expected, label):
    if value != expected:
        raise ValueError(f"{label}: observed {value!r}, expected {expected!r}")


def normalize(text):
    """Ignore TeX styling, retaining numbers, commas in cells, signs and fractions."""
    before = ""
    while text != before:
        before = text
        text = re.sub(r"\\(?:textbf|texttt|zh|pass|fail)\{([^{}]*)\}", r"\1", text)
    return re.sub(r"\s+", "", text.replace("$", ""))


def table_rows(table):
    region = table.split(r"\midrule", 1)[1].split(r"\bottomrule", 1)[0]
    return [[normalize(v) for v in line.split(r"\\", 1)[0].split("&")] for line in region.splitlines()
            if "&" in line and r"\multicolumn" not in line]


def read_tables():
    tables = {}
    blocks = re.findall(r"\\begin\{(?:table|figure)\*?\}(.*?)\\end\{(?:table|figure)\*?\}", TEX, re.S)
    for text in blocks:
        name = re.search(r"\\label\{(?:tab|fig):([^}]+)\}", text)[1]
        if name in tables:
            raise ValueError(name)
        tables[name] = text
    equal(set(tables), {"contrast", "records", "scale", "bounds", "strata", "examples", "scope", "segments"},
          "Complete figure and table coverage")
    return tables


def percent(x):
    return f"{100*float(x):.2f}"


def numbers(counts, names):
    return [f"{counts[k]:,}" for k in names.split()]


def summary(part, view="exact"):
    return READ["aggregate"](getattr(g, view) for g in part)


def figure_check(figure, groups, texts):
    rows = []
    for line in figure.splitlines():
        if "&" in line and " & Pass & Fail" not in line and r"\multicolumn" not in line:
            rows.append([normalize(v.replace("\\ ", "_")) for v in line.split(r"\\", 1)[0].split("&")])
    expected = []
    for name in ("A3", "C122"):
        g = groups[name]
        forms = []
        for text in texts[name]:
            if name == "A3":
                key = next(iter(json.loads(text.replace(":v1", ":0"))["result"]))
            else:
                key = re.search(r'"日期": ?"v1"', text)[0].replace(" ", "_")
            forms.append(key)
        equal(READ["encode"](forms), g.answer, "Exact distinctions in the figure")
        counts = Counter(zip(forms, g.labels, strict=True))
        for key in dict.fromkeys(forms):
            label = key
            if name == "C122":
                label += r"\quadspaced" if "_" in key else r"\quadcompact"
            expected.append([label, str(counts[key, "P"]), str(counts[key, "F"])])
    equal(rows, expected, "Two prompts in the figure")


def outward(v, upper):
    if v in (0, 1):
        return str(int(v)*100)
    rounding = ROUND_CEILING if upper else ROUND_FLOOR
    return str((100*v).quantize(Decimal(".01"), rounding=rounding))


def intervals(c):
    return ["[" + outward(c[a], False) + "," + outward(c[b], True) + "]"
            for a, b in (("Hlow", "Hhigh"), ("Glow", "Ghigh"))]


def weight(c):
    return [str(c["W"]), f'{c["Wsum"]:.4f}']


def volume(tables, groups, retained, results):
    records, scale, segments = [], [], []
    early = [g for g in groups.values() if g.run == "F"]
    for key, title, part in (("Structured", "Structured", retained), ("Free", "Freetext", early)):
        c = READ["summarize"](part)
        r = results[key]
        records.append([title, str(len(part)//4), *numbers(c, "updates gate_P gate_F gate_unknown groups"),
                        *numbers(r, "p f J conflict")])
        L, T, R = (float(r[k]) for k in ("mean_hard", "mean_T", "mean_R"))
        scale.append([title, percent(R), percent(T), percent(L), percent((L-T)/(L-R))])
    for tag in "ABCF":
        part = [g for g in retained + early if g.run == tag]
        batches = [g.batch for g in part]
        c = READ["summarize"](part)
        r = results[tag if tag != "F" else "Free"]
        segments.append([tag, f"{min(batches)}--{max(batches)}", *numbers(c, "updates groups"),
                         *numbers(r, "p f J conflict"), percent(r["mean_R"]), percent(r["mean_T"])])
    equal(table_rows(tables["records"]), records, "Archive counts")
    equal(table_rows(tables["scale"]), scale, "Scale decomposition and means")
    equal(table_rows(tables["segments"]), segments, "Segment counts")
    equal(sum(g.answer.count("0") for g in retained if g.live), 21, "Missing structured endings")
    equal(sum(g.lexemes.count("0") for g in retained if g.live), 44, "Missing lexical endings")
    equal(sum(g.answer.count("0") for g in early if g.live), 18, "Missing earlier endings")
    for k, n, all_distinct, t in (("Structured", 8, 2, Fraction(13381, 44100)),
                                  ("Free", 0, 56, Fraction(45893, 504000))):
        c = results[k]
        equal((c["full"], c["unique_classes"], c["mean_T"]), (n, all_distinct, t), k)


def results_check(tables, results):
    main, strata, scope = [], [], []
    for suffix, name in (("", "Allactive"), ("-paired", "Matchedtasks"), ("-complete", "Allanswersavailable")):
        for archive, title in (("Structured", "Structured"), ("Free", "Freetext")):
            c = results[archive+suffix]
            decision = {"three": "Three", "grid": "Uniform"}[c["comparison"]]
            main.append([name if archive == "Structured" else "", title, str(c["n"]),
                         *weight(c), *intervals(c), decision])
    for suffix, name in (("-weak", r"0<M\le1/2"), ("-strong", "1/2<M<1")):
        for archive, title in (("Structured", "Structured"), ("Free", "Freetext")):
            c = results[archive+suffix]
            strata.append([name if archive == "Structured" else "", title, str(c["n"]), str(c["T_above_R"]),
                           percent(c["mean_R"]), percent(c["mean_T"]), *intervals(c)])
    for key, name in (("Without-tie", "No missing tie-rule failure"),
                      ("Without-peak", "Outside peak-day requests"), ("Lexical", "Ignoring JSON layout"),
                      ("Tail", "Superseded continuations")):
        c = results[key]
        scope.append([normalize(name), *numbers(c, "n conflict"), *weight(c), *intervals(c)])
    equal(table_rows(tables["bounds"]), main, "Main intervals and both matched subsets")
    equal(table_rows(tables["strata"]), strata, "Weak and strong directions")
    equal(table_rows(tables["scope"]), scope, "Exclusions, layout and superseded responses")
    a, b = results["Structured"], results["Free"]
    equal((a["Glow"]-a["Hhigh"] > Decimal(".0078"), b["Hlow"]-b["Ghigh"] > Decimal(".0046")),
          (True, True), "Margins stated in the text")


def example_check(tables, groups, texts, pairs):
    links = {g.key: h.key for g, h in pairs}
    equal((links["F50"], links["F232"]), ("B209", "C14"), "Two matched examples")
    equal(texts["B209"][1], "\n"+texts["B209"][7], "One leading newline")
    equal(len({json.loads(t)["result"]["日期"] for t in texts["B209"]}), 1, "B209")
    equal(Counter(json.loads(t)["result"]["日期"] for t in texts["C14"]), {"v1": 7, "v2": 1}, "C14")
    # Table entries are counts. Only the first pair also has raw codes in the appendix.
    codes = {"F50": ("PFPFFFPP", "12234516"), "B209": ("FFFPFFPP", "12112223"),
             "F232": ("FPFPFFPF", "12213321"), "C14": ("PFPFPPPF", "12131222")}
    examples = []
    for tag, key in (("I", "F50"), ("", "B209"), ("II", "F232"), ("", "C14")):
        g = groups[key]
        c = READ["bounds"]([g.exact])
        equal(g.task, "top_day", key)
        cells = ",".join(f"({a},{b})" for a, b in g.sizes)
        cells = cells.replace("(0,1),(0,1),(0,1)", r"3\times(0,1)")
        if c["Hpoint"] < c["Glow"]:
            side = [r"\le"+outward(c["Hpoint"], True),
                    "=100" if c["Glow"] == 1 else r"\ge"+outward(c["Glow"], False)]
        else:
            equal(c["Ghigh"] < c["Hlow"], True, key)
            side = [r"\ge"+outward(c["Hlow"], False), r"\le"+outward(c["Ghigh"], True)]
        examples.append([tag, key, cells, str(g.exact["R"]), str(g.exact["M2"]), *side])
        equal((g.labels, g.answer), codes[key], key+" stored verdicts and classes")
        if key in ("F50", "B209"):
            for s in codes[key]:
                equal(s in TEX, True, key+" label or cell string")
    equal(table_rows(tables["examples"]), examples, "Matched examples and pointwise bounds")
    for key, corners in (("F50", [(3, 3), (5, 4)]), ("B209", [(1, 1), (4, 2)]), ("C122", [(7, 1)])):
        g = groups[key]
        equal(list(READ["empirical_corners"](g.labels, g.answer)), corners, key)
    equal((groups["C122"].exact["M2"], groups["C122"].exact["R"]),
          (Fraction(1, 49), Fraction(48, 49)), "C122")
    equal(int((Decimal(5)/Decimal(8).sqrt()+Decimal("0.000007"))/Decimal("0.000002"))+1, 883887,
          "First number of intervals for C122")


def records_check(groups, logs, primary, pairs):
    joint = [(g, h) for g, h in pairs if g.live and h.live]
    equal(Counter((g.exact["conflict"], h.exact["conflict"]) for g, h in joint),
          {(1, 1): 10, (0, 0): 18, (0, 1): 7}, "Joint conflict pattern")
    equal(Counter(g.task for g, h in joint),
          {"percentile": 15, "top_day": 11, "delta": 6, "multi": 2, "single": 1}, "Matched tasks")
    limits = READ["batch_limits"](primary, logs)
    equal(limits["complete", "lexemes"][1:], ([75, 148, 157, 183], [148, 157]), "Whole batches")
    for b, step, tokens in ((148, 137, 1372), (157, 146, 6394)):
        log = logs["C", b]
        equal((int(log["step"]), int(log["positions"])), (step, tokens), "Recorded updates")
        equal(b in limits["complete", "answer"][1], False, "Exact answers")
    equal([g.key for g in primary if g.batch in (148, 157) and g.incomplete], ["C109", "C145", "C147"],
          "Fixed exclusions")
    equal(groups["C111"].reasons[3], "unexpected_action_on_readonly_request", "Read-only constraint")
    peak = summary(g for g in primary if g.task == "top_day")
    equal((peak["n"], peak["conflict"]), (49, 48), "Peak-day requests")


def check_counting_argument():
    """Coefficient arithmetic for the universal score set, without enumerating partitions."""
    # Two singleton types for pure cells, and j-1 mixed types of size j.
    kinds = [0, 2] + [j-1 for j in range(2, 9)]
    coeff = [1] + [0]*8
    for j in range(1, 9):
        for _ in range(kinds[j]):
            for k in range(j, 9):
                coeff[k] += coeff[k-j]
    equal(coeff, [1, 2, 4, 8, 16, 30, 56, 100, 177], "Profile polynomial")
    marked = sum(kinds[j]*coeff[8-j] for j in range(1, 9))
    equal((marked, 1+marked-coeff[8]), (435, 259), "Union size bound")
    equal("259" in TEX, True, "Universal bound in manuscript")


def main():
    groups, logs, texts, settings = READ["load_data"]()
    primary = READ["attach_layout"](groups, texts)
    pairs, err = READ["attach_free"](groups)
    equal(max(err, READ["check_advantages"](groups)) < 6e-7, True, "Stored advantages")
    READ["examples"](groups, logs, texts, settings)
    results = READ["scopes"](groups, primary, pairs)
    tables = read_tables()
    check_counting_argument()
    figure_check(tables["contrast"], groups, texts)
    volume(tables, groups, primary, results)
    results_check(tables, results)
    example_check(tables, groups, texts, pairs)
    records_check(groups, logs, primary, pairs)
    count = sum(len(table_rows(t)) for k, t in tables.items() if k != "contrast")
    print(f"Verified {count} rows in {len(tables)-1} tables, both figure examples, recorded advantages, "
          "matched tasks, bounds and batch conditions.")


if __name__ == "__main__":
    main()
