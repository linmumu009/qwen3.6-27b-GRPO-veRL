"""Optional checks on the other archived verdict tables. No training or replay."""

import json
import runpy
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction
from itertools import product
from math import fsum, isclose
from pathlib import Path
from statistics import mean, median, stdev

HERE = Path(__file__).resolve().parent
CORE = runpy.run_path(str(HERE / "reproduce.py"))
STAGES = CORE["STAGES"]
require = CORE["require"]
read_rows = CORE["read_rows"]
group_rows = CORE["group_rows"]
eligible = CORE["eligible"]
vector = CORE["vector"]


# Earlier analyses of mandatory random coverage and unequal reading volumes.
def query_costs(ell):
    """Expected unit costs from the four closed forms (four prompts, audit two).

    No subset is drawn or evaluated. The lower tail for a uniform audit has
    extra cost 0, 1/3, 1/2 or 1 for one through four possible contributors.
    """
    require(ell in (1, 2, 3, 4), "Candidate count in historical segments")
    half = Fraction(1, 2)
    base = Fraction(3)
    screened = 2 + Fraction(ell, 4)
    uniform = 2 + (Fraction(0), Fraction(1, 3), half, Fraction(1))[ell-1]
    marginal = 2 + half * max(0, ell-2)
    require(marginal <= uniform <= screened <= base, "Expected cost order")
    return base, screened, uniform, marginal


def cost_summary(counts):
    """Four expected costs and the reductions from the two baselines."""
    n = sum(counts)
    require(len(counts) == 4 and n > 0, "Support histogram")
    costs = [query_costs(ell) for ell in range(1, 5)]
    means = tuple(sum(total*cost[i] for total, cost in zip(counts, costs, strict=True))/n
                  for i in range(4))
    return (*means, 1 - means[2]/means[0], 1 - means[2]/means[1])


def print_costs(label, counts):
    values = cost_summary(counts)
    print("Cost", label, counts, *(f"{float(x):.9f}" for x in values))
    print("Exact means", label, *(str(x) for x in values[:4]))
    return values


def length_costs():
    """Count all recorded positions in queried groups. All four groups are candidates."""
    totals = Counter()
    for row in read_rows("segments.csv"):
        totals[row["segment"], int(row["batch"]), int(row["position"])] += int(row["total_positions"])
    summaries = {}
    print("Lengths: segment, batches, total, independent, uniform, marginal, two reductions")
    for tag, n in (("A", 65), ("B", 77), ("C", 64)):
        counts = []
        for b in range(1, n+1):
            x, y, z, w = sorted(totals[tag, b, i] for i in range(1, 5))
            total = x+y+z+w
            independent = Fraction(3*total, 4)
            uniform = Fraction(total, 2) + Fraction(2*x+y+z+min(x+w, y+z), 6)
            marginal = Fraction(total+x+y, 2)
            require(x > 0 and marginal <= uniform < independent, "Length-cost inequalities")
            counts.append((total, independent, uniform, marginal))
        total, base, fixed, free = (sum(col) for col in zip(*counts, strict=True))
        summaries[tag] = (n, total, base, fixed, free, 1-fixed/base, 1-free/base)
        print("Lengths", tag, n, total, base, fixed, free,
              *(f"{float(x):.7%}" for x in summaries[tag][-2:]))
    return summaries


def historical_support():
    """Derive possible membership solely from archived output flags, then validate."""
    items = read_rows("segments.csv")
    linked = {(int(r["group"]), int(r["slot"])): r for r in read_rows("historical.csv")}
    windows = group_rows(items, ["segment", "batch", "position"])
    require(len(items) == 6592 and len(windows) == 824, "Original segment coverage")
    info = {"A": (65, 12, 11, 129, 5, [0, 1, 9, 55]),
            "B": (77, 33, 25, 143, 5, [0, 4, 17, 56]),
            "C": (64, 76, 61, 114, 4, [4, 13, 23, 24])}
    support, codes, summary = {}, {}, {}
    print("Costs by candidate count: physical, screened, uniform, equal marginal")
    for ell in range(1, 5):
        print(ell, *(str(x) for x in query_costs(ell)))
    print("Segment, batches, empty slots, groups with empties, active groups, zero-signal batches")
    for tag, (batches, *expected) in info.items():
        prompts, histogram = set(), Counter()
        no_output = excluded = activated = silent = 0
        for b in range(1, batches+1):
            ell = m = 0
            for pos in range(1, 5):
                block = windows[tag, str(b), str(pos)]
                require(len(block) == 8 and {int(r["slot"]) for r in block} == set(range(1, 9)),
                        "Segment slot numbering")
                keys = {r["prompt_code"] for r in block}
                require(len(keys) == 1 and not keys & prompts, "Prompt code within a segment")
                prompts.update(keys)
                flags = [int(r["output_present"]) for r in block]
                require(set(flags) <= {0, 1}, "Output flag")
                ell += all(flags)
                no_output += flags.count(0)
                excluded += not all(flags)
                live = eligible([r["verdict"] for r in block])
                m += live
                require(all(flags) or not live, "An empty slot cannot be active here")
                for row in block:
                    require(row["verdict"] in {"P", "F", "U"}
                            and int(row["output_present"]) == (int(row["total_positions"]) > 0)
                            and int(row["incomplete"]) == 1-int(row["output_present"])
                            and (not int(row["incomplete"]) or row["verdict"] == "U"),
                            "Empty slot and archived gate status")
                    require((int(row["active_positions"]) > 0) ==
                            (float(row["advantage_mean"]) != 0) == live,
                            "Segment training signal")
                    if tag == "C":
                        old = linked[4*b-4+pos, int(row["slot"])]
                        require(all(row[k] == old[k] for k in ("output_present", "total_positions",
                                    "verdict", "active_positions", "advantage_mean")),
                                "Segment C differs from original training export")
            require(0 <= m <= ell <= 4 and ell, "Candidate set and active support")
            histogram[ell] += 1
            activated += m
            silent += m == 0
            support[tag, b] = (ell, m)
        counts = [histogram[i] for i in range(1, 5)]
        require([no_output, excluded, activated, silent, counts] == expected,
                "Archived support by segment")
        codes[tag] = prompts
        print(tag, batches, no_output, excluded, activated, silent)
        summary[tag] = print_costs(tag, counts)
    overlaps = [len(codes[x] & codes[y]) for x, y in ("AB", "AC", "BC")]
    require(overlaps == [40, 0, 48] and len(set.union(*codes.values())) == 736,
            "Repeated prompt codes")
    print("Prompt codes shared by segments AB, AC and BC", overlaps)
    return support, summary


def historical_lengths():
    """Sum the two kinds of observed position counts, without sampling a query set."""
    by_group = group_rows(read_rows("segments.csv"), ["segment", "batch", "position"])
    volumes = {}
    for tag, b, _ in by_group:
        key = tag, int(b)
        if key in volumes:
            continue
        groups = [by_group[tag, b, str(i)] for i in range(1, 5)]
        total = [sum(int(x["total_positions"]) for x in g) for g in groups]
        sizes = [sum(int(x["active_positions"]) for x in g) for g in groups]
        keep = [all(int(x["output_present"]) for x in g) for g in groups]
        allowed = sum(n for n, flag in zip(total, keep, strict=True) if flag)
        require(all(0 <= t <= v and v > 0 for t, v in zip(sizes, total, strict=True))
                and 0 <= sum(sizes) <= allowed <= sum(keep)*max(total), "Available lengths")
        volumes[key] = sum(keep), sizes, max(total), allowed
    return volumes


def pair_cost(ell, active, capacity):
    """At unit price, ties have probability 0, 2/3, 0, 1 for ell = 1..4."""
    require(0 <= active <= capacity and capacity > 0, "Capacity bound")
    coeff = (0, Fraction(1, 3), 0, 1)[ell-1]
    return query_costs(ell)[2] - coeff * Fraction(active, capacity)


def pair_prices(volumes, support):
    """Use two archived upper bounds on the active positions. Unit costs throughout."""
    prices = {}
    for key, (ell, sizes, bound, allowed) in volumes.items():
        require(support[key] == (ell, sum(bool(n) for n in sizes)), "Observability counts")
        exact = query_costs(ell)[2]
        uniform = pair_cost(ell, sum(sizes), ell*bound)
        individual = pair_cost(ell, sum(sizes), allowed)
        require(2 <= individual <= uniform <= exact and
                (individual < exact) == (uniform < exact) == (ell % 2 == 0 and sum(sizes) > 0),
                "Pair comparison")
        prices[key] = exact, uniform, individual
    print("Checks: branch, batches, exact, tied common bound, tied individual bounds, lower count")
    for name, count in zip("ABC", (54, 57, 35), strict=True):
        group = [v for (s, b), v in prices.items() if s == name]
        lower = sum(y < x for x, y, _ in group)
        require(lower == count, "Number with lower price")
        print("Checks", name, len(group), *(f"{float(mean(c)):.9f}" for c in zip(*group)), lower)
    return prices


def norm_rows(volumes):
    """Cross-check both archived denominators and the common clipping threshold."""
    record = json.loads((HERE / "checks.json").read_text(encoding="utf-8"))
    config = record["training_loss"]
    require(config["mean"] == "active_positions" and config["groups_per_batch"] == 4
            and config["global_norm_cap"] == 1, "Training conventions")
    rows = {}
    for item in config["updates"]:
        first = item["first_group"]
        b = (first - 1) // 4 + 1
        ell, sizes, bound, _ = volumes["C", b]
        g = Decimal(item["grad_norm"])
        require(first == 4*b - 3 and b not in rows, "Unique batch number")
        require(sum(sizes) == item["positions"] > 0 and g > Decimal("3.34")
                and sum(n > 0 for n in sizes) == item["mixed"], "Recorded norm or denominator")
        rows[b] = ell, sizes, bound, g
    require(sorted(rows) == [3, 8, *range(32, 42), *range(44, 63), 64], "Norm coverage")
    return rows


def paired_limits(ell, positions, largest, norm):
    """Attainable endpoints at unit clip radius using the candidates' common bound.

    Odd numbers of candidates use the exact rule. With two candidates, two
    complementary splits contribute. With four, all three contribute.
    """
    half, quarter = Fraction(1, 2), Fraction(1, 4)
    parts = sorted(Fraction(n, ell*largest) for n in positions if n)
    require(len(positions) == 4 and 1 <= len(parts) <= ell <= 4 and norm > 1, "Risk inputs")
    if ell in (1, 3):
        return quarter, quarter
    r = sum(parts)
    q = r * Fraction(norm)
    total = 1 + r
    joint = q*q/(half+r) - q
    free = q*q/total - q
    # Verify all sufficient conditions also with a 10^-6 guard for printed norms.
    upper = q + r/Fraction(10**6)
    if ell == 2 and len(parts) == 2:
        require(upper < total and 2*upper <= total+half+parts[0], "Two-candidate lower bound")
        low = 2*free
        high = 2*(total + parts[-1]-parts[0])
    else:
        require(0 < q < upper < half, "Small-q cases")
        if ell == 2:
            low = high = 2*joint
        elif len(parts) == 1:
            low = high = 3*joint
        elif len(parts) == 2:
            low = joint + 2*free
            high = joint + 2*(total + parts[-1] - parts[0])
        elif len(parts) == 3:
            weight = sum((half+s)*(half+r-s) for s in parts)
            low = 3*free + q*q/(4*total*weight)
            high = 3*total + 4*parts[-1] - r
        else:
            low = 3*free
            high = 3*total + 2*(parts[-1]-parts[0]) + abs(r - 2*(parts[-1]+parts[0]))
    return quarter + low/6, quarter + high/6


def paired_norms(profile, prices):
    """Return the comparison table, using rational arithmetic for every endpoint."""
    frequencies, signs = Counter(), Counter()
    panel = {}
    quarter = Fraction(1, 4)
    print("C: batch, candidates, active, lengths 1-4, bound, norm, r, q, checks (exact, tied,"
          " individual), common-bound risk endpoints")
    for b, (ell, sizes, bound, g) in sorted(profile.items()):
        m = sum(t > 0 for t in sizes)
        frequencies[ell] += 1
        r = Fraction(sum(sizes), ell*bound)
        left, right = paired_limits(ell, sizes, bound, g)
        exact, partial, individual = prices["C", b]
        panel[b] = (ell, m, r, exact, partial, left, right, individual)
        if ell % 2:
            require(exact == partial and left == right == quarter, "No ties")
            signs["equal"] += 1
        elif m == 1:
            require(partial < exact and 0 < left == right < quarter, "One active contributor")
            signs["lower"] += 1
        else:
            require(partial < exact and 0 < left < quarter < right, "Unidentified ordering")
            signs["either"] += 1
        print(b, ell, m, *sizes, bound, g, *(f"{float(x):.9f}" for x in
              (r, r*Fraction(g), exact, partial, individual, left, right)))
    counts = [frequencies[i] for i in range(1, 5)]
    require(counts == [3, 9, 14, 6] and signs == {"equal": 17, "lower": 7, "either": 8},
            "Norm subgroup frequencies")
    summary = print_costs("C-norm", counts)
    print("Risk vs 1/4, equal, below, ambiguous", signs["equal"], signs["lower"], signs["either"])
    print("Means: candidates, batches, exact, partial, lower, upper, individual-bound cost")
    for k in (1, 2, 3, 4, None):
        part = [v for v in panel.values() if k is None or v[0] == k]
        values = [mean(v[i] for v in part) for i in range(3, 8)]
        print("Means", k or "all", len(part), *(f"{float(x):.9f}" for x in values))
    return panel, summary


def archive_costs():
    support, _ = historical_support()
    for k in range(1, 5):
        counts = []
        for tag in "ABC":
            freq = Counter(m for (s, _), (ell, m) in support.items() if s == tag and k == ell)
            counts.append(tuple(freq[i] for i in range(k+1)))
        print("Candidates by active count", k, *counts)
    length_costs()
    volumes = historical_lengths()
    prices = pair_prices(volumes, support)
    return paired_norms(norm_rows(volumes), prices)


# Earlier, separate analysis with an allowance for all four physical prompts.
def archive_order():
    """Describe the saved order only. The original sampling order is unobserved."""
    rows = read_rows("historical.csv")
    by_group = group_rows(rows, ["group"])
    empty, other, peaks, at_u, at_empty = (Counter() for _ in range(5))
    batches, both, starting = set(), 0, set()
    for (group,), items in by_group.items():
        items.sort(key=lambda x: int(x["slot"]))
        b, j = divmod(int(group) - 1, 4)
        sizes = [int(x["total_positions"]) for x in items]
        peak = sizes.index(max(sizes))
        require(sizes.count(max(sizes)) == 1
                and sizes[:peak] == sorted(sizes[:peak])
                and sizes[peak:] == sorted(sizes[peak:], reverse=True), "Saved length order")
        peaks[peak + 1] += 1
        if any(x["verdict"] == "U" for x in items):
            at_u[j + 1] += 1
        if 0 in sizes:
            batches.add(b + 1)
            at_empty[j + 1] += 1
            both += sizes.count(0) == 2
            if j == 0 and sizes[0] == 0:
                starting.add(b + 1)
        for x in items:
            if x["verdict"] == "U":
                (other if int(x["total_positions"]) else empty)[int(x["slot"])] += 1
    require(len(by_group) == 256 and peaks == {3: 20, 4: 95, 5: 114, 6: 21, 7: 5, 8: 1},
            "Peak locations")
    require(empty == {1: 51, 8: 25} and len(batches) == 40 and batches == starting and both == 15,
            "Empty responses in the saved ordering")
    require(other == dict(enumerate([6, 8, 4, 8, 5, 4, 7, 6], 1)), "Nonempty U locations")
    require(at_u == {1: 43, 2: 17, 3: 13, 4: 14} and at_empty == {1: 40, 2: 12, 3: 5, 4: 4},
            "Saved prompt positions")
    print("Peaks by saved slot", [peaks[i] for i in range(1, 9)])
    print("U by saved slot, empty then nonempty", [empty[i] for i in range(1, 9)],
          [other[i] for i in range(1, 9)])
    print("Saved prompt positions with U, with empty", [at_u[i] for i in range(1, 5)],
          [at_empty[i] for i in range(1, 5)])
    print("Empty groups, both endpoints empty, batches starting empty", sum(at_empty.values()),
          both, len(starting))


def single_group_identities(ratios, active):
    """Recount support and substitute raw scalars in the single-group formulas.

    The error is divided by the squared norm of the complete clipped vector.
    No assignments, samples, decompositions or mask patterns are generated.
    """
    one, half, quarter = Fraction(1), Fraction(1, 2), Fraction(1, 4)
    savings, single, many = {}, {}, []
    print("Batch, active groups, four original retained lengths, relative saving r/3")
    for b, (n, g, largest, *_) in sorted(ratios.items()):
        row = [active[i] for i in range(4*b-3, 4*b+1)]
        m = sum(t > 0 for t in row)
        r = Fraction(n, 4*largest)
        q = r * Fraction(g)  # The historical global norm cap is one.
        require(n == sum(row) and 0 < q < half, "Support for the comparison")
        savings[b] = r/3
        print(b, m, row, f"{float(savings[b]):.9f}")
        if m != 1:
            require(m > 1, "An update with no active groups")
            many.append(b)
            continue
        # The only nonzero numerator on stopping is the entire numerator.
        d = half + r
        excess = q - r
        mse = quarter - q/2 + q*q/(2*d)
        gain = one - mse/quarter
        require(q < quarter and 0 < excess < half and 0 < gain < one,
                "Single-group range, clipped bias and squared error")
        require(mse == quarter - q*(d-q)/(2*d), "Closed-form error identity")
        single[b] = (r, q, excess, mse, gain, savings[b])
    require(len(single) == 15 and len(many) == 17, "Identified and unidentified cases")
    print("Multiple active groups, no group inner products in the export", many)
    print("Single active group only, batch, r, q, relative excess, scaled MSE, "
          "relative MSE saving, relative cost saving")
    for b, values in single.items():
        print(b, *(f"{float(v):.9f}" for v in values))

    def summary(values):
        return " ".join(f"{float(op(values)):.9f}" for op in (min, median, max))

    print("Relative cost saving, all 32, min median max", summary(list(savings.values())))
    print("Relative cost saving, multiple active, median",
          f"{float(median(savings[b] for b in many)):.9f}")
    for k, key in enumerate(("r", "q", "relative excess", "scaled MSE", "relative MSE saving",
                             "relative cost saving")):
        values = {b: v[k] for b, v in single.items()}
        print("Single group", key, "min median max", summary(list(values.values())),
              "extreme batches", min(values, key=values.get), max(values, key=values.get))
    return single


def recorded_output_coverage(by_group, logged):
    """Count observed nonempty slots before consulting the label profile.

    A group with an empty entry was always gated out. The converse is false.
    No change in timing, billing or sampling is inferred from the output fields.
    """
    all_batches, with_norms = Counter(), Counter()
    single_possible, supported = [], []
    for b in range(1, 65):
        n, m = 0, 0
        for i in range(4*b-3, 4*b+1):
            rows = by_group[str(i),]
            intact = all(int(x["output_present"]) == 1 for x in rows)
            retained = any(int(x["active_positions"]) > 0 for x in rows)
            require(intact or (not retained and any(x["verdict"] == "U" for x in rows)),
                    "Gate on a group containing an empty record")
            n += intact
            m += retained
        all_batches[n, m] += 1
        if b in logged:
            with_norms[n, m] += 1
            if n == 1:
                single_possible.append(b)
            if m == 1:
                supported.append(n)
    for name, table, totals in (("all", all_batches, [4, 13, 23, 24]),
                                ("logged", with_norms, [3, 9, 14, 6])):
        counts = [sum(table[n, m] for m in range(5)) for n in range(1, 5)]
        require(counts == totals and sum(totals) == table.total(), "Output support")
        print("Groups with all eight outputs, 1 through 4", name, counts)
        print("Batches by nonempty groups (rows 1-4) and active count (columns 0-4)",
              [[table[n, m] for m in range(5)] for n in range(1, 5)])
    require(single_possible == [32, 55, 61] and sorted(Counter(supported).items()) ==
            [(1, 3), (2, 5), (3, 5), (4, 2)], "Single-active support in recorded batches")
    print("Norm records with only one group free of empty responses", single_possible)


def risk_limits(positions, largest, norm):
    """Sharp risk interval for uniform halves, using scalar inputs only.

    All algebra is exact for the logged decimal. Positions are the four
    retained group lengths. This is the closed form for a global cap of one.
    """
    half, quarter = Fraction(1, 2), Fraction(1, 4)
    parts = sorted(Fraction(n, 4*largest) for n in positions if n)
    r = sum(parts)
    q = r*Fraction(norm)
    require(len(positions) == 4 and 0 < q < half and norm >= 2, "Risk theorem conditions")
    total = 1 + r
    joint = q*q/(half+r) - q
    free = q*q/total - q
    if len(parts) == 1:
        low = high = 3*joint
    elif len(parts) == 2:
        low = joint + 2*free
        high = joint + 2*(total + parts[-1] - parts[0])
    elif len(parts) == 3:
        weight = sum((half+s)*(half+r-s) for s in parts)
        low = 3*free + q*q/(4*total*weight)
        high = 3*total + 4*parts[-1] - r
    else:
        low = 3*free
        high = 3*total + 2*(parts[-1]-parts[0]) + abs(r - 2*(parts[-1]+parts[0]))
    return quarter + low/6, quarter + high/6


def risk_intervals(ratios, active):
    """Format analytic limits from the observed scalars, without a verification replay."""
    cells, by_m = {}, defaultdict(list)
    print("Batch, active count, four original lengths, raw q and sharp squared-error endpoints")
    for b, (n, g, largest, *_) in sorted(ratios.items()):
        row = [active[i] for i in range(4*b-3, 4*b+1)]
        m = sum(t > 0 for t in row)
        left, right = risk_limits(row, largest, g)
        q, r = Fraction(g)*n/(4*largest), Fraction(n, 4*largest)
        require(sum(row) == n and 0 < left <= right, "Endpoint order and group lengths")
        if m == 1:
            require(left == right == Fraction(1, 4) - q/2 + q*q/(1+2*r), "Single-group limit")
        else:
            require(left < Fraction(1, 4) < right, "Multiple-group limits straddle the baseline")
        cells[b] = (m, row, left, right)
        by_m[m].append((left, right))
        print(b, m, *row, *(f"{float(z):.6f}" for z in (q, left, right)))
    multiple = [v for m, panel in by_m.items() for v in panel if m > 1]
    require(len(multiple) == 17 and len(by_m[1]) == 15, "Affected rows")
    require(max(v[0] for v in multiple) < Fraction(20580, 100000)
            and min(v[1] for v in multiple) > Fraction(57405, 100000),
            "Common interior of multiple-group intervals")
    for key, panel in [*sorted(by_m.items()), ("multiple", multiple)]:
        for index, label in enumerate(("lower", "upper")):
            values = [v[index] for v in panel]
            print("Active", key, label, "min median max",
                  *(f"{float(op(values)):.9f}" for op in (min, median, max)))
    return cells


def screened_norms(profile, limits, support):
    """Apply cost identities and average per-batch endpoints at a fixed cap of one."""
    frequencies, cheaper = Counter(), Counter()
    panel = {}
    for b, (n, _, bound, *_) in sorted(profile.items()):
        ell, m = support["C", b]
        require(m == limits[b][0], "Candidate and norm join")
        frequencies[ell] += 1
        r = Fraction(n, 4*bound)
        _, screened, exact, _ = query_costs(ell)
        adaptive = screened - (ell-1)*r/3
        require((adaptive < exact) == (ell == 4) and adaptive != exact, "Cost comparison")
        cheaper[adaptive < exact] += 1
        lo, hi = limits[b][2:]
        require(ell != 1 or lo == hi, "Error in the single-candidate cases")
        panel[b] = (ell, m, r, exact, adaptive, lo, hi)
    counts = [frequencies[i] for i in range(1, 5)]
    require(counts == [3, 9, 14, 6] and cheaper == {False: 26, True: 6}, "Norm subset")
    summary = print_costs("C-norm", counts)
    print("Batch, candidates, active, r, uniform exact cost, screened adaptive cost, error range")
    for b, values in panel.items():
        print(b, *values[:2], *(f"{float(x):.9f}" for x in values[2:]))
    print("Batches with lower expected cost, uniform exact then adaptive",
          cheaper[False], cheaper[True])
    for ell in [1, 2, 3, 4, None]:
        part = [v for v in panel.values() if ell is None or v[0] == ell]
        by_column = [mean(v[k] for v in part) for k in range(2, 7)]
        print("Norm means", ell or "all", *(f"{float(x):.9f}" for x in by_column))
    # The optional rule uses the partial estimator only when ell = 1.
    # In that stratum its cost is 9/4 and both analytical endpoints coincide.
    one = [row for row in panel.values() if row[0] == 1]
    cost = summary[2] + Fraction(len(one), 4*len(panel))
    risk = Fraction(1, 4) + sum(row[5]-Fraction(1, 4) for row in one)/len(panel)
    print("Only one candidate: aggregate expected checks and normalized error",
          f"{float(cost):.9f}", f"{float(risk):.9f}")
    return panel, summary


def full_batch_bounds():
    """Evaluate the paper's inequalities from original scalars, with no pilot draws.

    B is the maximum over four response lengths (eight outputs per question,
    including tool returns). N is the active count under the historical gate.
    Ratios apply only to a fixed additive gradient and one ideal Euclidean clip.
    """
    cfg = json.loads((HERE / "checks.json").read_text(encoding="utf-8"))["training_loss"]
    cap, slack = Decimal(str(cfg["global_norm_cap"])), Decimal("0.000001")
    require(cap == 1, "Clip threshold for the archived inequalities")
    groups = group_rows(read_rows("historical.csv"), ["group"])
    totals, active, complete = {}, {}, {}
    for (key,), rows in groups.items():
        g = int(key)
        require(len(rows) == 8 and {int(x["slot"]) for x in rows} == set(range(1, 9)),
                "Slot coverage for batch capacities")
        totals[g] = sum(int(x["total_positions"]) for x in rows)
        active[g] = sum(int(x["active_positions"]) for x in rows)
        complete[g] = all(x["verdict"] != "U" for x in rows)
        require(0 <= active[g] <= totals[g] and totals[g] > 0, "Historical capacity bounds")
    require(set(totals) == set(range(1, 257)), "Expected 64 original four-group batches")
    logged = {}
    for item in cfg["updates"]:
        first = item["first_group"]
        b = (first - 1) // 4 + 1
        require(first == 4*b - 3 and b not in logged, "Norm log batch identity")
        logged[b] = item
    require(sorted(logged) == [3, 8, *range(32, 42), *range(44, 63), 64], "Norm coverage")
    recorded_output_coverage(groups, logged)
    ratios, lengths, solo = {}, {}, []
    for b in range(1, 65):
        ids = range(4*b - 3, 4*b + 1)
        positions = [active[i] for i in ids]
        n = sum(positions)
        if b in logged:
            maximum = max(totals[i] for i in ids)
            g = Decimal(logged[b]["grad_norm"])
            require(n == logged[b]["positions"] > 0 and g - slack > 2*cap,
                    "Capacity and pre-clip norm inputs")
            r = Decimal(n) / (4*maximum)
            # Both ratios increase with the norm. Keep a margin for printed precision.
            hi = (g + slack) / cap
            width = r * hi
            angle = r * (hi + 2) / (2 + r * (hi - 2))
            require(0 < angle <= width < 1, "Non-vacuous angular certificate")
            ratios[b] = (n, g, maximum, r, r*g/cap, width, angle)
        if all(complete[i] for i in ids):
            positive = [t for t in positions if t]
            require(positive, "No positive group in a complete batch")
            if len(positive) < 2:
                solo.append(b)
                continue
            s, t = min(positive), max(positive)
            lower = Fraction(t-s, n-t)
            slope = Fraction(n*(t-s), (n-t)*(n-s))
            upper = Fraction(t*t-s*s, s*t)
            require(lower <= slope <= upper, "Length envelope endpoints")
            lengths[b] = (positions, lower, slope, upper, Fraction(t, s))
    print("Batch, N, pre-clip norm, largest group total, r, raw rg/c, upper rg/c, radius ratio")
    for b, (n, g, maximum, *values) in sorted(ratios.items()):
        print(b, n, g, maximum, *(f"{v:.9f}" for v in values))
    r, raw, width, angle = [dict((b, row[i]) for b, row in ratios.items()) for i in (3, 4, 5, 6)]
    require(max(width, key=width.get) == 64 and max(width.values()) < Decimal(".40750")
            and max(angle, key=angle.get) == 3 and max(angle.values()) < Decimal(".291"),
            "Largest guarded relative radii")
    require((1 - Decimal(".40750")**2).sqrt() > Decimal(".913")
            and (1 - Decimal(".291")**2).sqrt() > Decimal(".9567"), "Cosine floors")
    print("Historical ratios, min median max", *(f"{op(r.values()):.9f}" for op in (min, median, max)))
    print(f"Raw rg/c, median and max {median(raw.values()):.9f} {max(raw.values()):.9f}")
    print(f"Upper rg/c and radius ratio, with norm margin {max(width.values()):.9f} "
          f"{max(angle.values()):.9f}")
    print("Analytic group cost 3-r, min median max",
          *(f"{op(3-v for v in r.values()):.9f}" for op in (min, median, max)))
    require(solo == [54, 59] and list(lengths) == [1, 2, 3, 4, 6, 10, 14, 17, 18, 23, 27, 29],
            "Complete batches with a within-batch comparison")
    multiplicities = Counter()
    singles = []
    for b in sorted(ratios):
        m = sum(active[g] > 0 for g in range(4*b-3, 4*b+1))
        multiplicities[m] += 1
        if m == 1:
            singles.append(b)
    require(multiplicities == {1: 15, 2: 12, 3: 4, 4: 1} and max(width.values()) < Decimal(".5"),
            "Active group count and single-group stop condition")
    print("Logged batches by active count 1 to 4", [multiplicities[j] for j in range(1, 5)])
    print("Logged batches with one active group", singles)
    single_group_identities(ratios, active)
    limits = risk_intervals(ratios, active)
    support, _ = historical_support()
    screened_norms(ratios, limits, support)
    length_costs()
    # q = 1/sqrt(2) equalizes the two sufficient cutoffs. The integer check
    # (3T-N)^2 > 8T^2 avoids rounding at the strict threshold 3-2*sqrt(2).
    for n, _, largest, *_ in ratios.values():
        t = 4*largest
        require(3*t > n and (3*t-n)**2 > 8*t*t, "Whole-batch comparison")
    print("Maximum active fraction below 3 - 2 sqrt(2)", len(ratios),
          f"{max(r.values()):.9f}", f"{3-2*Decimal(2).sqrt():.9f}")
    print("Fully judged batches with one positive length", solo)
    print("Batch, four active lengths, lower bound, slope at full coverage, upper bound, t/s")
    for b, (positions, *values) in lengths.items():
        print(b, positions, *(f"{float(v):.8f}" for v in values))
    require(max(lengths, key=lambda b: lengths[b][4]) == 3
            and max(lengths, key=lambda b: lengths[b][2]) == 10,
            "Extreme length ratio and limiting slope")
    print("Medians across 12 complete batches",
          *(f"{float(median(row[i] for row in lengths.values())):.8f}" for i in range(1, 5)))
    return ratios, lengths



def switch_floors(before, after, counts, old_unanimous, new_unanimous):
    # Even if only net changes are known, an edited entrant must be judged
    # afterwards. For a net loss an edited exit must be judged beforehand.
    net = 8 * (after - before)
    side = 1 if net >= 0 else 0
    candidates = sum(n for pair, n in counts.items() if pair[0] != pair[1] and pair[side] != "U")
    if net < 0:
        old_unanimous, new_unanimous = new_unanimous, old_unanimous
    # Newly unanimous groups in this orientation need edits that could not
    # have been spent on entering groups. Subtract from e before clipping.
    elsewhere = sum(max(0, b - a) for a, b in zip(old_unanimous, new_unanimous, strict=True))
    require(elsewhere <= candidates, "Unanimous group changes lack supporting edits")
    return (max(0, abs(net) - candidates), max(0, abs(net) - candidates + elsewhere))


def norm_bounds():
    """Necessary conditions for a denominator change to survive ideal global clipping.

    No update is reconstructed. Each sum uses the original batch and original gate.
    The additional positions L must be drawn from the saved response tensor. R is
    an upper bound from that tensor. A prior text recount J is only a reference.
    """
    cfg = json.loads((HERE / "checks.json").read_text(encoding="utf-8"))["training_loss"]
    cap = Decimal(str(cfg["global_norm_cap"]))
    guard = Decimal("0.000001")
    require(cap == 1, "Global norm threshold")
    rows = read_rows("historical.csv")
    by_group = defaultdict(list)
    errors, suppressed, prior_errors = Counter(), 0, []
    for x in rows:
        r, j, n = (int(x[k]) for k in ("total_positions", "recoded_positions", "active_positions"))
        require(0 <= j <= r and 0 <= n <= r and int(j > 0) == int(r > 0) == int(x["output_present"]),
                "Saved length fields")
        prior = int(x["earlier_estimate"])
        require(0 <= prior <= r and bool(prior) == bool(r), "Earlier offline counts")
        if n:
            errors[j - n] += 1
            prior_errors.append(prior - n)
        elif r:
            suppressed += 1
        by_group[int(x["group"])].append(x)
    require(errors == {-1: 9, 0: 899, 1: 4} and suppressed == 1060, "Archived text counts")
    print("Prior text count minus active positions", sorted(errors.items()),
          "nonempty excluded responses", suppressed)
    prior_summary = (min(prior_errors), median(prior_errors), max(prior_errors))
    require(prior_summary == (-1, 11, 71), "Earlier text discrepancy")
    print("Earlier estimate minus active positions, min median max", *prior_summary)
    entries = cfg["updates"]
    norms = [Decimal(d["grad_norm"]) for d in entries]
    require(len(entries) == 32 and min(norms) == Decimal("3.340881829")
            and max(norms) == Decimal("15.6471873721"), "Norm log coverage or units")
    print("Historical norms, count and range", len(entries), min(norms), max(norms))
    full, sql, bounds, certified = [], [], {}, {"U": [], "all": []}
    for d, norm in zip(entries, norms, strict=True):
        start = d["first_group"]
        batch = (start - 1) // 4 + 1
        groups = [by_group[g] for g in range(start, start + 4)]
        n = sum(int(x["active_positions"]) for gr in groups for x in gr)
        require(n > 0 and n == d["positions"] and norm > cap, "Clipping inputs")
        missing = [gr for gr in groups if any(x["verdict"] == "U" for x in gr)]
        inactive = [gr for gr in groups if not any(int(x["active_positions"]) for x in gr)]
        if not missing:
            full.append(batch)
            continue
        if all(int(x["output_present"]) for gr in missing for x in gr):
            sql.append(batch)
        limit = n * ((norm - guard) / cap - 1)
        for kind, pool in (("U", missing), ("all", inactive)):
            total = sum(int(x["total_positions"]) for gr in pool for x in gr)
            reference = sum(int(x["recoded_positions"]) for gr in pool for x in gr)
            if batch == 57 and kind == "U":
                prior_sum = sum(int(x["earlier_estimate"]) for gr in pool for x in gr)
                require(prior_sum == 19296 and reference == 18987 and reference < limit < prior_sum,
                        "Recorded estimates for batch 57")
                print("Archived estimates for batch 57, threshold between them", reference, prior_sum)
            k = sum(int(x["output_present"]) for gr in pool for x in gr)
            require(k > 0, "Nonempty responses in excluded groups")
            if total <= limit:
                certified[kind].append(batch)
            bounds[batch, kind] = (n, norm, total, limit, reference, k, (limit - reference) / k)
    require(full == [3, 54, 59] and sql == [8, 34, 56] and len(bounds) == 58,
            "Missingness and update records")
    require(certified == {"U": [8, 33, 40, 50, 56, 58, 62, 64], "all": [8, 50, 56, 58]},
            "Cases certified by tensor widths")
    print("Updates without U, with U but no empty responses", full, sql)
    print("Ideal clipping certified by total response positions", certified)
    ordered = sorted((v[-1], b) for (b, kind), v in bounds.items() if kind == "U")
    require([b for _, b in ordered[:2]] == [57, 60] and ordered[0][0] > Decimal("11.505")
            and ordered[1][0] > 181, "Smallest excess above archived counts")
    require(bounds[41, "all"][-1] < -1 and bounds[41, "U"][-1] > 1,
            "Threshold bracket at batch 41")
    print("Batch, extra groups, N, G, R, guarded threshold, J, k, threshold excess per output")
    for (b, kind), (n, norm, total, limit, j, k, gap) in sorted(bounds.items()):
        print(b, kind, n, norm, total, limit, j, k, f"{gap:.6f}")
    return bounds, certified


def completion_sets(blocks):
    """Compare support for recorded completions. No missing label is assigned here.

    Each tuple gives (existing active groups, unresolved groups becoming mixed,
    unresolved groups becoming unanimous). The earlier scenarios supply counts.
    No positions of old U tokens are matched to post-review verdicts there.
    """
    def category(x, y):
        return "mixed" if y == 0 else "uniform" if x == 0 else "both"

    data = {s: {} for s in ("SQL", "first", "second")}
    rows = read_rows("historical.csv")
    eligible_counts = Counter()
    forced, forced_sql, structured = [], [], {}
    for b in range(1, 65):
        h, s = [[g[key] for g in blocks[4*b-4:4*b]] for key in "HS"]
        missing = [i for i in range(4) if "U" in h[i]]
        if not missing:
            continue
        active = sum(eligible(g) for g in h)
        batch = rows[32*b-32:32*b]
        require([int(x["group"]) for x in batch] == [4*b-3+i//8 for i in range(32)],
                "Structured batch indexing")
        n = sum(int(x["active_positions"]) for x in batch)
        known = sum(set(h[i]) == set("PFU") for i in missing)
        tag = "all" if known == len(missing) else "some" if known else "none"
        eligible_counts[tag] += 1
        if tag == "all":
            forced.append((b, active, n))
            if all(int(x["output_present"]) for x in batch):
                forced_sql.append(b)
        if any("U" in g for g in s):
            continue
        changed = [(a, z) for a, z in zip("".join(h), "".join(s), strict=True) if a != "U" and a != z]
        structured[b] = changed
        if changed:
            continue
        require(all(int(x["output_present"]) for x in batch), "Unexpected empty row")
        x = sum(eligible(s[i]) for i in missing)
        data["SQL"][b] = (active, x, len(missing)-x)
    require(eligible_counts == {"all": 27, "some": 13, "none": 10} and
            (sum(m > 0 for _, m, _ in forced), sum(m for _, m, _ in forced),
             sum(n for _, _, n in forced)) == (26, 44, 178926)
            and forced_sql == [12, 20, 24, 25], "Forced activity from visible verdicts")
    require(structured == {8: [], 9: [], 12: [], 20: [], 24: [], 25: [("F", "P")]},
            "Complete historical SQL resolutions")
    require(data["SQL"] == {8: (3, 0, 1), 9: (1, 1, 1), 12: (3, 1, 0),
                            20: (1, 2, 0), 24: (1, 1, 0)}, "Unchanged judged slots")
    observed = [sum(int(v["active_positions"]) for v in rows[32*b-32:32*b]) for b in data["SQL"]]
    require(observed == [14160, 4226, 14419, 903, 3244] and sum(observed) == 36952,
            "Surviving lengths in the five SQL batches")
    print("Unresolved groups already showing both labels, all / some / none by batch",
          [eligible_counts[t] for t in ("all", "some", "none")])
    print("All forced, with positive support, active groups, positions, SQL only",
          len(forced), sum(m > 0 for _, m, _ in forced), sum(m for _, m, _ in forced),
          sum(n for _, _, n in forced), forced_sql)
    print("SQL batch numbers and surviving positions", list(data["SQL"]), observed)
    old = sorted(read_rows("free_form.csv"), key=lambda g: int(g["group"]))
    presentation, open_after_review = [], []
    for b in range(1, 66):
        batch = old[4*b-4:4*b]
        missing = [v for v in batch if int(v["old_U"])]
        if not missing:
            continue
        present_only = all(v["ambiguous_U"] == v["old_U"] for v in missing)
        if present_only:
            presentation.append(b)
        if any(int(v["first_U"]) or int(v["second_U"]) for v in batch):
            if present_only:
                open_after_review.append(b)
            continue
        require(present_only, "Reason for a completed early batch")
        active = sum(int(v["positive"]) > 0 for v in batch)
        for stage in ("first", "second"):
            require(all(int(v[stage + "_" + key]) >= int(v["old_" + key])
                        for v in batch for key in "PF"), "Margins inconsistent with fixed decisions")
            x = sum(0 < int(v[stage + "_P"]) < 8 for v in missing)
            data[stage][b] = (active, x, len(missing)-x)
    require(len(presentation) == 41 and open_after_review == [4]
            and data["first"].keys() == data["second"].keys(), "Complete earlier reviews")
    expected = {"SQL": ((3, 1, 1), (3, 1, 1), 9), "first": ((20, 15, 5), (15, 14, 2), 52),
                "second": ((32, 4, 4), (25, 3, 3), 52)}
    joint = defaultdict(dict)
    for stage, panel in data.items():
        counts, selected = Counter(), Counter()
        for b, (m, x, y) in panel.items():
            counts[category(x, y)] += 1
            if m:
                selected[category(x, y)] += 1
                joint[stage][b] = category(x, y)
        totals = [tuple(c[t] for t in ("mixed", "uniform", "both")) for c in (counts, selected)]
        summary = (*totals, sum(m for m, _, _ in panel.values()))
        require(summary == expected[stage], "Support under recorded completions")
        print("Completed batches, retained batches, old active groups", stage, *summary)
        for key in ("mixed", "uniform", "both"):
            print("  ", key, [b for b, label in joint[stage].items() if label == key])
    pairs = [(b, a, joint["second"][b]) for b, a in joint["first"].items()]
    switches = [b for b, a, z in pairs if (a, z) == ("uniform", "mixed")]
    require(switches == [7, 11, 22, 28, 48, 56, 58, 64] and sum(a != z for _, a, z in pairs) == 13,
            "Changes of support classification in the same earlier batches")
    require([g["original_order"] for g in old[188:192]]
            == ["FPPPPFPP", "PPPFFPFP", "PFPPPFPP", "UUUUUUUU"]
            and old[191]["category"] == "audit" and old[191]["extra_count_evidence"] == "7" and
            [(old[191][s+"_P"], old[191][s+"_F"]) for s in ("first", "second")]
            == [("0", "8"), ("7", "1")], "Free-form batch 48")
    witness = [x for x in read_rows("free_reviews.csv") if x["group"] == "192"]
    require(len(witness) == 8 and all(x["query_review"] == "未通过反例测试" and
            x["count_review"] == "多列中两项计数通过" for x in witness) and
            Counter(x["conclusion_review"] for x in witness)
            == {"缺数据时仍附局部均值": 1, "主要结论与参考值一致": 7}, "Prior group 192 reviews")
    print("Earlier paired support categories", dict(Counter((a, z) for _, a, z in pairs)))
    print("All uniform to all mixed", switches)
    return data, joint


def compare(blocks, start, end):
    pairs, counts, recovery = Counter(), Counter(), Counter()
    fixed, edited = [], []
    for block in blocks:
        a, b = block[start], block[end]
        pairs.update(x + y for x, y in zip(a, b, strict=True))
        n_edits = sum(x != y for x, y in zip(a, b, strict=True))
        counts["edits"] += n_edits
        if eligible(a) != eligible(b):
            counts["in" if eligible(b) else "out"] += 1
            counts["switch"] += len(a)
            counts["own_switch"] += n_edits
            counts["other_switch"] += len(a) - n_edits
            if "U" in a + b:
                counts["other_switch_U"] += len(a) - n_edits
            if "U" in a:
                recovery[a.count("U"), b.count("P")] += 1
        elif eligible(a):
            counts["retained_edited_groups"] += int(n_edits > 0)
        else:
            counts["edits_still_skipped"] += n_edits
        old, new = vector(a), vector(b)
        signs_changed = 0
        for x, y, u, v in zip(a, b, old, new, strict=True):
            signs_changed += ((u > 0) - (u < 0)) != ((v > 0) - (v < 0))
            if u != v:
                (fixed if x == y else edited).append(abs(v - u))
        require(bool(signs_changed) == (old != new), "Full sign vector and coefficient support disagree")
        counts["sign_changes"] += signs_changed
        counts["groups_changed"] += int(old != new)
    unanimous = {stage: [sum(b[stage] == code * 8 for b in blocks) for code in "PF"]
                 for stage in (start, end)}
    floor, tightened = switch_floors(counts["out"], counts["in"], pairs,
                                     unanimous[start], unanimous[end])
    require(floor <= tightened <= counts["other_switch"], "Bound exceeded observed switches")
    mass, total = fsum(fixed), fsum(fixed + edited)
    return {
        "group_n": len(blocks), **counts,
        "other_min": floor, "with_unanimity": tightened,
        "other_reweighted": len(fixed) - counts["other_switch"],
        "other_changed": len(fixed), "changed": len(fixed) + len(edited),
        "other_abs": mass, "total_abs": total, "rho": mass / total if total else None,
        "pairs": {k: n for k, n in sorted(pairs.items()) if k[0] != k[1]},
        "recovered_by_initial_U_and_final_P": dict(sorted(recovery.items())),
    }


def show_comparisons(blocks):
    transitions = ["HS", "SC", "CA", "HA"]
    results = {t: compare(blocks, *t) for t in transitions}
    results["HS judged"] = compare([b for b in blocks if "U" not in b["H"]], "H", "S")
    results["HS with U"] = compare([b for b in blocks if "U" in b["H"]], "H", "S")
    fields = ("edits", "in", "out", "switch", "own_switch", "other_switch",
              "other_switch_U", "other_min", "with_unanimity", "other_reweighted",
              "edits_still_skipped")
    print("\nPair", *fields)
    for pair in transitions:
        item = results[pair]
        print(pair, *(item.get(key, 0) for key in fields))
        print("   Edited pairs", item["pairs"])
        print("   Groups changing, slots changing sign, slots changing weight only",
              item["groups_changed"], item["sign_changes"], item["changed"] - item["sign_changes"])
    print("\nPair       Groups   Changed  Unedited    L1 all     L1 unedited      Share")
    for pair, r in results.items():
        share = "undefined" if r["rho"] is None else f"{r['rho']:.4%}"
        print(f"{pair:10}{r['group_n']:6}{r['changed']:10}{r['other_changed']:10}"
              f"{r['total_abs']:13.5f}{r['other_abs']:15.5f}{share:>13}")
    print("H to S recoveries by (initial U, final P)",
          results["HS"]["recovered_by_initial_U_and_final_P"])
    # The binary stratum is bounded by 1/2 and a switched size-eight group
    # by 13/14. Mixture weights here are fractions of L1 mass, not groups.
    total = results["HS"]["total_abs"]
    require(isclose(total, results["HS judged"]["total_abs"] + results["HS with U"]["total_abs"]),
            "The two strata should partition the H to S change")
    floor = max(0, (results["HS"]["rho"] - 0.5) / (13 / 14 - 0.5))
    observed = results["HS with U"]["total_abs"] / total
    require(floor <= observed + 1e-12, "Inconsistent lower bound on unknown-group share")
    print(f"H to S fraction of L1 in groups with U, lower bound {floor:.4%}, observed {observed:.4%}")
    return results


def count_certificates(blocks):
    """Show marginal counts for analytic results. No alternate trainer is run."""
    old, new, failures = Counter(), Counter(), Counter()
    dual = []
    triples = []
    for i, block in enumerate(blocks, 1):
        a, b = block["H"], block["S"]
        old[a.count("P")] += a.count("U")
        new[b.count("P")] += b.count("U")
        edits = Counter(x + y for x, y in zip(a, b, strict=True) if x != y)
        require(set(edits) <= {"FP", "UP", "UF"}, "Unexpected H/S edit direction")
        failures[b.count("P")] += edits["UF"]
        if edits["UF"] and (edits["FP"] or edits["UP"]):
            dual.append((i, Counter(x + y for x, y in zip(a, b, strict=True))))
        if set(a) == set("PFU"):
            triples.append(i)
    require(all(not eligible(blocks[i - 1]["H"]) for i in triples), "Mixed P/F/U eligibility")
    print("Historical groups containing all three outcomes", len(triples))
    print("Groups containing both directions of edits", dual)
    print("Structured H groups with 4 P, 1 F and 3 U",
          [i for i, g in enumerate(blocks, 1) if Counter(g["H"]) == Counter(P=4, F=1, U=3)])
    print("k, old U, revised U, U-to-F by revised k, difference")
    for k in range(9):
        print(k, old[k], new[k], failures[k], old[k] - new[k] - 2 * failures[k])


def audit_choices(blocks):
    """Report the two statistics for the observed groups with one U-to-P edit."""
    profile = {}
    for block in blocks:
        a, b = block["H"], block["S"]
        edits = [x + y for x, y in zip(a, b, strict=True) if x != y]
        if not eligible(b) or edits != ["UP"]:
            continue
        kept = [abs(value) for x, y, value in zip(a, b, vector(b), strict=True) if x == y]
        k = b.count("P")
        total, peak = fsum(kept), max(kept)
        row = profile.setdefault(k, [0, total, peak])
        require(row[1:] == [total, peak], "Displacement varies inside one composition")
        row[0] += 1
    print("Final passes, groups, unedited absolute change, largest unedited change")
    for k, (n, total, peak) in sorted(profile.items()):
        print(k, n, f"{total:.5f}", f"{peak:.5f}")


def path_totals(blocks, results):
    """Compute adjacent versus endpoint displacement on identical archived slots."""
    gap = defaultdict(list)
    for group, block in enumerate(blocks, 1):
        stages = [vector(block[s]) for s in STAGES]
        for values in zip(*stages, strict=True):
            steps = [b - a for a, b in zip(values[:-1], values[1:], strict=True)]
            rise, drop = (fsum(max(0, sign * x) for x in steps) for sign in (1, -1))
            if min(rise, drop) > 0:
                gap[group].append(2 * min(rise, drop))
    transient = {i for i, b in enumerate(blocks, 1)
                 if [eligible(b[s]) for s in STAGES] == [False, True, True, False]}
    adjacent = fsum(results[t]["total_abs"] for t in ("HS", "SC", "CA"))
    direct = results["HA"]["total_abs"]
    via_mask = fsum(x for i in transient for x in gap[i])
    remainder = {i: fsum(xs) for i, xs in gap.items() if i not in transient}
    require(isclose(via_mask + fsum(remainder.values()), adjacent - direct), "Path gap mismatch")
    print(f"Adjacent {adjacent:.5f}, endpoints {direct:.5f}, difference {adjacent-direct:.5f}")
    print("Transient groups and pass counts", {i: blocks[i - 1]["S"].count("P")
                                               for i in sorted(transient)})
    print(f"Transient contribution {via_mask:.5f}, remaining groups",
          {i: round(x, 5) for i, x in remainder.items()})


def free_review_records(groups):
    """Verify the U-slot keys and an observed pair of opposite resolutions."""
    source = read_rows("free_reviews.csv")
    reviewed = {(int(row["group"]), int(row["slot"])): row for row in source}
    expected = {(int(g["group"]), i) for g in groups
                for i, code in enumerate(g["original_order"], 1) if code == "U"}
    require(len(reviewed) == len(source) and set(reviewed) == expected, "Review keys")
    tally = Counter(g for (g, _), row in reviewed.items() if row["reason"] == "presentation")
    require(all(tally[int(g["group"])] == int(g["ambiguous_U"]) for g in groups),
            "Group-by-group presentation counts")
    for r in source:
        require((r["reason"] == "presentation") ==
                bool(r["conclusion_review"] and r["query_review"]), "Missing review categories")
    print("Original unresolved reasons", dict(Counter(r["reason"] for r in source)))
    # Batch boundaries come from the source order. Each group has eight responses.
    reasons_by_batch = defaultdict(set)
    for (g, _), row in reviewed.items():
        reasons_by_batch[(g-1)//4 + 1].add(row["reason"])
    nonzero = Counter()
    pass_counts = Counter()
    for row in groups:
        p, f = int(row["positive"]), int(row["negative"])
        if p or f:
            require(p > 0 and f > 0 and p + f == 8, "Free-form mixed signs")
            nonzero[(int(row["group"])-1)//4 + 1] += 1
            pass_counts[p] += 1
    freq = [pass_counts[k] for k in range(1, 8)]
    joint = Counter((bool(reasons_by_batch[b]), nonzero[b]) for b in range(1, 66))
    grid = [[joint[flag, m] for m in range(5)] for flag in (False, True)]
    require(freq == [9, 3, 6, 7, 12, 19, 24] and grid == [[0, 2, 2, 2, 0], [14, 26, 15, 4, 0]],
            "Earlier training signs by pass count and batch eligibility")
    with_u = [b for b, rs in reasons_by_batch.items() if rs]
    only = [b for b in with_u if reasons_by_batch[b] == {"presentation"}]
    fields = (len(with_u), sum(nonzero[b] for b in with_u),
              len(only), sum(nonzero[b] for b in only))
    require(fields == (59, 68, 41, 54), "Earlier archive by recorded reason")
    print("Original free-form mixed groups by pass count", freq)
    print("Free-form batches by number of active groups without U and with U", *grid)
    print("Free-form batches and active groups, any U then presentation only", fields)
    print("Free-form original groups with 4 P, 1 F and 3 U",
          [int(g["group"]) for g in groups if Counter(g["original_order"]) == Counter(P=4, F=1, U=3)])
    witness = next(g for g in groups if g["group"] == "214")
    margins = [tuple(int(witness[f"{v}_{c}"]) for c in "PFU") for v in ("old", "first", "second")]
    require(witness["original_order"] == "PFFFFUFF" and witness["category"] == "audit" and
            witness["extra_count_evidence"] == "1" and
            margins == [(1, 6, 1), (1, 7, 0), (2, 6, 0)], "Archived two-way resolution")
    focal = reviewed[214, 6]
    require([focal[k] for k in ("conclusion_review", "query_review", "count_review")] ==
            ["主要结论与参考值一致", "未通过反例测试", "多列中两项计数通过"], "Witness review notes")
    print("Free-form group 214, slot 6", witness["original_order"], margins)
    print("Prior review entries", focal["conclusion_review"], focal["query_review"],
          focal["count_review"])


def free_form():
    """Read archived group counts, conditional on freezing the original P and F."""
    rows = read_rows("free_form.csv")
    free_review_records(rows)
    require(len(rows) == 260 and {int(r["group"]) for r in rows} == set(range(1, 261)),
            "Free-form groups")
    eligible_counts = Counter()
    totals = {stage: Counter() for stage in ("old", "first", "second")}
    entering = {s: [] for s in ("first", "second")}
    sums = defaultdict(Counter)
    for row in rows:
        old = row["original_order"]
        require(len(old) == 8 and set(old) <= set("PFU"), "Original free-form labels")
        require([int(row[k]) for k in ("positive", "negative")] ==
                [old.count(code) if eligible(old) else 0 for code in "PF"], "Old signs")
        p, f, u = (old.count(code) for code in "PFU")
        for stage in totals:
            k, l, t = (int(row[f"{stage}_{code}"]) for code in "PFU")
            require(k + l + t == 8 and k >= p and l >= f and 0 <= u - t <= int(row["ambiguous_U"]),
                    "Incompatible with changing only unresolved verdicts")
            totals[stage].update(P=k, F=l, U=t)
            mixed = t == 0 and k * l > 0
            eligible_counts[stage] += mixed
            if stage == "old" or eligible(old):
                require((k, l, t) == (p, f, u), "Historically eligible group changed")
            elif mixed:
                # Each class has the same total absolute weight. Only the
                # archived counts, not revised slot identities, are needed.
                d = 2 * k * l / ((8 * k * l / 7) ** 0.5 + 8e-6)
                b = d * (p / k + f / l) / 2
                sign = (p * l + f * k > k * l) - (p * l + f * k < k * l)
                entering[stage].append((p + f, d, b, sign))
                sums[stage, k].update(groups=1, p=p, f=f)
                sums[stage, k][sign] += 1
        require(int(row["second_P"]) - int(row["first_P"]) == int(row["extra_count_evidence"])
                and row["second_U"] == row["first_U"], "Second archived view")
    print("\nSeparate free-form training archive, conditional on the recorded review scope")
    print("Original ambiguous responses", sum(int(r["ambiguous_U"]) for r in rows))
    print("Additional count evidence", sum(int(r["extra_count_evidence"]) for r in rows))
    for stage, total in totals.items():
        print(stage, dict(total), "eligible", eligible_counts[stage])
        if stage == "old":
            continue
        cases = entering[stage]
        require(len(cases) == eligible_counts[stage] - eligible_counts["old"], "Unexpected exits")
        other = sum(x[0] for x in cases)
        distance = fsum(x[1] for x in cases)
        kept = fsum(x[2] for x in cases)
        signs = Counter(x[3] for x in cases)
        print(f"   Switching {8*len(cases)}, unchanged {other}, "
              f"{kept:.5f}/{distance:.5f} = {kept / distance:.4%}")
        print("   Groups above, at and below half", signs[1], signs[0], signs[-1])
        print("   Final passes, groups, original passes, original failures, above, at, below, B - D/2")
        for k in range(1, 8):
            c = sums[stage, k]
            excess = ((8 - k) * c["p"] + k * c["f"] - c["groups"] * k * (8 - k))
            scale = (8 * k * (8 - k) / 7) ** 0.5 + 8e-6
            print("  ", k, c["groups"], c["p"], c["f"], c[1], c[0], c[-1],
                  f"{excess/scale:.5f}")


def calibration():
    panels = read_rows("calibration.csv")
    require(len(panels) == 4 and {(r["temperature"], r["model"]) for r in panels}
            == set(product(("0.6", "1.0"), ("base", "sft"))), "Calibration panels")
    print("\nModel Temp  Passes  Mixed groups  Edits  Basic bound  With unanimity  With old U counts")
    floor_sum = tightened_sum = capacity_sum = 0
    for row in panels:
        pairs = {x + y: int(row[x + y]) for x, y in product("PFU", repeat=2)}
        before, after = int(row["mixed_before"]), int(row["mixed_after"])
        require(sum(pairs.values()) == 256 and min(pairs.values()) >= 0, "Calibration counts")
        passes = [sum(n for pair, n in pairs.items() if pair[i] == "P") for i in (0, 1)]
        edits = sum(n for (x, y), n in pairs.items() if x != y)
        margins = [[int(row[f"all_{y}_{side}"]) for y in "PF"] for side in ("before", "after")]
        for i, side in enumerate(("before", "after")):
            require(sum(margins[i]) + int(row[f"masked_{side}"]) + int(row[f"mixed_{side}"]) == 32,
                    "Unanimous, masked and mixed groups must partition the panel")
        bound, tightened = switch_floors(before, after, pairs, *margins)
        unknowns = [u for u in range(8, -1, -1) for _ in range(int(row[f"old_U{u}"]))]
        require(len(unknowns) == 32 and sum(unknowns) == sum(pairs["U" + y] for y in "PFU")
                and unknowns.count(0) == 32 - int(row["masked_before"]), "Old U histogram")
        # In an expansion, retain just h entrants. Their formerly unjudged
        # slots fit within the h largest U counts, even without new group IDs.
        h = max(0, after - before)
        capacity = max(tightened, 8 * h - sum(unknowns[:h]) - pairs["PF"] - pairs["FP"])
        floor_sum += bound
        tightened_sum += tightened
        capacity_sum += capacity
        print(row["model"], row["temperature"], f"{passes[0]} -> {passes[1]}",
              f"{before} -> {after}", edits, bound, tightened, capacity)
    print("Across the four panels, at least", floor_sum, "or", tightened_sum, "with unanimity",
          "or", capacity_sum, "with the old U histogram")


def short_run():
    rows = read_rows("short_run.csv")
    require(len(rows) == len({(r["arm"], r["batch"], r["row"]) for r in rows}) == 128,
            "Short-run alignment")
    print("\nArm       Batch  Mixed  Mixed after alias review  Alias positions  Negative positions")
    numerator = denominator = 0
    alias_groups = set()
    for (arm, batch), panel in group_rows(rows, ["arm", "batch"]).items():
        groups = group_rows(panel, ["group"])
        require(len(groups) == 4 and all(len(g) == 8 for g in groups.values()), "Short-run size")
        original = updated = 0
        for group in groups.values():
            original += eligible([r["label"] for r in group])
            updated += eligible(["P" if r["particle_alias"] == "1" else r["label"] for r in group])
        negative = [r for r in panel if r["advantage_sign"] == "-1"]
        aliases = [r for r in negative if r["particle_alias"] == "1"]
        require(all(float(r["alias_mean_advantage"]) < 0 and r["advantage_sign"] == "-1"
                    for r in panel if r["particle_alias"] == "1"), "Alias sign mismatch")
        alias_groups.update(r["group"] for r in aliases)
        x = sum(int(r["active_tokens"]) for r in aliases)
        y = sum(int(r["active_tokens"]) for r in negative)
        numerator += x
        denominator += y
        print(f"{arm:10}{batch:>4}{original:7}{updated:22}{x:18}{y:17}")
    print("Distinct alias prompts", len(alias_groups))
    print(f"Negative positions on reviewed aliases {numerator}/{denominator} = "
          f"{numerator/denominator:.2%}")


def supported_revisions(blocks):
    """Check which premises of the mathematical bounds occur in the archive."""
    edges = defaultdict(list)
    complete = Counter()
    disputed = []
    for gid, b in enumerate(blocks, 1):
        h, s = b["H"], b["S"]
        k, f, z = map(h.count, "PFU")
        if not z:
            complete[k] += 1
        edited = [(i, a, b1) for i, (a, b1) in enumerate(zip(h, s, strict=True), 1)
                  if a != b1]
        if 4 <= k <= 6 and f == 1 and len(edited) == 1 and edited[0][1:] == ("U", "P"):
            edges[k].append((gid, edited[0][0]))
        if b["C"] != b["A"]:
            changed = [i for i, (a, a1) in enumerate(zip(b["C"], b["A"], strict=True), 1)
                       if a != a1]
            require(changed == [i for i, v in enumerate(h, 1) if v == "F"]
                    and s == b["C"] == h.replace("U", "P") and b["A"] == "P" * 8,
                    "Field revisions and historical failures do not coincide")
            disputed.append((gid, k, f, z))
    require(edges == {4: [(86, 6), (253, 7)], 5: [(147, 1), (189, 4)],
                      6: [(36, 8), (45, 3), (60, 5), (64, 1), (80, 2), (93, 8), (99, 1)]},
            "Archive support for the three single-resolution edges")
    require([complete[j] for j in range(4, 8)] == [7, 13, 23, 51], "Complete comparisons")
    path = [blocks[g - 1] for g in (86, 147, 93)]
    require(path[0]["S"] == path[1]["H"] and path[1]["S"] == path[2]["H"],
            "Paths on different questions do not share the stated strings")
    require(disputed == [(11, 7, 1, 0), (36, 6, 1, 1), (167, 3, 3, 2),
                         (191, 7, 1, 0), (211, 5, 2, 1)], "Field groups at H")
    print("Single edits at H to S by original pass count", dict(sorted(edges.items())))
    print("Complete H groups by pass count", dict(sorted(complete.items())))
    print("Three distinct questions", path[0]["H"], *(row["S"] for row in path))
    print("Groups with C to A edits (id, H passes, failures, unresolved)", disputed)


def batch_bound(blocks):
    """Bounds from two archived batch losses and per-response clipping means."""
    config = json.loads((HERE / "checks.json").read_text(encoding="utf-8"))["training_loss"]
    require([config[k] for k in ("groups_per_batch", "mean", "pass_cap", "fail_floor", "fail_cap")]
            == [4, "active_positions", 1.2, 0.8, 3], "Historical loss conventions")
    positions = {(int(r["group"]), int(r["slot"])): int(r["active_positions"])
                 for r in read_rows("historical.csv")}
    keys = {g["group"]: g for g in json.loads((HERE / "field_keys.json").read_text(encoding="utf-8"))}
    for gid, keep, edit in ((11, 3, 6), (191, 2, 8)):
        texts = keys[gid]["keys_by_slot"]
        p, f = texts[keep - 1], texts[edit - 1]
        require(p != f and [v.replace(" ", "") for v in f] == p
                and blocks[gid - 1]["H"][keep - 1] == "P" and blocks[gid - 1]["H"][edit - 1] == "F"
                and blocks[gid - 1]["A"][edit - 1] == "P", "Spacing contrast")
    totals = {}
    for g, entry in enumerate(blocks, 1):
        totals[g] = tuple(sum(positions[g, i] for i, v in enumerate(entry["H"], 1) if v == lab)
                          for lab in "PF")
    updates = {u["first_group"]: u for u in config["updates"]}
    wanted = {9, 29} | (set(range(125, 254, 4)) - {165, 169, 249})
    require(len(updates) == len(config["updates"]) == 32 and set(updates) == wanted,
            "Coverage of the two supplementary batch logs")
    for start, u in updates.items():
        ids = range(start, start + 4)
        require(u["positions"] == sum(sum(totals[g]) for g in ids)
                and u["mixed"] == sum(eligible(blocks[g - 1]["H"]) for g in ids),
                "Batch totals and mask counts disagree")
    require(all(blocks[i][s] == blocks[i]["H"] for i in range(8, 12) for s in "SC")
            and [(g, j) for g in range(9, 13) for j in range(1, 9)
                 if blocks[g-1]["H"][j-1] != blocks[g-1]["A"][j-1]] == [(11, 6)],
            "Expected one change in the first batch with a field revision")
    counts = [totals[g] for g in range(9, 13)]
    require(counts == [(1186, 448), (2159, 690), (6317, 1714), (6187, 1105)]
            and [blocks[i]["H"].count("P") for i in range(8, 12)] == [7, 6, 7, 7],
            "Masked counts for the recorded batch")
    n = updates[9]["positions"]
    pg = float(updates[9]["pg_loss"])
    require(n == 19806 and pg == 0.187574237, "Recorded aggregate policy loss")
    alpha, beta = config["pass_cap"], config["fail_floor"]
    a, b = totals[11]
    d = (a + b) / (n - a - b)
    one, two = 8**0.5 + 8e-6, (8*2*6/7)**0.5 + 8e-6
    p, e = alpha * a / (one * n), beta * b * 7 / (one * n)
    x = alpha * ((totals[9][0] + totals[12][0]) / one + 2 * totals[10][0] / two) / n
    y = beta * (7 * (totals[9][1] + totals[12][1]) / one + 6 * totals[10][1] / two) / n
    gap = (1 + d) * y - (1 - d) * x - pg
    e_upper = pg + p + x - y
    require(d < 1 and p < .136 and e > .171 and x < .229 and y > .200 and
            gap > .075 and e_upper < .353, "Clipping inequalities")
    print("Archived positions by group (pass, fail)", counts, "batch size and loss", n, pg)
    print("Bounds on pass, fail, retained pass and retained fail terms", p, e, x, y)
    print("Full-batch gap lower bound and edited term upper bound", gap, e_upper)
    print("Share upper bound in removed group and lower bound in whole batch",
          p / (p + e), (e_upper + gap) / (2 * e_upper + gap))

    # Both formerly active field revisions. H and C may differ on ineligible groups.
    require([(g, j) for g, row in enumerate(blocks, 1) for j in range(1, 9)
             if row["C"][j-1] != row["A"][j-1] and positions[g, j]] == [(11, 6), (191, 8)],
            "Historical support of the two edits")
    ids = range(189, 193)
    require([(g, j) for g in ids for j in range(1, 9)
             if blocks[g-1]["C"][j-1] != blocks[g-1]["A"][j-1]] == [(191, 8)]
            and all(blocks[g-1]["C"] == blocks[g-1]["H"] for g in (190, 191))
            and all(not eligible(blocks[g-1][s]) for g in (189, 192) for s in "HSCA")
            and [blocks[g-1]["H"].count("P") for g in (190, 191)] == [6, 7],
            "Coverage and mask invariance for the second field edit")
    counts = [totals[g] for g in ids]
    n = updates[189]["positions"]
    pg = float(updates[189]["pg_loss"])
    require(counts == [(0, 0), (2545, 798), (3960, 668), (0, 0)]
            and n == 7971 and pg == 0.0416909996, "Other archived loss and active positions")
    a, b = totals[191]
    d = (a + b) / (n - a - b)
    p = alpha * a / (one * n)
    x = alpha * 2 * totals[190][0] / (two * n)
    y = beta * 6 * totals[190][1] / (two * n)
    gap = (1 + d) * y - pg  # (d - 1) X >= 0
    e_upper = pg + p + x - y
    require(d > 1 and p < .211 and x < .207 and y > .129 and pg < .042
            and gap > .265 and e_upper < .332, "Second gap using a positive X coefficient")
    print("Second set of positions", counts, "batch size and loss", n, pg)
    print("Full-batch lower bounds on gap and unedited share", gap,
          (e_upper + gap) / (2 * e_upper + gap))
    # Each response has a mean indicator over its own positions. Empty means are zero.
    size = config["groups_per_batch"] * len(blocks[190]["H"])
    clip = size * float(updates[189]["clip"])
    dual = size * float(updates[189]["dual"])
    require(config["clip_mean"] == "responses_empty_as_zero"
            and size == 32 and clip < 1.956 and dual < .0021, "Response mean clipping indicators")
    def lengths(g, lab):
        return [positions[g, i] for i, v in enumerate(blocks[g-1]["H"], 1) if v == lab]
    longest = [max(lengths(g, lab)) for g, lab in ((191, "P"), (190, "P"), (190, "F"))]
    require(longest == [747, 682, 481], "Maximum lengths for unchanged responses")
    cp, xp, yf = longest
    ordinary = max(cp * alpha / one, d * xp * alpha * 2 / two, d * yf * beta * 6 / two) / n
    upper = d * yf * config["fail_cap"] * 6 / (two * n)
    require(ordinary < .109 and upper < .407 and .109 * 1.956 + .407 * .0021 < .215,
            "Per-response bounds on plateau contributions")
    # This is a lower bound for sums of absolute coordinate slopes. At a kink
    # take the larger absolute one-sided slope in that coordinate.
    slope_gap = .265 - .215
    slope_share = (.332 + slope_gap) / (.664 + slope_gap)
    require(slope_share > .53, "Coordinate-slope bound on unchanged positions")
    print("Response clip totals and upper limits per response", clip, dual, ordinary, upper)
    print("Unedited coordinate-slope share exceeds", slope_share)
    # Integer constraints on dual clipping. Tolerance exceeds the log's rounding error.
    fa = sorted([v for g in range(9, 13) for v in lengths(g, "F")], reverse=True)
    fb = sorted(lengths(190, "F") + lengths(191, "F"), reverse=True)
    da = size * float(updates[9]["dual"])
    tol = 1e-6
    require(fa == [1714, 1105, 448, 350, 340] and fb == [668, 481, 317]
            and abs(da - 2 / fa[0]) < tol and abs(dual - 1 / fb[1]) < tol
            and 1 / fa[1] < da - tol < da + tol < min(1 / fa[2], 1 / fa[1] + 1 / fa[0])
            and 1 / fb[0] < dual - tol < dual + tol < min(1 / fb[2], 2 / fb[0]),
            "Only two hits on the 1714-position response and one on the 481-position response fit")
    print("Dual clipping by negative response length", (fa[0], 2), (fb[1], 1))


def archive_bounds(records, blocks, baseline):
    """Count the recorded edit types and check inequalities for a whole class of rules."""
    incomplete = {int(r["group"]) for r in records if r["reason_H"] == "incomplete"}
    mixed_u = {g for g, b in enumerate(blocks, 1) if set(b["H"]) == set("PFU")}
    require((len(incomplete), len(mixed_u), len(incomplete & mixed_u)) == (61, 61, 45),
            "Incomplete records and mixed groups with U")
    resolved, residual = defaultdict(list), defaultdict(list)
    for g, b in enumerate(blocks, 1):
        a, d = b["H"], b["S"]
        if g in incomplete:
            require("U" in a and "U" in d, "A missing record was completed")
        if a == d or ("U" not in a and "U" not in d):
            continue
        if not ({"P", "F"} <= set(a) or {"P", "F"} <= set(d)):
            continue
        k, f, z = map(a.count, "PFU")
        if "U" not in d:
            require(d == a.replace("U", "P") and eligible(d) and g not in incomplete,
                    "Resolution to full judgment")
            resolved[k, f, z].append(g)
        else:
            delta = [x+y for x, y in zip(a, d, strict=True) if x != y]
            require(set(delta) <= {"UP", "UF"}, "Other changes in a partial group")
            residual[k, f, delta.count("UP"), delta.count("UF")].append(g)
    require({key: len(v) for key, v in resolved.items()} ==
            {(2, 5, 1): 1, (3, 4, 1): 1, (4, 3, 1): 2, (5, 2, 1): 3,
             (6, 1, 1): 7, (3, 3, 2): 2}, "Completed group support")
    require(residual == {(2, 3, 1, 0): [197], (2, 4, 1, 0): [41], (4, 1, 1, 0): [86, 253],
                         (5, 1, 1, 0): [147, 189], (4, 0, 0, 1): [223], (5, 0, 1, 1): [169]},
            "Movement possible with U at both stages")
    kept = {g for ids in residual.values() for g in ids} - incomplete
    require(kept == {223}, "Incomplete-record partition")
    require({g for ids in resolved.values() for g in ids} == mixed_u - incomplete,
            "Initially mixed groups without incomplete records")
    # The values below come from bounds, never from a candidate rule's coefficients.
    def scale(j):
        return (8*j*(8-j)/7)**0.5 + 8e-6

    def saving(c):
        return 2*fsum(len(ids) * f * max(0, k-c*z) / scale(f)
                      for (k, f, z), ids in resolved.items())

    c0 = 6*(1 - scale(1)/scale(2))
    extra = fsum(len(ids) * (p*(f+q)/scale(f+q) + q*(k+p)/scale(k+p))
                 for (k, f, p, q), ids in residual.items())
    spared = sum(k*len(ids) for (k, f, z), ids in resolved.items() if k <= f)
    added = sum((k if f == 0 else k+f if k == 5 and f == 1 else min(k, f)) * len(ids)
                for (k, f, p, q), ids in residual.items())
    old_slots = sum((k+f)*len(ids) for (k, f, p, q), ids in residual.items())
    require((spared, added, old_slots) == (11, 27, 42), "Counts in the support proof")
    require(baseline["other_changed"] - spared + added == 200, "Lower bound on support")
    require(baseline["other_abs"] < 111.59 and baseline["total_abs"] < 146.54
            and baseline["total_abs"] - baseline["other_abs"] > 34.94, "Historical bounds")
    require(extra < 6 and saving(1.5) > 44.87, "Uniform bounds at one-fifth coverage")
    require(146.54 - 44.87 + 5*6 < 132 and 111.59 - 44.87 + 4*6 < 91, "Mass limits")
    require((14*c0-2)/scale(1) > 6.30 and (111.59-44.87+4*6)/(111.59-44.87+4*6+34.94+6) < .69
            and .5+6.30/(2*132) > .52, "Fraction bounds")
    require((1 - 1.5/6)/scale(1) > 1/scale(5) and scale(2) > (1-c0/5)*scale(3),
            "Strict transitions in the support proof")
    require(saving(c0) > 46.62 and 1+2*c0 < 3.84 and 146.54-46.62+4.84*6 < 130
            and 111.59-46.62+3.84*6 < 89, "Endpoint bounds")
    require(146.54 - 44.87 + 5*4/scale(4) < 107, "Contribution outside incomplete groups")
    print("Mixed with U, including incomplete, other", len(mixed_u), len(mixed_u & incomplete),
          len(mixed_u - incomplete))
    print("Full resolutions (H passes, failures, unresolved)", dict(sorted(resolved.items())))
    print("Residual groups (H passes, failures, UP, UF)", dict(sorted(residual.items())))
    print("Residual groups without an incomplete record", sorted(kept))
    print("Lower bound on savings, upper bound on additional edited mass", saving(1.5), extra)
    print("At most spared, at least added, original judged residual slots", spared, added, old_slots)
    print("At the no-amplification optimum, saving at least", saving(c0))
    print("Lower bound on unchanged minus edited mass", (14*c0-2)/scale(1))

    # Supporting linear inequalities for the full set of admissible count rules.
    # Each completed group contributes -2kf h(k,f). For an incomplete group,
    # store coefficients of lower bounds on b, and the identity for e.
    b_coeff = Counter({(k, f): -2*k*f*len(ids) for (k, f, z), ids in resolved.items()})
    e_coeff = Counter()
    links = 0
    for (k, f, dp, df), ids in residual.items():
        count = len(ids)
        after = k + dp, f + df
        e_coeff[after] += count * (dp*after[1] + df*after[0])
        if f == 0:
            b_coeff[after] += count*k*df
        elif k == 2:
            # b >= e. Keeping f old failures fixed would forfeit k'=3
            # spared passes per group on the adjacent completion edge.
            b_coeff[after] += count*f
            downstream = sum(len(rows) for (i, j, z), rows in resolved.items() if (i, j) == after)
            require(after[0]*downstream > (f-k)*count, "Support linkage")
            links += (f-k)*count
        else:
            # b >= f((2k+1)h' - 2kh).
            b_coeff[after] += count*f*(2*k+1)
            b_coeff[k, f] -= count*f*2*k
    def collect_ceiling(coeff):
        weights = Counter()
        for (k, f), value in coeff.items():
            require(value <= 0, "Nonpositive coefficient in the lower bound")
            s = max(k, f)
            weights[min(s, 8-s)] -= value
        return dict(weights)
    total_coeff = b_coeff.copy()
    total_coeff.update(e_coeff)
    cb, cd = collect_ceiling(b_coeff), collect_ceiling(total_coeff)
    require(cb == {2: 57, 3: 115, 4: 80} and cd == {2: 48, 3: 110, 4: 72}
            and b_coeff[5, 1] == -2 and total_coeff[5, 1] == 0, "Two linear bounds")
    br = baseline["other_abs"] - fsum(v/scale(i) for i, v in cb.items())
    dr = baseline["total_abs"] - fsum(v/scale(i) for i, v in cd.items())
    premium = 2*(1/scale(5) - 1/scale(4))
    require(1/scale(4) > (1-c0/5)/scale(6) and c0 > 1, "Attainment at the smaller support")
    r_min = baseline["other_changed"] - spared + added + links
    r_min_b = r_min + 4*len(residual[4, 1, 1, 0])
    require((r_min, r_min_b) == (203, 211) and 49.70 < br < 49.71 and 90.16 < dr < 90.17
            and .5512 < br/dr < .5513 and .01533 < premium < .01534, "Archive inequalities")
    print("Sharp support limits and error premium", r_min, r_min_b, premium)
    print("Sharp lower bounds on unedited, total and share", br, dr, br/dr)
    # The leading coefficient and the endpoint-to-center ratio of the
    # degree-six Bernstein polynomial from the required complete scale.
    leading = 2/scale(1)-12/scale(2)+30/scale(3)-20/scale(4)
    ratio = (64/scale(1))/(2/scale(1)+12/scale(2)+30/scale(3)+20/scale(4))
    require(.03535 < leading < .03536 and 1.4257 < ratio < 1.4258, "Scale identities")
    print("Degree-six coefficient, limiting ratio and margin", leading, ratio, (ratio-1)/(ratio+1))
    # The observed historical prompts cover every fully judged mixed composition.
    support = defaultdict(list)
    for index, group in enumerate(blocks, 1):
        if eligible(group["H"]):
            support[group["H"].count("P")].append(index)
    freq = [len(support[j]) for j in range(1, 8)]
    example = [support[j][0] for j in range(1, 8)]
    require(set(support) == set(range(1, 8)) and freq == [5, 9, 6, 7, 13, 23, 51]
            and example == [47, 4, 13, 5, 3, 10, 8] and sum(freq) == 114,
            "Coverage of the complete mixed compositions")
    print("Complete mixed H counts and first occurrence by pass count", freq, example)
    # Algebra for an eight-response scale. No masks are generated.
    odd = 2/scale(1) + 30/scale(3)
    even = 12/scale(2) + 20/scale(4)
    gamma = odd / even
    tau = 6*scale(1)/(8*scale(2))
    h1 = 1/scale(2)
    h2 = (8*tau*gamma/scale(2)-h1)/5
    h3 = (8*tau/scale(3)-2*h2)/4
    require(1.00446 < gamma < 1.00447 and abs(odd-even-leading) < 1e-12
            and abs(6*scale(4)*h3/8 - tau*gamma) < 1e-12, "Alternating identity")
    require(h1 > h2 > h3 > 0 and h1 < 2*h2 < 3*h3, "Scale on seven observed slots")
    for t, h in enumerate((h1, h2, h3), 1):
        s = 7-t
        require(h <= 1/scale(s) and h + 1e-14 >= max((1-c0/s)/scale(t), (1-c0/t)/scale(s)),
                "Inequalities across the final resolution")
    print("One uniform omission, sharp ratio and two multipliers", gamma, tau, tau*gamma)
    print("First-order spread coefficients near full retention", 8*tau*(gamma - 1), 8*(.75-tau))
    print("Three boundary coefficients from the scale alone", h1, h2, h3)


def earlier_bounds():
    """Only fixed margins enter. No U slot is assigned a new verdict here."""
    data = read_rows("free_form.csv")
    for stage in ("first", "second"):
        chosen, partial = defaultdict(list), {}
        for g in data:
            k, f, z = (int(g[f"old_{v}"]) for v in "PFU")
            p, q, u = (int(g[f"{stage}_{v}"]) for v in "PFU")
            gid = int(g["group"])
            if (k, f) in {(6, 1), (4, 3), (5, 2)} and (p, q) == (k+1, f):
                chosen[k, f].append(gid)
            if z > u > 0 and p*q:
                partial[gid] = k, f, p, q
        require(chosen == {(6, 1): [8, 62, 71, 97, 138, 207, 236, 242, 258],
                           (4, 3): [10, 73, 93, 174, 184], (5, 2): [1, 202]},
                "Free-form single resolutions")
        require(partial == {16: (3, 2, 3, 3), 53: (0, 1, 1, 6), 99: (4, 2, 4, 3),
                            161: (0, 1, 5, 2), 173: (4, 2, 4, 3), 206: (0, 3, 1, 6),
                            225: (5, 1, 6, 1)}, "Remaining mixed groups in each earlier review")

    def scale(j):
        return (8*j*(8-j)/7)**0.5 + 8e-6

    reduction = 2*fsum(len(ids)*f*(k-1.5)/scale(f) for (k, f), ids in chosen.items())
    increase = 3*(3/scale(3) + 8/scale(4) + 1/scale(1))
    require(reduction > 54.31 and increase < 8.85 and 44 - 54.31 + 8.85 < 0,
            "Sign of the displacement difference in both earlier archives")
    print("Common single edits in both earlier reviews", dict(sorted(chosen.items())))
    print("Earlier residual groups by margin", partial)
    print("Lower bound on the reduction and upper bound on the offset", reduction, increase)


def closed_form_constants():
    """Evaluate closed forms for the eight-slot example, without any training data."""
    n, eps = 8, 1e-6

    def scale(j):
        return (n * j * (n - j) / (n - 1)) ** 0.5 + n * eps

    one, two, middle = scale(1), scale(2), scale(n // 2)
    limit = (n - 2) * (1 - one / two)
    print("\nAnalytic constants for eight slots, sample standard deviation and epsilon=1e-6")
    print(f"L(1) {one:.7f}, L(2) {two:.7f}, L(4) {middle:.7f}")
    print(f"Conservative upper bound {(n-2)/two:.6f}, half-bound floor {(n-2)/one:.6f}")
    print(f"Local inflation floor {two/one:.6f}, uniform floor {middle/one:.6f}")
    print(f"Conservative optimum {1-1/(2*(1+limit)):.6%}, constant {limit:.6f}")
    m = n // 2 + 1
    print(f"Judged-only standardization, analytic inflation lower bound "
          f"{middle/(m**0.5+m*eps):.6f}")


def main():
    CORE["main"]()
    print("Earlier archival comparisons under a first-stage coverage requirement")
    archive_costs()
    print("Earlier calculations for four allowances (different partial estimator)")
    archive_order()
    full_batch_bounds()
    records, blocks = CORE["load_main"]()
    norm_bounds()
    completion_sets(blocks)
    print("\nAdditional archival calculations")
    results = show_comparisons(blocks)
    path_totals(blocks, results)
    count_certificates(blocks)
    supported_revisions(blocks)
    archive_bounds(records, blocks, results["HS"])
    batch_bound(blocks)
    audit_choices(blocks)
    free_form()
    earlier_bounds()
    closed_form_constants()
    calibration()
    short_run()
    require([results[t].get("other_switch", 0) for t in ("HS", "SC", "CA", "HA")] == [129, 0, 32, 122],
            "Unedited switches changed")
    require(isclose(results["HS judged"]["rho"], 0.5) and
            isclose(results["HS"]["total_abs"], 146.53061, abs_tol=0.00001),
            "Reference displacement changed")


if __name__ == "__main__":
    main()
