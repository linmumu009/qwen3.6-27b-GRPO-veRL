"""Reproduce the ten in-training validation windows using the published PI06 snapshot."""
from pathlib import Path
import argparse
import pandas as pd

HERE = Path(__file__).resolve().parent
METRICS = HERE.parents[1] / "experiments/pi06-step50-20261231/review-110/metrics"


def summarize():
    w = pd.read_csv(HERE / "windows.csv").set_index("step")
    t = pd.read_csv(METRICS / "train_selected.csv")
    v = pd.read_csv(METRICS / "validation_tasks.csv")
    # Cross-checked against the first 32 trajectory_start events at each step.
    v["first"] = v.task.str[-4:].astype(int).between(801, 832)
    v["correct"] = v.state.eq("PASS")
    v["observed"] = v.done + v.active
    links = v.op.isin(["ahead", "bridge"])
    a = v.groupby(["step", "first"]).agg(n=("task", "size"), passed=("correct", "sum"),
                                         timeout=("timeout", "sum"), tokens=("observed", "sum"),
                                         seconds=("decode", "sum"))
    a["rate"] = a.timeout / a.n
    a["speed"] = a.tokens / a.seconds
    a["linked_pass"] = v[links].groupby(["step", "first"]).correct.sum()
    first, rest = (a.xs(b, level="first") for b in (True, False))
    assert first.n.eq(32).all() and rest.n.eq(168).all()
    assert w.index.tolist() == list(range(10, 101, 10))
    assert (w.first_val_s.between(0, 1)).all()
    assert (w.train_timeouts.gt(0) == w.quorum_ge_900.gt(0)).all()
    assert w.quorum_lines.sum() == 35
    assert (w.val_first32_timeouts == first.loc[w.index].timeout).all()
    assert (w.val_rest_timeouts == rest.loc[w.index].timeout).all()
    post = w.index + 1
    assert (w.train_timeouts.to_numpy() == t.groupby("batch").timeout.sum().loc[post]).all()
    assert t.timeout.sum() == w.train_timeouts.sum() == 58
    assert t.loc[t.timeout.eq(1), "active_response_tokens"].sum() == 0
    for label, data in [("first32", first), ("other168", rest)]:
        print(label)
        print(data.loc[[0, 80, 100], ["passed", "timeout", "speed", "linked_pass"]].round(3))
        for subset in [w.index, w.index[w.train_timeouts.gt(0)], w.index[w.train_timeouts.eq(0)]]:
            h = data.loc[subset].sum()
            print("steps", list(subset), "pass/n", int(h.passed), int(h.n),
                  "timeout", int(h.timeout), "rate", round(h.tokens / h.seconds, 3))
    return w, first, rest


def plot(w, first, rest):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties, findfont
    from matplotlib.ticker import PercentFormatter

    fp = FontProperties(family=["Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC"])
    font = FontProperties(fname=findfont(fp, fallback_to_default=False)).get_name()
    ink, grey, teal, red = "#17324D", "#53697D", "#00796F", "#BB492E"
    mpl.rcParams.update({"font.family": font, "font.size": 11, "text.color": ink,
                         "xtick.color": grey, "ytick.color": grey, "xtick.major.size": 0,
                         "ytick.major.size": 0, "axes.spines.top": False,
                         "axes.spines.left": False, "axes.spines.right": False,
                         "axes.edgecolor": "#D4E1EA"})
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    fig.subplots_adjust(left=.10, right=.96, top=.813, bottom=.122, hspace=.53)
    fig.text(.06, .944, "PI 06     /     训练和验证切换     ·     旧调度", fontsize=12, color=teal)
    fig.text(.06, .882, "训练超时集中在验证后的首批，同期首批验证也明显变慢",
             size=20, weight="bold")
    for i, (ax, name) in enumerate(zip(axes, ["下一批训练超时数  /  每批 32 条",
                                              "验证超时率", "验证每条轨迹的生成速率  /  token 每秒"])):
        ax.text(-.02, 1.09, name, fontsize=13, weight="bold", transform=ax.transAxes)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E1EAF1")
        ax.set(xlim=(-4, 104), xticks=first.index)
        if i == 0:
            bars = ax.bar(w.index, w.train_timeouts, width=5.3, color="#315F95")
            ax.bar_label(bars, padding=2)
            ax.text(0, .8, "起点", ha="center", color=grey, size=10)
            ax.set(ylim=(0, 16), yticks=[0, 4, 8, 12, 16])
        else:
            key = "rate" if i == 1 else "speed"
            for data, c, label in [(first, red, "固定前 32 题"), (rest, teal, "其余 168 题")]:
                ax.plot(data.index, data[key], lw=2.4, marker="o", ms=5.5, c=c, label=label)
            if i == 1:
                ax.legend(ncol=2, frameon=False, loc="lower right", bbox_to_anchor=(1, 1.01))
                ax.set(ylim=(0, 1))
                ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
            else:
                ax.set(ylim=(3, 8.5))
    axes[-1].set_xlabel("验证时的优化器步数", color=grey)
    fig.text(.06, .026, "Step 0 为训练前验证。速率按各子集观测生成 token 合计除以生成阶段总题时计算，含等待和超时当轮的可见部分。",
             fontsize=10.5, color=grey)
    fig.savefig(HERE / "switch.png", dpi=150)
    plt.close(fig)


def plot_legacy():
    """Show all completed validation steps of the stopped run, including 110."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    h = pd.read_csv(HERE / "old_validation.csv").set_index("step")
    assert h.index.tolist() == list(range(0, 111, 10))
    base = pd.read_csv(METRICS / "validation_steps.csv").set_index("step")
    pd.testing.assert_frame_equal(h.iloc[:-1], base[h.columns])
    assert (h.accuracy == h.correct / 200).all()
    fig, axs = plt.subplots(2, 2, figsize=(13, 8))
    fig.subplots_adjust(left=.08, right=.965, bottom=.14, top=.76, hspace=.59, wspace=.23)
    fig.text(.05, .94, "PI 06  /  旧作业最后一次完整验证     ·     200 题", fontsize=12, color="#00796F")
    fig.text(.05, .864, "Step 110 答对 54 题，79 题超时，最佳仍为起点", size=21, weight="bold")
    for ax, (key, label, fmt, limits, color) in zip(axs.flat, [
        ("accuracy", "严格正确率", ".1%", (.24, .46), "#315F95"),
        ("rounds_est", "每题工具轮数 · 估计", ".3f", (4.78, 5.5), "#00796F"),
        ("parallelism", "每题每轮工具数", ".3f", (2.09, 2.27), "#00796F"),
        ("mean_seconds", "每题耗时 · 秒", ".1f", (580, 660), "#315F95"),
    ]):
        y = h[key]
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E1EAF1")
        ax.axhline(y.iloc[0], color="#70879E", ls="--", lw=1)
        ax.plot(h.index, y, marker="o", ms=5, lw=2.5, color=color)
        ax.set(xticks=h.index, xlim=(-3, 113), ylim=limits)
        ax.tick_params(axis="x", labelsize=10)
        if key == "accuracy":
            ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.text(0, 1.12, label, transform=ax.transAxes, fontsize=13, weight="bold")
        ax.text(1, 1.12, f"{y.iloc[0]:{fmt}}  →  {y.iloc[-1]:{fmt}}", ha="right",
                transform=ax.transAxes, color=color, fontsize=13, weight="bold")
    fig.text(.05, .038, "虚线为 Step 0。每次 55 题用生成次数减一补估工具轮数。并行度只统计有记录且轮数大于零的 142–145 题。", color="#53697D")
    fig.savefig(HERE / "old_validation.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    data = summarize()
    if args.plot:
        plot(*data)
        plot_legacy()
