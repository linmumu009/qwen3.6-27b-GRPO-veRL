"""Rebuild the GitHub figures from reviewed CSVs with Pillow and a CJK font."""
import csv
from functools import lru_cache
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "figures"
FONT = os.getenv("PI_FONT", "C:/Windows/Fonts/msyh.ttc")
BOLD = os.getenv("PI_BOLD", "C:/Windows/Fonts/msyhbd.ttc" if os.name == "nt" else FONT)
INK, HINT, GRID = "#152B41", "#53697C", "#DBE4EA"
GREEN, BLUE, AMBER = "#007569", "#455DB4", "#995305"
S, W = 2, 1280


@lru_cache(None)
def font(size, bold):
    return ImageFont.truetype(BOLD if bold else FONT, S * size)


class Chart:
    def __init__(self, height):
        self.image = Image.new("RGB", (S * W, S * height), "white")
        self.draw = ImageDraw.Draw(self.image)

    def text(self, x, y, text, color=HINT, size=19, anchor="lm", bold=False):
        self.draw.text((x*S, y*S), str(text), fill=color, font=font(size, bold), anchor=anchor)

    def line(self, points, color=GRID, width=1):
        self.draw.line([(x*S, y*S) for x, y in points], fill=color, width=width*S, joint="curve")

    def mark(self, x, y, color, diamond, r=5):
        if diamond:
            self.draw.polygon([(x*S, (y-r-1)*S), ((x+r+1)*S, y*S),
                               (x*S, (y+r+1)*S), ((x-r-1)*S, y*S)], fill=color)
        else:
            self.draw.ellipse(((x-r)*S, (y-r)*S, (x+r)*S, (y+r)*S), fill=color)

    def save(self, name):
        self.image.resize((W, self.image.height//S), Image.Resampling.LANCZOS).save(DEST / (name + ".png"))


def read(name):
    with (ROOT / "metrics" / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def comparison(rows, filename, metric, title, note, ticks, digits, unit=""):
    c = Chart(460)
    c.text(40, 37, title, INK, 28, bold=True)
    c.text(40, 78, note, size=18)
    left, right, top, bottom = 92, 1114, 120, 385
    def x(step):
        return left + step * (right - left) / 196

    def y(value):
        return bottom - (value - ticks[0]) * (bottom - top) / (ticks[-1] - ticks[0])

    for n in ticks:
        c.line([(left, y(n)), (right, y(n))])
        c.text(left - 17, y(n), f"{n:g}{unit}", anchor="rm")
    for step in (0, 30, 50, 80, 110, 140, 170, 196):
        c.text(x(step), bottom + 30, step, AMBER if step == 50 else HINT, 19, "mm", step == 50)
    c.text(1238, bottom+30, "更新步数", anchor="rm", size=17)
    for h in range(top, bottom, 12):
        c.line([(x(50), h), (x(50), h+6)], "#C49756", 2)
    c.text(1209, 76, "虚线为最佳 Step 50", AMBER, 17, "rm")
    values = {}
    for i, (group, color, label) in enumerate([("PI04", GREEN, "04 主验证"), ("PI01", BLUE, "01 原验证")]):
        lx = 862 + i * 193
        c.line([(lx, 37), (lx+40, 37)], color, 3)
        c.mark(lx+20, 37, color, i, 6)
        c.text(lx+51, 37, label, color, 21, bold=True)
        v = {int(r["step"]): float(r[metric]) for r in rows if r["dataset"] == group}
        assert list(v) == [*range(0, 191, 10), 196] and all(ticks[0] <= val <= ticks[-1] for val in v.values())
        values[group] = v
        pts = [(x(step), y(val)) for step, val in v.items()]
        c.line(pts, color, 3)
        for step, value in v.items():
            c.mark(x(step), y(value), color, i, 7 if step in (50, 196) else 5)
    for step in (50, 196):
        for group, color in [("PI04", GREEN), ("PI01", BLUE)]:
            val = values[group][step]
            upper = val == max(v[step] for v in values.values())
            gap = abs(y(values["PI04"][step]) - y(values["PI01"][step]))
            if step == 50:
                xx, yy = x(step)+10, y(val)+(-25 if upper else 25)
            else:
                xx = x(step)+17
                yy = y(val) + (-1 if upper else 1) * max(0, (34-gap)/2)
            c.text(xx, yy, f"{val:.{digits}f}{unit}", color, 22, bold=True)
    c.save(filename)


def training(rows):
    c = Chart(832)
    c.text(40, 38, "训练过程  /  200 个采样批次", INK, 28, bold=True)
    c.text(40, 79, "每点代表一个实际更新批次。空缺表示跳过更新或该项未记录。橙色竖线标记第 51 批完成的 Step 50。", size=18)
    for i, (metric, title, ticks, color) in enumerate([
            ("actor_pg_loss", "策略损失", [-0.5, -0.25, 0, 0.25, 0.5], BLUE),
            ("actor_kl_loss", "KL 损失", [0, 0.05, 0.1, 0.15], GREEN),
            ("actor_grad_norm", "梯度范数", [0, 5, 10, 15], BLUE)]):
        top = 151 + i*226
        bottom = top+153
        def x(b):
            return 104 + (b-1)*1118/199

        def y(v):
            return bottom - (v-ticks[0])*153/(ticks[-1]-ticks[0])

        c.text(40, top-31, title, INK, 20, bold=True)
        for t in ticks:
            c.line([(104, y(t)), (1222, y(t))], GRID if t else "#A6B8C2")
            c.text(86, y(t), f"{t:g}", size=16, anchor="rm")
        for h in range(top, bottom, 10):
            c.line([(x(51), h), (x(51), h+5)], "#C49756", 2)
        last, n = None, 0
        for row in rows:
            if row["skipped"] == "1" or not row[metric]:
                last = None
                continue
            p = (x(int(row["batch"])), y(float(row[metric])))
            if last:
                c.line([last, p], color, 2)
            c.mark(*p, color, False, 2)
            n += 1
            last = p
        c.text(1222, top-31, f"{metric}    ·    {n} 批", HINT, 17, "rm")
    for b in (1, 25, 50, 75, 100, 125, 150, 175, 200):
        c.text(x(b), bottom+34, b, anchor="mm", size=18)
    c.save("training")


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    v = read("validation_steps")
    comparison(v, "accuracy", "accuracy_pct", "严格正确率", "每套固定 200 题，超时与未判定均计入分母。",
               [0, 20, 40, 60, 80, 100], 1, "%")
    comparison(v, "rounds", "mean_rounds", "每题平均工具轮数", "同轮并行调用多个工具算一轮，含零调用及超时题。",
               [1.8, 2.2, 2.6, 3, 3.4], 2)
    comparison(v, "parallel", "calls_per_round", "每题每轮平均工具调用数", "逐题计算调用数与工具轮数之比，仅对使用过工具的题取平均。",
               [1.2, 1.5, 1.8, 2.1, 2.4], 2)
    comparison(v, "seconds", "mean_seconds", "每题平均推理耗时（秒）", "按单条轨迹执行时间取平均，包含达到 900 秒上限的题。",
               [0, 100, 200, 300, 400, 500], 1)
    training(read("training_batches"))
