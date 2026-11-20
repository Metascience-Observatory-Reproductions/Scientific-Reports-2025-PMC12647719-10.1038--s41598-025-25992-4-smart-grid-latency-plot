"""Read the plotted values of Figures 3, 4 and 5 out of the article PDF and convert them to axis units.

Needs PyMuPDF (`pip install pymupdf`) and the article PDF saved as
sources/10.1038--s41598-025-25992-4.pdf (open access, not redistributed with this repository).
Writes the CSV files that the other scripts of this repository read:

  axes.csv        the y-axis grid lines of each figure (PDF y coordinate in pt, tick value) and the left and right
                  edge of the plot box of Figure 5 (x axis: Jan 01 to Feb 12)
  Scientific-Reports-2025-PMC12647719-10.1038--s41598-025-25992-4-smart-grid-latency-plot.csv
                  one row per plotted dot of Figure 5, in the order the PDF draws them:
                  dot number, PDF x and y of the dot centre (pt) and the Latency read off the y axis (ms)
  figure_bars.csv one row per bar of Figures 3 and 4: bar edges (pt) and the bar height read off the y axis

How it works. Each dot of Figure 5 is a filled blue circle (four Bezier curves, 4.13 pt wide); its
centre is the centre of its bounding box. The y axis is calibrated from the horizontal grid lines,
each of which is paired with the tick value printed next to it (read off the figure: the labels are outlines, not text) (value = a + b * y_pt, least squares; the
largest residual is printed). The bars of Figures 3 and 4 are the rectangles of the filled bar
path; the bar height is the value of its top edge on the same calibration.

Run:  python extract_figure_points.py
"""

import csv
import re
import sys
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.1038--s41598-025-25992-4.pdf"
OUT = HERE / "Scientific-Reports-2025-PMC12647719-10.1038--s41598-025-25992-4-smart-grid-latency-plot.csv"
AXES = HERE / "axes.csv"
BARS = HERE / "figure_bars.csv"

DOT_FILL = (0.2, 0.6, 0.9)          # blue marker fill of Figure 5
DOT_SIZE = 4.13                     # marker width in pt
ATTACK_LABELS = ["APT", "Data Injection", "DoS", "Malware", "Normal"]   # x tick labels of Figure 4, left to right (read off the figure; drawn as outlines)


def drawings(page):
    return [d for d in page.get_drawings(extended=True) if d.get("type") not in ("clip", "group")]


def plot_box(drs):
    """The white plotting area: the second filled rectangle of the page (first is the page-wide white one)."""
    rects = [d["rect"] for d in drs if d["type"] == "f" and [it[0] for it in d["items"]] == ["re"]]
    return rects[1]


def grid_ys(drs, box):
    """y coordinates of the horizontal grid lines (grey stroke) spanning the whole plot box."""
    ys = set()
    for d in drs:
        if d["type"] == "s" and d.get("color") and abs(d["color"][0] - 0.87) < 0.01:
            for it in d["items"]:
                if it[0] == "l" and abs(it[1].y - it[2].y) < 1e-3 and abs(abs(it[2].x - it[1].x) - box.width) < 1:
                    ys.add(round(it[1].y, 4))
    return sorted(ys)


def calibrate(drs, box, ticks):
    """y axis: value = a + b * y_pt from the horizontal grid lines and the tick values read off the figure.

    The tick labels are drawn as outlines (not text), so their values are given here: `ticks` is the list
    of labels printed on the y axis from bottom to top; there is one grid line per tick."""
    ys = grid_ys(drs, box)[::-1]            # bottom (largest y_pt) first
    if len(ys) != len(ticks):
        sys.exit(f"{len(ys)} grid lines but {len(ticks)} tick values")
    b, a = np.polyfit(ys, ticks, 1)
    res = float(np.abs(a + b * np.array(ys) - np.array(ticks)).max())
    return ys, list(ticks), a, b, res


def calibrate_x(drs, box, ticks):
    """x axis of Figure 3 (bytes): vertical grid lines with the tick values 0, 500, 1000, 1500."""
    xs = set()
    for d in drs:
        if d["type"] == "s" and d.get("color") and abs(d["color"][0] - 0.87) < 0.01:
            for it in d["items"]:
                if it[0] == "l" and abs(it[1].x - it[2].x) < 1e-3 and abs(abs(it[2].y - it[1].y) - box.height) < 1:
                    xs.add(round(it[1].x, 4))
    xs = sorted(xs)
    if len(xs) != len(ticks):
        sys.exit(f"{len(xs)} vertical grid lines but {len(ticks)} tick values")
    b, a = np.polyfit(xs, ticks, 1)
    return a, b


def main():
    if not PDF.exists():
        sys.exit(f"missing {PDF}: save the open-access article PDF there first")
    doc = fitz.open(str(PDF))
    axes_rows, dot_rows, bar_rows = [], [], []

    # ---- Figure 5 (page 9): Latency over Time ----
    page = doc[8]
    drs = drawings(page)
    box = plot_box(drs)
    ys, labels, a, b, res = calibrate(drs, box, range(0, 501, 50))
    print(f"Figure 5: {len(ys)} y ticks, Latency = {a:.5f} + {b:.6f} * y_pt, largest tick residual {res:.2e}")
    for y, lab in zip(ys, labels):
        axes_rows.append({"figure": "Figure 5", "page": 9, "kind": "y_grid", "pt": f"{y:.4f}", "label": f"{lab:g}"})
    axes_rows.append({"figure": "Figure 5", "page": 9, "kind": "x_box_left", "pt": f"{box.x0:.4f}", "label": "Jan 01"})
    axes_rows.append({"figure": "Figure 5", "page": 9, "kind": "x_box_right", "pt": f"{box.x1:.4f}", "label": "Feb 12"})
    n = 0
    for d in drs:
        r = d["rect"]
        if (d["type"] == "f" and [it[0] for it in d["items"]] == ["c"] * 4 and d.get("fill")
                and all(abs(p - q) < 0.01 for p, q in zip(d["fill"], DOT_FILL)) and abs(r.width - DOT_SIZE) < 0.05):
            n += 1
            x, y = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
            dot_rows.append({"dot": n, "x_pt": f"{x:.4f}", "y_pt": f"{y:.4f}", "Latency": f"{a + b * y:.5f}"})
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dot_rows[0]))
        w.writeheader()
        w.writerows(dot_rows)
    print(f"wrote {OUT.name}: {n} dots")

    # ---- Figure 3 (page 7): histogram of Packet_Size ----
    page = doc[6]
    drs = drawings(page)
    box = plot_box(drs)
    ys, labels, a, b, res = calibrate(drs, box, range(0, 91, 10))
    ax_, bx_ = calibrate_x(drs, box, [0, 500, 1000, 1500])
    print(f"Figure 3: {len(ys)} y ticks, Frequency = {a:.5f} + {b:.6f} * y_pt, largest tick residual {res:.2e}")
    for y, lab in zip(ys, labels):
        axes_rows.append({"figure": "Figure 3", "page": 7, "kind": "y_grid", "pt": f"{y:.4f}", "label": f"{lab:g}"})
    rects = []
    for d in drs:
        if d["type"] == "f" and d.get("fill") and abs(d["fill"][0] - 0.52) < 0.01:
            run = []                      # a run of 'l' segments is one rectangle outline (neighbouring bars of equal height)
            for it in d["items"] + [("end",)]:
                if it[0] == "l":
                    run += [it[1], it[2]]
                    continue
                if run:
                    rects.append(fitz.Rect(min(p.x for p in run), min(p.y for p in run),
                                           max(p.x for p in run), max(p.y for p in run)))
                    run = []
                if it[0] == "re":
                    rects.append(it[1])
    rects.sort(key=lambda r: r.x0)
    bin_pt = 100 / bx_                    # width of a 100-byte bin in pt
    bars = []
    for r in rects:                       # a merged rectangle spans several bins of the same height
        for k in range(round(r.width / bin_pt)):
            bars.append(fitz.Rect(r.x0 + k * bin_pt, r.y0, r.x0 + (k + 1) * bin_pt, r.y1))
    for i, r in enumerate(bars, 1):
        bar_rows.append({"figure": "Figure 3", "bar": i, "label": f"{ax_ + bx_ * r.x0:.0f}-{ax_ + bx_ * r.x1:.0f} bytes",
                         "x0_pt": f"{r.x0:.4f}", "x1_pt": f"{r.x1:.4f}", "top_y_pt": f"{r.y0:.4f}",
                         "value": f"{a + b * r.y0:.5f}"})
    print(f"  {len(bars)} bars, x calibration: bytes = {ax_:.3f} + {bx_:.5f} * x_pt")

    # ---- Figure 4 (page 8): average Throughput by Attack_Type ----
    page = doc[7]
    drs = drawings(page)
    box = plot_box(drs)
    ys, labels, a, b, res = calibrate(drs, box, range(0, 61, 10))
    print(f"Figure 4: {len(ys)} y ticks, Throughput = {a:.5f} + {b:.6f} * y_pt, largest tick residual {res:.2e}")
    for y, lab in zip(ys, labels):
        axes_rows.append({"figure": "Figure 4", "page": 8, "kind": "y_grid", "pt": f"{y:.4f}", "label": f"{lab:g}"})
    bars = [it[1] for d in drs if d["type"] == "f" and d.get("fill") and abs(d["fill"][0] - 0.7) < 0.01
            for it in d["items"] if it[0] == "re"]
    bars.sort(key=lambda r: r.x0)
    for i, (r, lab) in enumerate(zip(bars, ATTACK_LABELS), 1):
        bar_rows.append({"figure": "Figure 4", "bar": i, "label": lab, "x0_pt": f"{r.x0:.4f}", "x1_pt": f"{r.x1:.4f}",
                         "top_y_pt": f"{r.y0:.4f}", "value": f"{a + b * r.y0:.5f}"})
    print(f"  {len(bars)} bars")

    with open(AXES, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(axes_rows[0]))
        w.writeheader()
        w.writerows(axes_rows)
    with open(BARS, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(bar_rows[0]))
        w.writeheader()
        w.writerows(bar_rows)
    print(f"wrote {AXES.name} and {BARS.name} ({len(bar_rows)} bars)")


if __name__ == "__main__":
    main()
