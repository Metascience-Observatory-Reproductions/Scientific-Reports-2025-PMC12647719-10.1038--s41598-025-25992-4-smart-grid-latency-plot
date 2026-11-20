"""Overlay the regenerated values on Figures 3, 4 and 5 of the article PDF.

For each figure: left, the figure as published; right, the same crop with
  - a red ring around every published point that replay.py reproduces (a dot of Figure 5; the centre of the
    top edge of a bar of Figures 3 and 4),
  - a black + at the generated value, at the point's own x position and the y position of the generated value,
  - a grey ring around every extracted point that is not reproduced (none at the moment),
  - a label with the stream positions and the recipe.

A point counts as reproduced when |published - generated| <= tolerance, both read from compare.csv.
Writes overlays/figure_3_overlay.png, figure_4_overlay.png, figure_5_overlay.png and a close-up of the first
dots of Figure 5. Needs PyMuPDF, NumPy and matplotlib. Run replay.py first: it writes compare.csv.
"""
import csv
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

HERE = Path(__file__).resolve().parent
NAME = "Scientific-Reports-2025-PMC12647719-10.1038--s41598-025-25992-4-smart-grid-latency-plot"
PDF = HERE / "sources" / "10.1038--s41598-025-25992-4.pdf"
OUT = HERE / "overlays"
ZOOM = 6          # render scale (pixels per pt)
RED = "#d62728"

FIGURES = {   # figure -> (page, crop (x0, y0, x1, y1) in pt, unit, label)
    "Figure 3": (7, (95, 45, 562, 390), "count",
                 "Packet_Size = randint(64, 1500)\n1000 values, bins of 100 bytes\nstream words 5031-6485"),
    "Figure 4": (8, (95, 45, 562, 395), "",
                 "mean Throughput of the rows with each Attack_Type\nThroughput = 0.1 + 99.9 u, draws 8048-9047\n"
                 "Attack_Type = randint(0, 5), draws 4243-5242 (words 8486-10095)"),
    "Figure 5": (9, (90, 28, 565, 372), "ms",
                 "draws 7048-8047 of np.random.seed(42)\nLatency = 1 + 499 u"),
}
TITLES = {"Figure 3": "bin heights", "Figure 4": "bar heights", "Figure 5": "dots"}
KIND = {"Figure 3": "bars", "Figure 4": "bars", "Figure 5": "dots"}


def render(page, clip):
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), clip=clip)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]


def read(name):
    with open(HERE / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def points():
    """Per figure: list of dicts with the PDF position of each published point and its generated value."""
    cmp_ = {}
    for r in read("compare.csv"):
        cmp_[(r["source"], r["id"])] = r
    axes = read("axes.csv")
    pts = {}
    for fig in FIGURES:
        g = [(float(r["pt"]), float(r["label"])) for r in axes if r["figure"] == fig and r["kind"] == "y_grid"]
        b, a = np.polyfit([p for p, _ in g], [v for _, v in g], 1)       # value = a + b * y_pt
        rows = []
        if fig == "Figure 5":
            for r in read(NAME + ".csv"):
                c = cmp_[(fig, r["dot"])]
                rows.append((float(r["x_pt"]), float(r["y_pt"]), c))
        else:
            for r in read("figure_bars.csv"):
                if r["figure"] == fig:
                    c = cmp_[(fig, r["label"])]
                    rows.append(((float(r["x0_pt"]) + float(r["x1_pt"])) / 2, float(r["top_y_pt"]), c))
        pts[fig] = [{"x": x, "y": y, "y_gen": (float(c["generated"]) - a) / b, "diff": float(c["diff"]),
                     "ok": abs(float(c["diff"])) <= float(c["tolerance"])} for x, y, c in rows]
    return pts


def panels(img, clip, size_hint):
    w_in = 7.5 * (clip.width / max(clip.width, clip.height)) + 0.5
    h_in = 7.5 * (clip.height / max(clip.width, clip.height)) + 0.9
    fig_, axes = plt.subplots(1, 2, figsize=(2 * w_in, h_in), dpi=size_hint)
    for ax in axes:
        ax.imshow(img, extent=[clip.x0, clip.x1, clip.y1, clip.y0], interpolation="lanczos")
        ax.set_xlim(clip.x0, clip.x1)
        ax.set_ylim(clip.y1, clip.y0)
        ax.axis("off")
    return fig_, axes


def mark(ax, pts, radius, plus_size):
    for p in pts:
        ax.add_patch(Circle((p["x"], p["y"]), radius, fill=False, ec=RED if p["ok"] else "0.55", lw=0.8 if p["ok"] else 0.7))
    ok = [p for p in pts if p["ok"]]
    ax.scatter([p["x"] for p in ok], [p["y_gen"] for p in ok], s=plus_size, marker="+", color="black", linewidths=0.7, zorder=5)


def legend(fig_, worst, unit, ncol=3):
    handles = [Line2D([], [], ls="", marker="o", mfc="none", mec=RED, label="published point, reproduced"),
               Line2D([], [], ls="", marker="+", color="black", label="generated value"),
               Line2D([], [], ls="", marker="o", mfc="none", mec="0.55", label="published point, not reproduced")]
    fig_.legend(handles=handles, loc="lower center", ncol=ncol, fontsize=8, frameon=False)
    fig_.text(0.5, 0.045, f"largest |published - generated| in this figure: {worst:.4f} {unit}".replace("  ", " "),
              ha="center", fontsize=7.5, color="0.3")
    fig_.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.1, wspace=0.03)


def main():
    OUT.mkdir(exist_ok=True)
    pts = points()
    doc = fitz.open(str(PDF))
    for fig, (pno, box, unit, label) in FIGURES.items():
        page = doc[pno - 1]
        clip = fitz.Rect(*box)
        img = render(page, clip)
        p = pts[fig]
        n_ok = sum(q["ok"] for q in p)
        fig_, axes = panels(img, clip, 108)
        axes[0].set_title(f"{fig} as published", fontsize=11)
        what = {"Figure 3": "bins", "Figure 4": "bars", "Figure 5": "dots"}[fig]
        axes[1].set_title(f"{fig}: {n_ok} of {len(p)} {what} reproduced by NumPy seed(42) draws", fontsize=11)
        ax = axes[1]
        if KIND[fig] == "dots":
            mark(ax, p, 3.2, 12)
            ax.annotate(label.replace("\n", "; "), (clip.x0 + 0.5 * clip.width, clip.y0 + 3), ha="center", va="top", fontsize=6.5, color=RED,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=RED, lw=0.5, alpha=0.95))
        else:
            mark(ax, p, 5.0, 40)
            ax.annotate(label, (clip.x0 + 0.5 * clip.width, clip.y0 + (8 if fig == "Figure 4" else 14)), ha="center",
                        va="top", fontsize=6.5, color=RED,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=RED, lw=0.5, alpha=0.95))
        legend(fig_, max(abs(q["diff"]) for q in p if q["ok"]), {"count": "(bin count)", "ms": "ms", "": "(Throughput units)"}[unit])
        fig_.savefig(OUT / f"{fig.lower().replace(' ', '_')}_overlay.png")
        plt.close(fig_)

        if fig == "Figure 5":      # close-up of the first dots, to show the crosses sit on the dots
            zc = fitz.Rect(100, 45, 180, 335)
            sub = [q for q in p if q["x"] < zc.x1 + 3]
            zimg = render(page, zc)
            fz, axz = plt.subplots(figsize=(4.2, 4.2 * zc.height / zc.width + 0.8), dpi=110)
            axz.imshow(zimg, extent=[zc.x0, zc.x1, zc.y1, zc.y0], interpolation="lanczos")
            mark(axz, sub, 3.2, 40)
            axz.set_xlim(zc.x0, zc.x1)
            axz.set_ylim(zc.y1, zc.y0)
            axz.axis("off")
            axz.set_title(f"Figure 5, first {len(sub)} dots (close-up)\nred ring = published dot, black + = 1 + 499 u (draws 7048-{7047 + len(sub)})", fontsize=7)
            fz.tight_layout()
            fz.savefig(OUT / "figure_5_zoom_first_dots.png")
            plt.close(fz)
    print("wrote", sorted(q.name for q in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
