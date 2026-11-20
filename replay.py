"""Regenerate the values of the SGIDD dataset columns that the paper plots or summarises, from one seeded
NumPy stream, and compare them with what the paper publishes. Needs only NumPy.

One program, seeded once, draws the columns in this order (np.random.seed(42), legacy RandomState):

    2000 draws (columns not in Table 2, probably Source_IP and Destination_IP; content unknown)
    Port, Protocol, Packet_Size, Duration, Attack_Type, Is_Attack,
    Packet_Loss, Latency, Throughput, Jitter, Authentication_Failure     (1000 rows each)

Compared with the published values:
  * Figure 5   the 1000 plotted dots (Latency, read off the y axis of the PDF, tolerance 0.005 ms)
  * Table 2    Min, Median, Max, Mean, Std of the nine numeric attributes, at the printed precision
  * Figure 3   the 15 bar heights of the Packet_Size histogram (bins of 100 bytes from 0 to 1500)
  * Figure 4   the 5 bar heights, mean Throughput by Attack_Type

Writes compare.csv (published, generated, diff) and exits non-zero unless every value is reproduced.
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NAME = "Scientific-Reports-2025-PMC12647719-10.1038--s41598-025-25992-4-smart-grid-latency-plot"
ATTACKS = ["Normal", "DoS", "Data Injection", "APT", "Malware"]    # Attack_Type = ATTACKS[randint(0, 5)]
DOT_TOL = 0.005      # ms: dots are read off the PDF to about 0.001 pt = 0.002 ms
BAR_TOL = 0.01       # axis units for the bar tops of Figures 3 and 4 (read to about 0.001 pt)

# ---- the generating program ------------------------------------------------------------
rs = np.random.RandomState(42)                  # np.random.seed(42)
n = 1000
rs.randint(0, 256, 2 * n)                       # 2000 draws used by columns not in Table 2 (stand-in, content unknown)
Port = rs.randint(20, 10000, n)
Protocol = rs.randint(0, 3, n)
Packet_Size = rs.randint(64, 1500, n)
Duration = rs.uniform(0.1, 100, n)
Attack_Type = rs.randint(0, 5, n)
Is_Attack = rs.choice([0, 1], n, p=[0.8, 0.2])
Packet_Loss = rs.uniform(0, 5, n)
Latency = rs.uniform(1, 500, n)
Throughput = rs.uniform(0.1, 100, n)
Jitter = rs.uniform(0.1, 50, n)
Authentication_Failure = rs.choice([0, 1], n, p=[0.9, 0.1])
# ----------------------------------------------------------------------------------------

COLUMNS = {"Port": Port, "Packet_Size": Packet_Size, "Duration": Duration, "Is_Attack": Is_Attack,
           "Packet_Loss": Packet_Loss, "Latency": Latency, "Throughput": Throughput, "Jitter": Jitter,
           "Authentication_Failure": Authentication_Failure}


def read(name):
    with open(HERE / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fmt(d):
    return "0" if d == 0 else f"{d:.2e}"


def main():
    out = []
    tally = {}

    def add(source, ident, quantity, published, generated, tol, ok):
        out.append({"source": source, "id": ident, "quantity": quantity, "published": repr(published),
                    "generated": repr(float(generated)), "diff": fmt(published - float(generated)),
                    "tolerance": repr(tol)})
        k = tally.setdefault(source, [0, 0])
        k[0] += bool(ok)
        k[1] += 1

    # Figure 5: dots in the order the PDF draws them = row order of the plotted data
    dots = read(NAME + ".csv")
    assert len(dots) == n
    for r, g in zip(dots, Latency):
        p = float(r["Latency"])
        add("Figure 5", r["dot"], "Latency (ms)", p, g, DOT_TOL, abs(p - g) <= DOT_TOL)

    # Table 2: every printed statistic must equal the generated one rounded to the printed digits
    for r in read("table2.csv"):
        col = COLUMNS.get(r["Attribute"])
        if col is None:
            continue
        stats = {"Min": col.min(), "Median": np.median(col), "Max": col.max(), "Mean": col.mean(),
                 "Std": col.std(ddof=1)}
        for q, g in stats.items():
            text = r[q]
            d = len(text.split(".")[1]) if "." in text else 0
            add("Table 2", r["Attribute"], q, float(text), g, 0.5 * 10 ** -d, f"{float(g):.{d}f}" == text)

    # Figure 3: histogram of Packet_Size, bins [0,100), [100,200), ... [1400,1500]
    counts, _ = np.histogram(Packet_Size, bins=np.arange(0, 1501, 100))
    for r in read("figure_bars.csv"):
        if r["figure"] == "Figure 3":
            g = counts[int(r["bar"]) - 1]
            p = float(r["value"])
            add("Figure 3", r["label"], "bin count", p, g, BAR_TOL, abs(p - g) <= BAR_TOL)

    # Figure 4: mean Throughput of each Attack_Type
    for r in read("figure_bars.csv"):
        if r["figure"] == "Figure 4":
            g = Throughput[Attack_Type == ATTACKS.index(r["label"])].mean()
            p = float(r["value"])
            add("Figure 4", r["label"], "mean Throughput", p, g, BAR_TOL, abs(p - g) <= BAR_TOL)

    with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)

    n_ok = sum(k[0] for k in tally.values())
    n_all = sum(k[1] for k in tally.values())
    parts = ", ".join(f"{s}: {k[0]} of {k[1]}" for s, k in tally.items())
    print(f"{n_ok} of {n_all} published values reproduced ({parts})")
    sys.exit(0 if n_ok == n_all else 1)


if __name__ == "__main__":
    main()
