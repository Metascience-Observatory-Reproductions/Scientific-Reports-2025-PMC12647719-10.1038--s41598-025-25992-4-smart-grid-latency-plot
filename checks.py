"""Consistency checks for the smart-grid dataset values. Part A needs no random-number generator: it
uses only the published numbers (Table 2 and the plotted values read off the PDF). Part B uses the
regenerated columns of replay.py. Run:  python checks.py   (needs numpy and scipy)
"""

import csv
from pathlib import Path

import numpy as np
from scipy import stats

import replay    # runs the generating program (no comparison happens on import)

HERE = Path(__file__).resolve().parent
NAME = replay.NAME


def read(name):
    with open(HERE / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


table2 = {r["Attribute"]: r for r in read("table2.csv")}
dots = read(NAME + ".csv")
bars = read("figure_bars.csv")
lat = np.array([float(r["Latency"]) for r in dots])
x = np.array([float(r["x_pt"]) for r in dots])

print("=== Part A: published numbers only ===")

# 1. the plotted dots of Figure 5 reproduce the Latency row of Table 2
t = table2["Latency"]
dot_stats = {"Min": lat.min(), "Median": np.median(lat), "Max": lat.max(), "Mean": lat.mean(), "Std": lat.std(ddof=1)}
print("1. Figure 5 dots (read off the PDF) against the Latency row of Table 2:")
for q, v in dot_stats.items():
    print(f"   {q:6s} dots {v:10.4f}   Table 2 {float(t[q]):10.4f}   difference {v - float(t[q]):+.4f}")
print(f"   {len(lat)} dots; the largest difference is {max(abs(dot_stats[q] - float(t[q])) for q in dot_stats):.4f} ms")

# 2. x positions: equally spaced, one step per hour of the axis Jan 01 - Feb 12 (42 days = 1008 h)
step = np.diff(x)
ax = {r["kind"]: float(r["pt"]) for r in read("axes.csv") if r["figure"] == "Figure 5" and r["kind"].startswith("x_")}
box_w = ax["x_box_right"] - ax["x_box_left"]
print(f"2. Figure 5 x positions: {len(x)} dots, spacing {step.mean():.5f} pt (min {step.min():.5f}, max {step.max():.5f});")
print(f"   1008 spacings span {1008 * step.mean():.2f} pt; the plot box of the PDF is {box_w:.2f} pt wide (Jan 01 to Feb 12 = 1008 h);")
print(f"   first dot {x[0] - ax['x_box_left']:+.3f} pt from the left edge (Jan 01 00:00), last dot {ax['x_box_right'] - x[-1]:.2f} pt "
      f"= {(ax['x_box_right'] - x[-1]) / step.mean():.1f} h before the right edge (Feb 12 00:00).")
hours = np.arange(1000)
ts_min = np.datetime64("2023-01-01T00:00")
ts = ts_min + hours.astype("timedelta64[h]")
print(f"   1000 hourly timestamps run {ts[0]} to {ts[-1]}; Table 2 Min/Max Timestamp: {table2['Timestamp']['Min']} / {table2['Timestamp']['Max']}")
print(f"   median/mean {ts[0] + (ts[-1] - ts[0]) // 2}; Table 2: {table2['Timestamp']['Median']} / {table2['Timestamp']['Mean']}")
sd_h = hours.std(ddof=1)
print(f"   std of the hour index {sd_h:.4f} h = {int(sd_h)}:{int(sd_h % 1 * 60):02d}:{int(sd_h * 3600 % 60):02d}; Table 2 Std: {table2['Timestamp']['Std']}")

# 3. counts implied by Table 2 and the histogram
print("3. Counts implied by the printed values:")
for col, p in (("Is_Attack", 0.2020), ("Authentication_Failure", 0.1000)):
    k = round(float(table2[col]["Mean"]) * 1000)
    sd = np.sqrt(k / 1000 * (1 - k / 1000) * 1000 / 999)
    print(f"   {col}: mean {table2[col]['Mean']} of 1000 rows = {k} ones; implied std {sd:.4f}, Table 2 {table2[col]['Std']}")
f3 = [float(r["value"]) for r in bars if r["figure"] == "Figure 3"]
print(f"   Figure 3: {len(f3)} bars, heights read off the PDF sum to {sum(f3):.3f} (a histogram of 1000 rows)")

# 4. Figure 4 against the sentences about it
f4 = {r["label"]: float(r["value"]) for r in bars if r["figure"] == "Figure 4"}
order = sorted(f4, key=f4.get)
print("4. Figure 4 bar heights, lowest to highest: " + ", ".join(f"{k} {f4[k]:.2f}" for k in order))
print("   Discussion of observations: 'DoS, Data Injection, and Malware attacks appear to have higher average throughputs';")
print(f"   in Figure 4 DoS has the {'lowest' if order[0] == 'DoS' else 'not the lowest'} bar.")

# 5. structure of the Figure 5 series
ks = stats.kstest(lat, "uniform", args=(1, 499))
r1 = np.corrcoef(lat[:-1], lat[1:])[0, 1]
print("5. Figure 5 series (published dots only):")
print(f"   Kolmogorov-Smirnov test against uniform(1, 500): statistic {ks.statistic:.4f}, p = {ks.pvalue:.3f}")
print(f"   lag-1 autocorrelation {r1:+.4f} (n = 1000; |r| above {1.96 / np.sqrt(1000):.3f} would be significant at 5%)")
print(f"   dots above 450 ms: {(lat > 450).sum()} of 1000 (10% = 100 expected for a flat spread); "
      f"mean absolute change between neighbours {np.abs(np.diff(lat)).mean():.1f} ms (flat spread: 166.5)")
lo, hi = lat.min(), lat.max()
print(f"   values span {lo:.2f} to {hi:.2f} ms; the 10 equal 50-ms bins hold {np.histogram(lat, bins=np.arange(0, 501, 50))[0].tolist()}")

print()
print("=== Part B: regenerated columns (replay.py) ===")

# 6. stream map: re-derive every column from the raw 32-bit words of the stream and find where each one starts
rs = np.random.RandomState(42)
words = rs.randint(0, 2**32, 40000, dtype=np.uint32)
pos = 0


def mask_of(r):
    m = r
    for s in (1, 2, 4, 8, 16):
        m |= m >> s
    return m


def take_int(lo, hi, size):
    global pos
    r = hi - lo - 1
    m = mask_of(r)
    out = []
    while len(out) < size:
        v = int(words[pos]) & m
        pos += 1
        if v <= r:
            out.append(v + lo)
    return np.array(out)


def take_doubles(size):
    global pos
    a = (words[pos:pos + 2 * size:2] >> 5).astype(np.float64)
    b = (words[pos + 1:pos + 2 * size:2] >> 6).astype(np.float64)
    pos += 2 * size
    return (a * 67108864.0 + b) / 9007199254740992.0


layout = [("2000 draws not in Table 2", lambda: take_int(0, 256, 2000)),
          ("Port", lambda: take_int(20, 10000, 1000)),
          ("Protocol", lambda: take_int(0, 3, 1000)),
          ("Packet_Size", lambda: take_int(64, 1500, 1000)),
          ("Duration", lambda: 0.1 + 99.9 * take_doubles(1000)),
          ("Attack_Type", lambda: take_int(0, 5, 1000)),
          ("Is_Attack", lambda: (take_doubles(1000) >= 0.8).astype(int)),
          ("Packet_Loss", lambda: 5 * take_doubles(1000)),
          ("Latency", lambda: 1 + 499 * take_doubles(1000)),
          ("Throughput", lambda: 0.1 + 99.9 * take_doubles(1000)),
          ("Jitter", lambda: 0.1 + 49.9 * take_doubles(1000)),
          ("Authentication_Failure", lambda: (take_doubles(1000) >= 0.9).astype(int))]
cols = {"Port": replay.Port, "Protocol": replay.Protocol, "Packet_Size": replay.Packet_Size,
        "Duration": replay.Duration, "Attack_Type": replay.Attack_Type, "Is_Attack": replay.Is_Attack,
        "Packet_Loss": replay.Packet_Loss, "Latency": replay.Latency, "Throughput": replay.Throughput,
        "Jitter": replay.Jitter, "Authentication_Failure": replay.Authentication_Failure}
print("6. Stream map (32-bit words of np.random.RandomState(42); a double uses 2 words, a randint value 1 or more):")
for name, fn in layout:
    start = pos
    v = fn()
    same = "" if name not in cols else f"  same as replay.py: {np.allclose(v, cols[name], rtol=0, atol=1e-12)}"
    print(f"   {name:26s} words {start:6d} to {pos:6d}  (draw {start / 2:8.1f}){same}")

# 7. independence of the generated columns
names = [n for n in cols if n not in ("Protocol", "Attack_Type")]   # numeric columns only
M = np.array([cols[n] for n in names], dtype=float)
C = np.corrcoef(M)
np.fill_diagonal(C, 0)
i, j = np.unravel_index(np.abs(C).argmax(), C.shape)
print(f"7. Largest |correlation| between any two of the {len(names)} numeric regenerated columns ({len(names) * (len(names) - 1) // 2} pairs): "
      f"{abs(C[i, j]):.3f} ({names[i]} and {names[j]}); 5% threshold for one pair, n = 1000: {1.96 / np.sqrt(1000):.3f}")
ct = np.zeros((2, 5), int)
for a, b in zip(replay.Is_Attack, replay.Attack_Type):
    ct[a, b] += 1
chi = stats.chi2_contingency(ct)
print(f"   Is_Attack by Attack_Type ({', '.join(replay.ATTACKS)}), rows Is_Attack 0/1: {ct.tolist()}, chi-square p = {chi[1]:.3f}")
groups = [replay.Throughput[replay.Attack_Type == k] for k in range(5)]
print(f"   one-way ANOVA of the regenerated Throughput by Attack_Type: F = {stats.f_oneway(*groups).statistic:.2f}, p = {stats.f_oneway(*groups).pvalue:.3f}")
