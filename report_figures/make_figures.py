"""make_figures.py - the report's charts, made from the files the programs wrote.  Nothing here trains or estimates anything: every number comes from a result file.

    python make_figures.py --max15 <results folder of the 15 % run> --max26 <results folder of the 26 % run> --diag <folder with the lidar_*_diagnostic.txt files> --out <folder>

The charts compare TWO Filter test runs on the same dataset with the same settings except the maximum error: the report's runs used 15 % and 26 %, and the charts are labelled that way.

  --max15 / --max26   a "Filter Test" results folder (it holds pictures.csv, summary.json, rounds.csv)
  --diag              the LiDAR network diagnostics the Trainer writes (lidar_k_..., lidar_t_..., lidar_s_...); optional
  --out               where the PNG charts, the CSV tables and facts.json go

Needs: numpy, pandas, matplotlib (scipy is used for the rank correlations when it is there).
"""
import argparse
import glob
import json
import os
import re
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from scipy.stats import spearmanr
except ImportError:                                              # the rank correlation is then done by ranking by hand
    spearmanr = None

# colours: two categorical hues that stay apart for colour-blind readers (checked with the dataviz validator), plus a green for a third group and a neutral grey for reference lines
BLUE, ORANGE, GREEN, GREY, INK = "#0072B2", "#D55E00", "#009E73", "#6B7280", "#1F2937"
def pct(x):
    """A fraction as per cent; empty when there is none (the spread between networks needs at least two repeats of each kind)."""
    return np.nan if x is None else 100 * x


def day_number(name):
    """The day of December in a recording's name (YYYYMMDD_HHMMSS); empty for any other name (the made-up recordings are called made_up_01 ...)."""
    return int(name[6:8]) if len(name) >= 8 and name[:8].isdigit() else ""


def day_text(prefix):
    """The label above a group of recordings that share the first 8 characters of their names."""
    return f"Dec {int(prefix[6:])}" if len(prefix) == 8 and prefix.isdigit() else prefix


plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#9CA3AF", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#E5E7EB",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False,
})
W = 6.5                                                          # inches: a page's text width


def rank_corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    if spearmanr is not None:
        return float(spearmanr(a[ok], b[ok])[0])
    ra, rb = pd.Series(a[ok]).rank().to_numpy(), pd.Series(b[ok]).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def load_run(folder):
    pic = pd.read_csv(os.path.join(folder, "pictures.csv"))
    with open(os.path.join(folder, "summary.json"), encoding="utf-8") as f:
        summ = json.load(f)
    return pic, summ


def save(fig, out, name):
    path = os.path.join(out, name)
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


# ------------------------------------------------------------------------------------------------------------ the filter test charts
def fig_error_distribution(g15, s15, s26, out):
    e = g15.error_round1_percent.to_numpy()
    fig, ax = plt.subplots(figsize=(W, 3.0))
    ax.hist(np.clip(e, 0, 80), bins=np.arange(0, 81, 1), color="#9CA3AF", edgecolor="white", linewidth=0.3)
    ymax = ax.get_ylim()[1]
    med = float(np.median(e))
    ax.axvline(med, color=GREY, lw=1.0, ls="--")
    for x, col, name in ((15, ORANGE, "15 %"), (26, BLUE, "26 %")):
        ax.axvline(x, color=col, lw=1.6)
        ax.text(x, ymax * 1.01, name, color=col, fontsize=8, ha="center", va="bottom")
    notes = [(ORANGE, f"15 % cut-off: {100.0 * (e <= 15).mean():.1f} % of the pictures are at or under it"),
             (BLUE, f"26 % cut-off: {100.0 * (e <= 26).mean():.1f} % of the pictures are at or under it"),
             (GREY, f"median picture error: {med:.1f} %")]
    for k, (col, t) in enumerate(notes):
        ax.text(34, ymax * (0.80 - 0.10 * k), t, color=col, fontsize=8, va="center")
    ax.set_xlim(0, 80)
    ax.set_xlabel("A picture's own error (median over its LiDAR dots, %), round 1; pictures over 80 % are put in the last bar")
    ax.set_ylabel("Pictures")
    ax.set_title(f"How wrong the networks are on each picture they never saw ({len(e):,} pictures)", loc="left", fontsize=10, pad=14)
    save(fig, out, "fig1_error_distribution.png")


def fig_threshold_curve(g15, s15, s26, r15, r26, out):
    e = np.sort(g15.error_round1_percent.to_numpy())
    xs = np.arange(0, 81, 0.5)
    share = np.searchsorted(e, xs, side="right") / len(e) * 100.0
    fig, ax = plt.subplots(figsize=(W, 3.1))
    ax.plot(xs, share, color=INK, lw=1.6)
    for x, col, name, row in ((15, ORANGE, "15 %", r15.iloc[0]), (26, BLUE, "26 %", r26.iloc[0])):
        y = 100.0 * row["good_share_percent"] / 100.0
        ax.plot([x], [y], "o", color=col, ms=7, mec="white", mew=1.2, zorder=5)
        ax.plot([x, x], [0, y], color=col, lw=1, ls=":")
        ax.annotate(f"{name}: {int(row['good']):,} of {int(row['graded']):,} pictures\n({y:.1f} % are good after round 1)", (x, y), xytext=(x + (11 if x == 15 else 5), y - (20 if x == 15 else 30)),
                    color=col, fontsize=8, arrowprops=dict(arrowstyle="-", color=col, lw=0.8))
    ax.set_xlim(0, 80)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Maximum error allowed for a picture to count as good (%)")
    ax.set_ylabel("Share of the pictures that are good (%)")
    ax.set_title("What each cut-off keeps (round 1 grades, the same in both runs)", loc="left", fontsize=10)
    save(fig, out, "fig2_good_share_vs_cutoff.png")


def fig_recordings(s15, s26, out):
    a = pd.DataFrame(s15["easier"]["recordings"]).set_index("recording")
    b = pd.DataFrame(s26["easier"]["recordings"]).set_index("recording")
    names = sorted(a.index)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(W, 3.4))
    ax.vlines(x, a.loc[names, "good_share"] * 100, b.loc[names, "good_share"] * 100, color="#D1D5DB", lw=1.4, zorder=1)
    ax.plot(x, b.loc[names, "good_share"] * 100, "o", color=BLUE, ms=4.2, label="26 % cut-off", zorder=3)
    ax.plot(x, a.loc[names, "good_share"] * 100, "o", color=ORANGE, ms=4.2, label="15 % cut-off", zorder=3)
    days = [n[:8] for n in names]
    for i in range(1, len(names)):
        if days[i] != days[i - 1]:
            ax.axvline(i - 0.5, color=GREY, lw=0.8, ls="--")
    for d in sorted(set(days)):
        idx = [i for i, v in enumerate(days) if v == d]
        ax.text(np.mean(idx), 103, day_text(d), ha="center", fontsize=8, color=GREY)
    ax.set_xticks([])
    ax.set_xlabel(f"The {len(names)} graded recordings, in the order they were recorded")
    ax.set_ylabel("Share of the recording's pictures that are good (%)")
    ax.set_ylim(0, 108)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, fontsize=8, handletextpad=0.2, columnspacing=1.5)
    ax.set_title("Some recordings are mostly good, a few almost never are", loc="left", fontsize=10, pad=6)
    save(fig, out, "fig3_good_share_per_recording.png")


def fig_ab_test(s15, s26, out):
    A, B15, B26 = s15["check"]["A"], s15["check"]["B"], s26["check"]["B"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(W, 3.1), gridspec_kw={"width_ratios": [1.0, 1.25]})
    groups = [("Random\npictures", A, GREY), ("Good at\n15 %", B15, ORANGE), ("Good at\n26 %", B26, BLUE)]
    for i, (lab, d, col) in enumerate(groups):
        v = np.array(d["median_rel"]) * 100
        ax.plot(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, "o", color=col, ms=6, mec="white", mew=1.0)
        ax.hlines(v.mean(), i - 0.25, i + 0.25, color=col, lw=2)
        ax.text(i, v.max() + 0.22, f"{v.mean():.1f}", ha="center", fontsize=8, color=col)
    ax.set_xticks(range(3))
    ax.set_xticklabels([g[0] for g in groups])
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(13.8, 17.2)
    ax.set_ylabel("Median error at the LiDAR dots (%)")
    ax.set_title("Each dot is one network;\nthe bar is the mean of three", loc="left", fontsize=9)
    labels = ["0 to 3 m", "3 to 6 m", "6 to 12 m"]
    xs = np.arange(3)
    for k, (lab, d, col) in enumerate(groups):
        vals = [np.nan if v is None else 100 * v for v in d["bands"][:3]]      # a band with no pictures has no value
        bx.bar(xs + (k - 1) * 0.26, vals, 0.24, color=col, label=lab.replace("\n", " "))
        for xx, vv in zip(xs + (k - 1) * 0.26, vals):
            bx.text(xx, vv + 0.4, f"{vv:.1f}", ha="center", fontsize=7, color=INK)
    bx.set_xticks(xs)
    bx.set_xticklabels(labels)
    bx.set_ylabel("Median error (%)")
    bx.set_ylim(0, 34)
    bx.legend(loc="upper left", fontsize=7.5)
    bx.set_title("By how far the dots are\n(test group: 12 recordings, 24,012 pictures)", loc="left", fontsize=9)
    fig.suptitle("Does training on the good pictures help? Scored on recordings no network saw", x=0.01, ha="left", fontsize=10, y=1.12)
    save(fig, out, "fig4_random_vs_filtered.png")


def fig_rounds(r15, r26, out):
    fig, ax = plt.subplots(figsize=(W * 0.72, 3.1))
    width = 0.34
    for k, (name, r, col) in enumerate((("15 % cut-off", r15, ORANGE), ("26 % cut-off", r26, BLUE))):
        vals = r["good_share_percent"].to_numpy()
        xs = np.arange(len(vals)) + (k - 0.5) * width
        ax.bar(xs, vals, width * 0.92, color=col, label=name)
        for xx, vv, (_, row) in zip(xs, vals, r.iterrows()):
            note = "" if pd.isna(row["changed_percent"]) else f"\n{row['changed_percent']:.0f} % changed"
            ax.text(xx, vv + 1.5, f"{vv:.1f} %{note}", ha="center", fontsize=7.5, color=col)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Round 1", "Round 2"])
    ax.set_ylim(0, 112)
    ax.set_ylabel("Share of the pictures that are good (%)")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("The good set after each round", loc="left", fontsize=10)
    ax.text(0.0, -0.2, "changed = the share of the good set that differs from the round before", transform=ax.transAxes, fontsize=7.5, color=GREY)
    save(fig, out, "fig5_rounds.png")


def fig_easy(g15, g26, s15, s26, out):
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.0), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.55})
    ax = axes[0]
    feats = [("sharpness", "Picture sharpness"), ("dots", "Dots in the picture"), ("distance_m", "Distance of the dots")]
    for k, (name, g, col) in enumerate((("15 % run", g15, ORANGE), ("26 % run", g26, BLUE))):
        vals = [rank_corr(g.error_round2_percent, g[c]) for c, _ in feats]
        ys = np.arange(len(feats)) + (-0.2 if k == 0 else 0.2)
        ax.barh(ys, vals, 0.36, color=col, label=name)
        for yy, vv in zip(ys, vals):
            ax.text(vv + (0.015 if vv >= 0 else -0.015), yy, f"{vv:+.2f}", va="center", ha="left" if vv >= 0 else "right", fontsize=8, color=col)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels([f[1] for f in feats])
    ax.invert_yaxis()
    ax.set_xlim(-0.35, 0.5)
    ax.set_xlabel("Rank correlation with the picture's error\n(0 = unrelated)")
    ax.legend(loc="lower right", fontsize=7.5)
    ax.set_title("What goes with a picture's error", loc="left", fontsize=9)
    bx = axes[1]
    rows = {r["what"]: r for r in s15["easier"]["rows"]}
    dist = rows["distance of the dots (m, median)"]
    shares = s15["easier"]["band_shares"]
    labels = ["0 to 3 m", "3 to 6 m", "6 to 12 m"]
    xs = np.arange(3)
    bx.bar(xs - 0.18, [100 * v for v in shares["all"][:3]], 0.34, color="#9CA3AF", label="All graded pictures")
    bx.bar(xs + 0.18, [100 * v for v in shares["good"][:3]], 0.34, color=ORANGE, label="Good at 15 %")
    for xx, vv in zip(xs - 0.18, shares["all"][:3]):
        bx.text(xx, 100 * vv + 1.5, f"{100 * vv:.0f}" if vv >= 0.005 else f"{100 * vv:.1f}", ha="center", fontsize=7.5)
    for xx, vv in zip(xs + 0.18, shares["good"][:3]):
        bx.text(xx, 100 * vv + 1.5, f"{100 * vv:.0f}" if vv >= 0.005 else f"{100 * vv:.1f}", ha="center", fontsize=7.5, color=ORANGE)
    bx.set_xticks(xs)
    bx.set_xticklabels(labels)
    bx.set_ylim(0, 132)
    bx.set_yticks([0, 20, 40, 60, 80, 100])
    bx.set_ylabel("Share of the pictures (%)")
    bx.legend(loc="upper right", fontsize=7.5)
    bx.set_title("Is the good set just the near pictures?", loc="left", fontsize=8.5)
    save(fig, out, "fig6_good_vs_not_good.png")


def fig_data(g15, s15, out):
    rec = g15.groupby("recording").agg(pictures=("id", "count"), role=("role", "first"), fold=("fold", "first")).reset_index().sort_values("recording")
    x = np.arange(len(rec))
    fig, ax = plt.subplots(figsize=(W, 3.1))
    colors = np.where(rec.role == "test", GREEN, BLUE)
    ax.bar(x, rec.pictures, 0.8, color=colors)
    days = rec.recording.str[:8].tolist()
    for i in range(1, len(rec)):
        if days[i] != days[i - 1]:
            ax.axvline(i - 0.5, ymax=0.72, color=GREY, lw=0.8, ls="--")
    ticks, labels = [], []
    for d in sorted(set(days)):
        idx = [i for i, v in enumerate(days) if v == d]
        ticks.append(np.mean(idx))
        labels.append(f"{day_text(d)}\n{len(idx)} recordings\n{int(rec.pictures.iloc[idx].sum()):,} pictures")
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=7)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, rec.pictures.max() * 1.3)
    ax.set_xlabel(f"The {len(rec)} recordings, in the order they were recorded", labelpad=6)
    ax.set_ylabel("Pictures in the recording")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="Graded by the folds (62 recordings)"), Patch(color=GREEN, label="Test group, never trained on or filtered with (12 recordings)")], loc="upper right", fontsize=7.5)
    ax.set_title(f"The data the filter test used: {int(rec.pictures.sum()):,} pictures", loc="left", fontsize=10)
    save(fig, out, "fig7_data_per_recording.png")


# ------------------------------------------------------------------------------------------------------------ the network charts (from the Trainer's diagnostics)
def parse_diag(path):
    """One Trainer diagnostic (lidar_*_diagnostic.txt) -> the numbers the charts need."""
    txt = open(path, encoding="utf-8").read()
    out = {"file": os.path.basename(path)}

    def grab(pat, conv=str, group=1, flags=re.M):
        m = re.search(pat, txt, flags)
        return conv(m.group(group)) if m else None

    out["trainer"] = grab(r"^Trainer:\s+(.+?)\s*$")
    m = re.search(r"^network:\s+(\w+) \((\w)\), ([\d,]+) parameters", txt, re.M)
    if m:
        out.update(kind=m.group(1), letter=m.group(2), params=int(m.group(3).replace(",", "")))
    m = re.search(r"^epochs:\s+(\d+) run of (\d+), best epoch (\d+)", txt, re.M)
    if m:
        out.update(epochs_run=int(m.group(1)), epochs_planned=int(m.group(2)), best_epoch=int(m.group(3)))
    m = re.search(r"^frames:\s+([\d,]+) training, ([\d,]+) held out", txt, re.M)
    if m:
        out.update(train_frames=int(m.group(1).replace(",", "")), held_frames=int(m.group(2).replace(",", "")))
    out["split"] = grab(r"^split:\s+(.+?)\s*$")
    m = re.search(r"held-out median error ([\d.]+) % \((\d+) % of dots within 20 %\), bias ([-\d.]+) %; training frames ([\d.]+) %", txt)
    if m:
        out.update(held_out=float(m.group(1)), within20=int(m.group(2)), bias=float(m.group(3)), training=float(m.group(4)))
    m = re.search(r"a rule that knows only the picture row: ([\d.]+) %; one constant answer: ([\d.]+) %", txt)
    if m:
        out.update(row_only=float(m.group(1)), constant=float(m.group(2)))
    m = re.search(r"with a scale fix: whole set ([\d.]+) %, per recording ([\d.]+) %, per frame ([\d.]+) %", txt)
    if m:
        out.update(fix_set=float(m.group(1)), fix_recording=float(m.group(2)), fix_frame=float(m.group(3)))
    m = re.search(r"slope of ln\(answer\) on ln\(truth\): held-out ([\d.]+), training ([\d.]+)", txt)
    if m:
        out.update(slope_held=float(m.group(1)), slope_train=float(m.group(2)))
    sect = re.search(r"== error by labelled distance ==\s+held-out:\n(.*?)\n\s+training frames:", txt, re.S)
    bands = {}
    if sect:
        for line in sect.group(1).splitlines():
            m = re.match(r"\s+(\d+-\d+ m|\d+ m or more)\s+([\d,]+)\s+([\d.]+) %\s+([\d.]+) %\s+(-?[\d.]+) %\s+(\d+) %", line)
            if m:
                bands[m.group(1)] = dict(dots=int(m.group(2).replace(",", "")), share=float(m.group(3)), median=float(m.group(4)), bias=float(m.group(5)), within20=int(m.group(6)))
    out["bands"] = bands
    sect = re.search(r"== epochs ==(.*?)== overall ==", txt, re.S)
    curve = []
    if sect:
        for m in re.finditer(r"^\s+(\d+)\s+([\d.]+)\s+([\d.]+) %\s+([\d.]+) %\s+([-+][\d.]+)", sect.group(1), re.M):
            curve.append((int(m.group(1)), float(m.group(3)), float(m.group(4))))
    out["curve"] = curve
    return out


def net_label(d):
    return f"{d['kind']}, {d['epochs_run']} epochs\n{d['params']:,} parameters"


def fig_networks(diags, out):
    order = sorted([d for d in diags if d.get("bands")], key=lambda d: (d["params"], d["epochs_run"]))
    if not order:
        return
    bands = ["0-2 m", "2-5 m", "5-10 m"]
    cols = [BLUE, GREEN, ORANGE]
    fig, ax = plt.subplots(figsize=(W, 3.5))
    xs = np.arange(len(order))
    for k, b in enumerate(bands):
        vals = [d["bands"].get(b, {}).get("median", np.nan) for d in order]
        ax.bar(xs + (k - 1) * 0.26, vals, 0.24, color=cols[k], label=b.replace("-", " to "))
        for xx, vv in zip(xs + (k - 1) * 0.26, vals):
            if not np.isnan(vv):
                ax.text(xx, vv + 0.4, f"{vv:.1f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks(xs)
    ax.set_xticklabels([net_label(d) + f"\nall dots: {d['held_out']:.1f} %" for d in order], fontsize=7.5)
    ax.set_ylabel("Median error at held-out LiDAR dots (%)")
    ax.set_ylim(0, 36)
    ax.legend(title="Dot's distance", loc="upper right", ncol=3, fontsize=7.5, title_fontsize=7.5)
    ax.set_title("Error grows with distance for every network (the Small one was scored on a different split)", loc="left", fontsize=9.5)
    save(fig, out, "fig8_error_by_distance.png")


def fig_curves(diags, out):
    pick = [d for d in diags if d.get("curve") and d["epochs_run"] in (40, 1000)]
    pick.sort(key=lambda d: d["epochs_run"])
    if not pick:
        return
    fig, axes = plt.subplots(1, len(pick), figsize=(W, 3.0), squeeze=False)
    for ax, d in zip(axes[0], pick):
        e = [c[0] for c in d["curve"]]
        ax.plot(e, [c[1] for c in d["curve"]], color=ORANGE, lw=1.4, label="Held-out frames")
        ax.plot(e, [c[2] for c in d["curve"]], color=BLUE, lw=1.4, label="Training frames")
        ymax = max(max(c[1], c[2]) for c in d["curve"][3:]) if len(d["curve"]) > 6 else 30
        ax.set_ylim(0, min(ymax * 1.15, 45))
        ax.axvline(d["best_epoch"], color=GREY, lw=0.9, ls=":")
        ax.text(d["best_epoch"], ax.get_ylim()[1] * 0.97, f" best epoch {d['best_epoch']}", fontsize=7.5, color=GREY, va="top")
        gap = d["curve"][-1][1] - d["curve"][-1][2]
        ax.text(0.97, 0.10, f"held-out minus training\nat the end: {gap:.1f} points", transform=ax.transAxes, ha="right", fontsize=7.5)
        shown = "" if len(d["curve"]) >= d["epochs_run"] else " (every 30th shown)"
        ax.set_title(f"{d['kind']}, {d['epochs_run']} epochs{shown}", loc="left", fontsize=9)
        ax.set_xlabel("Epoch")
    axes[0][0].set_ylabel("Median error (%)")
    axes[0][0].legend(fontsize=7.5, loc="lower left", bbox_to_anchor=(0.0, 0.22))
    save(fig, out, "fig9_training_curves.png")



# ------------------------------------------------------------------------------------------------------------ the numbers behind every chart, as plain CSV files (MATLAB: readtable / readmatrix)
def write_csv(df, folder, name):
    """One table -> <folder>/<name>.csv: comma separated, one header line of plain names (letters, digits, underscore: a valid MATLAB variable name), empty = no value, no index column."""
    path = os.path.join(folder, name + ".csv")
    df.to_csv(path, index=False, float_format="%.6g", lineterminator="\n")
    with open(path, encoding="utf-8") as f:                      # MATLAB reads Inf, not inf
        text = f.read()
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(re.sub(r"(?<![A-Za-z])inf(?![A-Za-z])", "Inf", text))
    print("wrote", path, f"({len(df)} rows)")
    return path


def band_edges(label):
    m = re.match(r"(\d+)-(\d+) m", label)
    return (float(m.group(1)), float(m.group(2))) if m else (float(re.match(r"(\d+)", label).group(1)), float("inf"))


def export_tables(out, pic15, pic26, g15, g26, s15, s26, r15, r26, diags):
    data = os.path.join(out, "data")
    os.makedirs(data, exist_ok=True)
    # fig 1: how many pictures at each error (round 1, graded pictures; the same in both runs)
    e = g15.error_round1_percent.to_numpy()
    edges = np.append(np.arange(0, 101, 1.0), np.inf)
    counts, _ = np.histogram(e, bins=edges)
    write_csv(pd.DataFrame({"bin_low_percent": edges[:-1], "bin_high_percent": edges[1:], "pictures": counts,
                            "share_percent": 100.0 * counts / len(e), "cumulative_share_percent": 100.0 * np.cumsum(counts) / len(e)}), data, "fig1_error_histogram")
    # fig 2: the share of pictures that are good for each maximum error (round 1)
    xs = np.arange(0, 100.5, 0.5)
    es = np.sort(e)
    n_ok = np.searchsorted(es, xs, side="right")
    write_csv(pd.DataFrame({"max_error_percent": xs, "good_pictures": n_ok, "good_share_percent": 100.0 * n_ok / len(es)}), data, "fig2_good_share_vs_max_error")
    # fig 3: the good share of every graded recording, after the last round (the good sets)
    a = pd.DataFrame(s15["easier"]["recordings"]).set_index("recording")
    b = pd.DataFrame(s26["easier"]["recordings"]).set_index("recording")
    names = sorted(a.index)
    write_csv(pd.DataFrame({"order": np.arange(1, len(names) + 1), "recording": names, "december_day": [day_number(n) for n in names],
                            "pictures": a.loc[names, "graded"].to_numpy(), "good_15": a.loc[names, "good"].to_numpy(), "good_share_15_percent": 100.0 * a.loc[names, "good_share"].to_numpy(),
                            "good_26": b.loc[names, "good"].to_numpy(), "good_share_26_percent": 100.0 * b.loc[names, "good_share"].to_numpy()}), data, "fig3_good_share_per_recording")
    # fig 4: the check on the test group: each network, and the error by distance
    rows, drows = [], []
    for cut, summ in ((15, s15), (26, s26)):
        for grp, key in (("random_pictures", "A"), ("good_pictures", "B")):
            c = summ["check"][key]
            for i in range(len(c["median_rel"])):
                rows.append(dict(run_max_error_percent=cut, group=grp, network=i + 1, median_error_percent=100 * c["median_rel"][i], within_20_percent=100 * c["within_20"][i],
                                 picture_median_error_percent=100 * c["picture_median"][i], picture_mean_error_percent=100 * c["picture_mean"][i],
                                 pictures_at_or_under_max_error_percent=100 * c["share_ok"][i], best_epoch=c["best_epoch"][i], training_pictures=c["train_pictures"][i], test_pictures=c["graded"][i]))
    write_csv(pd.DataFrame(rows), data, "fig4_check_networks")
    for grp, c in (("random_pictures", s15["check"]["A"]), ("good_pictures_15", s15["check"]["B"]), ("good_pictures_26", s26["check"]["B"])):
        for lo, hi, v in zip((0, 3, 6), (3, 6, 12), c["bands"][:3]):
            drows.append(dict(group=grp, band_low_m=lo, band_high_m=hi, median_error_percent=np.nan if v is None else 100 * v))
    write_csv(pd.DataFrame(drows), data, "fig4_check_by_distance")
    srows = []
    for cut, summ in ((15, s15), (26, s26)):
        ck = summ["check"]
        srows.append(dict(run_max_error_percent=cut, random_mean_median_error_percent=100 * ck["A"]["mean_median_rel"], good_mean_median_error_percent=100 * ck["B"]["mean_median_rel"],
                          improvement_points=pct(ck["improvement"]), spread_among_random_networks_points=pct(ck["spread_a"]), spread_among_good_networks_points=pct(ck["spread_b"]),
                          pairs_where_good_is_better=ck["pairs_b_better"], pairs=ck["pairs"]))
    write_csv(pd.DataFrame(srows), data, "fig4_check_summary")
    # fig 5: the rounds
    rr = []
    for cut, r in ((15, r15), (26, r26)):
        for _, row in r.iterrows():
            rr.append(dict(max_error_percent=cut, round=int(row["round"]), graded_pictures=int(row["graded"]), good_pictures=int(row["good"]), good_share_percent=row["good_share_percent"],
                           median_error_percent=row["median_error_percent"], changed_percent=row["changed_percent"]))
    write_csv(pd.DataFrame(rr), data, "fig5_rounds")
    # fig 6: is the good set only the easy pictures?
    rows, corr, shares = [], [], []
    for cut, summ, g in ((15, s15, g15), (26, s26, g26)):
        for r in summ["easier"]["rows"]:
            rows.append(dict(max_error_percent=cut, quantity=r["what"], good=r["good"], not_good=r["not_good"], all_pictures=r["all"]))
        for c, nm in (("sharpness", "sharpness"), ("dots", "dots"), ("distance_m", "distance_m")):
            corr.append(dict(max_error_percent=cut, quantity=nm, rank_correlation_with_picture_error=rank_corr(g.error_round2_percent, g[c])))
        for grp in ("all", "good"):
            for lo, hi, v in zip((0, 3, 6), (3, 6, 12), summ["easier"]["band_shares"][grp][:3]):
                shares.append(dict(max_error_percent=cut, group=grp, band_low_m=lo, band_high_m=hi, share_percent=100 * v))
    write_csv(pd.DataFrame(rows), data, "fig6_good_vs_not_good_medians")
    write_csv(pd.DataFrame(corr), data, "fig6_rank_correlations")
    write_csv(pd.DataFrame(shares), data, "fig6_distance_band_shares")
    # fig 7: the data
    rec = pic15.groupby("recording").agg(pictures=("id", "count"), role=("role", "first"), fold=("fold", "first")).reset_index().sort_values("recording")
    write_csv(pd.DataFrame({"order": np.arange(1, len(rec) + 1), "recording": rec.recording, "december_day": [day_number(n) for n in rec.recording], "pictures": rec.pictures.to_numpy(),
                            "role": rec.role.map({"graded": "folds", "test": "test"}), "fold": (rec.fold + 1).where(rec.role == "graded").to_numpy()}), data, "fig7_data_per_recording")
    # fig 8 / 9: the distance networks
    nets, bands, curves = [], [], []
    for d in sorted(diags, key=lambda d: (d["params"], d["epochs_run"])):
        nets.append(dict(trainer=d["trainer"], network=d["kind"], parameters=d["params"], epochs=d["epochs_run"], best_epoch=d["best_epoch"], training_frames=d["train_frames"], held_out_frames=d["held_frames"],
                         held_out_median_error_percent=d["held_out"], held_out_within_20_percent=d["within20"], held_out_bias_percent=d["bias"], training_frames_median_error_percent=d["training"],
                         row_only_rule_percent=d["row_only"], one_constant_answer_percent=d["constant"], scale_fix_whole_set_percent=d["fix_set"], scale_fix_per_recording_percent=d["fix_recording"],
                         scale_fix_per_frame_percent=d["fix_frame"], slope_ln_answer_on_ln_truth_held_out=d["slope_held"], slope_training=d["slope_train"], split=d["split"], source_file=d["file"]))
        for lab, v in d["bands"].items():
            lo, hi = band_edges(lab)
            bands.append(dict(trainer=d["trainer"], network=d["kind"], epochs=d["epochs_run"], band_low_m=lo, band_high_m=hi, dots=v["dots"], share_percent=v["share"],
                              median_error_percent=v["median"], bias_percent=v["bias"], within_20_percent=v["within20"]))
        for ep, held, train in d["curve"]:
            curves.append(dict(trainer=d["trainer"], network=d["kind"], epochs=d["epochs_run"], epoch=ep, held_out_median_error_percent=held, training_median_error_percent=train))
    write_csv(pd.DataFrame(nets), data, "fig8_networks")
    write_csv(pd.DataFrame(bands), data, "fig8_error_by_distance")
    write_csv(pd.DataFrame(curves), data, "fig9_training_curves")
    # the run itself
    nums = []
    for cut, summ in ((15, s15), (26, s26)):
        g = summ["good"]
        for k, v in (("recordings_used", summ["good"]["recordings"]), ("pictures_in_project", summ["pictures"]), ("pictures_gradable", summ["graded_pictures"]), ("test_recordings", len(summ["test"]["recordings"])),
                     ("test_pictures", summ["test"]["pictures"]), ("folds", len(summ["folds"])), ("max_range_m", summ["range_m"]), ("good_pictures", g["pictures"]), ("good_training_pictures", g["train_pictures"]),
                     ("good_training_recordings", g["train_recordings"]), ("good_validation_pictures", g["val_pictures"]), ("good_validation_recordings", g["val_recordings"]), ("run_seconds", summ["seconds"])):
            nums.append(dict(max_error_percent=cut, name=k, value=v))
        for k in ("test_share", "folds", "rounds", "repeats", "train_pictures", "val_pictures", "val_share", "stop_growth", "seed", "epochs", "batch", "imgsz", "lr", "bins", "softness"):
            nums.append(dict(max_error_percent=cut, name="setting_" + k, value=summ["settings"][k]))
    write_csv(pd.DataFrame(nums), data, "filter_test_run_numbers")
    # every graded picture's numbers (for histograms, scatter plots and your own questions): not copied to the report folder
    per = os.path.join(out, "per_picture")
    os.makedirs(per, exist_ok=True)
    keep = ["id", "recording", "index", "role", "fold", "error_round1_percent", "error_round2_percent", "distance_m", "dots", "sharpness", "good", "good_side"]
    for cut, pic in ((15, pic15), (26, pic26)):
        pic[keep].to_csv(os.path.join(per, f"pictures_max{cut}.csv"), index=False)
        print("wrote", os.path.join(per, f"pictures_max{cut}.csv"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max15", required=True)
    ap.add_argument("--max26", required=True)
    ap.add_argument("--diag", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pic15, s15 = load_run(a.max15)
    pic26, s26 = load_run(a.max26)
    r15, r26 = pd.read_csv(os.path.join(a.max15, "rounds.csv")), pd.read_csv(os.path.join(a.max26, "rounds.csv"))
    g15, g26 = pic15[pic15.role == "graded"].copy(), pic26[pic26.role == "graded"].copy()
    assert (g15.error_round1_percent.to_numpy() == g26.error_round1_percent.to_numpy()).all(), "round 1 is not the same in the two runs: they must be runs on the same dataset with the same settings except the maximum error"
    for name, summ, want in (("--max15", s15, 15.0), ("--max26", s26, 26.0)):
        got = (summ.get("settings") or {}).get("max_error")
        if got is not None and abs(float(got) - want) > 1e-9:
            print(f"WARNING: {name} is a run with maximum error {got:g} %, but the charts and tables are labelled {want:g} %.  The numbers are the run's; the labels are wrong.")
    if s15["check"]["A"]["median_rel"] != s26["check"]["A"]["median_rel"]:
        print("NOTE: the random-picture networks (A) are not the same in the two runs, so the charts compare A of one run with A of the other run's good pictures; "
              "in the report's runs they were identical (the same pictures, because both good sets were large enough to fill the 3,000 pictures of a network).")
    fig_error_distribution(g15, s15, s26, a.out)
    fig_threshold_curve(g15, s15, s26, r15, r26, a.out)
    fig_recordings(s15, s26, a.out)
    fig_ab_test(s15, s26, a.out)
    fig_rounds(r15, r26, a.out)
    fig_easy(g15, g26, s15, s26, a.out)
    fig_data(pic15, s15, a.out)
    facts = {"filter_test": {}, "networks": []}
    for tag, pic, g, summ, rr in (("max15", pic15, g15, s15, r15), ("max26", pic26, g26, s26, r26)):
        facts["filter_test"][tag] = {
            "pictures": int(len(pic)), "recordings": int(pic.recording.nunique()), "graded": int(len(g)), "test_pictures": int((pic.role == "test").sum()),
            "good": summ["good"], "rounds": summ["rounds"], "check": {k: v for k, v in summ["check"].items() if k in ("pairs_b_better", "pairs", "improvement", "spread_a", "spread_b")},
            "A_median_rel": summ["check"]["A"]["median_rel"], "B_median_rel": summ["check"]["B"]["median_rel"], "A_bands": summ["check"]["A"]["bands"], "B_bands": summ["check"]["B"]["bands"],
            "A_within_20": summ["check"]["A"]["within_20"], "B_within_20": summ["check"]["B"]["within_20"], "seconds": summ["seconds"],
            "rank_corr_error_vs_sharpness_dots_distance": [round(rank_corr(g.error_round2_percent, g[c]), 3) for c in ("sharpness", "dots", "distance_m")],
        }
    facts["filter_test"]["round1_median_error_percent"] = float(np.median(g15.error_round1_percent))
    facts["filter_test"]["round1_share_at_or_under_percent"] = {str(t): round(100.0 * float((g15.error_round1_percent <= t).mean()), 2) for t in (5, 10, 15, 20, 26, 30, 40, 50)}
    diags = []
    if a.diag:
        for p in sorted(glob.glob(os.path.join(a.diag, "lidar_*_diagnostic*.txt"))):
            diags.append(parse_diag(p))
        fig_networks(diags, a.out)
        fig_curves(diags, a.out)
        facts["networks"] = [{k: v for k, v in d.items() if k != "curve"} for d in diags]
    export_tables(a.out, pic15, pic26, g15, g26, s15, s26, r15, r26, diags)
    with open(os.path.join(a.out, "facts.json"), "w", encoding="utf-8") as f:
        json.dump(facts, f, indent=1, default=float)
    # small tables the documents use
    rec = pd.DataFrame(s15["easier"]["recordings"])[["recording", "pictures", "good", "good_share"]].rename(columns={"good": "good_15", "good_share": "share_15"})
    rec26 = pd.DataFrame(s26["easier"]["recordings"])[["recording", "good", "good_share"]].rename(columns={"good": "good_26", "good_share": "share_26"})
    rec.merge(rec26, on="recording").to_csv(os.path.join(a.out, "table_recordings.csv"), index=False)
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "matlab")          # the data dictionary and the MATLAB loader go next to the tables
    if os.path.isdir(here):
        for n in os.listdir(here):
            shutil.copyfile(os.path.join(here, n), os.path.join(a.out, "data", n))
    print("done")


if __name__ == "__main__":
    main()
