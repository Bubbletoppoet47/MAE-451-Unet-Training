"""make_figures.py - the report's charts, made from the files the programs wrote.  Nothing here trains or estimates anything: every number comes from a result file.

    python make_figures.py --max15 <results folder of the 15 % run> --max26 <results folder of the 26 % run> --diag <folder with the lidar_*_diagnostic.txt files> --out <folder>

The charts compare TWO Filter test runs on the same dataset with the same settings except the maximum error: the report's runs used 15 % and 26 %, and the charts are labelled that way.

  --max15 / --max26   a "Filter Test" results folder (it holds pictures.csv, summary.json, rounds.csv)
  --diag              the LiDAR network diagnostics the Trainer writes (lidar_k_..., lidar_t_..., lidar_s_...); optional
  --out               where the PNG charts, the CSV tables and facts.json go

Needs: numpy, pandas, matplotlib (scipy is used for the rank correlations when it is there).
"""
import argparse  # command-line options
import glob  # finds files by a pattern
import json  # reads summary.json and writes facts.json
import os  # file paths and folders
import re  # pulls the numbers out of the diagnostic text files
import shutil  # copies files

import matplotlib  # matplotlib: draws the charts
# Draw straight to picture files, with no window.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # the plotting functions
import numpy as np  # numpy: arrays and statistics
import pandas as pd  # pandas: tables

try:
    from scipy.stats import spearmanr  # rank correlation, when scipy is installed
except ImportError:                                              # the rank correlation is then done by ranking by hand
    spearmanr = None

# colours: two categorical hues that stay apart for colour-blind readers (checked with the dataviz validator), plus a green for a third group and a neutral grey for reference lines
BLUE, ORANGE, GREEN, GREY, INK = "#0072B2", "#D55E00", "#009E73", "#6B7280", "#1F2937"
def pct(x):
    """A fraction as per cent; empty when there is none (the spread between networks needs at least two repeats of each kind)."""
    # No value stays "no value" (NaN); a fraction becomes per cent.
    return np.nan if x is None else 100 * x


def day_number(name):
    """The day of December in a recording's name (YYYYMMDD_HHMMSS); empty for any other name (the made-up recordings are called made_up_01 ...)."""
    # Characters 7 and 8 of YYYYMMDD are the day; any other name gives an empty text.
    return int(name[6:8]) if len(name) >= 8 and name[:8].isdigit() else ""


def day_text(prefix):
    """The label above a group of recordings that share the first 8 characters of their names."""
    # "Dec" and the day for a date; any other prefix is shown as it is.
    return f"Dec {int(prefix[6:])}" if len(prefix) == 8 and prefix.isdigit() else prefix


# The look of every chart: font, colours, a light grid, no top or right frame, and a sharp saved picture.
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#9CA3AF", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#E5E7EB",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False,
})
W = 6.5                                                          # inches: a page's text width


def rank_corr(a, b):
    # Both lists as arrays of numbers.
    a, b = np.asarray(a, float), np.asarray(b, float)
    # np.isnan(b))|Keep only the pairs where neither value is missing.
    ok = ~(np.isnan(a) | np.isnan(b))
    # With scipy, use its rank correlation (the first number it returns).
    if spearmanr is not None:
        return float(spearmanr(a[ok], b[ok])[0])
    # Without scipy: rank each list by hand...
    ra, rb = pd.Series(a[ok]).rank().to_numpy(), pd.Series(b[ok]).rank().to_numpy()
    # ...and take the ordinary correlation of the ranks.
    return float(np.corrcoef(ra, rb)[0, 1])


def load_run(folder):
    # The run's table of pictures.
    pic = pd.read_csv(os.path.join(folder, "pictures.csv"))
    # The run's summary file.
    with open(os.path.join(folder, "summary.json"), encoding="utf-8") as f:
        summ = json.load(f)
    # Both of them.
    return pic, summ


def save(fig, out, name):
    # Where the chart goes.
    path = os.path.join(out, name)
    # Save it as a picture.
    fig.savefig(path)
    # Free the memory.
    plt.close(fig)
    print("wrote", path)


# ------------------------------------------------------------------------------------------------------------ the filter test charts
def fig_error_distribution(g15, s15, s26, out):
    # Each graded picture's error after round 1.
    e = g15.error_round1_percent.to_numpy()
    # A new chart, one page wide.
    fig, ax = plt.subplots(figsize=(W, 3.0))
    # A histogram in 1 % bars, with everything over 80 % put in the last bar.
    ax.hist(np.clip(e, 0, 80), bins=np.arange(0, 81, 1), color="#9CA3AF", edgecolor="white", linewidth=0.3)
    # The top of the chart, to place the labels.
    ymax = ax.get_ylim()[1]
    # The median error.
    med = float(np.median(e))
    # A dashed line at the median.
    ax.axvline(med, color=GREY, lw=1.0, ls="--")
    # A coloured line for each cut-off, 15 % and 26 % (typed in here).
    for x, col, name in ((15, ORANGE, "15 %"), (26, BLUE, "26 %")):
        # The line...
        ax.axvline(x, color=col, lw=1.6)
        # ...and its label above the chart.
        ax.text(x, ymax * 1.01, name, color=col, fontsize=8, ha="center", va="bottom")
    # Three notes: the share of pictures at or under each cut-off, and the median.
    notes = [(ORANGE, f"15 % cut-off: {100.0 * (e <= 15).mean():.1f} % of the pictures are at or under it"),
             (BLUE, f"26 % cut-off: {100.0 * (e <= 26).mean():.1f} % of the pictures are at or under it"),
             (GREY, f"median picture error: {med:.1f} %")]
    # Write them one under the other.
    for k, (col, t) in enumerate(notes):
        ax.text(34, ymax * (0.80 - 0.10 * k), t, color=col, fontsize=8, va="center")
    # The horizontal range.
    ax.set_xlim(0, 80)
    # The axis labels and the title.
    ax.set_xlabel("A picture's own error (median over its LiDAR dots, %), round 1; pictures over 80 % are put in the last bar")
    ax.set_ylabel("Pictures")
    ax.set_title(f"How wrong the networks are on each picture they never saw ({len(e):,} pictures)", loc="left", fontsize=10, pad=14)
    # Save it as figure 1.
    save(fig, out, "fig1_error_distribution.png")


def fig_threshold_curve(g15, s15, s26, r15, r26, out):
    # The errors, smallest first.
    e = np.sort(g15.error_round1_percent.to_numpy())
    # The cut-offs to try: 0 to 80 % in steps of half a per cent.
    xs = np.arange(0, 81, 0.5)
    # For each cut-off, the share of pictures at or under it.
    share = np.searchsorted(e, xs, side="right") / len(e) * 100.0
    # A new chart.
    fig, ax = plt.subplots(figsize=(W, 3.1))
    # The curve.
    ax.plot(xs, share, color=INK, lw=1.6)
    # Mark the two cut-offs the runs used, with the first row (round 1) of each run's rounds table.
    for x, col, name, row in ((15, ORANGE, "15 %", r15.iloc[0]), (26, BLUE, "26 %", r26.iloc[0])):
        # The share that run found good after round 1.
        y = 100.0 * row["good_share_percent"] / 100.0
        # A dot there...
        ax.plot([x], [y], "o", color=col, ms=7, mec="white", mew=1.2, zorder=5)
        # ...and a dotted line down to the axis.
        ax.plot([x, x], [0, y], color=col, lw=1, ls=":")
        # A note with the number of good pictures out of the graded ones.
        ax.annotate(f"{name}: {int(row['good']):,} of {int(row['graded']):,} pictures\n({y:.1f} % are good after round 1)", (x, y), xytext=(x + (11 if x == 15 else 5), y - (20 if x == 15 else 30)),
                    color=col, fontsize=8, arrowprops=dict(arrowstyle="-", color=col, lw=0.8))
    # The ranges, labels and title.
    ax.set_xlim(0, 80)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Maximum error allowed for a picture to count as good (%)")
    ax.set_ylabel("Share of the pictures that are good (%)")
    ax.set_title("What each cut-off keeps (round 1 grades, the same in both runs)", loc="left", fontsize=10)
    # Save it as figure 2.
    save(fig, out, "fig2_good_share_vs_cutoff.png")


def fig_recordings(s15, s26, out):
    # The 15 % run's table, one row per recording.
    a = pd.DataFrame(s15["easier"]["recordings"]).set_index("recording")
    # The same for the 26 % run.
    b = pd.DataFrame(s26["easier"]["recordings"]).set_index("recording")
    # The recording names in order (they start with the date).
    names = sorted(a.index)
    # One position for each.
    x = np.arange(len(names))
    # A new chart.
    fig, ax = plt.subplots(figsize=(W, 3.4))
    # A grey line joining each recording's two values.
    ax.vlines(x, a.loc[names, "good_share"] * 100, b.loc[names, "good_share"] * 100, color="#D1D5DB", lw=1.4, zorder=1)
    # A blue dot for the 26 % run's share of good pictures...
    ax.plot(x, b.loc[names, "good_share"] * 100, "o", color=BLUE, ms=4.2, label="26 % cut-off", zorder=3)
    # ...and an orange one for the 15 % run's.
    ax.plot(x, a.loc[names, "good_share"] * 100, "o", color=ORANGE, ms=4.2, label="15 % cut-off", zorder=3)
    # The date part of each name.
    days = [n[:8] for n in names]
    # A dashed line wherever the date changes.
    for i in range(1, len(names)):
        if days[i] != days[i - 1]:
            ax.axvline(i - 0.5, color=GREY, lw=0.8, ls="--")
    # Write each date above its recordings.
    for d in sorted(set(days)):
        # Which recordings are from that day.
        idx = [i for i, v in enumerate(days) if v == d]
        # The date's label, in the middle of them.
        ax.text(np.mean(idx), 103, day_text(d), ha="center", fontsize=8, color=GREY)
    # No labels along the bottom: the recordings have none.
    ax.set_xticks([])
    # The labels, the range, the legend below the chart and the title.
    ax.set_xlabel(f"The {len(names)} graded recordings, in the order they were recorded")
    ax.set_ylabel("Share of the recording's pictures that are good (%)")
    ax.set_ylim(0, 108)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, fontsize=8, handletextpad=0.2, columnspacing=1.5)
    ax.set_title("Some recordings are mostly good, a few almost never are", loc="left", fontsize=10, pad=6)
    # Save it as figure 3.
    save(fig, out, "fig3_good_share_per_recording.png")


def fig_ab_test(s15, s26, out):
    # The test group's results: A is networks trained on random pictures, B on the good ones (the 15 % and the 26 % run).
    A, B15, B26 = s15["check"]["A"], s15["check"]["B"], s26["check"]["B"]
    # Two charts side by side.
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(W, 3.1), gridspec_kw={"width_ratios": [1.0, 1.25]})
    # The three groups compared, with their colours.
    groups = [("Random\npictures", A, GREY), ("Good at\n15 %", B15, ORANGE), ("Good at\n26 %", B26, BLUE)]
    # Left chart: one dot for each network in each group.
    for i, (lab, d, col) in enumerate(groups):
        # The networks' median errors, in per cent.
        v = np.array(d["median_rel"]) * 100
        # The dots, spread a little sideways.
        ax.plot(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, "o", color=col, ms=6, mec="white", mew=1.0)
        # A bar at their mean...
        ax.hlines(v.mean(), i - 0.25, i + 0.25, color=col, lw=2)
        # ...and the mean's value above them.
        ax.text(i, v.max() + 0.22, f"{v.mean():.1f}", ha="center", fontsize=8, color=col)
    # Name the groups under the dots.
    ax.set_xticks(range(3))
    ax.set_xticklabels([g[0] for g in groups])
    ax.set_xlim(-0.6, 2.6)
    # A narrow range (typed in), so that the small differences show.
    ax.set_ylim(13.8, 17.2)
    ax.set_ylabel("Median error at the LiDAR dots (%)")
    ax.set_title("Each dot is one network;\nthe bar is the mean of three", loc="left", fontsize=9)
    # Right chart: the error in three distance bands.
    labels = ["0 to 3 m", "3 to 6 m", "6 to 12 m"]
    xs = np.arange(3)
    # One bar for each group in each band.
    for k, (lab, d, col) in enumerate(groups):
        vals = [np.nan if v is None else 100 * v for v in d["bands"][:3]]      # a band with no pictures has no value
        # Draw the bars side by side.
        bx.bar(xs + (k - 1) * 0.26, vals, 0.24, color=col, label=lab.replace("\n", " "))
        # Write each bar's value above it.
        for xx, vv in zip(xs + (k - 1) * 0.26, vals):
            bx.text(xx, vv + 0.4, f"{vv:.1f}", ha="center", fontsize=7, color=INK)
    # Name the bands.
    bx.set_xticks(xs)
    bx.set_xticklabels(labels)
    bx.set_ylabel("Median error (%)")
    bx.set_ylim(0, 34)
    bx.legend(loc="upper left", fontsize=7.5)
    # The title's test group size (12 recordings, 24,012 pictures) is typed in here, not read from the files.
    bx.set_title("By how far the dots are\n(test group: 12 recordings, 24,012 pictures)", loc="left", fontsize=9)
    # The title across both charts.
    fig.suptitle("Does training on the good pictures help? Scored on recordings no network saw", x=0.01, ha="left", fontsize=10, y=1.12)
    # Save it as figure 4.
    save(fig, out, "fig4_random_vs_filtered.png")


def fig_rounds(r15, r26, out):
    # A narrower chart.
    fig, ax = plt.subplots(figsize=(W * 0.72, 3.1))
    # The width of each bar.
    width = 0.34
    # One set of bars for each run.
    for k, (name, r, col) in enumerate((("15 % cut-off", r15, ORANGE), ("26 % cut-off", r26, BLUE))):
        # The good share after each round.
        vals = r["good_share_percent"].to_numpy()
        # The bar positions: the two runs sit side by side at each round.
        xs = np.arange(len(vals)) + (k - 0.5) * width
        # Draw the bars.
        ax.bar(xs, vals, width * 0.92, color=col, label=name)
        # Label each bar.
        for xx, vv, (_, row) in zip(xs, vals, r.iterrows()):
            # How much the good set changed since the round before (round 1 has no value).
            note = "" if pd.isna(row["changed_percent"]) else f"\n{row['changed_percent']:.0f} % changed"
            # Write it above the bar.
            ax.text(xx, vv + 1.5, f"{vv:.1f} %{note}", ha="center", fontsize=7.5, color=col)
    # Name the two rounds.
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Round 1", "Round 2"])
    # Leave room above the bars for the labels.
    ax.set_ylim(0, 112)
    ax.set_ylabel("Share of the pictures that are good (%)")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("The good set after each round", loc="left", fontsize=10)
    # A footnote saying what "changed" means.
    ax.text(0.0, -0.2, "changed = the share of the good set that differs from the round before", transform=ax.transAxes, fontsize=7.5, color=GREY)
    # Save it as figure 5.
    save(fig, out, "fig5_rounds.png")


def fig_easy(g15, g26, s15, s26, out):
    # Two charts side by side.
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.0), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.55})
    # The left one: what goes with a picture's error.
    ax = axes[0]
    # The three things compared with the error: sharpness, dots in the picture and the dots' distance.
    feats = [("sharpness", "Picture sharpness"), ("dots", "Dots in the picture"), ("distance_m", "Distance of the dots")]
    # One set of bars for each run.
    for k, (name, g, col) in enumerate((("15 % run", g15, ORANGE), ("26 % run", g26, BLUE))):
        # The rank correlation of each thing with the picture's round 2 error.
        vals = [rank_corr(g.error_round2_percent, g[c]) for c, _ in feats]
        # The bar positions: the two runs sit just above and below each other.
        ys = np.arange(len(feats)) + (-0.2 if k == 0 else 0.2)
        # Draw the bars sideways.
        ax.barh(ys, vals, 0.36, color=col, label=name)
        # Write each value, with its sign, beside its bar.
        for yy, vv in zip(ys, vals):
            ax.text(vv + (0.015 if vv >= 0 else -0.015), yy, f"{vv:+.2f}", va="center", ha="left" if vv >= 0 else "right", fontsize=8, color=col)
    # A line at 0: no relation.
    ax.axvline(0, color=INK, lw=0.8)
    # Name the rows.
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels([f[1] for f in feats])
    # The first row at the top.
    ax.invert_yaxis()
    ax.set_xlim(-0.35, 0.5)
    ax.set_xlabel("Rank correlation with the picture's error\n(0 = unrelated)")
    ax.legend(loc="lower right", fontsize=7.5)
    ax.set_title("What goes with a picture's error", loc="left", fontsize=9)
    # The right one: is the good set just the near pictures?
    bx = axes[1]
    # The 15 % run's comparison table, by name.
    rows = {r["what"]: r for r in s15["easier"]["rows"]}
    # The distance row (not used further down).
    dist = rows["distance of the dots (m, median)"]
    # The share of pictures in each distance band: all graded pictures, and the good ones.
    shares = s15["easier"]["band_shares"]
    labels = ["0 to 3 m", "3 to 6 m", "6 to 12 m"]
    xs = np.arange(3)
    # Grey bars: all the graded pictures.
    bx.bar(xs - 0.18, [100 * v for v in shares["all"][:3]], 0.34, color="#9CA3AF", label="All graded pictures")
    # Orange bars: the pictures that are good at 15 %.
    bx.bar(xs + 0.18, [100 * v for v in shares["good"][:3]], 0.34, color=ORANGE, label="Good at 15 %")
    # Write each grey bar's value (with a decimal when it is under half a per cent).
    for xx, vv in zip(xs - 0.18, shares["all"][:3]):
        bx.text(xx, 100 * vv + 1.5, f"{100 * vv:.0f}" if vv >= 0.005 else f"{100 * vv:.1f}", ha="center", fontsize=7.5)
    # The same for the orange bars.
    for xx, vv in zip(xs + 0.18, shares["good"][:3]):
        bx.text(xx, 100 * vv + 1.5, f"{100 * vv:.0f}" if vv >= 0.005 else f"{100 * vv:.1f}", ha="center", fontsize=7.5, color=ORANGE)
    # Name the bands, then the range, the labels and the title.
    bx.set_xticks(xs)
    bx.set_xticklabels(labels)
    bx.set_ylim(0, 132)
    bx.set_yticks([0, 20, 40, 60, 80, 100])
    bx.set_ylabel("Share of the pictures (%)")
    bx.legend(loc="upper right", fontsize=7.5)
    bx.set_title("Is the good set just the near pictures?", loc="left", fontsize=8.5)
    # Save it as figure 6.
    save(fig, out, "fig6_good_vs_not_good.png")


def fig_data(g15, s15, out):
    # One row per recording: its number of pictures, its role (graded or test) and its fold.
    rec = g15.groupby("recording").agg(pictures=("id", "count"), role=("role", "first"), fold=("fold", "first")).reset_index().sort_values("recording")
    # A position for each.
    x = np.arange(len(rec))
    # A new chart.
    fig, ax = plt.subplots(figsize=(W, 3.1))
    # Green bars for the test group, blue for the others.
    colors = np.where(rec.role == "test", GREEN, BLUE)
    # One bar for each recording.
    ax.bar(x, rec.pictures, 0.8, color=colors)
    # The date part of each name.
    days = rec.recording.str[:8].tolist()
    # A dashed line wherever the date changes.
    for i in range(1, len(rec)):
        if days[i] != days[i - 1]:
            ax.axvline(i - 0.5, ymax=0.72, color=GREY, lw=0.8, ls="--")
    # The labels under the bars: one for each day.
    ticks, labels = [], []
    # For each day...
    for d in sorted(set(days)):
        # ...the recordings from that day...
        idx = [i for i, v in enumerate(days) if v == d]
        # ...a label in the middle of them...
        ticks.append(np.mean(idx))
        # ...with the day, the number of recordings and the number of pictures.
        labels.append(f"{day_text(d)}\n{len(idx)} recordings\n{int(rec.pictures.iloc[idx].sum()):,} pictures")
    # Use them as the labels along the bottom.
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=7)
    # No tick marks.
    ax.tick_params(axis="x", length=0)
    # Leave room above the tallest bar.
    ax.set_ylim(0, rec.pictures.max() * 1.3)
    ax.set_xlabel(f"The {len(rec)} recordings, in the order they were recorded", labelpad=6)
    ax.set_ylabel("Pictures in the recording")
    # A coloured square for the legend.
    from matplotlib.patches import Patch
    # The legend (its counts, 62 and 12 recordings, are typed in here).
    ax.legend(handles=[Patch(color=BLUE, label="Graded by the folds (62 recordings)"), Patch(color=GREEN, label="Test group, never trained on or filtered with (12 recordings)")], loc="upper right", fontsize=7.5)
    ax.set_title(f"The data the filter test used: {int(rec.pictures.sum()):,} pictures", loc="left", fontsize=10)
    # Save it as figure 7.
    save(fig, out, "fig7_data_per_recording.png")


# ------------------------------------------------------------------------------------------------------------ the network charts (from the Trainer's diagnostics)
def parse_diag(path):
    """One Trainer diagnostic (lidar_*_diagnostic.txt) -> the numbers the charts need."""
    # The whole diagnostic file as text.
    txt = open(path, encoding="utf-8").read()
    # The numbers found, starting with the file's name.
    out = {"file": os.path.basename(path)}

    # Finds a pattern in the text and gives the part wanted (None when it is not there).
    def grab(pat, conv=str, group=1, flags=re.M):
        # Search for it.
        m = re.search(pat, txt, flags)
        # The part found, converted, or None.
        return conv(m.group(group)) if m else None

    # Which Trainer wrote it.
    out["trainer"] = grab(r"^Trainer:\s+(.+?)\s*$")
    # The network's kind, its letter and its number of parameters.
    m = re.search(r"^network:\s+(\w+) \((\w)\), ([\d,]+) parameters", txt, re.M)
    if m:
        out.update(kind=m.group(1), letter=m.group(2), params=int(m.group(3).replace(",", "")))
    # The epochs run, the epochs planned and the best epoch.
    m = re.search(r"^epochs:\s+(\d+) run of (\d+), best epoch (\d+)", txt, re.M)
    if m:
        out.update(epochs_run=int(m.group(1)), epochs_planned=int(m.group(2)), best_epoch=int(m.group(3)))
    # The numbers of training and held-out frames.
    m = re.search(r"^frames:\s+([\d,]+) training, ([\d,]+) held out", txt, re.M)
    if m:
        out.update(train_frames=int(m.group(1).replace(",", "")), held_frames=int(m.group(2).replace(",", "")))
    # How the recordings were split.
    out["split"] = grab(r"^split:\s+(.+?)\s*$")
    # The held-out error and the share of dots within 20 %, the bias and the error on the training frames.
    m = re.search(r"held-out median error ([\d.]+) % \((\d+) % of dots within 20 %\), bias ([-\d.]+) %; training frames ([\d.]+) %", txt)
    if m:
        out.update(held_out=float(m.group(1)), within20=int(m.group(2)), bias=float(m.group(3)), training=float(m.group(4)))
    # The error of two simple rules to compare with: the picture row alone, and one constant answer.
    m = re.search(r"a rule that knows only the picture row: ([\d.]+) %; one constant answer: ([\d.]+) %", txt)
    if m:
        out.update(row_only=float(m.group(1)), constant=float(m.group(2)))
    # The error with a scale fix: over the whole set, per recording and per frame.
    m = re.search(r"with a scale fix: whole set ([\d.]+) %, per recording ([\d.]+) %, per frame ([\d.]+) %", txt)
    if m:
        out.update(fix_set=float(m.group(1)), fix_recording=float(m.group(2)), fix_frame=float(m.group(3)))
    # The slope of the answers against the truth on a log scale, held-out and training.
    m = re.search(r"slope of ln\(answer\) on ln\(truth\): held-out ([\d.]+), training ([\d.]+)", txt)
    if m:
        out.update(slope_held=float(m.group(1)), slope_train=float(m.group(2)))
    # The table of error by labelled distance.
    sect = re.search(r"== error by labelled distance ==\s+held-out:\n(.*?)\n\s+training frames:", txt, re.S)
    # One entry for each distance band.
    bands = {}
    if sect:
        # Read the held-out rows of that table:
        for line in sect.group(1).splitlines():
            # a band's name, its dots, its share, its median error, its bias and the share within 20 %.
            m = re.match(r"\s+(\d+-\d+ m|\d+ m or more)\s+([\d,]+)\s+([\d.]+) %\s+([\d.]+) %\s+(-?[\d.]+) %\s+(\d+) %", line)
            if m:
                # Keep them under the band's name.
                bands[m.group(1)] = dict(dots=int(m.group(2).replace(",", "")), share=float(m.group(3)), median=float(m.group(4)), bias=float(m.group(5)), within20=int(m.group(6)))
    # Add them to the numbers found.
    out["bands"] = bands
    # The table of epochs.
    sect = re.search(r"== epochs ==(.*?)== overall ==", txt, re.S)
    # One entry for each epoch: (epoch, held-out error, training error).
    curve = []
    if sect:
        # Read each epoch's row...
        for m in re.finditer(r"^\s+(\d+)\s+([\d.]+)\s+([\d.]+) %\s+([\d.]+) %\s+([-+][\d.]+)", sect.group(1), re.M):
            # ...and keep the epoch number, the held-out error and the training error.
            curve.append((int(m.group(1)), float(m.group(3)), float(m.group(4))))
    # Add them to the numbers found.
    out["curve"] = curve
    # All the numbers found.
    return out


def net_label(d):
    # A two-line label: the kind and epochs, then the parameters.
    return f"{d['kind']}, {d['epochs_run']} epochs\n{d['params']:,} parameters"


def fig_networks(diags, out):
    # The networks that have a distance table, smallest first.
    order = sorted([d for d in diags if d.get("bands")], key=lambda d: (d["params"], d["epochs_run"]))
    # None: no chart.
    if not order:
        return
    # The three distance bands shown.
    bands = ["0-2 m", "2-5 m", "5-10 m"]
    # One colour for each.
    cols = [BLUE, GREEN, ORANGE]
    # A new chart.
    fig, ax = plt.subplots(figsize=(W, 3.5))
    # One group of bars for each network.
    xs = np.arange(len(order))
    # One bar in each group for each band.
    for k, b in enumerate(bands):
        # That band's median error in each network (blank where there is none).
        vals = [d["bands"].get(b, {}).get("median", np.nan) for d in order]
        # Draw the bars.
        ax.bar(xs + (k - 1) * 0.26, vals, 0.24, color=cols[k], label=b.replace("-", " to "))
        # Write each value above its bar.
        for xx, vv in zip(xs + (k - 1) * 0.26, vals):
            if not np.isnan(vv):
                ax.text(xx, vv + 0.4, f"{vv:.1f}", ha="center", fontsize=7, color=INK)
    # Name each network: its kind, epochs and parameters, and its error on all dots.
    ax.set_xticks(xs)
    ax.set_xticklabels([net_label(d) + f"\nall dots: {d['held_out']:.1f} %" for d in order], fontsize=7.5)
    # The axis label, the range, the legend and the title.
    ax.set_ylabel("Median error at held-out LiDAR dots (%)")
    ax.set_ylim(0, 36)
    ax.legend(title="Dot's distance", loc="upper right", ncol=3, fontsize=7.5, title_fontsize=7.5)
    ax.set_title("Error grows with distance for every network (the Small one was scored on a different split)", loc="left", fontsize=9.5)
    # Save it as figure 8.
    save(fig, out, "fig8_error_by_distance.png")


def fig_curves(diags, out):
    # Only the networks trained for 40 or 1000 epochs.
    pick = [d for d in diags if d.get("curve") and d["epochs_run"] in (40, 1000)]
    # Shortest training first.
    pick.sort(key=lambda d: d["epochs_run"])
    # None: no chart.
    if not pick:
        return
    # One small chart for each network.
    fig, axes = plt.subplots(1, len(pick), figsize=(W, 3.0), squeeze=False)
    # Draw each one.
    for ax, d in zip(axes[0], pick):
        # The epoch numbers.
        e = [c[0] for c in d["curve"]]
        # The held-out error by epoch (orange)...
        ax.plot(e, [c[1] for c in d["curve"]], color=ORANGE, lw=1.4, label="Held-out frames")
        # ...and the training error (blue).
        ax.plot(e, [c[2] for c in d["curve"]], color=BLUE, lw=1.4, label="Training frames")
        # The highest value after the first few epochs, so that the early spike does not squash the chart (30 when there are few points).
        ymax = max(max(c[1], c[2]) for c in d["curve"][3:]) if len(d["curve"]) > 6 else 30
        # The top of the chart: a little above that, but no more than 45.
        ax.set_ylim(0, min(ymax * 1.15, 45))
        # A dotted line at the best epoch...
        ax.axvline(d["best_epoch"], color=GREY, lw=0.9, ls=":")
        # ...with its label.
        ax.text(d["best_epoch"], ax.get_ylim()[1] * 0.97, f" best epoch {d['best_epoch']}", fontsize=7.5, color=GREY, va="top")
        # The gap between the held-out and training errors at the end.
        gap = d["curve"][-1][1] - d["curve"][-1][2]
        # Write it in the corner.
        ax.text(0.97, 0.10, f"held-out minus training\nat the end: {gap:.1f} points", transform=ax.transAxes, ha="right", fontsize=7.5)
        # Note when the table holds only some of the epochs (every 30th).
        shown = "" if len(d["curve"]) >= d["epochs_run"] else " (every 30th shown)"
        ax.set_title(f"{d['kind']}, {d['epochs_run']} epochs{shown}", loc="left", fontsize=9)
        ax.set_xlabel("Epoch")
    # The label and the legend, on the first chart only.
    axes[0][0].set_ylabel("Median error (%)")
    axes[0][0].legend(fontsize=7.5, loc="lower left", bbox_to_anchor=(0.0, 0.22))
    # Save it as figure 9.
    save(fig, out, "fig9_training_curves.png")



# ------------------------------------------------------------------------------------------------------------ the numbers behind every chart, as plain CSV files (MATLAB: readtable / readmatrix)
def write_csv(df, folder, name):
    """One table -> <folder>/<name>.csv: comma separated, one header line of plain names (letters, digits, underscore: a valid MATLAB variable name), empty = no value, no index column."""
    # Where the table goes.
    path = os.path.join(folder, name + ".csv")
    # Write the table.
    df.to_csv(path, index=False, float_format="%.6g", lineterminator="\n")
    with open(path, encoding="utf-8") as f:                      # MATLAB reads Inf, not inf
        text = f.read()
    # Write it again with every "inf" changed to "Inf".
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(re.sub(r"(?<![A-Za-z])inf(?![A-Za-z])", "Inf", text))
    print("wrote", path, f"({len(df)} rows)")
    # Where it went.
    return path


def band_edges(label):
    m = re.match(r"(\d+)-(\d+) m", label)
    # A band such as "2-5 m" gives (2, 5); "10 m or more" gives (10, infinity).
    return (float(m.group(1)), float(m.group(2))) if m else (float(re.match(r"(\d+)", label).group(1)), float("inf"))


def export_tables(out, pic15, pic26, g15, g26, s15, s26, r15, r26, diags):
    # The folder for the tables.
    data = os.path.join(out, "data")
    # Make it.
    os.makedirs(data, exist_ok=True)
    # fig 1: how many pictures at each error (round 1, graded pictures; the same in both runs)
    # The errors after round 1.
    e = g15.error_round1_percent.to_numpy()
    # 1 % bins up to 100 %, then one for everything above.
    edges = np.append(np.arange(0, 101, 1.0), np.inf)
    # Count the pictures in each bin.
    counts, _ = np.histogram(e, bins=edges)
    # Write the table: each bin, its count, its share and the running total of the shares.
    write_csv(pd.DataFrame({"bin_low_percent": edges[:-1], "bin_high_percent": edges[1:], "pictures": counts,
                            "share_percent": 100.0 * counts / len(e), "cumulative_share_percent": 100.0 * np.cumsum(counts) / len(e)}), data, "fig1_error_histogram")
    # fig 2: the share of pictures that are good for each maximum error (round 1)
    # The cut-offs, 0 to 100 % in steps of half a per cent.
    xs = np.arange(0, 100.5, 0.5)
    # The errors, smallest first.
    es = np.sort(e)
    # The number of pictures at or under each cut-off.
    n_ok = np.searchsorted(es, xs, side="right")
    # Write the table.
    write_csv(pd.DataFrame({"max_error_percent": xs, "good_pictures": n_ok, "good_share_percent": 100.0 * n_ok / len(es)}), data, "fig2_good_share_vs_max_error")
    # fig 3: the good share of every graded recording, after the last round (the good sets)
    # The two runs' tables of recordings, as for the chart.
    a = pd.DataFrame(s15["easier"]["recordings"]).set_index("recording")
    b = pd.DataFrame(s26["easier"]["recordings"]).set_index("recording")
    # The recording names in order.
    names = sorted(a.index)
    # Write each recording's pictures, good pictures and good share in both runs.
    write_csv(pd.DataFrame({"order": np.arange(1, len(names) + 1), "recording": names, "december_day": [day_number(n) for n in names],
                            "pictures": a.loc[names, "graded"].to_numpy(), "good_15": a.loc[names, "good"].to_numpy(), "good_share_15_percent": 100.0 * a.loc[names, "good_share"].to_numpy(),
                            "good_26": b.loc[names, "good"].to_numpy(), "good_share_26_percent": 100.0 * b.loc[names, "good_share"].to_numpy()}), data, "fig3_good_share_per_recording")
    # fig 4: the check on the test group: each network, and the error by distance
    # The rows of the per-network table and of the by-distance table.
    rows, drows = [], []
    # For each run...
    for cut, summ in ((15, s15), (26, s26)):
        # ...and each group in it: random pictures (A) and good pictures (B)...
        for grp, key in (("random_pictures", "A"), ("good_pictures", "B")):
            # ...its results...
            c = summ["check"][key]
            # ...one row for each network.
            for i in range(len(c["median_rel"])):
                # The network's errors and the pictures it was trained and tested on.
                rows.append(dict(run_max_error_percent=cut, group=grp, network=i + 1, median_error_percent=100 * c["median_rel"][i], within_20_percent=100 * c["within_20"][i],
                                 picture_median_error_percent=100 * c["picture_median"][i], picture_mean_error_percent=100 * c["picture_mean"][i],
                                 pictures_at_or_under_max_error_percent=100 * c["share_ok"][i], best_epoch=c["best_epoch"][i], training_pictures=c["train_pictures"][i], test_pictures=c["graded"][i]))
    # Write the table.
    write_csv(pd.DataFrame(rows), data, "fig4_check_networks")
    # The by-distance table: the random pictures, then the good pictures of each run.
    for grp, c in (("random_pictures", s15["check"]["A"]), ("good_pictures_15", s15["check"]["B"]), ("good_pictures_26", s26["check"]["B"])):
        # Each of the three distance bands, with its lower and upper edge.
        for lo, hi, v in zip((0, 3, 6), (3, 6, 12), c["bands"][:3]):
            # A band with no pictures has no value.
            drows.append(dict(group=grp, band_low_m=lo, band_high_m=hi, median_error_percent=np.nan if v is None else 100 * v))
    # Write the table.
    write_csv(pd.DataFrame(drows), data, "fig4_check_by_distance")
    # The summary rows.
    srows = []
    # One row for each run:
    for cut, summ in ((15, s15), (26, s26)):
        # its check results,
        ck = summ["check"]
        # the mean errors of the two groups, the improvement, the spreads and the pairs where the good pictures did better.
        srows.append(dict(run_max_error_percent=cut, random_mean_median_error_percent=100 * ck["A"]["mean_median_rel"], good_mean_median_error_percent=100 * ck["B"]["mean_median_rel"],
                          improvement_points=pct(ck["improvement"]), spread_among_random_networks_points=pct(ck["spread_a"]), spread_among_good_networks_points=pct(ck["spread_b"]),
                          pairs_where_good_is_better=ck["pairs_b_better"], pairs=ck["pairs"]))
    # Write the table.
    write_csv(pd.DataFrame(srows), data, "fig4_check_summary")
    # fig 5: the rounds
    # The rounds table of both runs.
    rr = []
    # Copy each run's rounds, row by row.
    for cut, r in ((15, r15), (26, r26)):
        for _, row in r.iterrows():
            rr.append(dict(max_error_percent=cut, round=int(row["round"]), graded_pictures=int(row["graded"]), good_pictures=int(row["good"]), good_share_percent=row["good_share_percent"],
                           median_error_percent=row["median_error_percent"], changed_percent=row["changed_percent"]))
    # Write the table.
    write_csv(pd.DataFrame(rr), data, "fig5_rounds")
    # fig 6: is the good set only the easy pictures?
    # Three tables: the medians, the rank correlations and the distance shares.
    rows, corr, shares = [], [], []
    # For each run...
    for cut, summ, g in ((15, s15, g15), (26, s26, g26)):
        # ...copy the comparison table: good, not good and all pictures...
        for r in summ["easier"]["rows"]:
            rows.append(dict(max_error_percent=cut, quantity=r["what"], good=r["good"], not_good=r["not_good"], all_pictures=r["all"]))
        # ...the rank correlation of each thing with the error...
        for c, nm in (("sharpness", "sharpness"), ("dots", "dots"), ("distance_m", "distance_m")):
            corr.append(dict(max_error_percent=cut, quantity=nm, rank_correlation_with_picture_error=rank_corr(g.error_round2_percent, g[c])))
        # ...and the share of pictures in each distance band, for all pictures and for the good ones.
        for grp in ("all", "good"):
            # Each of the three bands.
            for lo, hi, v in zip((0, 3, 6), (3, 6, 12), summ["easier"]["band_shares"][grp][:3]):
                shares.append(dict(max_error_percent=cut, group=grp, band_low_m=lo, band_high_m=hi, share_percent=100 * v))
    # Write the three tables.
    write_csv(pd.DataFrame(rows), data, "fig6_good_vs_not_good_medians")
    write_csv(pd.DataFrame(corr), data, "fig6_rank_correlations")
    write_csv(pd.DataFrame(shares), data, "fig6_distance_band_shares")
    # fig 7: the data
    # One row for each recording: its pictures, its role and its fold.
    rec = pic15.groupby("recording").agg(pictures=("id", "count"), role=("role", "first"), fold=("fold", "first")).reset_index().sort_values("recording")
    # Write the table (the fold counted from 1, and only for the graded recordings).
    write_csv(pd.DataFrame({"order": np.arange(1, len(rec) + 1), "recording": rec.recording, "december_day": [day_number(n) for n in rec.recording], "pictures": rec.pictures.to_numpy(),
                            "role": rec.role.map({"graded": "folds", "test": "test"}), "fold": (rec.fold + 1).where(rec.role == "graded").to_numpy()}), data, "fig7_data_per_recording")
    # fig 8 / 9: the distance networks
    # Three tables: one row for each network, each distance band and each epoch.
    nets, bands, curves = [], [], []
    # Each network, smallest first.
    for d in sorted(diags, key=lambda d: (d["params"], d["epochs_run"])):
        # Its row: what it is, its errors, the simple rules to compare with, and the file it came from.
        nets.append(dict(trainer=d["trainer"], network=d["kind"], parameters=d["params"], epochs=d["epochs_run"], best_epoch=d["best_epoch"], training_frames=d["train_frames"], held_out_frames=d["held_frames"],
                         held_out_median_error_percent=d["held_out"], held_out_within_20_percent=d["within20"], held_out_bias_percent=d["bias"], training_frames_median_error_percent=d["training"],
                         row_only_rule_percent=d["row_only"], one_constant_answer_percent=d["constant"], scale_fix_whole_set_percent=d["fix_set"], scale_fix_per_recording_percent=d["fix_recording"],
                         scale_fix_per_frame_percent=d["fix_frame"], slope_ln_answer_on_ln_truth_held_out=d["slope_held"], slope_training=d["slope_train"], split=d["split"], source_file=d["file"]))
        # One row for each distance band...
        for lab, v in d["bands"].items():
            # ...with its lower and upper edge.
            lo, hi = band_edges(lab)
            bands.append(dict(trainer=d["trainer"], network=d["kind"], epochs=d["epochs_run"], band_low_m=lo, band_high_m=hi, dots=v["dots"], share_percent=v["share"],
                              median_error_percent=v["median"], bias_percent=v["bias"], within_20_percent=v["within20"]))
        # One row for each epoch.
        for ep, held, train in d["curve"]:
            curves.append(dict(trainer=d["trainer"], network=d["kind"], epochs=d["epochs_run"], epoch=ep, held_out_median_error_percent=held, training_median_error_percent=train))
    # Write the three tables.
    write_csv(pd.DataFrame(nets), data, "fig8_networks")
    write_csv(pd.DataFrame(bands), data, "fig8_error_by_distance")
    write_csv(pd.DataFrame(curves), data, "fig9_training_curves")
    # the run itself
    # The numbers that describe each run.
    nums = []
    # For each run...
    for cut, summ in ((15, s15), (26, s26)):
        # ...its good-set block...
        g = summ["good"]
        # ...the counts: recordings, pictures, the test group, folds, range, the good set's sizes and how long it ran...
        for k, v in (("recordings_used", summ["good"]["recordings"]), ("pictures_in_project", summ["pictures"]), ("pictures_gradable", summ["graded_pictures"]), ("test_recordings", len(summ["test"]["recordings"])),
                     ("test_pictures", summ["test"]["pictures"]), ("folds", len(summ["folds"])), ("max_range_m", summ["range_m"]), ("good_pictures", g["pictures"]), ("good_training_pictures", g["train_pictures"]),
                     ("good_training_recordings", g["train_recordings"]), ("good_validation_pictures", g["val_pictures"]), ("good_validation_recordings", g["val_recordings"]), ("run_seconds", summ["seconds"])):
            # ...one row for each.
            nums.append(dict(max_error_percent=cut, name=k, value=v))
        # Then each setting the run used...
        for k in ("test_share", "folds", "rounds", "repeats", "train_pictures", "val_pictures", "val_share", "stop_growth", "seed", "epochs", "batch", "imgsz", "lr", "bins", "softness"):
            # ...named setting_<name>.
            nums.append(dict(max_error_percent=cut, name="setting_" + k, value=summ["settings"][k]))
    # Write the table.
    write_csv(pd.DataFrame(nums), data, "filter_test_run_numbers")
    # every graded picture's numbers (for histograms, scatter plots and your own questions): not copied to the report folder
    # The folder for every picture's numbers.
    per = os.path.join(out, "per_picture")
    # Make it.
    os.makedirs(per, exist_ok=True)
    # The columns to keep.
    keep = ["id", "recording", "index", "role", "fold", "error_round1_percent", "error_round2_percent", "distance_m", "dots", "sharpness", "good", "good_side"]
    # One file for each run.
    for cut, pic in ((15, pic15), (26, pic26)):
        # Write it.
        pic[keep].to_csv(os.path.join(per, f"pictures_max{cut}.csv"), index=False)
        print("wrote", os.path.join(per, f"pictures_max{cut}.csv"))


def main():
    # The command-line options.
    ap = argparse.ArgumentParser()
    ap.add_argument("--max15", required=True)
    ap.add_argument("--max26", required=True)
    ap.add_argument("--diag", default="")
    ap.add_argument("--out", required=True)
    # Read them.
    a = ap.parse_args()
    # Make the output folder.
    os.makedirs(a.out, exist_ok=True)
    # Load each run: its table of pictures and its summary.
    pic15, s15 = load_run(a.max15)
    pic26, s26 = load_run(a.max26)
    # Each run's rounds table.
    r15, r26 = pd.read_csv(os.path.join(a.max15, "rounds.csv")), pd.read_csv(os.path.join(a.max26, "rounds.csv"))
    # The graded pictures of each run (not the test group).
    g15, g26 = pic15[pic15.role == "graded"].copy(), pic26[pic26.role == "graded"].copy()
    # Stop if round 1 differs: the two runs must be on the same dataset with the same settings except the maximum error.
    assert (g15.error_round1_percent.to_numpy() == g26.error_round1_percent.to_numpy()).all(), "round 1 is not the same in the two runs: they must be runs on the same dataset with the same settings except the maximum error"
    # Check that each run really used the cut-off its label says...
    for name, summ, want in (("--max15", s15, 15.0), ("--max26", s26, 26.0)):
        # The maximum error the run used.
        got = (summ.get("settings") or {}).get("max_error")
        # It differs from the label: warn.
        if got is not None and abs(float(got) - want) > 1e-9:
            print(f"WARNING: {name} is a run with maximum error {got:g} %, but the charts and tables are labelled {want:g} %.  The numbers are the run's; the labels are wrong.")
    # The random-picture networks should be the same in both runs: say so if they are not.
    if s15["check"]["A"]["median_rel"] != s26["check"]["A"]["median_rel"]:
        print("NOTE: the random-picture networks (A) are not the same in the two runs, so the charts compare A of one run with A of the other run's good pictures; "
              "in the report's runs they were identical (the same pictures, because both good sets were large enough to fill the 3,000 pictures of a network).")
    # Draw the Filter test charts, figures 1 to 7.
    fig_error_distribution(g15, s15, s26, a.out)
    fig_threshold_curve(g15, s15, s26, r15, r26, a.out)
    fig_recordings(s15, s26, a.out)
    fig_ab_test(s15, s26, a.out)
    fig_rounds(r15, r26, a.out)
    fig_easy(g15, g26, s15, s26, a.out)
    fig_data(pic15, s15, a.out)
    # The facts file's contents: the numbers behind the charts.
    facts = {"filter_test": {}, "networks": []}
    # For each run...
    for tag, pic, g, summ, rr in (("max15", pic15, g15, s15, r15), ("max26", pic26, g26, s26, r26)):
        # ...its picture counts, good set, rounds, check results and rank correlations.
        facts["filter_test"][tag] = {
            "pictures": int(len(pic)), "recordings": int(pic.recording.nunique()), "graded": int(len(g)), "test_pictures": int((pic.role == "test").sum()),
            "good": summ["good"], "rounds": summ["rounds"], "check": {k: v for k, v in summ["check"].items() if k in ("pairs_b_better", "pairs", "improvement", "spread_a", "spread_b")},
            "A_median_rel": summ["check"]["A"]["median_rel"], "B_median_rel": summ["check"]["B"]["median_rel"], "A_bands": summ["check"]["A"]["bands"], "B_bands": summ["check"]["B"]["bands"],
            "A_within_20": summ["check"]["A"]["within_20"], "B_within_20": summ["check"]["B"]["within_20"], "seconds": summ["seconds"],
            "rank_corr_error_vs_sharpness_dots_distance": [round(rank_corr(g.error_round2_percent, g[c]), 3) for c in ("sharpness", "dots", "distance_m")],
        }
    # The round 1 median error...
    facts["filter_test"]["round1_median_error_percent"] = float(np.median(g15.error_round1_percent))
    # ...and the share of pictures at or under several cut-offs.
    facts["filter_test"]["round1_share_at_or_under_percent"] = {str(t): round(100.0 * float((g15.error_round1_percent <= t).mean()), 2) for t in (5, 10, 15, 20, 26, 30, 40, 50)}
    # The network diagnostics.
    diags = []
    # Only when a folder of them was given.
    if a.diag:
        # Read each diagnostic file...
        for p in sorted(glob.glob(os.path.join(a.diag, "lidar_*_diagnostic*.txt"))):
            diags.append(parse_diag(p))
        # ...draw the two network charts...
        fig_networks(diags, a.out)
        fig_curves(diags, a.out)
        # ...and add each network's numbers to the facts (without its curve).
        facts["networks"] = [{k: v for k, v in d.items() if k != "curve"} for d in diags]
    # Write every chart's numbers as CSV files.
    export_tables(a.out, pic15, pic26, g15, g26, s15, s26, r15, r26, diags)
    # Write the facts file.
    with open(os.path.join(a.out, "facts.json"), "w", encoding="utf-8") as f:
        json.dump(facts, f, indent=1, default=float)
    # small tables the documents use
    # Each recording's good count and share in the 15 % run...
    rec = pd.DataFrame(s15["easier"]["recordings"])[["recording", "pictures", "good", "good_share"]].rename(columns={"good": "good_15", "good_share": "share_15"})
    # ...and in the 26 % run...
    rec26 = pd.DataFrame(s26["easier"]["recordings"])[["recording", "good", "good_share"]].rename(columns={"good": "good_26", "good_share": "share_26"})
    # ...side by side in table_recordings.csv.
    rec.merge(rec26, on="recording").to_csv(os.path.join(a.out, "table_recordings.csv"), index=False)
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "matlab")          # the data dictionary and the MATLAB loader go next to the tables
    # When that folder exists, copy its files into the data folder.
    if os.path.isdir(here):
        for n in os.listdir(here):
            shutil.copyfile(os.path.join(here, n), os.path.join(a.out, "data", n))
    print("done")


if __name__ == "__main__":
    # Run it.
    main()
