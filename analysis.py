#!/usr/bin/env python3
"""
PredPrey Analysis Tool
Beautiful multi-run analysis with correlation, evolution trends,
and Lotka-Volterra phase portraits.
"""

import os
import sys
import glob
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
from scipy import stats
from scipy.signal import savgol_filter

matplotlib.use("Qt5Agg")
plt.style.use("dark_background")

FONT_TITLE = 16
FONT_AXIS = 11
FONT_LABEL = 10
FONT_TICK = 9
FONT_CBUF = 8

PREY_COLOR = "#4ade80"
PRED_COLOR = "#f87171"
PREY_FILL = "#4ade8033"
PRED_FILL = "#f8717133"
ACCENT = "#a78bfa"
SECONDARY = "#38bdf8"
GRID_COLOR = "#ffffff18"
TEXT_COLOR = "#e2e8f0"

CATEGORY_COLORS = {
    "Population": ["#4ade80", "#f87171"],
    "Speed": ["#86efac", "#fca5a5"],
    "Size": ["#34d399", "#fb923c"],
    "Metabolism": ["#6ee7b7", "#fdba74"],
}

RUN_COLOR_MAP = {
    0: ["#4ade80", "#f87171"],
    1: ["#38bdf8", "#fb7185"],
    2: ["#a78bfa", "#facc15"],
    3: ["#34d399", "#f97316"],
    4: ["#60a5fa", "#e879f9"],
    5: ["#2dd4bf", "#f43f5e"],
}


def load_all_runs(logs_dir):
    pattern = os.path.join(logs_dir, "*.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"No CSV files found in {logs_dir}")
        sys.exit(1)

    runs = []
    for f in files:
        df = pd.read_csv(f)
        df["run"] = os.path.basename(f).replace(".csv", "")
        runs.append(df)
    return runs


def moving_average(series, window=31):
    if len(series) < window:
        return series.values
    return pd.Series(series).rolling(window, min_periods=1, center=True).mean().values


def pearson_safe(x, y):
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan, np.nan
    r, p = stats.pearsonr(x, y)
    return r, p


def population_chart(ax, df, run_label="", window=31):
    t = df["time_s"].values
    prey = moving_average(df["prey"], window)
    pred = moving_average(df["pred"], window)

    ax.fill_between(t, prey, alpha=0.15, color=PREY_COLOR)
    ax.fill_between(t, pred, alpha=0.15, color=PRED_COLOR)
    ax.plot(t, prey, color=PREY_COLOR, linewidth=1.8, label="Prey")
    ax.plot(t, pred, color=PRED_COLOR, linewidth=1.8, label="Predator")

    if run_label:
        ax.text(
            0.02,
            0.97,
            run_label,
            transform=ax.transAxes,
            fontsize=8,
            va="top",
            color=TEXT_COLOR,
            alpha=0.6,
        )

    ax.set_xlabel("Time (s)", fontsize=FONT_LABEL, color=TEXT_COLOR)
    ax.set_ylabel("Population", fontsize=FONT_LABEL, color=TEXT_COLOR)
    ax.tick_params(labelsize=FONT_TICK, colors=TEXT_COLOR)
    ax.legend(fontsize=FONT_TICK, framealpha=0.3)
    ax.grid(True, color=GRID_COLOR, linewidth=0.5)


def trait_chart(ax, df, col_prey, col_pred, ylabel, window=31):
    t = df["time_s"].values
    p_y = moving_average(df[col_prey], window)
    r_y = moving_average(df[col_pred], window)

    ax.plot(t, p_y, color=PREY_COLOR, linewidth=1.6, label="Prey")
    ax.plot(t, r_y, color=PRED_COLOR, linewidth=1.6, label="Predator")
    ax.set_xlabel("Time (s)", fontsize=FONT_LABEL, color=TEXT_COLOR)
    ax.set_ylabel(ylabel, fontsize=FONT_LABEL, color=TEXT_COLOR)
    ax.tick_params(labelsize=FONT_TICK, colors=TEXT_COLOR)
    ax.legend(fontsize=FONT_TICK, framealpha=0.3)
    ax.grid(True, color=GRID_COLOR, linewidth=0.5)


def phase_portrait(ax, df):
    prey = df["prey"].values
    pred = df["pred"].values
    t = df["time_s"].values

    points = np.array(list(zip(prey, pred)))
    colors = t
    sc = ax.scatter(prey, pred, c=colors, cmap="plasma", s=4, alpha=0.7)
    ax.plot(
        prey[0], pred[0], "o", color=PREY_COLOR, markersize=8, label="Start", zorder=5
    )
    ax.plot(
        prey[-1], pred[-1], "s", color=PRED_COLOR, markersize=8, label="End", zorder=5
    )

    ax.set_xlabel("Prey", fontsize=FONT_LABEL, color=TEXT_COLOR)
    ax.set_ylabel("Predator", fontsize=FONT_LABEL, color=TEXT_COLOR)
    ax.tick_params(labelsize=FONT_TICK, colors=TEXT_COLOR)
    ax.legend(fontsize=FONT_TICK, framealpha=0.3)
    ax.grid(True, color=GRID_COLOR, linewidth=0.5)
    plt.colorbar(sc, ax=ax, label="Time (s)", shrink=0.8)


def correlation_heatmap(ax, df, columns):
    cols = [c for c in columns if c in df.columns]
    data = df[cols].dropna()

    corr = np.zeros((len(cols), len(cols)))
    for i, ci in enumerate(cols):
        for j, cj in enumerate(cols):
            corr[i, j], _ = pearson_safe(data[ci].values, data[cj].values)

    im = ax.imshow(corr, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(
        cols, rotation=45, ha="right", fontsize=FONT_CBUF, color=TEXT_COLOR
    )
    ax.set_yticklabels(cols, fontsize=FONT_CBUF, color=TEXT_COLOR)
    ax.tick_params(colors=TEXT_COLOR)

    for i in range(len(cols)):
        for j in range(len(cols)):
            val = corr[i, j]
            if np.isnan(val):
                ax.text(
                    j,
                    i,
                    "—",
                    ha="center",
                    va="center",
                    fontsize=FONT_CBUF,
                    color=TEXT_COLOR,
                )
            else:
                ax.text(
                    j,
                    i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    fontsize=FONT_CBUF,
                    color="white" if abs(val) > 0.5 else TEXT_COLOR,
                )

    plt.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")


def run_summary(df, run_name):
    duration = df["time_s"].iloc[-1] if len(df) > 1 else 0
    peak_prey = int(df["prey"].max())
    peak_pred = int(df["pred"].max())
    end_prey = int(df["prey"].iloc[-1])
    end_pred = int(df["pred"].iloc[-1])

    def first_last(col):
        first = df[col].iloc[0]
        last = df[col].iloc[-1]
        delta = last - first
        sign = "+" if delta > 0 else ""
        return f"{first:.3f} → {last:.3f} ({sign}{delta:.3f})"

    spd_prey = first_last("avg_spd_prey")
    spd_pred = first_last("avg_spd_pred")
    rad_prey = first_last("avg_rad_prey")
    rad_pred = first_last("avg_rad_pred")
    met_prey = first_last("avg_met_prey")
    met_pred = first_last("avg_met_pred")

    r_prey_pred, _ = pearson_safe(df["prey"].values, df["pred"].values)
    corr_str = f"{r_prey_pred:.3f}" if not np.isnan(r_prey_pred) else "—"

    lines = [
        f"  Run: {run_name}",
        f"  Duration: {duration:.1f}s",
        f"  Peak — Prey: {peak_prey}, Predator: {peak_pred}",
        f"  Final — Prey: {end_prey}, Predator: {end_pred}",
        f"  Corr(prey,pred): {corr_str}",
        f"  Speed — Prey: {spd_prey}",
        f"         Pred: {spd_pred}",
        f"  Radius — Prey: {rad_prey}",
        f"         Pred: {rad_pred}",
        f"  Metab  — Prey: {met_prey}",
        f"         Pred: {met_pred}",
    ]
    return "\n".join(lines)


def plot_all_runs(runs):
    n = len(runs)

    fig = plt.figure(figsize=(20, 14), facecolor="#0f172a")
    fig.suptitle(
        "PredPrey Simulation — All Runs Overview",
        fontsize=FONT_TITLE + 2,
        color="white",
        y=0.98,
    )

    gs = gridspec.GridSpec(
        3,
        4,
        figure=fig,
        hspace=0.5,
        wspace=0.4,
        left=0.06,
        right=0.98,
        top=0.93,
        bottom=0.06,
    )

    titles = ["Population", "Avg Speed", "Avg Radius", "Avg Metabolism"]
    cols = [
        ("prey", "pred"),
        ("avg_spd_prey", "avg_spd_pred"),
        ("avg_rad_prey", "avg_rad_pred"),
        ("avg_met_prey", "avg_met_pred"),
    ]
    yunits = ["Count", "Speed (u/s)", "Radius (px)", "Metabolism (u/s)"]

    for row in range(2):
        for col in range(4):
            ax = fig.add_subplot(gs[row, col])
            c0, c1 = RUN_COLOR_MAP[col % len(RUN_COLOR_MAP)]

            if row == 0:
                for r_idx, df in enumerate(runs):
                    run_df = df[cols[col][0]].dropna()
                    t = df["time_s"].values[: len(run_df)]
                    p = moving_average(run_df, 21)
                    ci = r_idx % len(RUN_COLOR_MAP)
                    color_pair = list(RUN_COLOR_MAP.values())[ci]
                    ax.plot(
                        t,
                        p,
                        color=color_pair[0],
                        linewidth=1.2,
                        alpha=0.6 if n > 1 else 1.0,
                        label=f"Run {r_idx}",
                    )
                ax.set_title(titles[col], fontsize=FONT_AXIS, color="white", pad=6)
                ax.set_xlabel("Time (s)", fontsize=FONT_LABEL, color=TEXT_COLOR)
                ax.set_ylabel(yunits[col], fontsize=FONT_LABEL, color=TEXT_COLOR)
                ax.tick_params(labelsize=FONT_TICK, colors=TEXT_COLOR)
                ax.grid(True, color=GRID_COLOR, linewidth=0.5)
                if col == 0:
                    ax.legend(fontsize=7, framealpha=0.3, ncol=2)
            else:
                for r_idx, df in enumerate(runs):
                    t = df["time_s"].values
                    p = moving_average(df[cols[col][0]], 21)
                    r = moving_average(df[cols[col][1]], 21)
                    ci = r_idx % len(RUN_COLOR_MAP)
                    color_pair = list(RUN_COLOR_MAP.values())[ci]
                    ax.plot(t, p, color=color_pair[0], linewidth=1.2, alpha=0.7)
                    ax.plot(t, r, color=color_pair[1], linewidth=1.2, alpha=0.7)
                ax.set_title(titles[col], fontsize=FONT_AXIS, color="white", pad=6)
                ax.set_xlabel("Time (s)", fontsize=FONT_LABEL, color=TEXT_COLOR)
                ax.set_ylabel(yunits[col], fontsize=FONT_LABEL, color=TEXT_COLOR)
                ax.tick_params(labelsize=FONT_TICK, colors=TEXT_COLOR)
                ax.grid(True, color=GRID_COLOR, linewidth=0.5)

    ax_phase = fig.add_subplot(gs[2, :2])
    ax_corr = fig.add_subplot(gs[2, 2:])
    ax_phase.set_facecolor("#1e293b")
    ax_corr.set_facecolor("#1e293b")

    combined = pd.concat(runs, ignore_index=True)
    phase_portrait(
        ax_phase, combined.groupby("run").mean(numeric_only=True).reset_index()
    )
    ax_phase.set_facecolor("#1e293b")

    all_cols = [
        "prey",
        "pred",
        "avg_spd_prey",
        "avg_spd_pred",
        "avg_rad_prey",
        "avg_rad_pred",
        "avg_met_prey",
        "avg_met_pred",
    ]
    correlation_heatmap(ax_corr, combined, all_cols)

    return fig


def plot_single_run(df, run_name):
    fig = plt.figure(figsize=(20, 12), facecolor="#0f172a")
    fig.suptitle(f"Run: {run_name}", fontsize=FONT_TITLE + 2, color="white", y=0.98)

    gs = gridspec.GridSpec(
        3,
        4,
        figure=fig,
        hspace=0.55,
        wspace=0.4,
        left=0.06,
        right=0.98,
        top=0.92,
        bottom=0.06,
    )

    ax_pop = fig.add_subplot(gs[0, :2])
    ax_spd = fig.add_subplot(gs[0, 2:])
    ax_rad = fig.add_subplot(gs[1, :2])
    ax_met = fig.add_subplot(gs[1, 2:])
    ax_phase = fig.add_subplot(gs[2, 0])
    ax_corr = fig.add_subplot(gs[2, 1])
    ax_ev = fig.add_subplot(gs[2, 2:])

    for ax in [ax_pop, ax_spd, ax_rad, ax_met, ax_ev]:
        ax.set_facecolor("#1e293b")
    ax_phase.set_facecolor("#1e293b")
    ax_corr.set_facecolor("#1e293b")

    population_chart(ax_pop, df)
    trait_chart(ax_spd, df, "avg_spd_prey", "avg_spd_pred", "Avg Speed (u/s)")
    trait_chart(ax_rad, df, "avg_rad_prey", "avg_rad_pred", "Avg Radius (px)")
    trait_chart(ax_met, df, "avg_met_prey", "avg_met_pred", "Avg Metabolism (u/s)")
    phase_portrait(ax_phase, df)

    all_cols = [
        "prey",
        "pred",
        "avg_spd_prey",
        "avg_spd_pred",
        "avg_rad_prey",
        "avg_rad_pred",
        "avg_met_prey",
        "avg_met_pred",
    ]
    correlation_heatmap(ax_corr, df, all_cols)

    t = df["time_s"].values
    ax_ev.plot(
        t,
        moving_average(df["avg_spd_prey"], 31),
        color=PREY_COLOR,
        linewidth=1.8,
        label="Speed Prey",
    )
    ax_ev.plot(
        t,
        moving_average(df["avg_spd_pred"], 31),
        color=PRED_COLOR,
        linewidth=1.8,
        label="Speed Pred",
    )
    ax_ev.set_xlabel("Time (s)", fontsize=FONT_LABEL, color=TEXT_COLOR)
    ax_ev.set_ylabel("Trait Value", fontsize=FONT_LABEL, color=TEXT_COLOR)
    ax_ev.legend(fontsize=FONT_TICK, framealpha=0.3)
    ax_ev.grid(True, color=GRID_COLOR, linewidth=0.5)
    ax_ev.set_title("Trait Evolution", fontsize=FONT_AXIS, color="white")

    summary = run_summary(df, run_name)
    bbox_color = "#1e293b"

    return fig


def analysis_window(runs):
    print("\n" + "=" * 60)
    print("  PREDPREY SIMULATION ANALYSIS")
    print("=" * 60)
    for i, df in enumerate(runs):
        print(f"\n{run_summary(df, df['run'].iloc[0])}")
    print("\n" + "=" * 60)


def main():
    parser = argparse.ArgumentParser(description="PredPrey Analysis Tool")
    parser.add_argument(
        "--logs", default="logs", help="Path to logs directory (default: logs)"
    )
    parser.add_argument(
        "--run",
        type=int,
        default=None,
        help="Show only a specific run by index (0-based)",
    )
    parser.add_argument("--save", default=None, help="Save combined chart to PNG path")
    args = parser.parse_args()

    base = Path(__file__).parent.resolve()
    logs = Path(args.logs) if Path(args.logs).is_absolute() else (base / args.logs)

    runs = load_all_runs(str(logs))
    print(f"Loaded {len(runs)} run(s) from {logs}")

    analysis_window(runs)

    fig_overview = plot_all_runs(runs)

    if args.save:
        fig_overview.savefig(
            args.save, dpi=150, bbox_inches="tight", facecolor="#0f172a"
        )
        print(f"Saved overview to {args.save}")

    if args.run is not None:
        if 0 <= args.run < len(runs):
            fig_single = plot_single_run(runs[args.run], runs[args.run]["run"].iloc[0])
        else:
            print(f"Run index {args.run} out of range (0-{len(runs) - 1})")
            return

    plt.show()
    print("\nDone.")


if __name__ == "__main__":
    main()
