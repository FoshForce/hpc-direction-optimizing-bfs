#!/usr/bin/env python3
"""Summarize BFS timing results and draw runtime / speedup / efficiency plots.

Usage:
    python3 experiments/scripts/plot_results.py

Reads  experiments/results/raw_data.csv  (columns: run, workload, threads, time_s)
Writes experiments/results/summary.csv and experiments/figures/*.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw_data.csv"
SUMMARY = ROOT / "results" / "summary.csv"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

WORKLOADS = ["1x", "2x", "4x"]
COLORS = {"1x": "#2a6fdb", "2x": "#e07b39", "4x": "#3a9d5d"}


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    s = (df.groupby(["workload", "threads"])["time_s"]
           .agg(mean="mean", sd="std", n="count")
           .reset_index())
    s["cv_pct"] = 100 * s["sd"] / s["mean"]
    t1 = s[s.threads == 1].set_index("workload")["mean"]
    s["speedup"] = s.apply(lambda r: t1[r.workload] / r["mean"], axis=1)
    s["efficiency_pct"] = 100 * s["speedup"] / s["threads"]
    # Karp-Flatt metric: experimentally determined serial fraction
    s["karp_flatt"] = s.apply(
        lambda r: ((1 / r.speedup) - (1 / r.threads)) / (1 - 1 / r.threads)
        if r.threads > 1 else float("nan"), axis=1)
    return s.round(4)


def style(ax, ylabel, title):
    ax.set_xlabel("Threads (OMP_NUM_THREADS)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks([1, 2, 3, 4])
    ax.grid(alpha=0.3)
    ax.legend()


def main():
    df = pd.read_csv(RAW)
    s = summarize(df)
    s.to_csv(SUMMARY, index=False)
    print(s.to_string(index=False))

    # 1) Runtime with error bars (±1 SD)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for w in WORKLOADS:
        d = s[s.workload == w]
        ax.errorbar(d.threads, d["mean"], yerr=d.sd, marker="o", capsize=4,
                    color=COLORS[w], label=f"workload {w}")
    style(ax, "Time (s), mean of 10 runs", "BFS runtime vs. threads (scale 20)")
    fig.tight_layout(); fig.savefig(FIG / "runtime.png", dpi=150); plt.close(fig)

    # 2) Speedup vs. ideal
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.plot([1, 4], [1, 4], "k--", lw=1, label="ideal (linear)")
    for w in WORKLOADS:
        d = s[s.workload == w]
        ax.plot(d.threads, d.speedup, marker="o", color=COLORS[w], label=f"workload {w}")
    style(ax, "Speedup  T(1) / T(p)", "Speedup of direction-optimizing BFS")
    fig.tight_layout(); fig.savefig(FIG / "speedup.png", dpi=150); plt.close(fig)

    # 3) Parallel efficiency
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.axhline(100, color="k", ls="--", lw=1, label="ideal (100%)")
    for w in WORKLOADS:
        d = s[s.workload == w]
        ax.plot(d.threads, d.efficiency_pct, marker="o", color=COLORS[w], label=f"workload {w}")
    ax.set_ylim(0, 110)
    style(ax, "Parallel efficiency (%)", "Parallel efficiency = speedup / threads")
    fig.tight_layout(); fig.savefig(FIG / "efficiency.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
