"""
Generate crisp vector PDF figures (Figs. 3-6) directly from canonical Phase 13B run
`phase13b_full_20261127_141045_379088` tables and JSON outputs.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
FIG_DIR = BASE_DIR / "figures"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def make_fig3_region_latency() -> None:
    rows = {r["method"]: r for r in load_csv(DATA_DIR / "tables" / "reference_plane_ablation.csv")}
    methods = [
        ("B_ols_plane", "OLS"),
        ("C_ransac_baseline", "RANSAC"),
        ("D_optimized_msac_ransac", "Optimized"),
    ]
    labels = [m[1] for m in methods]
    means = [float(rows[m[0]]["mean_latency_ms"]) for m in methods]
    p95s = [float(rows[m[0]]["p95_latency_ms"]) for m in methods]

    x = np.arange(len(labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    b1 = ax.bar(x - width / 2, means, width, label="Mean", color="#2B5B84", edgecolor="black", linewidth=0.5)
    b2 = ax.bar(x + width / 2, p95s, width, label="P95", color="#A9C1D4", edgecolor="black", linewidth=0.5)

    for rect in list(b1) + list(b2):
        h = rect.get_height()
        ax.annotate(
            f"{h:.2f}",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.2,
        )

    ax.set_ylabel("Latency (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(p95s) * 1.18)
    ax.yaxis.grid(True, linestyle="--", alpha=0.45, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=2, loc="upper left")

    fig.tight_layout(pad=0.35)
    fig.savefig(FIG_DIR / "fig3_region_latency.pdf")
    plt.close(fig)


def make_fig4_depth_tradeoff() -> None:
    rows = {r["arm"]: r for r in load_csv(DATA_DIR / "tables" / "depth_resolution_ablation.csv")}

    specs = [
        ("midas_256_fp32", "M256 / 32", "s", "#D95F02", (6, 4), "left"),
        ("midas_256_fp16", "M256 / 16", "s", "#D95F02", (0, -11), "center"),
        ("dav2_266_fp16", "D266 / 16", "o", "#2B5B84", (6, -3), "left"),
        ("dav2_336_fp16", "D336 / 16", "o", "#1B9E77", (7, -6), "left"),
        ("dav2_336_fp32", "D336 / 32", "^", "#2B5B84", (-6, 5), "right"),
        ("dav2_392_fp16", "D392 / 16", "o", "#2B5B84", (6, 4), "left"),
        ("dav2_518_fp16", "D518 / 16", "o", "#2B5B84", (-4, -11), "right"),
    ]

    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    for arm_id, label, marker, color, offset, ha in specs:
        r = rows[arm_id]
        mx = float(r["inference_ms_mean"])
        cov = float(r["fresh_valid_coverage_pct"])
        ms = 48 if arm_id == "dav2_336_fp16" else 36
        ax.scatter([mx], [cov], marker=marker, s=ms, color=color, edgecolors="black", linewidths=0.55, zorder=3)
        ax.annotate(
            label,
            xy=(mx, cov),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=7.3,
        )

    ax.set_xlabel("Mean inference latency (ms)")
    ax.set_ylabel("Fresh-valid coverage (%)")
    ax.set_xlim(0, 165)
    ax.set_ylim(20, 74)
    ax.grid(True, linestyle="--", alpha=0.45, linewidth=0.5)
    ax.set_axisbelow(True)

    fig.tight_layout(pad=0.35)
    fig.savefig(FIG_DIR / "fig4_depth_tradeoff.pdf")
    plt.close(fig)


def make_fig5_scheduler_states() -> None:
    rows = {r["strategy"]: r for r in load_csv(DATA_DIR / "tables" / "scheduler_ablation.csv")}
    order = [
        ("E_budget_aware", "Budget-aware"),
        ("D_track_aware", "Track-aware"),
        ("C_fixed_interval", "Fixed"),
        ("B_candidate_gated", "Candidate"),
        ("A_always_on", "Always-on"),
    ]
    cats = [
        ("fresh_valid_count", "Fresh valid", "#2B5B84"),
        ("cached_valid_count", "Cached valid", "#9ECAE1"),
        ("fresh_invalid_count", "Fresh invalid", "#E5B475"),
        ("expired_count", "Expired", "#9E5E4E"),
        ("not_evaluated_count", "Not evaluated", "#C7C7C7"),
    ]

    y = np.arange(len(order))
    left = np.zeros(len(order), dtype=float)

    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    for key, cname, color in cats:
        vals = np.array([float(rows[s[0]][key]) for s in order])
        ax.barh(y, vals, left=left, height=0.58, label=cname, color=color, edgecolor="white", linewidth=0.4)
        left += vals

    ax.set_yticks(y)
    ax.set_yticklabels([s[1] for s in order])
    ax.set_xlabel("Observations")
    ax.set_xlim(0, 480)
    ax.xaxis.grid(True, linestyle="--", alpha=0.45, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.48, -0.22), fontsize=7.5)

    fig.tight_layout(pad=0.35)
    fig.savefig(FIG_DIR / "fig5_scheduler_states.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig6_quality_categories() -> None:
    data = json.loads((DATA_DIR / "result_quality_geo_maint.json").read_text(encoding="utf-8"))
    dists = data["phase9_quality_ablation"]["exploratory_0f286074_full"]["distributions"]
    variants = [
        ("E_conservative_gated", "Conservative"),
        ("D_missing_penalized", "Missing penalty"),
        ("C_deployed", "Deployed"),
    ]
    cats = [
        ("HIGH_QUALITY", "High", "#2B5B84"),
        ("MODERATE_QUALITY", "Moderate", "#9ECAE1"),
        ("INVALID", "Invalid", "#E5B475"),
        ("INSUFFICIENT_EVIDENCE", "Insufficient", "#C7C7C7"),
    ]

    y = np.arange(len(variants))
    left = np.zeros(len(variants), dtype=float)

    fig, ax = plt.subplots(figsize=(3.45, 2.25))
    for key, cname, color in cats:
        vals = np.array([float(dists[v[0]].get(key, 0)) for v in variants])
        ax.barh(y, vals, left=left, height=0.55, label=cname, color=color, edgecolor="white", linewidth=0.4)
        left += vals

    ax.set_yticks(y)
    ax.set_yticklabels([v[1] for v in variants])
    ax.set_xlabel("Observations")
    ax.set_xlim(0, 810)
    ax.xaxis.grid(True, linestyle="--", alpha=0.45, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.48, -0.25), fontsize=7.5)

    fig.tight_layout(pad=0.35)
    fig.savefig(FIG_DIR / "fig6_quality_categories.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_fig3_region_latency()
    make_fig4_depth_tradeoff()
    make_fig5_scheduler_states()
    make_fig6_quality_categories()
    print("Generated vector PDF plots in", FIG_DIR)


if __name__ == "__main__":
    main()
