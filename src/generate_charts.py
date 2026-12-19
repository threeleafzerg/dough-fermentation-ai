from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd

from train_model import compute_features

PALETTE = {
    "navy": "#1B365D",
    "gold": "#D97706",
    "teal": "#2A9D8F",
    "slate": "#64748B",
    "crimson": "#C0392B",
    "bg": "#FFFFFF",
    "grid": "#E2E8F0",
}


def configure_style() -> None:
    preferred = ["Noto Sans CJK SC", "Noto Sans CJK JP", "Microsoft YaHei", "PingFang SC", "SimHei", "DejaVu Sans"]
    available = {f.name for f in fm.fontManager.ttflist}
    chosen = [f for f in preferred if f in available] or ["DejaVu Sans"]
    plt.rcParams["font.sans-serif"] = chosen
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = PALETTE["bg"]
    plt.rcParams["axes.facecolor"] = PALETTE["bg"]
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.color"] = PALETTE["grid"]
    plt.rcParams["grid.linestyle"] = "--"
    plt.rcParams["grid.alpha"] = 0.8


def demo_subtitle(weights: Dict[str, object]) -> str:
    if weights.get("is_demo_weights", False):
        return " [SYNTHETIC DEMO DATA — Pre-Break Pipeline Test]"
    return f" [Model {weights.get('model_version', 'v1.0')}]"


def plot_temp_vs_time(df: pd.DataFrame, weights: Dict[str, object], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=200)
    tr = df[df["split"] == "train"]
    te = df[df["split"] == "test"]

    ax.scatter(tr["T_avg_early"], tr["T_target_min"], s=75, color=PALETTE["navy"], label="Modeling Batches (Train, n=12)", zorder=3)
    if not te.empty:
        ax.scatter(te["T_avg_early"], te["T_target_min"], s=95, marker="D", color=PALETTE["gold"], edgecolor="#FFFFFF", linewidth=0.8, label="Holdout Batches (Test, n=6)", zorder=4)

    lookup = weights["baselines"]["temp_lookup"]
    xs = sorted(float(k) for k in lookup.keys())
    ys = [float(lookup[str(int(x))]) for x in xs]
    ax.plot(xs, ys, color=PALETTE["teal"], linewidth=2.2, linestyle="-", marker="o", markersize=6, label="Temperature Group Median (Method B)", zorder=2)

    ax.set_title("Fermentation Endpoint Time vs. Early Ambient Temperature" + demo_subtitle(weights), fontsize=11.5, fontweight="bold", color=PALETTE["navy"], pad=12)
    ax.set_xlabel("Early Mean Ambient Air Temperature T_avg (C)", fontsize=10.5)
    ax.set_ylabel("Time to Target Ratio R = 1.80 (minutes)", fontsize=10.5)
    ax.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_method_mae(weights: Dict[str, object], out_path: Path) -> None:
    mae_map = weights.get("evaluation_summary", {}).get("mae_by_method", {})
    labels = [
        "A: Fixed Timer\n(Median)",
        "B: Temp Lookup\n(Per-Temp Median)",
        "C: Linear Rate\n(Extrapolation)",
        "D: Physics Ridge\n(AI Model)",
    ]
    keys = ["A_fixed", "B_temp_lookup", "C_linear_rate", "D_ridge"]
    vals = [float(mae_map.get(k) or 0.0) for k in keys]
    colors = [PALETTE["slate"], PALETTE["teal"], PALETTE["gold"], PALETTE["navy"]]

    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=200)
    bars = ax.bar(labels, vals, color=colors, width=0.56, zorder=3)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + max(vals) * 0.025, f"{val:.2f} min", ha="center", va="bottom", fontsize=10, fontweight="bold", color=PALETTE["navy"])

    ax.set_ylim(0, max(vals) * 1.18 + 1.0)
    ax.set_ylabel("Mean Absolute Error — MAE (minutes)", fontsize=10.5)
    ax.set_title("Holdout Test Error Comparison Across 4 Methods" + demo_subtitle(weights), fontsize=11.5, fontweight="bold", color=PALETTE["navy"], pad=12)
    ax.xaxis.grid(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_prediction_parity(weights: Dict[str, object], out_path: Path) -> None:
    per_batch = weights.get("evaluation_summary", {}).get("per_batch", [])
    actuals = [b["actual_min"] for b in per_batch]
    pred_b = [b["predictions_min"]["B_temp_lookup"] for b in per_batch]
    pred_c = [b["predictions_min"]["C_linear_rate"] for b in per_batch]
    pred_d = [b["predictions_min"]["D_ridge"] for b in per_batch]

    fig, ax = plt.subplots(figsize=(6.8, 5.2), dpi=200)
    if actuals:
        lo = min(actuals) - 10
        hi = max(actuals) + 10
        grid = np.linspace(lo, hi, 100)
        ax.plot(grid, grid, color="#475569", linestyle="--", linewidth=1.4, label="Ideal Prediction (y = x)")
        ax.fill_between(grid, grid - 5, grid + 5, color="#E2E8F0", alpha=0.55, label="+/- 5 min Target Band")

        ax.scatter(actuals, pred_b, s=70, marker="s", color=PALETTE["teal"], label="B: Temp Lookup", zorder=3)
        c_pts = [(a, p) for a, p in zip(actuals, pred_c) if p is not None]
        if c_pts:
            ax.scatter([p[0] for p in c_pts], [p[1] for p in c_pts], s=70, marker="^", color=PALETTE["gold"], label="C: Linear Rate", zorder=3)
        d_pts = [(a, p) for a, p in zip(actuals, pred_d) if p is not None]
        if d_pts:
            ax.scatter([p[0] for p in d_pts], [p[1] for p in d_pts], s=95, marker="o", color=PALETTE["navy"], edgecolor="#FFFFFF", linewidth=0.9, label="D: Physics Ridge (AI)", zorder=4)

        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)

    ax.set_xlabel("Actual Time to R = 1.80 (minutes)", fontsize=10.5)
    ax.set_ylabel("Predicted Time to R = 1.80 (minutes)", fontsize=10.5)
    ax.set_title("Predicted vs. Actual Endpoint Time (Holdout Test)" + demo_subtitle(weights), fontsize=11, fontweight="bold", color=PALETTE["navy"], pad=12)
    ax.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_ridge_weights(weights: Dict[str, object], out_path: Path) -> None:
    names = [
        "Early Ambient Temp (T_avg)",
        "Early Height Ratio (R_20)",
        "Early Expansion Rate (slope)",
    ]
    w_vals = [float(v) for v in weights["weights"]]
    colors = [PALETTE["navy"] if v < 0 else PALETTE["crimson"] for v in w_vals]

    fig, ax = plt.subplots(figsize=(7.6, 4.0), dpi=200)
    y_pos = np.arange(len(names))
    bars = ax.barh(y_pos, w_vals, color=colors, height=0.52, zorder=3)
    ax.axvline(0.0, color="#334155", linewidth=1.1)

    span = max(abs(v) for v in w_vals) if w_vals else 1.0
    for bar, val in zip(bars, w_vals):
        offset = -span * 0.04 if val < 0 else span * 0.04
        ha = "right" if val < 0 else "left"
        ax.text(val + offset, bar.get_y() + bar.get_height() / 2.0, f"{val:+.2f} min / SD", va="center", ha=ha, fontsize=9.8, fontweight="bold", color=PALETTE["navy"])

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(min(min(w_vals) * 1.38, -1.0), max(max(w_vals) * 1.35, 1.5))
    ax.set_xlabel("Standardized Ridge Weight (minutes change per +1 SD feature increase)", fontsize=9.8)
    ax.set_title("Learned Physics-Informed Ridge Weights" + demo_subtitle(weights), fontsize=11.5, fontweight="bold", color=PALETTE["navy"], pad=12)
    ax.yaxis.grid(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication charts for dough-fermentation-ai.")
    parser.add_argument("--data", type=Path, default=Path("data/demo_sample_data.csv"))
    parser.add_argument("--weights", type=Path, default=Path("models/model_weights.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("assets/charts"))
    args = parser.parse_args()

    configure_style()
    weights = json.loads(args.weights.read_text(encoding="utf-8"))
    df = pd.read_csv(args.data)
    df = compute_features(df, mid_minutes=weights["mid_minutes"], window_minutes=weights["window_minutes"])
    df = df[(df["status"].astype(str).str.lower() == "ok") & df["T_target_min"].notna()]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_temp_vs_time(df, weights, args.out_dir / "temp_vs_fermentation_time.png")
    plot_method_mae(weights, args.out_dir / "method_mae_comparison.png")
    plot_prediction_parity(weights, args.out_dir / "prediction_parity.png")
    plot_ridge_weights(weights, args.out_dir / "ridge_weights.png")
    print(f"Generated 4 charts in {args.out_dir}")


if __name__ == "__main__":
    main()
