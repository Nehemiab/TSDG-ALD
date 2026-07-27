import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Plot moving-window V8 evaluation metrics.")
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--bins", type=int, default=100)
    parser.add_argument("--rolling", type=int, default=5)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--formats", default="png,pdf,svg")
    return parser.parse_args()


def load_window_metrics(result_dir):
    frames = []
    for path in sorted(Path(result_dir).glob("*_predictions.csv")):
        df = pd.read_csv(path)
        df = df[df["label_mask"]].copy()
        if df.empty:
            continue
        df["abs_err"] = (df["pred"] - df["target"]).abs()
        df["sq_err"] = (df["pred"] - df["target"]) ** 2
        grouped = (
            df.groupby(["asset_id", "mode", "start"], as_index=False)
            .agg(mae=("abs_err", "mean"), rmse=("sq_err", lambda x: float(np.sqrt(np.mean(x)))))
        )
        max_start = grouped.groupby("asset_id")["start"].transform("max")
        grouped["progress"] = np.where(max_start > 0, grouped["start"] / max_start, 0.0)
        frames.append(grouped)
    if not frames:
        raise ValueError(f"No prediction CSVs found in {result_dir}")
    return pd.concat(frames, ignore_index=True)


def aggregate_by_progress(window_df, bins, rolling):
    out = window_df.copy()
    out["progress_bin"] = pd.cut(out["progress"], bins=np.linspace(0, 1, bins + 1), include_lowest=True, labels=False)
    agg = out.groupby(["mode", "progress_bin"], as_index=False).agg(
        progress=("progress", "mean"),
        mae=("mae", "mean"),
        rmse=("rmse", "mean"),
    )
    agg = agg.sort_values(["mode", "progress_bin"])
    if rolling > 1:
        for metric in ["mae", "rmse"]:
            agg[metric] = agg.groupby("mode")[metric].transform(
                lambda s: s.rolling(rolling, min_periods=1, center=True).mean()
            )
    return agg


def plot_metrics(agg, output_path):
    colors = {"no_adapt": "#3B82F6", "adapt": "#EF4444"}
    labels = {"no_adapt": "No Adapt", "adapt": "Online TTA"}
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for ax, metric, ylabel in zip(axes, ["mae", "rmse"], ["MAE", "RMSE"]):
        for mode in ["no_adapt", "adapt"]:
            mode_df = agg[agg["mode"] == mode]
            ax.plot(mode_df["progress"], mode_df[metric], label=labels[mode], color=colors[mode], linewidth=2)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)
        ax.legend()
    axes[-1].set_xlabel("Moving window position in V8 lifecycle")
    fig.suptitle("Moving-window V8 RMS Forecast Metrics")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main():
    args = parse_args()
    result_dir = Path(args.result_dir)
    window_df = load_window_metrics(result_dir)
    agg = aggregate_by_progress(window_df, args.bins, args.rolling)
    window_df.to_csv(result_dir / "moving_window_metrics.csv", index=False)
    agg.to_csv(result_dir / "moving_window_metrics_by_progress.csv", index=False)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    colors = {"no_adapt": "#3B82F6", "adapt": "#EF4444"}
    labels = {"no_adapt": "No Adapt", "adapt": "Online TTA"}
    for ax, metric, ylabel in zip(axes, ["mae", "rmse"], ["MAE", "RMSE"]):
        for mode in ["no_adapt", "adapt"]:
            mode_df = agg[agg["mode"] == mode]
            ax.plot(mode_df["progress"], mode_df[metric], label=labels[mode], color=colors[mode], linewidth=2)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)
        ax.legend()
    axes[-1].set_xlabel("Moving window position in V8 lifecycle")
    fig.suptitle("Moving-window V8 RMS Forecast Metrics")
    fig.tight_layout()
    for fmt in [item.strip().lower() for item in args.formats.split(",") if item.strip()]:
        fig.savefig(result_dir / f"moving_window_metrics.{fmt}", dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved moving-window metrics to {result_dir}")


if __name__ == "__main__":
    main()
