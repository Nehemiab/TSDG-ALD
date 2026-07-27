import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bearing_data import build_v8_cache


SEQ_LEN = 32
PRED_LEN = 10


def parse_args():
    parser = argparse.ArgumentParser(description="Plot V8 no-adaptation/adaptation fitting examples.")
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--asset-id", default="", help="Plot one asset only. Empty means all assets.")
    parser.add_argument("--horizons", default="1,5,10")
    parser.add_argument("--segment-quantiles", default="0.1,0.5,0.9")
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--formats", default="png,pdf,svg")
    return parser.parse_args()


def load_predictions(result_dir, asset_id):
    paths = sorted(Path(result_dir).glob("*_predictions.csv"))
    frames = []
    for path in paths:
        df = pd.read_csv(path)
        if asset_id and df["asset_id"].iloc[0] != asset_id:
            continue
        frames.append(df)
    if not frames:
        raise ValueError(f"No prediction files found for asset_id={asset_id!r}")
    out = pd.concat(frames, ignore_index=True)
    out["step"] = out["start"] + SEQ_LEN + out["horizon"] - 1
    return out[out["label_mask"]].copy()


def load_v8_series(asset_ids):
    cache = build_v8_cache()
    df = pd.read_csv(cache)
    df = df[df["asset_id"].isin(asset_ids)].copy()
    return df.sort_values(["asset_id", "step"])


def save_figure(fig, out_dir, stem, formats, dpi):
    for fmt in formats:
        fig.savefig(out_dir / f"{stem}.{fmt}", dpi=dpi, bbox_inches="tight")


def plot_horizon_fit(asset_pred, out_dir, horizons, formats, dpi):
    asset_id = asset_pred["asset_id"].iloc[0]
    fig, axes = plt.subplots(len(horizons), 1, figsize=(11, 3.2 * len(horizons)), sharex=True)
    if len(horizons) == 1:
        axes = [axes]

    for ax, horizon in zip(axes, horizons):
        h_df = asset_pred[asset_pred["horizon"] == horizon].copy()
        for mode, color, label in [
            ("no_adapt", "#3B82F6", "No Adapt"),
            ("adapt", "#EF4444", "Online TTA"),
        ]:
            mode_df = h_df[h_df["mode"] == mode].sort_values("step")
            ax.plot(mode_df["step"], mode_df["pred"], color=color, linewidth=1.5, label=label)
        target_df = h_df[h_df["mode"] == "no_adapt"].sort_values("step")
        ax.plot(target_df["step"], target_df["target"], color="#111827", linewidth=1.2, label="Target")
        ax.set_ylabel(f"h={horizon}")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper left")

    axes[-1].set_xlabel("V8 lifecycle step")
    fig.suptitle(f"{asset_id} - Horizon-wise RMS Fit")
    fig.tight_layout()
    save_figure(fig, out_dir, f"{asset_id}_horizon_fit", formats, dpi)
    plt.close(fig)


def pick_segment_starts(asset_pred, quantiles):
    starts = np.array(sorted(asset_pred["start"].unique()))
    if len(starts) == 0:
        return []
    picked = []
    for q in quantiles:
        idx = int(round(q * (len(starts) - 1)))
        picked.append(int(starts[idx]))
    return list(dict.fromkeys(picked))


def plot_forecast_segments(asset_pred, asset_series, out_dir, quantiles, formats, dpi):
    asset_id = asset_pred["asset_id"].iloc[0]
    starts = pick_segment_starts(asset_pred, quantiles)
    if not starts:
        return

    series = asset_series.set_index("step")["Vibration_RMS_m_s2"]
    fig, axes = plt.subplots(len(starts), 1, figsize=(11, 3.2 * len(starts)), sharex=False)
    if len(starts) == 1:
        axes = [axes]

    for ax, start in zip(axes, starts):
        hist_steps = np.arange(start, start + SEQ_LEN)
        future_steps = np.arange(start + SEQ_LEN, start + SEQ_LEN + PRED_LEN)
        hist = series.reindex(hist_steps)
        future = series.reindex(future_steps)

        ax.plot(hist_steps, hist, color="#6B7280", linewidth=1.5, label="History 32")
        ax.plot(future_steps, future, color="#111827", linewidth=1.8, label="Future Target")

        win_df = asset_pred[asset_pred["start"] == start].copy()
        for mode, color, label in [
            ("no_adapt", "#3B82F6", "No Adapt"),
            ("adapt", "#EF4444", "Online TTA"),
        ]:
            mode_df = win_df[win_df["mode"] == mode].sort_values("horizon")
            ax.plot(
                mode_df["step"],
                mode_df["pred"],
                marker="o",
                markersize=3,
                color=color,
                linewidth=1.6,
                label=label,
            )

        ax.axvline(start + SEQ_LEN - 0.5, color="#9CA3AF", linestyle="--", linewidth=1)
        ax.set_title(f"start={start}")
        ax.set_ylabel("RMS")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper left")

    axes[-1].set_xlabel("V8 lifecycle step")
    fig.suptitle(f"{asset_id} - 10-step Forecast Segments")
    fig.tight_layout()
    save_figure(fig, out_dir, f"{asset_id}_forecast_segments", formats, dpi)
    plt.close(fig)


def main():
    args = parse_args()
    result_dir = Path(args.result_dir)
    out_dir = result_dir / "fit_plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    horizons = [int(item) for item in args.horizons.split(",") if item]
    quantiles = [float(item) for item in args.segment_quantiles.split(",") if item]
    formats = [item.strip().lower() for item in args.formats.split(",") if item.strip()]
    pred = load_predictions(result_dir, args.asset_id)
    series_df = load_v8_series(pred["asset_id"].unique())

    for asset_id, asset_pred in pred.groupby("asset_id", sort=False):
        asset_pred = asset_pred.sort_values(["start", "mode", "horizon"])
        asset_series = series_df[series_df["asset_id"] == asset_id].copy()
        plot_horizon_fit(asset_pred, out_dir, horizons, formats, args.dpi)
        plot_forecast_segments(asset_pred, asset_series, out_dir, quantiles, formats, args.dpi)
        print(f"Saved fit plots for {asset_id}")

    print(f"Saved all plots to {out_dir}")


if __name__ == "__main__":
    main()
