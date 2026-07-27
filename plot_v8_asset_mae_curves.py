import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Plot per-asset moving-window MAE curves.")
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--rolling", type=int, default=15)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--formats", default="png,pdf,svg")
    return parser.parse_args()


def load_window_mae(result_dir):
    frames = []
    for path in sorted(Path(result_dir).glob("*_predictions.csv")):
        df = pd.read_csv(path)
        df = df[df["label_mask"]].copy()
        if df.empty:
            continue
        df["abs_err"] = (df["pred"] - df["target"]).abs()
        grouped = (
            df.groupby(["asset_id", "mode", "start"], as_index=False)
            .agg(mae=("abs_err", "mean"))
            .sort_values(["asset_id", "mode", "start"])
        )
        max_start = grouped.groupby("asset_id")["start"].transform("max")
        grouped["progress"] = grouped["start"] / max_start.where(max_start > 0, 1)
        frames.append(grouped)
    if not frames:
        raise ValueError(f"No prediction files found in {result_dir}")
    return pd.concat(frames, ignore_index=True)


def save_figure(fig, out_dir, stem, formats, dpi):
    for fmt in formats:
        fig.savefig(out_dir / f"{stem}.{fmt}", dpi=dpi, bbox_inches="tight")


def plot_asset(asset_df, out_dir, formats, dpi, rolling):
    asset_id = asset_df["asset_id"].iloc[0]
    colors = {"no_adapt": "#3B82F6", "adapt": "#EF4444"}
    labels = {"no_adapt": "No Adapt", "adapt": "Online TTA"}

    fig, ax = plt.subplots(figsize=(10, 4.8))
    for mode in ["no_adapt", "adapt"]:
        mode_df = asset_df[asset_df["mode"] == mode].sort_values("start").copy()
        if rolling > 1:
            mode_df["mae_plot"] = mode_df["mae"].rolling(rolling, min_periods=1, center=True).mean()
        else:
            mode_df["mae_plot"] = mode_df["mae"]
        ax.plot(
            mode_df["progress"],
            mode_df["mae_plot"],
            color=colors[mode],
            linewidth=1.8,
            label=labels[mode],
        )

    ax.set_title(f"{asset_id} - Moving-window MAE")
    ax.set_xlabel("Moving window position in V8 lifecycle")
    ax.set_ylabel("MAE")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left")
    fig.tight_layout()
    save_figure(fig, out_dir, f"{asset_id}_mae_curve", formats, dpi)
    plt.close(fig)


def main():
    args = parse_args()
    result_dir = Path(args.result_dir)
    out_dir = result_dir / "mae_curves"
    out_dir.mkdir(parents=True, exist_ok=True)
    formats = [item.strip().lower() for item in args.formats.split(",") if item.strip()]

    window_mae = load_window_mae(result_dir)
    window_mae.to_csv(out_dir / "per_asset_window_mae.csv", index=False)

    for asset_id, asset_df in window_mae.groupby("asset_id", sort=False):
        plot_asset(asset_df, out_dir, formats, args.dpi, args.rolling)
        print(f"Saved MAE curve for {asset_id}")

    print(f"Saved per-asset MAE curves to {out_dir}")


if __name__ == "__main__":
    main()
