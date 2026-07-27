import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Summarize V8 no-adapt/adapt prediction CSVs.")
    parser.add_argument("--result-dir", default="experiments/v8_rul_tta")
    return parser.parse_args()


def summarise(df):
    labelled = df[df["label_mask"].astype(bool)].copy()
    if labelled.empty:
        return {"n": 0, "mse": np.nan, "mae": np.nan, "rmse": np.nan, "nrmse": np.nan, "smape": np.nan, "trend_acc": np.nan}
    err = labelled["pred"] - labelled["target"]
    mse = float(np.mean(err * err))
    rmse = float(np.sqrt(mse))
    denom = float(np.mean(np.abs(labelled["target"])))
    if denom < 1e-8:
        denom = 1.0
    smape_denom = np.abs(labelled["pred"]) + np.abs(labelled["target"]) + 1e-8
    trend_hits = []
    for _, window_df in labelled.groupby("start"):
        window_df = window_df.sort_values("horizon")
        if len(window_df) < 2:
            continue
        pred_delta = np.sign(np.diff(window_df["pred"].to_numpy()))
        target_delta = np.sign(np.diff(window_df["target"].to_numpy()))
        trend_hits.extend((pred_delta == target_delta).tolist())
    return {
        "n": int(len(labelled)),
        "mse": mse,
        "mae": float(err.abs().mean()),
        "rmse": rmse,
        "nrmse": rmse / denom,
        "smape": float(np.mean(2.0 * np.abs(err) / smape_denom)),
        "trend_acc": float(np.mean(trend_hits)) if trend_hits else np.nan,
    }


def main():
    args = parse_args()
    result_dir = Path(args.result_dir)
    rows = []
    for path in sorted(result_dir.glob("*_predictions.csv")):
        df = pd.read_csv(path)
        asset_id = df["asset_id"].iloc[0]
        no_adapt = summarise(df[df["mode"] == "no_adapt"])
        adapt = summarise(df[df["mode"] == "adapt"])
        row = {"asset_id": asset_id}
        for key, value in no_adapt.items():
            row[f"no_adapt_{key}"] = value
        for key, value in adapt.items():
            row[f"adapt_{key}"] = value
        for metric in ["mse", "mae", "rmse", "nrmse", "smape"]:
            base = row[f"no_adapt_{metric}"]
            tuned = row[f"adapt_{metric}"]
            row[f"{metric}_delta_pct"] = (tuned - base) / base * 100 if base and np.isfinite(base) else np.nan
        rows.append(row)

    summary = pd.DataFrame(rows)
    summary.to_csv(result_dir / "summary_by_asset.csv", index=False)
    numeric = summary.select_dtypes(include=[np.number])
    overall = pd.DataFrame({"mean": numeric.mean(), "std": numeric.std()})
    overall.to_csv(result_dir / "summary_overall.csv")
    print(summary[["asset_id", "no_adapt_mse", "adapt_mse", "mse_delta_pct", "no_adapt_mae", "adapt_mae", "mae_delta_pct"]].to_string(index=False))
    print(f"Saved summaries to {result_dir}")


if __name__ == "__main__":
    main()
