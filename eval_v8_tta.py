import argparse
import copy
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch.distributions import Normal

from algorithms.DLinear_ald import DLinear_ald
from bearing_data import build_v8_cache
from lib.utils import fix_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate XJTU-trained ALD with online TTA on V8 assets.")
    parser.add_argument("--checkpoint", default="", help="Source checkpoint trained on XJTU. Empty when --no-checkpoint is set.")
    parser.add_argument("--no-checkpoint", action="store_true", help="Initialize the model from its default weights and skip source checkpoint loading.")
    parser.add_argument("--algorithm", default="DLinear_ald")
    parser.add_argument("--output-dir", default="experiments/v8_rul_tta", help="Directory for per-asset predictions and summaries.")
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--pred-len", type=int, default=10)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--N", type=int, default=3)
    parser.add_argument("--moving-avg", type=int, default=5)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--source-domains", type=int, default=15)
    parser.add_argument("--target", choices=["rul", "rms", "rms_norm"], default="rul")
    parser.add_argument("--adapt-lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--asset-id", default="", help="Optional single V8 asset_id to evaluate.")
    return parser.parse_args()


def load_model(args, device):
    model_cls = getattr(importlib.import_module(f"algorithms.{args.algorithm}"), args.algorithm)
    model = model_cls(
        1,
        0,
        1,
        args.hidden,
        args.dropout,
        args.N,
        args.seq_len,
        args.pred_len,
        args.moving_avg,
        args.beta,
        args.alpha,
        args.source_domains,
    ).to(device)
    if not args.no_checkpoint:
        if not args.checkpoint:
            raise ValueError("--checkpoint is required unless --no-checkpoint is set")
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
    return model


def make_tensors(asset_df, device, target_col, use_label_mask):
    y = asset_df[target_col].to_numpy(dtype=np.float32)
    domain = np.full_like(y, fill_value=float(asset_df["domain_id"].iloc[0]), dtype=np.float32)
    x = np.stack([domain, y], axis=1)
    if use_label_mask:
        mask = asset_df["label_mask"].to_numpy(dtype=bool)
    else:
        mask = np.ones(len(asset_df), dtype=bool)
    return torch.from_numpy(x).to(device), torch.from_numpy(y[:, None]).to(device), mask


def predict_window(model, x_window, y_window, seq_len, pred_len):
    X = x_window[:, None, :]
    Y = y_window[-pred_len:, None, :]
    domain = X[0, :, 0]
    X_no_domain = X[:, :, 1:]
    X_cov = X_no_domain[:, :, :0]
    X_lag = X_no_domain[:seq_len, :, -1:]
    with torch.no_grad():
        mean, variance, _ = model(X_cov, X_lag, pred_len, Y, domain)
    return mean[:, 0, 0], variance[:, 0, 0]


def adapt_on_revealed_window(model, optimizer, x_window, y_window, seq_len, pred_len):
    X = x_window[:, None, :]
    Y = y_window[-pred_len:, None, :]
    domain = X[0, :, 0]
    X_no_domain = X[:, :, 1:]
    X_cov = X_no_domain[:, :, :0]
    X_lag = X_no_domain[:seq_len, :, -1:]

    model.train()
    optimizer.zero_grad()
    mean, variance, add_loss = model(X_cov, X_lag, pred_len, Y, domain, "")
    if getattr(model, "use_token_loss", False):
        loss = add_loss
    else:
        loss = -Normal(mean, variance).log_prob(Y).mean()
        if add_loss:
            loss = loss + add_loss
    loss.backward()
    optimizer.step()


def collect_predictions(base_model, asset_df, args, device, adapt):
    model = copy.deepcopy(base_model).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.adapt_lr, weight_decay=args.weight_decay)
    if args.target == "rms":
        target_col = "Vibration_RMS_m_s2"
    elif args.target == "rms_norm":
        target_col = "rms_target"
    else:
        target_col = "rul_norm"
    x, y, label_mask = make_tensors(asset_df, device, target_col, args.target == "rul")
    rows = []
    max_start = len(asset_df) - (args.seq_len + args.pred_len)
    starts = list(range(0, max_start + 1, args.stride))
    next_update = 0

    for start in starts:
        if adapt:
            current_origin = start + args.seq_len
            while next_update < len(starts):
                update_start = starts[next_update]
                update_end = update_start + args.seq_len + args.pred_len
                if update_end > current_origin:
                    break
                update_x = x[update_start:update_end]
                update_y = y[update_start:update_end]
                adapt_on_revealed_window(model, optimizer, update_x, update_y, args.seq_len, args.pred_len)
                next_update += 1
            model.eval()

        end = start + args.seq_len + args.pred_len
        x_window = x[start:end]
        y_window = y[start:end]

        pred, _ = predict_window(model, x_window, y_window, args.seq_len, args.pred_len)
        target = y_window[-args.pred_len:, 0]
        target_mask = label_mask[start + args.seq_len : end]
        for horizon in range(args.pred_len):
            pred_value = float(pred[horizon].detach().cpu())
            target_value = float(target[horizon].detach().cpu())
            if args.target == "rms_norm":
                pred_value = pred_value * args.rms_scale + args.rms_min
                target_value = target_value * args.rms_scale + args.rms_min
            rows.append(
                {
                    "asset_id": asset_df["asset_id"].iloc[0],
                    "start": start,
                    "horizon": horizon + 1,
                    "pred": pred_value,
                    "target": target_value,
                    "label_mask": bool(target_mask[horizon]),
                    "mode": "adapt" if adapt else "no_adapt",
                }
            )
    return pd.DataFrame(rows)


def summarise(pred_df):
    labelled = pred_df[pred_df["label_mask"]].copy()
    if labelled.empty:
        return {
            "n": 0,
            "mse": np.nan,
            "mae": np.nan,
            "rmse": np.nan,
            "nrmse": np.nan,
            "smape": np.nan,
            "trend_acc": np.nan,
        }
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
    fix_seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    v8_cache = build_v8_cache()
    df = pd.read_csv(v8_cache)
    args.rms_min = float(df["Vibration_RMS_m_s2"].min())
    args.rms_scale = float(df["Vibration_RMS_m_s2"].max() - args.rms_min)
    if args.rms_scale < 1e-8:
        args.rms_scale = 1.0
    if args.asset_id:
        df = df[df["asset_id"] == args.asset_id].copy()
        if df.empty:
            raise ValueError(f"asset_id not found: {args.asset_id}")
    base_model = load_model(args, device)
    summaries = []

    for asset_id, asset_df in df.groupby("asset_id", sort=False):
        asset_df = asset_df.sort_values("step").reset_index(drop=True)
        if len(asset_df) < args.seq_len + args.pred_len:
            continue
        no_adapt = collect_predictions(base_model, asset_df, args, device, adapt=False)
        adapt = collect_predictions(base_model, asset_df, args, device, adapt=True)
        pred_df = pd.concat([no_adapt, adapt], ignore_index=True)
        pred_df.to_csv(output_dir / f"{asset_id}_predictions.csv", index=False)

        no_summary = summarise(no_adapt)
        adapt_summary = summarise(adapt)
        row = {"asset_id": asset_id}
        for key, value in no_summary.items():
            row[f"no_adapt_{key}"] = value
        for key, value in adapt_summary.items():
            row[f"adapt_{key}"] = value
        for metric in ["mse", "mae", "rmse", "nrmse", "smape"]:
            base = row[f"no_adapt_{metric}"]
            tuned = row[f"adapt_{metric}"]
            row[f"{metric}_delta_pct"] = (tuned - base) / base * 100 if base and np.isfinite(base) else np.nan
        summaries.append(row)
        print(asset_id, row)

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(output_dir / "summary_by_asset.csv", index=False)
    numeric = summary_df.select_dtypes(include=[np.number])
    numeric.mean().to_frame("mean").join(numeric.std().to_frame("std")).to_csv(output_dir / "summary_overall.csv")
    print(f"Saved V8 TTA results to {output_dir}")


if __name__ == "__main__":
    main()
