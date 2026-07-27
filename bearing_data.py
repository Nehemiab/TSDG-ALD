import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.utils.data as torchdata


XJTU_ROOT = Path("data/xjtu_sy/XJTU-SY_Bearing_Datasets")
V8_ROOT = Path("data/V8.0_Phase3.5_每日采样_36条_RUL核心波形CSV_20260719")
CACHE_DIR = Path("data/bearing_cache")

XJTU_VALIDATION_ASSETS = {"Bearing1_5", "Bearing2_5", "Bearing3_5"}
V8_SCALAR_COLUMNS = [
    "wheel_speed_rad_s",
    "control_torque_Nm",
    "motor_current_A",
    "motor_voltage_V",
    "temperature_C",
    "Vibration_RMS_m_s2",
    "Peak_m_s2",
    "Peak_to_Peak_m_s2",
    "Kurtosis",
    "Crest_Factor",
    "Envelope_Energy",
]


def _cache_has_columns(cache, required):
    if not cache.exists():
        return False
    cols = pd.read_csv(cache, nrows=0).columns
    return all(col in cols for col in required)


def _minmax(series):
    min_val = float(series.min())
    max_val = float(series.max())
    denom = max(max_val - min_val, 1e-8)
    return (series - min_val) / denom


def _normalise_by_train(df, feature_cols, train_mask):
    out = df.copy()
    for col in feature_cols:
        mean = float(out.loc[train_mask, col].mean())
        std = float(out.loc[train_mask, col].std())
        if not math.isfinite(std) or std < 1e-8:
            std = 1.0
        out[col] = (out[col] - mean) / std
    return out


def _read_xjtu_rms(asset_dir):
    rms_path = asset_dir / "rms.csv"
    if not rms_path.exists():
        raise FileNotFoundError(f"Expected precomputed RMS file: {rms_path}")
    df = pd.read_csv(rms_path)
    if not {"file", "rms"}.issubset(df.columns):
        raise ValueError(f"{rms_path} must contain file,rms columns")
    df["snapshot"] = df["file"].map(lambda value: int(Path(str(value)).stem))
    return df.sort_values("snapshot")["rms"].to_numpy(dtype=np.float32)


def build_xjtu_cache(force=False):
    cache = CACHE_DIR / "xjtu_features.csv"
    required = ["asset_id", "domain_id", "step", "rul_norm", "rms", "rms_target", "split"]
    if _cache_has_columns(cache, required) and not force:
        return cache

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    asset_dirs = sorted(XJTU_ROOT.glob("*Hz*kN/Bearing*"))
    domain_map = {asset.name: i for i, asset in enumerate(asset_dirs)}

    for asset_dir in asset_dirs:
        rms_values = _read_xjtu_rms(asset_dir)
        n = len(rms_values)
        if n == 0:
            continue
        denom = max(n - 1, 1)
        for idx, rms in enumerate(rms_values):
            rows.append(
                {
                    "asset_id": asset_dir.name,
                    "condition": asset_dir.parent.name,
                    "domain_id": domain_map[asset_dir.name],
                    "step": idx,
                    "life_fraction": idx / denom,
                    "rul_norm": (n - 1 - idx) / denom,
                    "rms": float(rms),
                    "split": "validate" if asset_dir.name in XJTU_VALIDATION_ASSETS else "train",
                }
            )

    df = pd.DataFrame(rows)
    df["rms_target"] = _minmax(df["rms"])
    df = _normalise_by_train(df, ["life_fraction"], df["split"] == "train")
    df.to_csv(cache, index=False)
    return cache


def build_v8_cache(force=False):
    cache = CACHE_DIR / "v8_features.csv"
    required = ["asset_id", "domain_id", "step", "rul_norm", "Vibration_RMS_m_s2", "rms_target", "label_mask"]
    if _cache_has_columns(cache, required) and not force:
        return cache

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    index_path = V8_ROOT / "manifests" / "DATASET_INDEX.csv"
    index_df = pd.read_csv(index_path, encoding="utf-8-sig")
    rows = []

    for domain_id, item in enumerate(index_df.itertuples(index=False)):
        path = V8_ROOT / item.csv_relative_path
        usecols = [
            "asset_id",
            "elapsed_time_days",
            "RUL_days",
            "rul_target_mask",
            "event_observed",
            "is_right_censored",
            "observed_time_to_end_days",
        ] + V8_SCALAR_COLUMNS
        df = pd.read_csv(path, usecols=usecols, encoding="utf-8-sig")
        denom = float(df["observed_time_to_end_days"].max())
        if not math.isfinite(denom) or denom <= 0:
            denom = float(max(len(df) - 1, 1))
        rul_norm = df["RUL_days"] / denom
        fallback_rul = (denom - df["elapsed_time_days"]) / denom
        df["rul_norm"] = rul_norm.fillna(fallback_rul).clip(lower=0.0)
        df["label_mask"] = df["rul_target_mask"].astype(bool)
        df["domain_id"] = domain_id
        df["step"] = np.arange(len(df), dtype=np.int64)
        df["life_fraction"] = df["elapsed_time_days"] / denom
        rows.append(df)

    out = pd.concat(rows, ignore_index=True)
    out["rms_target"] = _minmax(out["Vibration_RMS_m_s2"])
    out = _normalise_by_train(out, ["life_fraction"], np.ones(len(out), dtype=bool))
    out.to_csv(cache, index=False)
    return cache


class BearingRULDataset(torchdata.Dataset):
    def __init__(self, name, dim_inputseqlen, dim_outputseqlen, mode, force_cache=False):
        self.name = name
        self.dim_inputseqlen = dim_inputseqlen
        self.dim_outputseqlen = dim_outputseqlen
        self.window = dim_inputseqlen + dim_outputseqlen
        self.mode = mode
        self.d_lag = 1
        self.d_cov = 0
        self.dim_output = 1

        if name in {"xjtu_rul", "xjtu_rms", "xjtu_rms_norm"}:
            cache = build_xjtu_cache(force=force_cache)
            df = pd.read_csv(cache)
            target_col = {
                "xjtu_rul": "rul_norm",
                "xjtu_rms": "rms",
                "xjtu_rms_norm": "rms_target",
            }[name]
            num_doms = int(df["domain_id"].max()) + 1
            if mode in {"train", "validate"}:
                df = df[df["split"] == mode].copy()
            elif mode == "test":
                df = df[df["split"] == "validate"].copy()
        elif name in {"v8_rul", "v8_rms", "v8_rms_norm"}:
            cache = build_v8_cache(force=force_cache)
            df = pd.read_csv(cache)
            target_col = {
                "v8_rul": "rul_norm",
                "v8_rms": "Vibration_RMS_m_s2",
                "v8_rms_norm": "rms_target",
            }[name]
            num_doms = int(df["domain_id"].max()) + 1
        else:
            raise ValueError(f"Unknown bearing dataset: {name}")

        self.df = df.sort_values(["domain_id", "step"]).reset_index(drop=True)
        self.assets = list(self.df["asset_id"].drop_duplicates())
        self.num_doms = num_doms
        self.d_dim = self.num_doms
        self.dim_input = 2

        x = self.df[["domain_id", target_col]].to_numpy(dtype=np.float32)
        y = self.df[[target_col]].to_numpy(dtype=np.float32)
        self.X = torch.from_numpy(x)
        self.Y = torch.from_numpy(y)
        self.index = self._make_window_index()

    def _make_window_index(self):
        starts = []
        for _, asset_df in self.df.groupby("asset_id", sort=False):
            positions = asset_df.index.to_numpy()
            max_start = len(positions) - self.window
            if max_start < 0:
                continue
            starts.extend(positions[: max_start + 1].tolist())
        return torch.tensor(starts, dtype=torch.long)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        start = int(self.index[idx])
        end = start + self.window
        return self.X[start:end], self.Y[start:end]

