from __future__ import annotations

import argparse
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iteracion6a_eval import DEVICE, MetaMLP, load_prod_margin_full, rolling_mean, rolling_std
from v5_family_eval import build_features_17, simulate_pnl


warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


BASE_DIR = Path(__file__).parent
CSV_PATH = BASE_DIR / "SOLUSDT_5min_full.csv"


def add_structural_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    close = pd.Series(df["close"].to_numpy())
    high = pd.Series(df["high"].to_numpy())
    low = pd.Series(df["low"].to_numpy())
    struct_windows = list(cfg.get("struct_windows", [4, 8, 16, 32]))
    fib_tol = float(cfg.get("fib_tol", 0.06))
    cluster_tol = float(cfg.get("cluster_tol", 0.12))
    fib_levels = np.array([0.236, 0.382, 0.500, 0.618, 0.786], dtype=np.float32)

    def safe_nanmin(arr: np.ndarray, axis: int) -> np.ndarray:
        valid = np.isfinite(arr)
        tmp = np.where(valid, arr, np.inf)
        out = tmp.min(axis=axis)
        out[valid.sum(axis=axis) == 0] = np.nan
        return out

    def safe_nanmean(arr: np.ndarray, axis: int) -> np.ndarray:
        valid = np.isfinite(arr)
        num = np.where(valid, arr, 0.0).sum(axis=axis)
        den = valid.sum(axis=axis)
        return np.divide(num, den, out=np.full(num.shape, np.nan, dtype=np.float64), where=den > 0)

    def safe_nanstd(arr: np.ndarray, axis: int) -> np.ndarray:
        mean = safe_nanmean(arr, axis=axis)
        expanded = np.expand_dims(mean, axis=axis)
        valid = np.isfinite(arr)
        sq = np.where(valid, (arr - expanded) ** 2, 0.0).sum(axis=axis)
        den = valid.sum(axis=axis)
        out = np.divide(sq, den, out=np.full(sq.shape, np.nan, dtype=np.float64), where=den > 0)
        return np.sqrt(out)

    for w in struct_windows:
        hh = high.rolling(w, min_periods=w).max()
        ll = low.rolling(w, min_periods=w).min()
        rng = (hh - ll).replace(0, np.nan)
        pos = (close - ll) / rng
        span = rng / close.replace(0, np.nan)
        mid_dev = (close - (hh + ll) / 2.0) / rng

        fib_mat = np.abs(pos.to_numpy()[:, None] - fib_levels[None, :])
        df[f"range_pos_{w}"] = pos
        df[f"range_span_{w}"] = span
        df[f"mid_dev_{w}"] = mid_dev
        df[f"fib_min_{w}"] = safe_nanmin(fib_mat, axis=1)
        df[f"fib_382_{w}"] = fib_mat[:, 1]
        df[f"fib_618_{w}"] = fib_mat[:, 3]

        near_high_now = (high >= (hh - cluster_tol * rng)).astype(float)
        near_low_now = (low <= (ll + cluster_tol * rng)).astype(float)
        df[f"high_cluster_{w}"] = near_high_now.rolling(w, min_periods=w).mean()
        df[f"low_cluster_{w}"] = near_low_now.rolling(w, min_periods=w).mean()

    fib_min_cols = [f"fib_min_{w}" for w in struct_windows]
    hi_cols = [f"range_pos_{w}" for w in struct_windows]
    span_cols = [f"range_span_{w}" for w in struct_windows]
    high_cluster_cols = [f"high_cluster_{w}" for w in struct_windows]
    low_cluster_cols = [f"low_cluster_{w}" for w in struct_windows]
    fib_stack = df[fib_min_cols].to_numpy()
    hi_stack = df[hi_cols].to_numpy()
    span_stack = df[span_cols].to_numpy()
    high_cluster_stack = df[high_cluster_cols].to_numpy()
    low_cluster_stack = df[low_cluster_cols].to_numpy()

    df["fib_confluence"] = np.nansum(fib_stack <= fib_tol, axis=1).astype(np.float32)
    df["high_extreme_confluence"] = np.nansum(hi_stack >= 0.85, axis=1).astype(np.float32)
    df["low_extreme_confluence"] = np.nansum(hi_stack <= 0.15, axis=1).astype(np.float32)
    df["range_compression_4_32"] = df[f"range_span_{struct_windows[0]}"] / df[f"range_span_{struct_windows[-1]}"]
    df["high_cluster_mean"] = safe_nanmean(high_cluster_stack, axis=1)
    df["low_cluster_mean"] = safe_nanmean(low_cluster_stack, axis=1)
    df["fib_min_best"] = safe_nanmin(fib_stack, axis=1)
    df["swing_pos_dispersion"] = safe_nanstd(hi_stack, axis=1)
    return df


def add_round_level_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    close = df["close"].to_numpy(dtype=np.float64)
    high = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)
    round_grids = [float(x) for x in cfg.get("round_grids", [0.25, 0.5, 1.0, 2.0, 5.0])]
    round_windows = [int(x) for x in cfg.get("round_windows", [12, 48, 144])]
    round_tol = float(cfg.get("round_tol", 0.08))
    eps = 1e-12

    def tag_from_grid(grid: float) -> str:
        text = f"{grid:g}"
        return text.replace(".", "p")

    def same_bucket_density(bucket: np.ndarray, window: int) -> np.ndarray:
        bucket = bucket.astype(np.int64, copy=False)
        n = len(bucket)
        out = np.empty(n, dtype=np.float32)
        seen: dict[int, int] = {}
        occ = np.empty(n, dtype=np.int32)
        pos_map: dict[int, list[int]] = {}
        for i, b in enumerate(bucket):
            occ_i = seen.get(int(b), 0)
            occ[i] = occ_i
            seen[int(b)] = occ_i + 1
            pos_map.setdefault(int(b), []).append(i)
        pos_map_np = {k: np.asarray(v, dtype=np.int32) for k, v in pos_map.items()}
        left_edge = np.arange(n, dtype=np.int32) - window + 1
        for i, b in enumerate(bucket):
            arr = pos_map_np[int(b)]
            left = np.searchsorted(arr, left_edge[i], side="left")
            count = (occ[i] + 1) - left
            out[i] = count / float(window)
        return out

    def safe_nanmean(arr: np.ndarray, axis: int) -> np.ndarray:
        valid = np.isfinite(arr)
        num = np.where(valid, arr, 0.0).sum(axis=axis)
        den = valid.sum(axis=axis)
        return np.divide(num, den, out=np.full(num.shape, np.nan, dtype=np.float64), where=den > 0)

    def safe_nanmax(arr: np.ndarray, axis: int) -> np.ndarray:
        valid = np.isfinite(arr)
        tmp = np.where(valid, arr, -np.inf)
        out = tmp.max(axis=axis)
        out[valid.sum(axis=axis) == 0] = np.nan
        return out

    round_abs_cols: list[str] = []
    touch_rate_cols_by_win: dict[int, list[str]] = {w: [] for w in round_windows}
    reject_up_cols_by_win: dict[int, list[str]] = {w: [] for w in round_windows}
    reject_dn_cols_by_win: dict[int, list[str]] = {w: [] for w in round_windows}
    same_density_cols_by_win: dict[int, list[str]] = {w: [] for w in round_windows}

    for grid in round_grids:
        tag = tag_from_grid(grid)
        scaled_close = close / grid
        nearest = np.round(scaled_close)
        signed_offset = scaled_close - nearest
        abs_offset = np.abs(signed_offset)
        up_gap = np.ceil(scaled_close) - scaled_close
        dn_gap = scaled_close - np.floor(scaled_close)
        near_round = (abs_offset <= round_tol).astype(np.float32)

        scaled_high = high / grid
        scaled_low = low / grid
        high_abs = np.abs(scaled_high - np.round(scaled_high))
        low_abs = np.abs(scaled_low - np.round(scaled_low))
        high_level = np.round(scaled_high) * grid
        low_level = np.round(scaled_low) * grid
        reject_up = ((high_abs <= round_tol) & (close + eps < high_level)).astype(np.float32)
        reject_dn = ((low_abs <= round_tol) & (close - eps > low_level)).astype(np.float32)
        bucket = np.round(close / grid).astype(np.int64)

        df[f"round_abs_{tag}"] = abs_offset.astype(np.float32)
        df[f"round_signed_{tag}"] = signed_offset.astype(np.float32)
        df[f"round_up_gap_{tag}"] = up_gap.astype(np.float32)
        df[f"round_dn_gap_{tag}"] = dn_gap.astype(np.float32)
        round_abs_cols.append(f"round_abs_{tag}")

        for window in round_windows:
            touch_col = f"round_touch_{tag}_{window}"
            rej_up_col = f"round_reject_up_{tag}_{window}"
            rej_dn_col = f"round_reject_dn_{tag}_{window}"
            same_col = f"round_same_bucket_{tag}_{window}"
            df[touch_col] = rolling_mean(near_round, window)
            df[rej_up_col] = rolling_mean(reject_up, window)
            df[rej_dn_col] = rolling_mean(reject_dn, window)
            df[same_col] = same_bucket_density(bucket, window)
            touch_rate_cols_by_win[window].append(touch_col)
            reject_up_cols_by_win[window].append(rej_up_col)
            reject_dn_cols_by_win[window].append(rej_dn_col)
            same_density_cols_by_win[window].append(same_col)

    round_abs_stack = df[round_abs_cols].to_numpy(dtype=np.float32)
    df["round_confluence"] = np.nansum(round_abs_stack <= round_tol, axis=1).astype(np.float32)
    df["round_abs_best"] = np.nanmin(round_abs_stack, axis=1).astype(np.float32)
    for window in round_windows:
        touch_stack = df[touch_rate_cols_by_win[window]].to_numpy(dtype=np.float32)
        rej_up_stack = df[reject_up_cols_by_win[window]].to_numpy(dtype=np.float32)
        rej_dn_stack = df[reject_dn_cols_by_win[window]].to_numpy(dtype=np.float32)
        same_stack = df[same_density_cols_by_win[window]].to_numpy(dtype=np.float32)
        df[f"round_touch_mean_{window}"] = safe_nanmean(touch_stack, axis=1).astype(np.float32)
        df[f"round_reject_up_mean_{window}"] = safe_nanmean(rej_up_stack, axis=1).astype(np.float32)
        df[f"round_reject_dn_mean_{window}"] = safe_nanmean(rej_dn_stack, axis=1).astype(np.float32)
        df[f"round_same_bucket_best_{window}"] = safe_nanmax(same_stack, axis=1).astype(np.float32)
        df[f"round_pressure_{window}"] = (df[f"round_reject_up_mean_{window}"] - df[f"round_reject_dn_mean_{window}"]).astype(np.float32)
    return df


def build_frame(cfg: dict, data_start: str, feature_cols: list[str]) -> pd.DataFrame:
    raw_df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    raw_df = raw_df[raw_df["timestamp"] >= data_start].reset_index(drop=True)
    feat17 = build_features_17(raw_df)
    first_valid = feat17.notna().all(axis=1).idxmax()
    df = pd.concat([raw_df[["timestamp", "high", "low", "close"]], feat17], axis=1)
    df = df.iloc[first_valid:].reset_index(drop=True)
    margin_df = load_prod_margin_full(data_start)
    df = df.merge(margin_df, on=["timestamp", "close"], how="inner").reset_index(drop=True)
    df = add_structural_features(df, cfg)
    df = add_round_level_features(df, cfg)

    score = df["v3m_score"].to_numpy()
    df["m3"] = rolling_mean(score, 3)
    df["m6"] = rolling_mean(score, int(cfg["mid_win"]))
    df["m12"] = rolling_mean(score, int(cfg["long_win"]))
    df["m24"] = rolling_mean(score, 24)
    df["s6"] = rolling_std(score, int(cfg["mid_win"]))
    df["s12"] = rolling_std(score, int(cfg["long_win"]))
    df["strong_buy"] = score >= cfg["strong_buy"]
    df["strong_sell"] = score <= -cfg["strong_sell"]
    df["weak_buy"] = (
        (~df["strong_buy"])
        & (score >= cfg["weak_buy"])
        & (df["m6"] >= cfg["mid_thr"])
        & (df["m12"] >= cfg["long_thr"])
    )
    df["weak_sell"] = (
        (~df["strong_sell"])
        & (score <= -cfg["weak_sell"])
        & (df["m6"] <= -cfg["mid_thr"])
        & (df["m12"] <= -cfg["long_thr"])
    )
    df["score_abs"] = np.abs(score)
    df["slope_3_12"] = df["m3"] - df["m12"]
    df["slope_6_24"] = df["m6"] - df["m24"]
    df["gap_buy_strong"] = cfg["strong_buy"] - score
    df["gap_sell_strong"] = cfg["strong_sell"] - np.abs(score)
    df["close_pos_score"] = df["v3m_score"].clip(lower=0.0)
    df["close_neg_score"] = (-df["v3m_score"]).clip(lower=0.0)
    df = df[["timestamp", "close", "strong_buy", "strong_sell", "weak_buy", "weak_sell", *feature_cols]].copy()
    df = df[df.notna().all(axis=1)].reset_index(drop=True)
    return df


def make_actions(frame: pd.DataFrame, buy_prob: np.ndarray, sell_prob: np.ndarray, thr_buy: float, thr_sell: float) -> np.ndarray:
    buy = frame["strong_buy"].to_numpy() | (frame["weak_buy"].to_numpy() & (buy_prob >= thr_buy))
    sell = frame["strong_sell"].to_numpy() | (frame["weak_sell"].to_numpy() & (sell_prob >= thr_sell))
    return np.where(buy, "BUY", np.where(sell, "SELL", "HOLD"))


def selection_value(res: dict, min_trades: int) -> float:
    if res["n_trades"] < min_trades:
        return -1e18
    return res["pnl"] * math.sqrt(res["n_trades"])


def predict_prob(model: MetaMLP, x_np: np.ndarray) -> np.ndarray:
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(x_np), 4096):
            xb = torch.tensor(x_np[i:i + 4096], dtype=torch.float32, device=DEVICE)
            out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data-start", default="2022-01-01")
    ap.add_argument("--min-val-trades", type=int, default=20)
    ap.add_argument("--thr-from", type=float, default=0.55)
    ap.add_argument("--thr-to", type=float, default=0.90)
    ap.add_argument("--thr-step", type=float, default=0.02)
    args = ap.parse_args()

    ckpt = torch.load(Path(args.run_dir) / "model_final.pt", map_location=DEVICE, weights_only=False)
    cfg = ckpt["config"]
    feature_cols = ckpt["feature_cols"]
    frame = build_frame(cfg, args.data_start, feature_cols)

    buy_model = MetaMLP(len(feature_cols)).to(DEVICE)
    sell_model = MetaMLP(len(feature_cols)).to(DEVICE)
    buy_model.load_state_dict(ckpt["buy_state_dict"])
    sell_model.load_state_dict(ckpt["sell_state_dict"])

    x_buy = frame[feature_cols].to_numpy(dtype=np.float32)
    x_sell = frame[feature_cols].to_numpy(dtype=np.float32)
    x_buy = (x_buy - np.array(ckpt["buy_scaler_mean"], dtype=np.float32)) / np.array(ckpt["buy_scaler_scale"], dtype=np.float32)
    x_sell = (x_sell - np.array(ckpt["sell_scaler_mean"], dtype=np.float32)) / np.array(ckpt["sell_scaler_scale"], dtype=np.float32)
    prob_buy = predict_prob(buy_model, x_buy)
    prob_sell = predict_prob(sell_model, x_sell)

    ts = pd.to_datetime(frame["timestamp"])
    recent_start = ts.max() - pd.Timedelta(days=14)
    splits = {
        "val": frame[(ts > "2025-04-30") & (ts <= "2025-10-31")].reset_index(drop=True),
        "test": frame[ts > "2025-10-31"].reset_index(drop=True),
        "recent": frame[ts >= recent_start].reset_index(drop=True),
    }
    split_buy = {
        "val": prob_buy[((ts > "2025-04-30") & (ts <= "2025-10-31")).to_numpy()],
        "test": prob_buy[(ts > "2025-10-31").to_numpy()],
        "recent": prob_buy[(ts >= recent_start).to_numpy()],
    }
    split_sell = {
        "val": prob_sell[((ts > "2025-04-30") & (ts <= "2025-10-31")).to_numpy()],
        "test": prob_sell[(ts > "2025-10-31").to_numpy()],
        "recent": prob_sell[(ts >= recent_start).to_numpy()],
    }

    thresholds = [round(x, 3) for x in np.arange(args.thr_from, args.thr_to + 1e-9, args.thr_step)]
    rows = []
    for thr_buy in thresholds:
        for thr_sell in thresholds:
            val = simulate_pnl(make_actions(splits["val"], split_buy["val"], split_sell["val"], thr_buy, thr_sell), splits["val"]["close"].to_numpy())
            test = simulate_pnl(make_actions(splits["test"], split_buy["test"], split_sell["test"], thr_buy, thr_sell), splits["test"]["close"].to_numpy())
            recent = simulate_pnl(make_actions(splits["recent"], split_buy["recent"], split_sell["recent"], thr_buy, thr_sell), splits["recent"]["close"].to_numpy())
            rows.append((thr_buy, thr_sell, selection_value(val, args.min_val_trades), val, test, recent))
    rows.sort(key=lambda row: row[2], reverse=True)

    print(f"\nEval {Path(args.run_dir).name}")
    print(f"{'BuyThr':>7} {'SellThr':>7} {'ValScore':>10} {'TEST PnL':>10} {'TEST N':>6} {'TEST WR':>8} {'REC PnL':>10} {'REC N':>6}")
    print("-" * 92)
    for thr_buy, thr_sell, score, _, test, recent in rows[:25]:
        print(
            f"{thr_buy:>7.3f} {thr_sell:>7.3f} {score:>10.3f} "
            f"${test['pnl']:>+8.2f} {test['n_trades']:>6} {test['win_rate']:>7.1f}% "
            f"${recent['pnl']:>+8.2f} {recent['n_trades']:>6}"
        )


if __name__ == "__main__":
    main()
