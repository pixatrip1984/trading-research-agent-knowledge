from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from v5_family_eval import build_features_17, simulate_pnl


BASE_DIR = Path(__file__).parent
CSV_PATH = BASE_DIR / "SOLUSDT_5min_full.csv"
V3P_PATH = BASE_DIR / "imitation_results" / "v3p" / "model_final.pt"
V3I_PATH = BASE_DIR / "imitation_results" / "v3i" / "model_final.pt"
V3L_PATH = BASE_DIR / "imitation_results" / "v3l" / "model_final.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class PolicyMLP_2L(nn.Module):
    def __init__(self, i, h1, h2, d):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(i, h1), nn.ReLU(), nn.Dropout(d),
            nn.Linear(h1, h2), nn.ReLU(), nn.Dropout(d / 2),
        )
        self.policy_head = nn.Linear(h2, 3)

    def forward(self, x):
        return self.policy_head(self.backbone(x))


class PolicyMLP_3L(nn.Module):
    def __init__(self, i, h1, h2, h3, d):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(i, h1), nn.ReLU(), nn.Dropout(d),
            nn.Linear(h1, h2), nn.ReLU(), nn.Dropout(d / 2),
            nn.Linear(h2, h3), nn.ReLU(),
        )
        self.policy_head = nn.Linear(h3, 3)

    def forward(self, x):
        return self.policy_head(self.backbone(x))


class MetaMLP(nn.Module):
    def __init__(self, n_in: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 64),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    return pd.Series(x).rolling(window=window, min_periods=window).mean().to_numpy()


def rolling_std(x: np.ndarray, window: int) -> np.ndarray:
    return pd.Series(x).rolling(window=window, min_periods=window).std().to_numpy()


def load_prod_margin_full(data_start: str) -> pd.DataFrame:
    ck_i = torch.load(V3I_PATH, map_location=DEVICE, weights_only=False)
    ck_l = torch.load(V3L_PATH, map_location=DEVICE, weights_only=False)
    ck_p = torch.load(V3P_PATH, map_location=DEVICE, weights_only=False)

    model_i = PolicyMLP_2L(17, ck_i["config"]["h1"], ck_i["config"]["h2"], ck_i["config"]["dropout"]).to(DEVICE)
    model_l = PolicyMLP_3L(len(ck_l["feature_cols"]), ck_l["config"]["h1"], ck_l["config"]["h2"], ck_l["config"]["h3"], ck_l["config"]["dropout"]).to(DEVICE)
    if "h3" in ck_p["config"]:
        model_p = PolicyMLP_3L(len(ck_p["feature_cols"]), ck_p["config"]["h1"], ck_p["config"]["h2"], ck_p["config"]["h3"], ck_p["config"]["dropout"]).to(DEVICE)
    else:
        model_p = PolicyMLP_2L(len(ck_p["feature_cols"]), ck_p["config"]["h1"], ck_p["config"]["h2"], ck_p["config"]["dropout"]).to(DEVICE)
    model_i.load_state_dict(ck_i["state_dict"])
    model_l.load_state_dict(ck_l["state_dict"])
    model_p.load_state_dict(ck_p["state_dict"])
    model_i.eval()
    model_l.eval()
    model_p.eval()

    base_df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    base_df = base_df[base_df["timestamp"] >= data_start].reset_index(drop=True)
    feats17 = build_features_17(base_df)
    full17 = pd.concat([base_df[["timestamp", "close"]], feats17], axis=1)
    full17 = full17.iloc[feats17.notna().all(axis=1).idxmax():].reset_index(drop=True)

    def build_features_20(df: pd.DataFrame) -> pd.DataFrame:
        feats = build_features_17(df)
        s_c = pd.Series(df["close"].values)
        s_h = pd.Series(df["high"].values)
        s_l = pd.Series(df["low"].values)
        log_c = np.log(df["close"].values)
        extra = {
            "hl_range": (s_h - s_l) / s_c.replace(0, np.nan),
            "ret_96": pd.Series(np.concatenate([[np.nan] * 96, log_c[96:] - log_c[:-96]])),
            "ret_144": pd.Series(np.concatenate([[np.nan] * 144, log_c[144:] - log_c[:-144]])),
        }
        return pd.concat([feats, pd.DataFrame(extra)], axis=1)

    feats20 = build_features_20(base_df)
    full20 = pd.concat([base_df[["timestamp", "close"]], feats20], axis=1)
    full20 = full20.iloc[feats20.notna().all(axis=1).idxmax():].reset_index(drop=True)

    def transform(df_in, feature_cols, ckpt):
        x = df_in[feature_cols].values.astype(np.float64)
        x[np.isinf(x)] = np.nan
        med = np.array(ckpt["medians"])
        lo = np.array(ckpt["clip_lo"])
        hi = np.array(ckpt["clip_hi"])
        mean = np.array(ckpt["scaler_mean"])
        scale = np.array(ckpt["scaler_scale"])
        nan_idx = np.where(np.isnan(x))
        x[nan_idx] = np.take(med, nan_idx[1])
        np.clip(x, lo, hi, out=x)
        return ((x - mean) / scale).astype(np.float32)

    def probs(model_, x):
        out = []
        with torch.no_grad():
            for i in range(0, len(x), 1024):
                xb = torch.tensor(x[i:i + 1024], device=DEVICE)
                out.append(torch.softmax(model_(xb), dim=1).cpu())
        return torch.cat(out).numpy()

    x17 = transform(full17, list(feats17.columns), ck_i)
    x20 = transform(full20, ck_l["feature_cols"], ck_l)
    p_src = full20 if len(ck_p["feature_cols"]) == len(feats20.columns) else full17
    xp = transform(p_src, ck_p["feature_cols"], ck_p)

    pi = probs(model_i, x17)
    pl = probs(model_l, x20)
    pp = probs(model_p, xp)

    fi = pd.DataFrame({"timestamp": pd.to_datetime(full17["timestamp"]), "close": full17["close"], "i_sell": pi[:, 0], "i_hold": pi[:, 1], "i_buy": pi[:, 2]})
    fl = pd.DataFrame({"timestamp": pd.to_datetime(full20["timestamp"]), "close": full20["close"], "l_sell": pl[:, 0], "l_hold": pl[:, 1], "l_buy": pl[:, 2]})
    fp = pd.DataFrame({"timestamp": pd.to_datetime(p_src["timestamp"]), "close": p_src["close"], "p_sell": pp[:, 0], "p_hold": pp[:, 1], "p_buy": pp[:, 2]})
    merged = fp.merge(fi, on=["timestamp", "close"], how="inner").merge(fl, on=["timestamp", "close"], how="inner")
    merged["v3m_score"] = (0.70 * merged["p_buy"] + 0.24 * merged["i_buy"] + 0.06 * merged["l_buy"]) - (
        0.70 * merged["p_sell"] + 0.24 * merged["i_sell"] + 0.06 * merged["l_sell"]
    )
    return merged[["timestamp", "close", "v3m_score"]].reset_index(drop=True)


def build_eval_frame(cfg: dict, data_start: str) -> pd.DataFrame:
    raw_df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    raw_df = raw_df[raw_df["timestamp"] >= data_start].reset_index(drop=True)
    feat17 = build_features_17(raw_df)
    first_valid = feat17.notna().all(axis=1).idxmax()
    df_full = pd.concat([raw_df[["timestamp", "close"]], feat17], axis=1)
    df_full = df_full.iloc[first_valid:].reset_index(drop=True)
    margin_df = load_prod_margin_full(data_start)
    df_full = df_full.merge(margin_df, on=["timestamp", "close"], how="inner").reset_index(drop=True)

    score = df_full["v3m_score"].to_numpy()
    direction = np.where(score >= 0, 1.0, -1.0)
    df_full["m3"] = rolling_mean(score, 3)
    df_full["m6"] = rolling_mean(score, cfg["mid_win"])
    df_full["m12"] = rolling_mean(score, cfg["long_win"])
    df_full["m24"] = rolling_mean(score, 24)
    df_full["s6"] = rolling_std(score, cfg["mid_win"])
    df_full["s12"] = rolling_std(score, cfg["long_win"])

    strong_buy = score >= cfg["strong_buy"]
    strong_sell = score <= -cfg["strong_sell"]
    weak_buy = (~strong_buy) & (score >= cfg["weak_buy"]) & (df_full["m6"].to_numpy() >= cfg["mid_thr"]) & (df_full["m12"].to_numpy() >= cfg["long_thr"])
    weak_sell = (~strong_sell) & (score <= -cfg["weak_sell"]) & (df_full["m6"].to_numpy() <= -cfg["mid_thr"]) & (df_full["m12"].to_numpy() <= -cfg["long_thr"])

    feat_map = {
        "margin_abs": np.abs(score),
        "m3_dir": direction * df_full["m3"].to_numpy(),
        "m6_dir": direction * df_full["m6"].to_numpy(),
        "m12_dir": direction * df_full["m12"].to_numpy(),
        "m24_dir": direction * df_full["m24"].to_numpy(),
        "slope_3_12": direction * (df_full["m3"].to_numpy() - df_full["m12"].to_numpy()),
        "slope_6_24": direction * (df_full["m6"].to_numpy() - df_full["m24"].to_numpy()),
        "std_6": df_full["s6"].to_numpy(),
        "std_12": df_full["s12"].to_numpy(),
        "gap_to_strong": np.where(direction > 0, cfg["strong_buy"] - score, cfg["strong_sell"] - np.abs(score)),
        "bb_pos_dir": direction * df_full["bb_pos"].to_numpy(),
        "price_pos_dir": direction * (df_full["price_pos_288"].to_numpy() - 0.5),
        "rsi_dir": direction * (df_full["rsi_14"].to_numpy() - 0.5),
        "ret1_dir": direction * df_full["ret_1"].to_numpy(),
        "ret6_dir": direction * df_full["ret_6"].to_numpy(),
        "ret12_dir": direction * df_full["ret_12"].to_numpy(),
        "ret24_dir": direction * df_full["ret_24"].to_numpy(),
        "ret48_dir": direction * df_full["ret_48"].to_numpy(),
        "vol12": df_full["vol_12"].to_numpy(),
        "vol48": df_full["vol_48"].to_numpy(),
        "vol_z50": df_full["vol_z50"].to_numpy(),
        "delta_dir": direction * df_full["delta_ratio"].to_numpy(),
    }
    meta = pd.DataFrame(feat_map)
    meta["timestamp"] = df_full["timestamp"]
    meta["close"] = df_full["close"]
    meta["strong_buy"] = strong_buy
    meta["strong_sell"] = strong_sell
    meta["weak_buy"] = weak_buy
    meta["weak_sell"] = weak_sell
    meta = meta[meta.notna().all(axis=1)].reset_index(drop=True)
    return meta


def make_actions(frame: pd.DataFrame, prob: np.ndarray, thr: float) -> np.ndarray:
    buy = frame["strong_buy"].to_numpy() | (frame["weak_buy"].to_numpy() & (prob >= thr))
    sell = frame["strong_sell"].to_numpy() | (frame["weak_sell"].to_numpy() & (prob >= thr))
    return np.where(buy, "BUY", np.where(sell, "SELL", "HOLD"))


def selection_value(res: dict, min_trades: int) -> float:
    if res["n_trades"] < min_trades:
        return -1e18
    return res["pnl"] * math.sqrt(res["n_trades"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data-start", default="2022-01-01")
    ap.add_argument("--min-val-trades", type=int, default=20)
    ap.add_argument("--thr-from", type=float, default=0.35)
    ap.add_argument("--thr-to", type=float, default=0.95)
    ap.add_argument("--thr-step", type=float, default=0.05)
    args = ap.parse_args()

    ckpt = torch.load(Path(args.run_dir) / "model_final.pt", map_location=DEVICE, weights_only=False)
    cfg = ckpt["config"]
    frame = build_eval_frame(cfg, args.data_start)
    feature_cols = ckpt["feature_cols"]

    x = frame[feature_cols].to_numpy(dtype=np.float32)
    mean = np.array(ckpt["scaler_mean"], dtype=np.float32)
    scale = np.array(ckpt["scaler_scale"], dtype=np.float32)
    x = (x - mean) / scale

    model = MetaMLP(len(feature_cols)).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    probs = []
    with torch.no_grad():
        for i in range(0, len(x), 4096):
            xb = torch.tensor(x[i:i + 4096], dtype=torch.float32, device=DEVICE)
            probs.append(torch.sigmoid(model(xb)).cpu().numpy())
    prob = np.concatenate(probs, axis=0)

    ts = pd.to_datetime(frame["timestamp"])
    recent_start = ts.max() - pd.Timedelta(days=14)
    splits = {
        "val": frame[(ts > "2025-04-30") & (ts <= "2025-10-31")].reset_index(drop=True),
        "test": frame[ts > "2025-10-31"].reset_index(drop=True),
        "recent": frame[ts >= recent_start].reset_index(drop=True),
    }
    split_prob = {
        "val": prob[((ts > "2025-04-30") & (ts <= "2025-10-31")).to_numpy()],
        "test": prob[(ts > "2025-10-31").to_numpy()],
        "recent": prob[(ts >= recent_start).to_numpy()],
    }

    thresholds = [round(x, 3) for x in np.arange(args.thr_from, args.thr_to + 1e-9, args.thr_step)]
    rows = []
    for thr in thresholds:
        val_res = simulate_pnl(make_actions(splits["val"], split_prob["val"], thr), splits["val"]["close"].to_numpy())
        test_res = simulate_pnl(make_actions(splits["test"], split_prob["test"], thr), splits["test"]["close"].to_numpy())
        recent_res = simulate_pnl(make_actions(splits["recent"], split_prob["recent"], thr), splits["recent"]["close"].to_numpy())
        rows.append((thr, selection_value(val_res, args.min_val_trades), val_res, test_res, recent_res))

    rows.sort(key=lambda row: row[1], reverse=True)
    print(f"\nEvaluacion {Path(args.run_dir).name}")
    print(f"{'Thr':>6} {'ValScore':>10} {'VAL PnL':>10} {'VAL N':>6} {'TEST PnL':>10} {'TEST N':>6} {'TEST WR':>8} {'REC PnL':>10} {'REC N':>6}")
    print("-" * 96)
    for thr, score, rv, rt, rr in rows[:20]:
        print(
            f"{thr:>6.3f} {score:>10.3f} ${rv['pnl']:>+8.2f} {rv['n_trades']:>6} "
            f"${rt['pnl']:>+8.2f} {rt['n_trades']:>6} {rt['win_rate']:>7.1f}% "
            f"${rr['pnl']:>+8.2f} {rr['n_trades']:>6}"
        )


if __name__ == "__main__":
    main()
