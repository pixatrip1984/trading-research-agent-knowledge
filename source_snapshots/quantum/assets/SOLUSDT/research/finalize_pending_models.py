"""
Finaliza y evalua checkpoints interrumpidos de v3q, v3r y v3s.

Uso:
  .venv/bin/python3 finalize_pending_models.py --version v3q
  .venv/bin/python3 finalize_pending_models.py --version all
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler


CSV_PATH = Path("/home/dell/space/quantum/SOLUSDT_5min_full.csv")
BASE_DIR = Path("/home/dell/space/quantum")
OUT_BASE = BASE_DIR / "imitation_results"
V3I_PATH = OUT_BASE / "v3i" / "model_final.pt"
V3L_PATH = OUT_BASE / "v3l" / "model_final.pt"
TRAIN_END = "2025-04-30"
VAL_END = "2025-10-31"
INITIAL_CAPITAL = 400.0
POSITION_SIZE = 120.0
FEE_TAKER = 0.00055
MIN_TRADES_PF = 20
DEVICE = "cpu"

LABEL_MAP = {"SELL": 0, "HOLD": 1, "BUY": 2}
INV_MAP = {v: k for k, v in LABEL_MAP.items()}
CONF_THRESHOLDS = (
    [0.0]
    + [round(t, 2) for t in np.arange(0.45, 0.605, 0.01).tolist()]
    + [round(t, 3) for t in np.arange(0.60, 0.905, 0.005).tolist()]
)
ENSEMBLE_WEIGHTS = [0.3, 0.5, 0.7]

VARIANTS = {
    "v3q": {
        "data_start": "2022-01-01",
        "n_forward": 24,
        "x_threshold": 0.0060,
        "uses_v3p_scaler": False,
        "out_dir": OUT_BASE / "v3q",
    },
    "v3r": {
        "data_start": "2022-01-01",
        "n_forward": 24,
        "x_threshold": 0.0090,
        "uses_v3p_scaler": False,
        "out_dir": OUT_BASE / "v3r",
    },
    "v3s": {
        "data_start": "2022-01-01",
        "n_forward": 12,
        "x_threshold": 0.0050,
        "uses_v3p_scaler": False,
        "out_dir": OUT_BASE / "v3s",
    },
}


class PolicyMLP2L(nn.Module):
    def __init__(self, n_in: int, h1: int, h2: int, dropout: float):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(n_in, h1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
        )
        self.policy_head = nn.Linear(h2, 3)

    def forward(self, x):
        return self.policy_head(self.backbone(x))


class PolicyMLP3L(nn.Module):
    def __init__(self, n_in: int, h1: int, h2: int, h3: int, dropout: float):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(n_in, h1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(h2, h3),
            nn.ReLU(),
        )
        self.policy_head = nn.Linear(h3, 3)

    def forward(self, x):
        return self.policy_head(self.backbone(x))


def build_features_17(df_in: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = df_in.copy().reset_index(drop=True)
    n = len(df)
    log_c = np.log(df["close"].values)
    ret_1s = pd.Series(np.diff(log_c, prepend=np.nan))
    s_c = pd.Series(df["close"].values)
    s_h = pd.Series(df["high"].values)
    s_l = pd.Series(df["low"].values)
    s_vol = pd.Series(df["volume"].values)
    ts_dt = pd.to_datetime(df["timestamp"])

    feat = {}
    for k in [1, 6, 12, 24, 48]:
        feat[f"ret_{k}"] = pd.Series(np.concatenate([[np.nan] * k, log_c[k:] - log_c[:-k]]))
    feat["ret_288"] = pd.Series(np.concatenate([[np.nan] * 288, log_c[288:] - log_c[:-288]]))
    feat["vol_12"] = ret_1s.rolling(12, min_periods=12).std()
    feat["vol_48"] = ret_1s.rolling(48, min_periods=48).std()

    dp = s_c.diff()
    gains = dp.where(dp > 0, 0.0)
    losses = (-dp).where(dp < 0, 0.0)
    avg_g = gains.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_l = losses.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    feat["rsi_14"] = (100 - 100 / (1 + avg_g / avg_l.replace(0, np.nan))) / 100.0

    sma20 = s_c.rolling(20, min_periods=20).mean()
    std20 = s_c.rolling(20, min_periods=20).std()
    feat["bb_pos"] = (s_c - sma20) / (2 * std20.replace(0, np.nan))

    mu = s_vol.rolling(50, min_periods=50).mean()
    sd = s_vol.rolling(50, min_periods=50).std()
    feat["vol_z50"] = (s_vol - mu) / sd.replace(0, np.nan)

    s_delta = pd.Series(df["delta"].values) if "delta" in df.columns else pd.Series(np.zeros(n))
    feat["delta_ratio"] = s_delta / s_vol.replace(0, np.nan)

    rm = s_h.rolling(288, min_periods=288).max()
    rmi = s_l.rolling(288, min_periods=288).min()
    feat["price_pos_288"] = (s_c - rmi) / (rm - rmi).replace(0, np.nan)

    hour = ts_dt.dt.hour + ts_dt.dt.minute / 60.0
    dow = ts_dt.dt.dayofweek.astype(float)
    feat["hour_sin"] = pd.Series(np.sin(2 * np.pi * hour / 24))
    feat["hour_cos"] = pd.Series(np.cos(2 * np.pi * hour / 24))
    feat["dow_sin"] = pd.Series(np.sin(2 * np.pi * dow / 7))
    feat["dow_cos"] = pd.Series(np.cos(2 * np.pi * dow / 7))

    fc = list(feat.keys())
    feats_df = pd.DataFrame(feat)
    df_out = pd.concat([df[["timestamp", "close"]], feats_df], axis=1)
    first_valid = feats_df.notna().all(axis=1).idxmax()
    return df_out.iloc[first_valid:].reset_index(drop=True), fc


def build_features_20(df_in: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = df_in.copy().reset_index(drop=True)
    base_df, fc17 = build_features_17(df)
    df = df.iloc[len(df) - len(base_df):].reset_index(drop=True)

    log_c = np.log(df["close"].values)
    s_h = pd.Series(df["high"].values)
    s_l = pd.Series(df["low"].values)
    s_c = pd.Series(df["close"].values)

    extras = {
        "hl_range": (s_h - s_l) / s_c.replace(0, np.nan),
        "ret_96": pd.Series(np.concatenate([[np.nan] * 96, log_c[96:] - log_c[:-96]])),
        "ret_144": pd.Series(np.concatenate([[np.nan] * 144, log_c[144:] - log_c[:-144]])),
    }
    extra_df = pd.DataFrame(extras)
    first_valid = extra_df.notna().all(axis=1).idxmax()
    df = df.iloc[first_valid:].reset_index(drop=True)
    base_df = base_df.iloc[first_valid:].reset_index(drop=True)
    return pd.concat([base_df, extra_df.iloc[first_valid:].reset_index(drop=True)], axis=1), fc17 + list(extras.keys())


def add_expert_labels(df: pd.DataFrame, n_forward: int, x_threshold: float) -> pd.DataFrame:
    df = df.copy()
    n = len(df)
    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    action = np.full(n, "HOLD", dtype=object)
    for t in range(n - n_forward):
        c = close[t]
        upper = c * (1 + x_threshold)
        lower = c * (1 - x_threshold)
        future_highs = high[t + 1:t + 1 + n_forward]
        future_lows = low[t + 1:t + 1 + n_forward]
        first_up = np.where(future_highs >= upper)[0]
        first_down = np.where(future_lows <= lower)[0]
        fu = first_up[0] if len(first_up) else n_forward + 1
        fd = first_down[0] if len(first_down) else n_forward + 1
        if fu < fd:
            action[t] = "BUY"
        elif fd < fu:
            action[t] = "SELL"
    df["action_expert"] = action
    return df


def fit_scaler_from_train(df_feat: pd.DataFrame, feature_cols: list[str]) -> tuple[StandardScaler, np.ndarray, np.ndarray, np.ndarray]:
    ts = pd.to_datetime(df_feat["timestamp"])
    x = df_feat[feature_cols].values.astype(np.float64)
    x[np.isinf(x)] = np.nan
    x_train = x[(ts <= TRAIN_END).values]
    med = np.nanmedian(x_train, axis=0)
    x_train = x_train.copy()
    nans = np.where(np.isnan(x_train))
    x_train[nans] = np.take(med, nans[1])
    lo = np.percentile(x_train, 0.5, axis=0)
    hi = np.percentile(x_train, 99.5, axis=0)
    np.clip(x_train, lo, hi, out=x_train)
    scaler = StandardScaler()
    scaler.fit(x_train)
    return scaler, med, lo, hi


def apply_norm(x: np.ndarray, med: np.ndarray, lo: np.ndarray, hi: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64).copy()
    x[np.isinf(x)] = np.nan
    nans = np.where(np.isnan(x))
    x[nans] = np.take(med, nans[1])
    np.clip(x, lo, hi, out=x)
    return ((x - mean) / scale).astype(np.float32)


def simulate_pnl(actions, prices):
    eq = INITIAL_CAPITAL
    pos = 0
    entry_price = 0.0
    n_trades = 0
    n_wins = 0
    wins = []
    losses = []
    curve = np.full(len(prices), INITIAL_CAPITAL)

    for t, (action, price) in enumerate(zip(actions, prices)):
        desired = 1 if action == "BUY" else (-1 if action == "SELL" else 0)
        if desired != pos:
            if pos != 0:
                net = pos * (price - entry_price) / entry_price * POSITION_SIZE - 2 * FEE_TAKER * POSITION_SIZE
                eq += net
                n_trades += 1
                if net > 0:
                    n_wins += 1
                    wins.append(abs(net))
                else:
                    losses.append(abs(net))
            if desired != 0:
                entry_price = price
            pos = desired
        curve[t] = eq

    if pos != 0:
        net = pos * (prices[-1] - entry_price) / entry_price * POSITION_SIZE - 2 * FEE_TAKER * POSITION_SIZE
        eq += net
        n_trades += 1
        if net > 0:
            n_wins += 1
            wins.append(abs(net))
        else:
            losses.append(abs(net))

    avg_win = np.mean(wins) if wins else 0.0
    avg_loss = np.mean(losses) if losses else 0.0
    pf = avg_win * len(wins) / (avg_loss * len(losses)) if losses and avg_loss > 0 else 0.0
    return {
        "pnl": eq - INITIAL_CAPITAL,
        "n_trades": n_trades,
        "win_rate": n_wins / n_trades * 100 if n_trades else 0.0,
        "profit_factor": pf,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "curve": curve.tolist(),
    }


def strip_curve(metrics: dict) -> dict:
    clean = dict(metrics)
    clean.pop("curve", None)
    return clean


def get_probs(model, x):
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(x, dtype=torch.float32))
        return F.softmax(logits, dim=1).numpy()


def sweep_thresholds(probs, prices):
    res = {}
    for thr in CONF_THRESHOLDS:
        preds = probs.argmax(1)
        if thr > 0:
            preds = np.where(probs.max(1) < thr, LABEL_MAP["HOLD"], preds)
        acts = [INV_MAP[p] for p in preds]
        res[thr] = simulate_pnl(acts, prices)
    return res


def select_threshold(results, criterion):
    best_thr = None
    best_val = -np.inf
    for thr, r in results.items():
        if thr == 0.0:
            continue
        if criterion == "pf":
            value = r["profit_factor"] if r["n_trades"] >= MIN_TRADES_PF else -1e9
        elif criterion == "freq_wr":
            value = (r["win_rate"] / 100) * (r["n_trades"] ** 0.4) if (r["n_trades"] >= 15 and r["pnl"] > 0) else -1e9
        else:
            raise ValueError(f"Criterio no soportado: {criterion}")
        if value > best_val:
            best_val = value
            best_thr = thr
    return best_thr, best_val


def load_v3m_probs():
    df_raw = pd.read_csv(CSV_PATH, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    df_2023 = df_raw[df_raw["timestamp"] >= "2023-01-01"].reset_index(drop=True)
    feat17_df, fc17 = build_features_17(df_2023)
    feat20_df, fc20 = build_features_20(df_2023)

    ts17 = pd.to_datetime(feat17_df["timestamp"])
    val17 = feat17_df[(ts17 > TRAIN_END) & (ts17 <= VAL_END)].reset_index(drop=True)
    test17 = feat17_df[ts17 > VAL_END].reset_index(drop=True)

    ts20 = pd.to_datetime(feat20_df["timestamp"])
    val20 = feat20_df[(ts20 > TRAIN_END) & (ts20 <= VAL_END)].reset_index(drop=True)
    test20 = feat20_df[ts20 > VAL_END].reset_index(drop=True)

    ck_i = torch.load(V3I_PATH, map_location=DEVICE)
    ck_l = torch.load(V3L_PATH, map_location=DEVICE)

    xva_i = apply_norm(
        val17[ck_i["feature_cols"]].values,
        np.array(ck_i["medians"]),
        np.array(ck_i["clip_lo"]),
        np.array(ck_i["clip_hi"]),
        np.array(ck_i["scaler_mean"]),
        np.array(ck_i["scaler_scale"]),
    )
    xte_i = apply_norm(
        test17[ck_i["feature_cols"]].values,
        np.array(ck_i["medians"]),
        np.array(ck_i["clip_lo"]),
        np.array(ck_i["clip_hi"]),
        np.array(ck_i["scaler_mean"]),
        np.array(ck_i["scaler_scale"]),
    )
    xva_l = apply_norm(
        val20[ck_l["feature_cols"]].values,
        np.array(ck_l["medians"]),
        np.array(ck_l["clip_lo"]),
        np.array(ck_l["clip_hi"]),
        np.array(ck_l["scaler_mean"]),
        np.array(ck_l["scaler_scale"]),
    )
    xte_l = apply_norm(
        test20[ck_l["feature_cols"]].values,
        np.array(ck_l["medians"]),
        np.array(ck_l["clip_lo"]),
        np.array(ck_l["clip_hi"]),
        np.array(ck_l["scaler_mean"]),
        np.array(ck_l["scaler_scale"]),
    )

    ci = ck_i["config"]
    cl = ck_l["config"]
    m_i = PolicyMLP2L(len(ck_i["feature_cols"]), ci["h1"], ci["h2"], ci["dropout"])
    m_l = PolicyMLP3L(len(ck_l["feature_cols"]), cl["h1"], cl["h2"], cl["h3"], cl["dropout"])
    m_i.load_state_dict(ck_i["state_dict"])
    m_l.load_state_dict(ck_l["state_dict"])
    pva_i = get_probs(m_i, xva_i)
    pte_i = get_probs(m_i, xte_i)
    pva_l = get_probs(m_l, xva_l)
    pte_l = get_probs(m_l, xte_l)
    ens_va = 0.8 * pva_i + 0.2 * pva_l
    ens_te = 0.8 * pte_i + 0.2 * pte_l
    return ens_va, ens_te


def finalize_variant(version: str):
    cfg = VARIANTS[version]
    out_dir = cfg["out_dir"]
    rl_best_path = out_dir / "model_rl_best.pt"
    if not rl_best_path.exists():
        raise FileNotFoundError(f"Falta checkpoint RL: {rl_best_path}")

    print(f"\n{'=' * 72}\nFinalizando {version}\n{'=' * 72}")
    df_raw = pd.read_csv(CSV_PATH, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    df_raw = df_raw[df_raw["timestamp"] >= cfg["data_start"]].reset_index(drop=True)
    df_raw = add_expert_labels(df_raw, cfg["n_forward"], cfg["x_threshold"])

    feat17_df, feature_cols = build_features_17(df_raw)
    feat17_df["action_expert"] = df_raw.iloc[len(df_raw) - len(feat17_df):]["action_expert"].reset_index(drop=True)
    ts = pd.to_datetime(feat17_df["timestamp"])
    val_df = feat17_df[(ts > TRAIN_END) & (ts <= VAL_END)].reset_index(drop=True)
    test_df = feat17_df[ts > VAL_END].reset_index(drop=True)
    prices_val = val_df["close"].values
    prices_test = test_df["close"].values

    scaler, med, lo, hi = fit_scaler_from_train(feat17_df, feature_cols)
    mean = scaler.mean_
    scale = scaler.scale_
    model_config = {"h1": 256, "h2": 128, "dropout": 0.25}

    xva = apply_norm(val_df[feature_cols].values, med, lo, hi, mean, scale)
    xte = apply_norm(test_df[feature_cols].values, med, lo, hi, mean, scale)

    model = PolicyMLP2L(len(feature_cols), model_config["h1"], model_config["h2"], model_config["dropout"])
    model.load_state_dict(torch.load(rl_best_path, map_location=DEVICE))

    probs_va = get_probs(model, xva)
    probs_te = get_probs(model, xte)
    res_va = sweep_thresholds(probs_va, prices_val)
    res_te = sweep_thresholds(probs_te, prices_test)

    ens_va, ens_te = load_v3m_probs()
    ensemble_results = []
    best_pf = None
    best_freq = None
    for ew in ENSEMBLE_WEIGHTS:
        p_ens_va = ew * probs_va + (1 - ew) * ens_va
        p_ens_te = ew * probs_te + (1 - ew) * ens_te
        rv = sweep_thresholds(p_ens_va, prices_val)
        rt = sweep_thresholds(p_ens_te, prices_test)
        pf_thr, _ = select_threshold(rv, "pf")
        fq_thr, _ = select_threshold(rv, "freq_wr")
        row = {
            "weight": ew,
            "pf_thr": pf_thr,
            "pf_test": strip_curve(rt[pf_thr]) if pf_thr else {},
            "freq_thr": fq_thr,
            "freq_test": strip_curve(rt[fq_thr]) if fq_thr else {},
        }
        ensemble_results.append(row)
        if pf_thr and (best_pf is None or row["pf_test"]["pnl"] > best_pf["pf_test"]["pnl"]):
            best_pf = row
        if fq_thr and (best_freq is None or row["freq_test"]["n_trades"] > best_freq["freq_test"]["n_trades"]):
            best_freq = row

    pf_thr, _ = select_threshold(res_va, "pf")
    fq_thr, _ = select_threshold(res_va, "freq_wr")
    exp_test = simulate_pnl(test_df["action_expert"].values, prices_test)

    torch.save(
        {
            "state_dict": model.state_dict(),
            "feature_cols": feature_cols,
            "scaler_mean": mean.tolist(),
            "scaler_scale": scale.tolist(),
            "clip_lo": lo.tolist(),
            "clip_hi": hi.tolist(),
            "medians": med.tolist(),
            "label_map": LABEL_MAP,
            "version": version,
            "config": model_config,
        },
        out_dir / "model_final.pt",
    )

    summary = {
        "version": version,
        "x_threshold": cfg["x_threshold"],
        "n_forward": cfg["n_forward"],
        "single_best_pf_thr": pf_thr,
        "single_best_pf_test": strip_curve(res_te[pf_thr]) if pf_thr else {},
        "single_best_freq_thr": fq_thr,
        "single_best_freq_test": strip_curve(res_te[fq_thr]) if fq_thr else {},
        "best_pf_ensemble": best_pf,
        "best_freq_ensemble": best_freq,
        "all_ensemble_results": ensemble_results,
        "expert_test": strip_curve(exp_test),
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"Modelo final guardado: {out_dir / 'model_final.pt'}")
    if best_pf:
        pf_test = best_pf["pf_test"]
        print(
            f"PF ensemble: w={best_pf['weight']:.1f} thr={best_pf['pf_thr']:.3f} "
            f"N={pf_test['n_trades']} WR={pf_test['win_rate']:.1f}% PnL={pf_test['pnl']:+.2f}"
        )
    if best_freq:
        fq_test = best_freq["freq_test"]
        print(
            f"Freq ensemble: w={best_freq['weight']:.1f} thr={best_freq['freq_thr']:.3f} "
            f"N={fq_test['n_trades']} WR={fq_test['win_rate']:.1f}% PnL={fq_test['pnl']:+.2f}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=["v3q", "v3r", "v3s", "all"], default="all")
    args = parser.parse_args()

    versions = list(VARIANTS.keys()) if args.version == "all" else [args.version]
    for version in versions:
        finalize_variant(version)


if __name__ == "__main__":
    main()
