"""
signal_amplification_research.py

Investiga formas de desbloquear más trades sin reentrenar:
  1. Umbral relajado solo cuando hay consenso entre modelos.
  2. Gate de tendencia con un filtro de Kalman 1D sobre close.
  3. Combinación de consenso + tendencia.

La selección de parámetros se hace en VAL y se reporta en TEST y RECENT.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


BASE = Path("/home/dell/space/quantum")
CSV_PATH = BASE / "SOLUSDT_5min_full.csv"
MODELS_DIR = BASE / "imitation_results"
VAL_END = pd.Timestamp("2025-10-31", tz="UTC")
RECENT_DAYS = 14

INITIAL_CAPITAL = 400.0
POSITION_SIZE = 120.0
FEE_TAKER = 0.00055
LABEL_MAP = {"SELL": 0, "HOLD": 1, "BUY": 2}
INV_MAP = {v: k for k, v in LABEL_MAP.items()}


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


@dataclass(frozen=True)
class Rule:
    name: str
    high_thr: float
    low_thr: float
    agree_a: str | None = None
    agree_b: str | None = None
    agree_conf: float = 0.0
    use_kalman: bool = False
    kalman_floor: float = 0.0


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = df.sort_values("timestamp").reset_index(drop=True)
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

    mu_v = s_vol.rolling(50, min_periods=50).mean()
    sd_v = s_vol.rolling(50, min_periods=50).std()
    feat["vol_z50"] = (s_vol - mu_v) / sd_v.replace(0, np.nan)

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

    feat["hl_range"] = (s_h - s_l) / s_c.replace(0, np.nan)
    feat["ret_96"] = pd.Series(np.concatenate([[np.nan] * 96, log_c[96:] - log_c[:-96]]))
    feat["ret_144"] = pd.Series(np.concatenate([[np.nan] * 144, log_c[144:] - log_c[:-144]]))

    feature_names = list(feat.keys())
    feats_df = pd.DataFrame(feat)
    first_valid = feats_df.notna().all(axis=1).idxmax()
    df_out = pd.concat([df[["timestamp", "close"]], feats_df], axis=1)
    return df_out.iloc[first_valid:].reset_index(drop=True), feature_names


def load_checkpoint(version: str) -> tuple[nn.Module, dict]:
    path = MODELS_DIR / version / "model_final.pt"
    ck = torch.load(path, map_location="cpu")
    cfg = ck["config"]
    if "h3" in cfg:
        model = PolicyMLP3L(len(ck["feature_cols"]), cfg["h1"], cfg["h2"], cfg["h3"], cfg["dropout"])
    else:
        model = PolicyMLP2L(len(ck["feature_cols"]), cfg["h1"], cfg["h2"], cfg["dropout"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


def apply_scaler(x_raw: np.ndarray, feat_names: list[str], ck: dict) -> np.ndarray:
    cols = ck["feature_cols"]
    idx = [feat_names.index(c) for c in cols]
    x = x_raw[:, idx].copy().astype(np.float64)
    x[np.isinf(x)] = np.nan
    med = np.array(ck["medians"])
    lo = np.array(ck["clip_lo"])
    hi = np.array(ck["clip_hi"])
    mean = np.array(ck["scaler_mean"])
    scale = np.array(ck["scaler_scale"])
    nans = np.where(np.isnan(x))
    x[nans] = np.take(med, nans[1])
    np.clip(x, lo, hi, out=x)
    return ((x - mean) / scale).astype(np.float32)


def model_probs(model: nn.Module, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return F.softmax(model(torch.tensor(x, dtype=torch.float32)), dim=1).numpy()


def kalman_state(close: np.ndarray, q: float = 1e-4, r: float = 2.5e-3) -> tuple[np.ndarray, np.ndarray]:
    est = np.zeros_like(close, dtype=np.float64)
    slope = np.zeros_like(close, dtype=np.float64)
    x = float(close[0])
    p = 1.0
    est[0] = x
    for i in range(1, len(close)):
        p = p + q
        k = p / (p + r)
        x = x + k * (close[i] - x)
        p = (1 - k) * p
        est[i] = x
        slope[i] = (est[i] - est[i - 1]) / est[i - 1]
    return est, slope


def simulate(actions: list[str], prices: np.ndarray) -> dict:
    eq = INITIAL_CAPITAL
    pos = 0
    entry = 0.0
    n_trades = 0
    n_wins = 0
    wins = []
    losses = []
    for action, price in zip(actions, prices):
        desired = 1 if action == "BUY" else (-1 if action == "SELL" else 0)
        if desired != pos:
            if pos != 0:
                net = pos * (price - entry) / entry * POSITION_SIZE - 2 * FEE_TAKER * POSITION_SIZE
                eq += net
                n_trades += 1
                if net > 0:
                    n_wins += 1
                    wins.append(abs(net))
                else:
                    losses.append(abs(net))
            if desired != 0:
                entry = price
            pos = desired
    if pos != 0:
        net = pos * (prices[-1] - entry) / entry * POSITION_SIZE - 2 * FEE_TAKER * POSITION_SIZE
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
    }


def run_rule(
    prices: np.ndarray,
    base_probs: np.ndarray,
    aux_probs: dict[str, np.ndarray],
    kalman_slope: np.ndarray,
    rule: Rule,
) -> dict:
    base_pred = base_probs.argmax(axis=1)
    base_conf = base_probs.max(axis=1)
    actions = np.full(len(base_pred), LABEL_MAP["HOLD"], dtype=np.int64)

    if rule.agree_a and rule.agree_b:
        pa = aux_probs[rule.agree_a]
        pb = aux_probs[rule.agree_b]
        pred_a = pa.argmax(axis=1)
        pred_b = pb.argmax(axis=1)
        conf_a = pa.max(axis=1)
        conf_b = pb.max(axis=1)
        consensus = (
            (pred_a == pred_b)
            & (pred_a != LABEL_MAP["HOLD"])
            & (conf_a >= rule.agree_conf)
            & (conf_b >= rule.agree_conf)
            & (base_pred == pred_a)
        )
    else:
        consensus = np.zeros(len(base_pred), dtype=bool)

    thresholds = np.where(consensus, rule.low_thr, rule.high_thr)
    accepted = base_conf >= thresholds

    if rule.use_kalman:
        buy_ok = kalman_slope >= rule.kalman_floor
        sell_ok = kalman_slope <= -rule.kalman_floor
        trend_ok = np.where(base_pred == LABEL_MAP["BUY"], buy_ok, np.where(base_pred == LABEL_MAP["SELL"], sell_ok, False))
        accepted &= trend_ok

    actions[accepted] = base_pred[accepted]
    actions_txt = [INV_MAP[int(x)] for x in actions]
    out = simulate(actions_txt, prices)
    out["actions_buy"] = int(np.sum(actions == LABEL_MAP["BUY"]))
    out["actions_sell"] = int(np.sum(actions == LABEL_MAP["SELL"]))
    out["consensus_hits"] = int(consensus.sum())
    out["max_conf"] = float(base_conf.max())
    out["mean_conf"] = float(base_conf.mean())
    return out


def score_row(row: dict) -> float:
    if row["n_trades"] < 12:
        return -1e9 + row["n_trades"]
    wr_bonus = max(0.0, row["win_rate"] - 66.0) * 0.6
    pf_bonus = row["profit_factor"] * 2.5
    return row["pnl"] + wr_bonus + pf_bonus


def main():
    df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    feat_df, feat_names = build_features(df)
    x_raw = feat_df[feat_names].values.astype(np.float64)
    ts = pd.to_datetime(feat_df["timestamp"], utc=True)
    prices = feat_df["close"].values

    recent_start = ts.max() - pd.Timedelta(days=RECENT_DAYS)
    masks = {
        "val": (ts > VAL_END - pd.Timedelta(days=184)) & (ts <= VAL_END),
        "test": ts > VAL_END,
        "recent": ts >= recent_start,
    }

    loaded = {}
    for version in ["v3p", "v3i", "v3l", "v4c"]:
        model, ck = load_checkpoint(version)
        loaded[version] = (model, ck)

    all_probs = {}
    for version, (model, ck) in loaded.items():
        x = apply_scaler(x_raw, feat_names, ck)
        all_probs[version] = model_probs(model, x)

    base_probs = 0.70 * all_probs["v3p"] + 0.24 * all_probs["v3i"] + 0.06 * all_probs["v3l"]
    candidate_probs = 0.10 * all_probs["v4c"] + 0.72 * all_probs["v3i"] + 0.18 * all_probs["v3l"]
    _, slope = kalman_state(prices)

    rules: list[Rule] = [Rule("baseline_074", 0.74, 0.74)]
    for low_thr in [0.55, 0.57, 0.59, 0.61, 0.63]:
        for agree_conf in [0.40, 0.45, 0.50]:
            rules.append(Rule(f"cons_p_i_l{low_thr:.2f}_c{agree_conf:.2f}", 0.74, low_thr, "v3p", "v3i", agree_conf))
            rules.append(Rule(f"cons_p_4c_l{low_thr:.2f}_c{agree_conf:.2f}", 0.74, low_thr, "v3p", "v4c", agree_conf))
    for low_thr in [0.55, 0.57, 0.59, 0.61]:
        for agree_conf in [0.40, 0.45]:
            for kal_floor in [0.0, 0.00003, 0.00006]:
                rules.append(
                    Rule(
                        f"cons_p_i_k_l{low_thr:.2f}_c{agree_conf:.2f}_k{kal_floor:.5f}",
                        0.74,
                        low_thr,
                        "v3p",
                        "v3i",
                        agree_conf,
                        True,
                        kal_floor,
                    )
                )

    val_rows = []
    for rule in rules:
        row = run_rule(
            prices[masks["val"].values],
            base_probs[masks["val"].values],
            {k: v[masks["val"].values] for k, v in all_probs.items()},
            slope[masks["val"].values],
            rule,
        )
        row["rule"] = rule.name
        row["score"] = score_row(row)
        val_rows.append(row)
    val_df = pd.DataFrame(val_rows).sort_values(["score", "pnl", "win_rate"], ascending=False).reset_index(drop=True)

    short_list = []
    for _, row in val_df.head(8).iterrows():
        short_list.append(next(r for r in rules if r.name == row["rule"]))
    if "baseline_074" not in [r.name for r in short_list]:
        short_list.append(next(r for r in rules if r.name == "baseline_074"))

    print(f"RECENT window: {recent_start} -> {ts.max()}")
    print(f"VAL bars={int(masks['val'].sum())} TEST bars={int(masks['test'].sum())} RECENT bars={int(masks['recent'].sum())}")
    print("\nTop reglas en VAL:")
    print(val_df[["rule", "n_trades", "win_rate", "pnl", "profit_factor", "consensus_hits", "score"]].head(10).to_string(index=False))

    full_rows = []
    for rule in rules:
        for label, probs_source in [("baseline", base_probs), ("v4c_minor", candidate_probs)]:
            test_row = run_rule(
                prices[masks["test"].values],
                probs_source[masks["test"].values],
                {k: v[masks["test"].values] for k, v in all_probs.items()},
                slope[masks["test"].values],
                rule,
            )
            recent_row = run_rule(
                prices[masks["recent"].values],
                probs_source[masks["recent"].values],
                {k: v[masks["recent"].values] for k, v in all_probs.items()},
                slope[masks["recent"].values],
                rule,
            )
            full_rows.append(
                {
                    "rule": rule.name,
                    "label": label,
                    "test_trades": test_row["n_trades"],
                    "test_wr": test_row["win_rate"],
                    "test_pnl": test_row["pnl"],
                    "test_pf": test_row["profit_factor"],
                    "recent_trades": recent_row["n_trades"],
                    "recent_wr": recent_row["win_rate"],
                    "recent_pnl": recent_row["pnl"],
                    "recent_pf": recent_row["profit_factor"],
                }
            )

    full_df = pd.DataFrame(full_rows)
    filt = full_df[(full_df["test_trades"] >= 20) & (full_df["test_wr"] >= 65.0) & (full_df["test_pnl"] > 0)]
    print("\nTop reglas por RECENT con piso de calidad en TEST:")
    if filt.empty:
        print("  Ninguna regla pasó el filtro.")
    else:
        cols = ["rule", "label", "test_trades", "test_wr", "test_pnl", "recent_trades", "recent_wr", "recent_pnl"]
        print(filt.sort_values(["recent_trades", "recent_pnl", "test_wr"], ascending=[False, False, False]).head(12)[cols].to_string(index=False))

    report_rules = []
    seen = set()
    for rule in short_list:
        if rule.name not in seen:
            report_rules.append(rule)
            seen.add(rule.name)

    for rule in report_rules:
        print(f"\nRule: {rule.name}")
        for label, probs_source in [("baseline", base_probs), ("v4c_minor", candidate_probs)]:
            for split in ["test", "recent"]:
                row = run_rule(
                    prices[masks[split].values],
                    probs_source[masks[split].values],
                    {k: v[masks[split].values] for k, v in all_probs.items()},
                    slope[masks[split].values],
                    rule,
                )
                print(
                    f"  {label:10s} {split:6s} trades={row['n_trades']:3d} WR={row['win_rate']:5.1f}% "
                    f"PnL={row['pnl']:+6.2f} PF={row['profit_factor']:.2f} "
                    f"BUY={row['actions_buy']:4d} SELL={row['actions_sell']:4d} cons={row['consensus_hits']:4d}"
                )


if __name__ == "__main__":
    main()
