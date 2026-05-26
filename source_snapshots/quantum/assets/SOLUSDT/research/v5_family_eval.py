import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


BASE_DIR = Path(__file__).parent
CSV_PATH = BASE_DIR / "SOLUSDT_5min_full.csv"
V3I_PATH = BASE_DIR / "imitation_results" / "v3i" / "model_final.pt"
V3L_PATH = BASE_DIR / "imitation_results" / "v3l" / "model_final.pt"
V3P_PATH = BASE_DIR / "imitation_results" / "v3p" / "model_final.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TRAIN_END = "2025-04-30"
VAL_END = "2025-10-31"
RECENT_DAYS = 14
SEQ_LEN_DEFAULT = 48
FEE_TAKER = 0.00055
INITIAL_CAPITAL = 400.0
POSITION_SIZE = 120.0


class SimpleStandardScaler:
    def __init__(self):
        self.mean_ = None
        self.scale_ = None

    def transform(self, x):
        return (x - self.mean_) / self.scale_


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


class CausalTrim1d(nn.Module):
    def __init__(self, trim):
        super().__init__()
        self.trim = trim

    def forward(self, x):
        if self.trim == 0:
            return x
        return x[:, :, :-self.trim]


class TemporalBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation, dropout):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad, dilation=dilation),
            CausalTrim1d(pad),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad, dilation=dilation),
            CausalTrim1d(pad),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return F.relu(out + res)


class EdgeRankTCN(nn.Module):
    def __init__(self, in_ch, channels, levels, kernel_size, dropout, residual_mode="simple"):
        super().__init__()
        self.residual_mode = residual_mode
        layers = []
        ch_in = in_ch
        for i in range(levels):
            layers.append(TemporalBlock(ch_in, channels, kernel_size, 2 ** i, dropout))
            ch_in = channels
        self.encoder = nn.Sequential(*layers)
        self.norm = nn.LayerNorm(channels)
        self.edge_head = nn.Linear(channels, 1)
        self.dir_head = nn.Linear(channels, 2)
        if residual_mode == "gate":
            self.gate_head = nn.Linear(channels, 1)
        elif residual_mode == "side_gate":
            self.gate_head = nn.Linear(channels, 2)
        else:
            self.gate_head = None

    def forward(self, x):
        h = self.encoder(x)[:, :, -1]
        h = self.norm(h)
        gate_raw = self.gate_head(h) if self.gate_head is not None else None
        if gate_raw is not None and gate_raw.ndim == 2 and gate_raw.shape[1] == 1:
            gate_raw = gate_raw.squeeze(1)
        return self.edge_head(h).squeeze(1), self.dir_head(h), gate_raw


def build_features_17(df):
    n = len(df)
    ts_dt = pd.to_datetime(df["timestamp"])
    s_c = pd.Series(df["close"].values)
    log_c = np.log(df["close"].values)
    ret_1s = pd.Series(np.diff(log_c, prepend=np.nan))
    s_h = pd.Series(df["high"].values)
    s_l = pd.Series(df["low"].values)
    s_vol = pd.Series(df["volume"].values)
    feat = {}
    for k in [1, 6, 12, 24, 48]:
        feat[f"ret_{k}"] = pd.Series(np.concatenate([[np.nan] * k, log_c[k:] - log_c[:-k]]))
    feat["ret_288"] = pd.Series(np.concatenate([[np.nan] * 288, log_c[288:] - log_c[:-288]]))
    feat["vol_12"] = ret_1s.rolling(12, min_periods=12).std()
    feat["vol_48"] = ret_1s.rolling(48, min_periods=48).std()
    dp = s_c.diff()
    gain = dp.where(dp > 0, 0.0)
    loss = (-dp).where(dp < 0, 0.0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    feat["rsi_14"] = (100 - 100 / (1 + avg_gain / avg_loss.replace(0, np.nan))) / 100.0
    sma20 = s_c.rolling(20, min_periods=20).mean()
    std20 = s_c.rolling(20, min_periods=20).std()
    feat["bb_pos"] = (s_c - sma20) / (2 * std20.replace(0, np.nan))

    def cz(series, window):
        mu = series.rolling(window, min_periods=window).mean()
        sd = series.rolling(window, min_periods=window).std()
        return (series - mu) / sd.replace(0, np.nan)

    feat["vol_z50"] = cz(s_vol, 50)
    s_delta = pd.Series(df["delta"].values) if "delta" in df.columns else pd.Series(np.zeros(n))
    feat["delta_ratio"] = s_delta / s_vol.replace(0, np.nan)
    roll_max = s_h.rolling(288, min_periods=288).max()
    roll_min = s_l.rolling(288, min_periods=288).min()
    feat["price_pos_288"] = (s_c - roll_min) / (roll_max - roll_min).replace(0, np.nan)
    hour = ts_dt.dt.hour + ts_dt.dt.minute / 60.0
    dow = ts_dt.dt.dayofweek.astype(float)
    feat["hour_sin"] = pd.Series(np.sin(2 * np.pi * hour / 24))
    feat["hour_cos"] = pd.Series(np.cos(2 * np.pi * hour / 24))
    feat["dow_sin"] = pd.Series(np.sin(2 * np.pi * dow / 7))
    feat["dow_cos"] = pd.Series(np.cos(2 * np.pi * dow / 7))
    return pd.DataFrame(feat)


def build_features_20(df):
    feats17 = build_features_17(df)
    s_c = pd.Series(df["close"].values)
    s_h = pd.Series(df["high"].values)
    s_l = pd.Series(df["low"].values)
    log_c = np.log(df["close"].values)
    extra = {
        "hl_range": (s_h - s_l) / s_c.replace(0, np.nan),
        "ret_96": pd.Series(np.concatenate([[np.nan] * 96, log_c[96:] - log_c[:-96]])),
        "ret_144": pd.Series(np.concatenate([[np.nan] * 144, log_c[144:] - log_c[:-144]])),
    }
    return pd.concat([feats17, pd.DataFrame(extra)], axis=1)


def load_v3m_frames(data_start, base_score_mode="v3m_margin"):
    ck_i = torch.load(V3I_PATH, map_location=DEVICE)
    ck_l = torch.load(V3L_PATH, map_location=DEVICE)
    ck_p = torch.load(V3P_PATH, map_location=DEVICE) if base_score_mode != "v3m_margin" else None
    model_i = PolicyMLP_2L(17, ck_i["config"]["h1"], ck_i["config"]["h2"], ck_i["config"]["dropout"]).to(DEVICE)
    model_l = PolicyMLP_3L(20, ck_l["config"]["h1"], ck_l["config"]["h2"], ck_l["config"]["h3"], ck_l["config"]["dropout"]).to(DEVICE)
    model_p = None
    if ck_p is not None:
        if "h3" in ck_p["config"]:
            model_p = PolicyMLP_3L(len(ck_p["feature_cols"]), ck_p["config"]["h1"], ck_p["config"]["h2"], ck_p["config"]["h3"], ck_p["config"]["dropout"]).to(DEVICE)
        else:
            model_p = PolicyMLP_2L(len(ck_p["feature_cols"]), ck_p["config"]["h1"], ck_p["config"]["h2"], ck_p["config"]["dropout"]).to(DEVICE)
    model_i.load_state_dict(ck_i["state_dict"])
    model_l.load_state_dict(ck_l["state_dict"])
    if model_p is not None:
        model_p.load_state_dict(ck_p["state_dict"])
    model_i.eval()
    model_l.eval()
    if model_p is not None:
        model_p.eval()

    base_df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
    base_df = base_df.sort_values("timestamp").reset_index(drop=True)
    base_df = base_df[base_df["timestamp"] >= data_start].reset_index(drop=True)
    feats17 = build_features_17(base_df)
    feats20 = build_features_20(base_df)
    full17 = pd.concat([base_df[["timestamp", "close"]], feats17], axis=1)
    full20 = pd.concat([base_df[["timestamp", "close"]], feats20], axis=1)
    full17 = full17.iloc[feats17.notna().all(axis=1).idxmax():].reset_index(drop=True)
    full20 = full20.iloc[feats20.notna().all(axis=1).idxmax():].reset_index(drop=True)
    recent_start = pd.to_datetime(full17["timestamp"]).max() - pd.Timedelta(days=RECENT_DAYS)
    ts17 = pd.to_datetime(full17["timestamp"])
    ts20 = pd.to_datetime(full20["timestamp"])

    split_17 = {
        "val": full17[(ts17 > TRAIN_END) & (ts17 <= VAL_END)].reset_index(drop=True),
        "test": full17[ts17 > VAL_END].reset_index(drop=True),
        "recent": full17[ts17 >= recent_start].reset_index(drop=True),
    }
    split_20 = {
        "val": full20[(ts20 > TRAIN_END) & (ts20 <= VAL_END)].reset_index(drop=True),
        "test": full20[ts20 > VAL_END].reset_index(drop=True),
        "recent": full20[ts20 >= recent_start].reset_index(drop=True),
    }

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

    frames = {}
    for split_name in ["val", "test", "recent"]:
        df17_s = split_17[split_name]
        df20_s = split_20[split_name]
        x17 = transform(df17_s, list(feats17.columns), ck_i)
        x20 = transform(df20_s, ck_l["feature_cols"], ck_l)
        p_i = probs(model_i, x17)
        p_l = probs(model_l, x20)
        if model_p is not None:
            p_cols = ck_p["feature_cols"]
            p_df = df20_s if len(p_cols) == len(feats20.columns) else df17_s
            x_p = transform(p_df, p_cols, ck_p)
            p_p = probs(model_p, x_p)
        else:
            p_p = None
        f17 = pd.DataFrame({"timestamp": pd.to_datetime(df17_s["timestamp"]), "close": df17_s["close"], "score_i": p_i[:, 2] - p_i[:, 0]})
        f20 = pd.DataFrame({"timestamp": pd.to_datetime(df20_s["timestamp"]), "score_l": p_l[:, 2] - p_l[:, 0]})
        merged = f17.merge(f20, on="timestamp", how="inner")
        if p_p is None:
            merged["v3m_score"] = 0.8 * merged["score_i"] + 0.2 * merged["score_l"]
        else:
            p_src = df20_s if len(ck_p["feature_cols"]) == len(feats20.columns) else df17_s
            f_p = pd.DataFrame({
                "timestamp": pd.to_datetime(p_src["timestamp"]),
                "p_sell": p_p[:, 0],
                "p_hold": p_p[:, 1],
                "p_buy": p_p[:, 2],
            })
            f_i = pd.DataFrame({"timestamp": pd.to_datetime(df17_s["timestamp"]), "i_sell": p_i[:, 0], "i_hold": p_i[:, 1], "i_buy": p_i[:, 2]})
            f_l = pd.DataFrame({"timestamp": pd.to_datetime(df20_s["timestamp"]), "l_sell": p_l[:, 0], "l_hold": p_l[:, 1], "l_buy": p_l[:, 2]})
            probs_df = f_p.merge(f_i, on="timestamp", how="inner").merge(f_l, on="timestamp", how="inner")
            probs_df["base_sell"] = 0.70 * probs_df["p_sell"] + 0.24 * probs_df["i_sell"] + 0.06 * probs_df["l_sell"]
            probs_df["base_hold"] = 0.70 * probs_df["p_hold"] + 0.24 * probs_df["i_hold"] + 0.06 * probs_df["l_hold"]
            probs_df["base_buy"] = 0.70 * probs_df["p_buy"] + 0.24 * probs_df["i_buy"] + 0.06 * probs_df["l_buy"]
            base_probs = probs_df[["base_sell", "base_hold", "base_buy"]].to_numpy()
            pred = base_probs.argmax(axis=1)
            conf = base_probs.max(axis=1)
            dir_conf = np.maximum(base_probs[:, 0], base_probs[:, 2])
            if base_score_mode == "prod_signed_conf":
                signed = np.where(pred == 2, conf, np.where(pred == 0, -conf, 0.0))
            elif base_score_mode == "prod_dir_conf":
                signed = np.where(base_probs[:, 2] >= base_probs[:, 0], dir_conf, -dir_conf)
            elif base_score_mode == "prod_dir_margin":
                signed = base_probs[:, 2] - base_probs[:, 0]
            else:
                raise ValueError(f"base_score_mode desconocido: {base_score_mode}")
            probs_df["v3m_score"] = signed
            merged = merged.merge(probs_df[["timestamp", "v3m_score"]], on="timestamp", how="inner")
        merged["v3m_abs"] = merged["v3m_score"].abs()
        frames[split_name] = merged[["timestamp", "close", "v3m_score", "v3m_abs"]].reset_index(drop=True)
    return frames


class SeqDataset(Dataset):
    def __init__(self, x, base_score, bb_pos, seq_len):
        self.x = x
        self.base_score = base_score
        self.bb_pos = bb_pos
        self.seq_len = seq_len

    def __len__(self):
        return len(self.x) - self.seq_len + 1

    def __getitem__(self, idx):
        end = idx + self.seq_len
        pos = end - 1
        return (
            torch.from_numpy(self.x[idx:end].T.copy()),
            torch.tensor(self.base_score[pos], dtype=torch.float32),
            torch.tensor(self.bb_pos[pos], dtype=torch.float32),
        )


def simulate_pnl(actions, prices):
    eq = INITIAL_CAPITAL
    pos = 0
    entry_price = 0.0
    n_trades = 0
    n_wins = 0
    wins = []
    losses = []
    for act, price in zip(actions, prices):
        desired = 1 if act == "BUY" else (-1 if act == "SELL" else 0)
        if desired != pos:
            if pos != 0:
                net = pos * (price - entry_price) / entry_price * POSITION_SIZE - 2 * FEE_TAKER * POSITION_SIZE
                eq += net
                n_trades += 1
                if net > 0:
                    n_wins += 1
                    wins.append(net)
                else:
                    losses.append(-net)
            if desired != 0:
                entry_price = price
            pos = desired
    if pos != 0:
        net = pos * (prices[-1] - entry_price) / entry_price * POSITION_SIZE - 2 * FEE_TAKER * POSITION_SIZE
        eq += net
        n_trades += 1
        if net > 0:
            n_wins += 1
            wins.append(net)
        else:
            losses.append(-net)
    avg_win = np.mean(wins) if wins else 0.0
    avg_loss = np.mean(losses) if losses else 0.0
    pf = avg_win * len(wins) / (avg_loss * len(losses)) if losses and avg_loss > 0 else 0.0
    return {"pnl": eq - INITIAL_CAPITAL, "n_trades": n_trades, "win_rate": n_wins / n_trades * 100 if n_trades else 0.0, "profit_factor": pf}


def selection_value(res, min_trades):
    if res["n_trades"] <= 0:
        return -1e18
    if min_trades > 0 and res["n_trades"] < min_trades:
        return -1e18
    return res["pnl"] * math.sqrt(res["n_trades"])


def sweep_score_thresholds(scores, prices, thresholds):
    out = {}
    for thr in thresholds:
        actions = np.where(scores >= thr, "BUY", np.where(scores <= -thr, "SELL", "HOLD"))
        out[thr] = simulate_pnl(actions, prices)
    return out


def select_threshold(results, min_trades):
    best_thr = None
    best_val = -1e18
    for thr, res in results.items():
        val = selection_value(res, min_trades)
        if val > best_val:
            best_val = val
            best_thr = thr
    return best_thr, best_val


def build_model(checkpoint):
    cfg = checkpoint["config"]
    return EdgeRankTCN(
        len(checkpoint["feature_cols"]),
        cfg["channels"],
        cfg["levels"],
        cfg["kernel"],
        cfg["dropout"],
        residual_mode=cfg.get("residual_mode", "simple"),
    ).to(DEVICE)


def load_split_frames(data_start):
    df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    df = df[df["timestamp"] >= data_start].reset_index(drop=True)
    feats17 = build_features_17(df)
    df_full = pd.concat([df[["timestamp", "close"]], feats17], axis=1)
    df_full = df_full.iloc[feats17.notna().all(axis=1).idxmax():].reset_index(drop=True)
    ts = pd.to_datetime(df_full["timestamp"])
    recent_start = ts.max() - pd.Timedelta(days=RECENT_DAYS)
    return {
        "val": df_full[(ts > TRAIN_END) & (ts <= VAL_END)].reset_index(drop=True),
        "test": df_full[ts > VAL_END].reset_index(drop=True),
        "recent": df_full[ts >= recent_start].reset_index(drop=True),
    }


def prepare_x(df_split, checkpoint, v3m_frames):
    split_name = df_split.name
    if "v3m_score" in checkpoint["feature_cols"]:
        df_split = df_split.merge(v3m_frames[split_name], on=["timestamp", "close"], how="inner")
    x = df_split[checkpoint["feature_cols"]].values.astype(np.float64)
    x[np.isinf(x)] = np.nan
    med = np.array(checkpoint["medians"])
    lo = np.array(checkpoint["clip_lo"])
    hi = np.array(checkpoint["clip_hi"])
    mean = np.array(checkpoint["scaler_mean"])
    scale = np.array(checkpoint["scaler_scale"])
    nan_idx = np.where(np.isnan(x))
    x[nan_idx] = np.take(med, nan_idx[1])
    np.clip(x, lo, hi, out=x)
    x = ((x - mean) / scale).astype(np.float32)
    base = np.zeros(len(df_split), dtype=np.float32)
    bb_pos = df_split["bb_pos"].values.astype(np.float32) if "bb_pos" in df_split.columns else np.zeros(len(df_split), dtype=np.float32)
    cfg = checkpoint["config"]
    if cfg.get("use_v3m_residual", 0) or cfg.get("objective_mode", "edge_rank") in {"boost_accept", "accept_context", "accept_gate"}:
        base = cfg.get("base_alpha", 0.0) * df_split["v3m_score"].values.astype(np.float32)
        if cfg.get("objective_mode", "edge_rank") == "boost_accept" and abs(cfg.get("base_alpha", 0.0)) <= 1e-9:
            base = df_split["v3m_score"].values.astype(np.float32)
    if cfg.get("objective_mode", "edge_rank") in {"accept_context", "accept_gate"} and abs(cfg.get("base_alpha", 0.0)) <= 1e-9:
        base = df_split["v3m_score"].values.astype(np.float32)
    return df_split, x, base, bb_pos


def predict_scores(model, checkpoint, x, base, bb_pos, seq_len):
    ds = SeqDataset(x, base, bb_pos, seq_len)
    dl = DataLoader(ds, batch_size=256, shuffle=False, num_workers=0)
    out = []
    cfg = checkpoint["config"]
    objective_mode = cfg.get("objective_mode", "edge_rank")
    residual = cfg.get("use_v3m_residual", 0)
    residual_max = cfg.get("residual_max", 0.45)
    residual_mode = cfg.get("residual_mode", "simple")
    gate_max = cfg.get("gate_max", 0.30)
    base_cand_min = cfg.get("base_cand_min", 0.10)
    base_cand_max = cfg.get("base_cand_max", 0.60)
    boost_max = cfg.get("boost_max", 0.18)
    accept_lo_buy = cfg.get("accept_lo_buy", 0.30)
    accept_hi_buy = cfg.get("accept_hi_buy", 0.50)
    accept_lo_sell = cfg.get("accept_lo_sell", 0.28)
    accept_hi_sell = cfg.get("accept_hi_sell", 0.46)
    accept_bb_buy_cut = cfg.get("accept_bb_buy_cut", 0.10)
    accept_bb_sell_cut = cfg.get("accept_bb_sell_cut", -0.10)
    accept_infer_regime_gate = cfg.get("accept_infer_regime_gate", 1)
    with torch.no_grad():
        model.eval()
        for xb, baseb, bb in dl:
            xb = xb.to(DEVICE)
            baseb = baseb.to(DEVICE)
            bb = bb.to(DEVICE)
            edge_raw, _, gate_raw = model(xb)
            if objective_mode == "accept_gate":
                base_sign = torch.sign(baseb)
                is_buy = baseb >= 0
                lo = torch.where(is_buy, torch.full_like(baseb, accept_lo_buy), torch.full_like(baseb, accept_lo_sell))
                hi = torch.where(is_buy, torch.full_like(baseb, accept_hi_buy), torch.full_like(baseb, accept_hi_sell))
                candidate = (baseb.abs() >= lo) & (baseb.abs() <= hi)
                if accept_infer_regime_gate:
                    reg_buy = (baseb >= 0) & (bb >= accept_bb_buy_cut)
                    reg_sell = (baseb < 0) & (bb <= accept_bb_sell_cut)
                    candidate = candidate & (reg_buy | reg_sell)
                pred = base_sign * torch.sigmoid(edge_raw) * candidate.float()
            elif objective_mode == "boost_accept":
                base_sign = torch.sign(baseb)
                candidate = ((baseb.abs() >= base_cand_min) & (baseb.abs() <= base_cand_max)).float()
                boost = boost_max * torch.sigmoid(edge_raw)
                pred = baseb + base_sign * boost * candidate
            elif objective_mode == "accept_context":
                base_sign = torch.sign(baseb)
                is_buy = baseb >= 0
                lo = torch.where(is_buy, torch.full_like(baseb, accept_lo_buy), torch.full_like(baseb, accept_lo_sell))
                hi = torch.where(is_buy, torch.full_like(baseb, accept_hi_buy), torch.full_like(baseb, accept_hi_sell))
                candidate = (baseb.abs() >= lo) & (baseb.abs() <= hi)
                if accept_infer_regime_gate:
                    reg_buy = (baseb >= 0) & (bb >= accept_bb_buy_cut)
                    reg_sell = (baseb < 0) & (bb <= accept_bb_sell_cut)
                    candidate = candidate & (reg_buy | reg_sell)
                boost = boost_max * torch.sigmoid(edge_raw)
                pred = baseb + base_sign * boost * candidate.float()
            elif residual:
                delta = residual_max * torch.tanh(edge_raw)
                if residual_mode == "gate":
                    gate = 1.0 + gate_max * torch.tanh(gate_raw)
                elif residual_mode == "side_gate":
                    gate_sell = 1.0 + gate_max * torch.tanh(gate_raw[:, 0])
                    gate_buy = 1.0 + gate_max * torch.tanh(gate_raw[:, 1])
                    gate = torch.where(baseb >= 0, gate_buy, gate_sell)
                else:
                    gate = torch.ones_like(delta)
                pred = gate * baseb + delta
            else:
                pred = torch.tanh(edge_raw)
            out.append(pred.cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data-start", default="2022-01-01")
    ap.add_argument("--min-val-trades", type=int, default=0)
    ap.add_argument("--weights", default="0.10,0.20,0.30")
    ap.add_argument("--allow-double-ensemble", action="store_true")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    ckpt = torch.load(run_dir / "model_final.pt", map_location=DEVICE)
    model = build_model(ckpt)
    model.load_state_dict(ckpt["state_dict"])
    v3m_frames = load_v3m_frames(args.data_start, ckpt["config"].get("base_score_mode", "v3m_margin"))
    split_frames = load_split_frames(args.data_start)
    seq_len = ckpt["config"].get("seq_len", SEQ_LEN_DEFAULT)
    if ckpt["config"].get("objective_mode", "edge_rank") in {"boost_accept", "accept_context"}:
        thresholds = [round(t, 3) for t in np.arange(0.28, 0.761, 0.02).tolist()]
    elif ckpt["config"].get("objective_mode", "edge_rank") == "accept_gate":
        thresholds = [round(t, 3) for t in np.arange(0.10, 0.951, 0.05).tolist()]
    else:
        thresholds = [round(t, 3) for t in np.arange(0.05, 0.251, 0.01).tolist()] + [round(t, 3) for t in np.arange(0.26, 0.501, 0.02).tolist()]
    ens_weights = [float(x) for x in args.weights.split(",") if x.strip()]

    frames = {}
    for split_name, df_split in split_frames.items():
        df_split = df_split.copy()
        df_split.name = split_name
        df_used, x, base, bb_pos = prepare_x(df_split, ckpt, v3m_frames)
        scores = predict_scores(model, ckpt, x, base, bb_pos, seq_len)
        frames[split_name] = pd.DataFrame({
            "timestamp": pd.to_datetime(df_used["timestamp"].iloc[seq_len - 1:].reset_index(drop=True)),
            "close": df_used["close"].iloc[seq_len - 1:].reset_index(drop=True),
            "score": scores,
        })

    rows = []
    rv = sweep_score_thresholds(frames["val"]["score"].to_numpy(), frames["val"]["close"].to_numpy(), thresholds)
    rt = sweep_score_thresholds(frames["test"]["score"].to_numpy(), frames["test"]["close"].to_numpy(), thresholds)
    rr = sweep_score_thresholds(frames["recent"]["score"].to_numpy(), frames["recent"]["close"].to_numpy(), thresholds)
    thr, metric = select_threshold(rv, args.min_val_trades)
    rows.append((run_dir.name, thr, metric, rv[thr], rt[thr], rr[thr]))

    residual = ckpt["config"].get("use_v3m_residual", 0)
    if (not residual) or args.allow_double_ensemble:
        for ew in ens_weights:
            val_m = frames["val"].merge(v3m_frames["val"], on=["timestamp", "close"], how="inner")
            test_m = frames["test"].merge(v3m_frames["test"], on=["timestamp", "close"], how="inner")
            recent_m = frames["recent"].merge(v3m_frames["recent"], on=["timestamp", "close"], how="inner")
            val_m["combo"] = ew * val_m["score"] + (1 - ew) * val_m["v3m_score"]
            test_m["combo"] = ew * test_m["score"] + (1 - ew) * test_m["v3m_score"]
            recent_m["combo"] = ew * recent_m["score"] + (1 - ew) * recent_m["v3m_score"]
            rv = sweep_score_thresholds(val_m["combo"].to_numpy(), val_m["close"].to_numpy(), thresholds)
            rt = sweep_score_thresholds(test_m["combo"].to_numpy(), test_m["close"].to_numpy(), thresholds)
            rr = sweep_score_thresholds(recent_m["combo"].to_numpy(), recent_m["close"].to_numpy(), thresholds)
            thr, metric = select_threshold(rv, args.min_val_trades)
            rows.append((f"Ens {run_dir.name}({ew:.2f})+v3m", thr, metric, rv[thr], rt[thr], rr[thr]))

    print(f"\nEvaluacion {run_dir.name}")
    print(f"{'Modelo':<28} {'Thr':>6} {'ValScore':>10} {'TEST PnL':>10} {'N':>5} {'WR':>7} {'REC PnL':>10} {'REC N':>6}")
    print("-" * 94)
    for name, thr, metric, _, test_res, recent_res in rows:
        print(
            f"{name:<28} {thr:>6.3f} {metric:>10.3f} "
            f"${test_res['pnl']:>+8.2f} {test_res['n_trades']:>5} {test_res['win_rate']:>6.1f}% "
            f"${recent_res['pnl']:>+8.2f} {recent_res['n_trades']:>6}"
        )

    viable = [r for r in rows if r[4]["pnl"] > 0 and r[5]["n_trades"] > 0]
    if viable:
        best = max(viable, key=lambda r: selection_value(r[4], 0) + 2.0 * r[5]["pnl"])
        print(
            f"\nMejor con vida reciente: {best[0]} thr={best[1]:.3f} "
            f"TEST ${best[4]['pnl']:+.2f} N={best[4]['n_trades']} WR={best[4]['win_rate']:.1f}% "
            f"| REC ${best[5]['pnl']:+.2f} N={best[5]['n_trades']}"
        )


if __name__ == "__main__":
    main()
