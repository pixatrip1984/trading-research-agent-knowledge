from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from iteracion8f1_common import (
    DEVICE,
    LABEL_BUY,
    LABEL_HOLD,
    LABEL_SELL,
    RECENT_DAYS,
    TRAIN_END,
    VAL_END,
    SimpleStandardScaler,
    build_f1_frame,
    selection_value,
    simulate_pnl,
)


BASE_DIR = Path(__file__).parent
CACHE_DIR = BASE_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


class MultiScaleMoE(nn.Module):
    def __init__(
        self,
        n_feat: int,
        seq_len: int,
        regime_dim: int,
        gru_hidden: int,
        gate_h1: int,
        expert_h1: int,
        expert_h2: int,
        n_experts: int,
        dropout: float,
        gate_temp: float,
    ):
        super().__init__()
        assert seq_len % 6 == 0
        self.seq_len = seq_len
        self.n_micro = 12
        self.n_meso = seq_len // 3
        self.n_macro = seq_len // 6
        self.n_experts = n_experts
        self.gate_temp = gate_temp

        self.gru_micro = nn.GRU(n_feat, gru_hidden, batch_first=True)
        self.gru_meso = nn.GRU(n_feat, gru_hidden, batch_first=True)
        self.gru_macro = nn.GRU(n_feat, gru_hidden, batch_first=True)
        self.attn_micro = nn.Linear(gru_hidden, 1)
        self.attn_meso = nn.Linear(gru_hidden, 1)
        self.attn_macro = nn.Linear(gru_hidden, 1)

        fused_dim = gru_hidden * 3
        self.gate = nn.Sequential(
            nn.Linear(regime_dim, gate_h1),
            nn.ReLU(),
            nn.Dropout(dropout / 2.0),
            nn.Linear(gate_h1, n_experts),
        )
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(fused_dim, expert_h1),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(expert_h1, expert_h2),
                nn.ReLU(),
            )
            for _ in range(n_experts)
        ])
        self.dir_heads = nn.ModuleList([nn.Linear(expert_h2, 1) for _ in range(n_experts)])
        self.mag_heads = nn.ModuleList([nn.Linear(expert_h2, 1) for _ in range(n_experts)])
        self.vol_heads = nn.ModuleList([nn.Linear(expert_h2, 1) for _ in range(n_experts)])

    @staticmethod
    def _attn_pool(seq_out: torch.Tensor, attn_layer: nn.Linear) -> torch.Tensor:
        scores = attn_layer(seq_out).squeeze(-1)
        weights = torch.softmax(scores, dim=1)
        return torch.sum(seq_out * weights.unsqueeze(-1), dim=1)

    def forward(self, x: torch.Tensor, regime_x: torch.Tensor):
        bsz, _, n_feat = x.shape
        x_micro = x[:, -self.n_micro:, :]
        o_micro, _ = self.gru_micro(x_micro)
        h_micro = self._attn_pool(o_micro, self.attn_micro)

        x_meso = x.reshape(bsz, self.n_meso, 3, n_feat).mean(2)
        o_meso, _ = self.gru_meso(x_meso)
        h_meso = self._attn_pool(o_meso, self.attn_meso)

        x_macro = x.reshape(bsz, self.n_macro, 6, n_feat).mean(2)
        o_macro, _ = self.gru_macro(x_macro)
        h_macro = self._attn_pool(o_macro, self.attn_macro)

        fused = torch.cat([h_micro, h_meso, h_macro], dim=1)
        gate_logits = self.gate(regime_x)
        gate_probs = torch.softmax(gate_logits / max(self.gate_temp, 1e-4), dim=1)

        dir_raws, mag_raws, vol_raws = [], [], []
        for idx in range(self.n_experts):
            h = self.experts[idx](fused)
            dir_raws.append(self.dir_heads[idx](h))
            mag_raws.append(self.mag_heads[idx](h))
            vol_raws.append(self.vol_heads[idx](h))

        dir_raw = torch.cat(dir_raws, dim=1)
        mag_raw = torch.cat(mag_raws, dim=1)
        vol_raw = torch.cat(vol_raws, dim=1)

        dir_mix = torch.sum(gate_probs * dir_raw, dim=1)
        mag_mix = torch.sum(gate_probs * mag_raw, dim=1)
        vol_mix = torch.sum(gate_probs * vol_raw, dim=1)

        direction = torch.tanh(dir_mix)
        magnitude = torch.sigmoid(mag_mix)
        vol_pred = torch.nn.functional.softplus(vol_mix)
        return direction, magnitude, vol_pred, gate_probs


def build_regime_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    close = pd.Series(frame["close"].to_numpy(dtype=np.float64))
    log_close = np.log(close)
    ret_1 = log_close.diff()
    sigma_24h = ret_1.rolling(288, min_periods=288).std() * np.sqrt(288)

    sma20 = close.rolling(20, min_periods=20).mean()
    std20 = close.rolling(20, min_periods=20).std()
    bb_width = (4.0 * std20 / sma20.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)

    trend_strength = frame["ret_288"].abs() / sigma_24h.replace(0, np.nan)
    trend_strength = trend_strength.replace([np.inf, -np.inf], np.nan)
    vol_expansion = frame["vol_12"] / frame["vol_48"].replace(0, np.nan)
    vol_expansion = vol_expansion.replace([np.inf, -np.inf], np.nan)

    regime = pd.DataFrame({
        "sigma_24h": sigma_24h,
        "trend_strength_24h": trend_strength,
        "hour_sin_gate": frame["hour_sin"].to_numpy(dtype=np.float32),
        "hour_cos_gate": frame["hour_cos"].to_numpy(dtype=np.float32),
        "bb_width": bb_width,
        "vol_expansion_ratio": vol_expansion,
        "volume_regime": frame["vol_z50"].to_numpy(dtype=np.float32),
        "bb_pos_gate": frame["bb_pos"].to_numpy(dtype=np.float32),
        "price_pos_288_gate": frame["price_pos_288"].to_numpy(dtype=np.float32),
    })
    regime = regime.replace([np.inf, -np.inf], np.nan)
    regime_cols = list(regime.columns)
    med = regime.median(numeric_only=True)
    regime = regime.fillna(med).fillna(0.0)
    return regime.astype(np.float32), regime_cols


def load_cached_f3_bundle(data_start: str, cfg: dict):
    key_src = json.dumps({"data_start": data_start, **cfg}, sort_keys=True)
    key = hashlib.md5(key_src.encode("utf-8")).hexdigest()[:12]
    cache_path = CACHE_DIR / f"v8f3_bundle_{key}.pkl"
    if cache_path.exists():
        bundle = pd.read_pickle(cache_path)
        return bundle["frame"], bundle["feature_cols"], bundle["regime_frame"], bundle["regime_cols"]

    frame, feature_cols = build_f1_frame(data_start, cfg)
    regime_frame, regime_cols = build_regime_frame(frame)
    pd.to_pickle(
        {
            "frame": frame,
            "feature_cols": feature_cols,
            "regime_frame": regime_frame,
            "regime_cols": regime_cols,
        },
        cache_path,
    )
    return frame, feature_cols, regime_frame, regime_cols


def predict_continuous(model, x_np: np.ndarray, regime_np: np.ndarray, seq_len: int, batch_size: int = 256):
    model.eval()
    dirs, mags = [], []
    n_rows = len(x_np) - seq_len + 1
    with torch.no_grad():
        for start in range(0, n_rows, batch_size):
            end = min(start + batch_size, n_rows)
            seqs = np.stack([x_np[i:i + seq_len] for i in range(start, end)])
            reg = regime_np[start + seq_len - 1:end + seq_len - 1]
            xb = torch.tensor(seqs, dtype=torch.float32, device=DEVICE)
            rb = torch.tensor(reg, dtype=torch.float32, device=DEVICE)
            d, m, _, _ = model(xb, rb)
            dirs.append(d.cpu().numpy())
            mags.append(m.cpu().numpy())
    return np.concatenate(dirs), np.concatenate(mags)


def make_actions(dir_scores: np.ndarray, magnitudes: np.ndarray, buy_dir_thr: float, sell_dir_thr: float, mag_thr: float) -> np.ndarray:
    buy = (dir_scores > buy_dir_thr) & (magnitudes > mag_thr)
    sell = (dir_scores < -sell_dir_thr) & (magnitudes > mag_thr)
    return np.where(buy, "BUY", np.where(sell, "SELL", "HOLD"))


def sweep(dir_scores, magnitudes, prices, buy_thrs, sell_thrs, mag_thrs):
    rows = []
    for b in buy_thrs:
        for s in sell_thrs:
            for m in mag_thrs:
                acts = make_actions(dir_scores, magnitudes, b, s, m)
                rows.append((b, s, m, simulate_pnl(acts, prices)))
    return rows


def build_split_features(frame: pd.DataFrame, regime: pd.DataFrame, feature_cols: list[str], regime_cols: list[str], feat_scaler, reg_scaler):
    x = feat_scaler.transform(frame[feature_cols].to_numpy(dtype=np.float32))
    r = reg_scaler.transform(regime[regime_cols].to_numpy(dtype=np.float32))
    return x, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data-start", default="2022-01-01")
    ap.add_argument("--min-val-trades", type=int, default=20)
    ap.add_argument("--buy-min", type=float, default=0.15)
    ap.add_argument("--buy-max", type=float, default=0.70)
    ap.add_argument("--sell-min", type=float, default=0.15)
    ap.add_argument("--sell-max", type=float, default=0.70)
    ap.add_argument("--mag-min", type=float, default=0.30)
    ap.add_argument("--mag-max", type=float, default=0.80)
    ap.add_argument("--step", type=float, default=0.05)
    args = ap.parse_args()

    run_dir = BASE_DIR / "imitation_results" / args.run
    ckpt = torch.load(run_dir / "model_final.pt", map_location=DEVICE, weights_only=False)
    label_cfg = ckpt["label_cfg"]

    frame, feature_cols, regime_frame, regime_cols = load_cached_f3_bundle(args.data_start, label_cfg)

    ts = pd.to_datetime(frame["timestamp"])
    recent_start = ts.max() - pd.Timedelta(days=RECENT_DAYS)
    train_mask = ts <= TRAIN_END
    val_mask = (ts > TRAIN_END) & (ts <= VAL_END)
    test_mask = ts > VAL_END
    recent_mask = ts >= recent_start

    train_frame = frame[train_mask].reset_index(drop=True)
    val_frame = frame[val_mask].reset_index(drop=True)
    test_frame = frame[test_mask].reset_index(drop=True)
    recent_frame = frame[recent_mask].reset_index(drop=True)

    train_regime = regime_frame[train_mask].reset_index(drop=True)
    val_regime = regime_frame[val_mask].reset_index(drop=True)
    test_regime = regime_frame[test_mask].reset_index(drop=True)
    recent_regime = regime_frame[recent_mask].reset_index(drop=True)

    feat_scaler = SimpleStandardScaler()
    reg_scaler = SimpleStandardScaler()
    feat_scaler.fit(train_frame[feature_cols].to_numpy(dtype=np.float32))
    reg_scaler.fit(train_regime[regime_cols].to_numpy(dtype=np.float32))

    x_val, r_val = build_split_features(val_frame, val_regime, feature_cols, regime_cols, feat_scaler, reg_scaler)
    x_test, r_test = build_split_features(test_frame, test_regime, feature_cols, regime_cols, feat_scaler, reg_scaler)
    x_recent, r_recent = build_split_features(recent_frame, recent_regime, feature_cols, regime_cols, feat_scaler, reg_scaler)

    arch = ckpt["arch"]
    model = MultiScaleMoE(
        n_feat=arch["n_feat"],
        seq_len=arch["seq_len"],
        regime_dim=arch["regime_dim"],
        gru_hidden=arch["gru_hidden"],
        gate_h1=arch["gate_h1"],
        expert_h1=arch["expert_h1"],
        expert_h2=arch["expert_h2"],
        n_experts=arch["n_experts"],
        dropout=arch["dropout"],
        gate_temp=arch.get("gate_temp", 1.0),
    ).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])

    seq_len = arch["seq_len"]
    d_val, m_val = predict_continuous(model, x_val, r_val, seq_len)
    d_test, m_test = predict_continuous(model, x_test, r_test, seq_len)
    d_recent, m_recent = predict_continuous(model, x_recent, r_recent, seq_len)
    p_val = val_frame["close"].to_numpy()[seq_len - 1:]
    p_test = test_frame["close"].to_numpy()[seq_len - 1:]
    p_recent = recent_frame["close"].to_numpy()[seq_len - 1:]

    buy_thrs = [round(float(x), 2) for x in np.arange(args.buy_min, args.buy_max, args.step)]
    sell_thrs = [round(float(x), 2) for x in np.arange(args.sell_min, args.sell_max, args.step)]
    mag_thrs = [round(float(x), 2) for x in np.arange(args.mag_min, args.mag_max, args.step)]

    rows = []
    for b, s, m, val_res in sweep(d_val, m_val, p_val, buy_thrs, sell_thrs, mag_thrs):
        test_res = simulate_pnl(make_actions(d_test, m_test, b, s, m), p_test)
        recent_res = simulate_pnl(make_actions(d_recent, m_recent, b, s, m), p_recent)
        rows.append((b, s, m, selection_value(val_res, args.min_val_trades), val_res, test_res, recent_res))

    viable = [r for r in rows if r[5]["pnl"] > 0 and r[6]["pnl"] >= 0]
    viable.sort(key=lambda r: r[5]["pnl"], reverse=True)

    print(f"RUN={args.run}")
    print(f"rows={len(rows)} viable={len(viable)} seq_len={seq_len}")
    print("\nTOP_TEST_POSITIVE:")
    print(f"{'buy':>5} {'sell':>5} {'mag':>5} | {'VAL n':>6} {'PnL':>8} | {'TEST n':>6} {'WR':>6} {'PnL':>8} | {'REC n':>5} {'PnL':>7}")
    print("-" * 90)
    for b, s, m, _, val_res, test_res, recent_res in viable[:20]:
        print(
            f"{b:>5.2f} {s:>5.2f} {m:>5.2f} | "
            f"{val_res['n_trades']:>6d} {val_res['pnl']:>+8.2f} | "
            f"{test_res['n_trades']:>6d} {test_res['win_rate']:>5.1f}% {test_res['pnl']:>+8.2f} | "
            f"{recent_res['n_trades']:>5d} {recent_res['pnl']:>+7.2f}"
        )

    live = [r for r in viable if r[6]["n_trades"] > 0]
    live.sort(key=lambda r: (r[6]["n_trades"], r[5]["pnl"]), reverse=True)
    print("\nTOP_RECENT_LIVE:")
    print(f"{'buy':>5} {'sell':>5} {'mag':>5} | {'TEST n':>6} {'WR':>6} {'PnL':>8} | {'REC n':>5} {'PnL':>7}")
    print("-" * 72)
    for b, s, m, _, _, test_res, recent_res in live[:20]:
        print(
            f"{b:>5.2f} {s:>5.2f} {m:>5.2f} | "
            f"{test_res['n_trades']:>6d} {test_res['win_rate']:>5.1f}% {test_res['pnl']:>+8.2f} | "
            f"{recent_res['n_trades']:>5d} {recent_res['pnl']:>+7.2f}"
        )

    out = {
        "run": args.run,
        "viable": len(viable),
        "top_test_positive": [
            {
                "buy_thr": b,
                "sell_thr": s,
                "mag_thr": m,
                "val": val_res,
                "test": test_res,
                "recent": recent_res,
            }
            for b, s, m, _, val_res, test_res, recent_res in viable[:20]
        ],
        "top_recent_live": [
            {
                "buy_thr": b,
                "sell_thr": s,
                "mag_thr": m,
                "test": test_res,
                "recent": recent_res,
            }
            for b, s, m, _, _, test_res, recent_res in live[:20]
        ],
    }
    with open(run_dir / "eval_asym.json", "w") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
