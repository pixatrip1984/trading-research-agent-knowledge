from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F_nn

from iteracion8f1_common import (
    DEVICE,
    RECENT_DAYS,
    TRAIN_END,
    VAL_END,
    build_f1_frame,
    selection_value,
    simulate_pnl,
)


class MultiScaleGRU(nn.Module):
    def __init__(self, n_feat: int, seq_len: int, gru_hidden: int,
                 head_h1: int, head_h2: int, dropout: float, pooling: str = "last_hidden"):
        super().__init__()
        assert seq_len % 6 == 0
        self.pooling = pooling
        self.seq_len = seq_len
        self.n_micro = 12
        self.n_meso = seq_len // 3
        self.n_macro = seq_len // 6

        self.gru_micro = nn.GRU(n_feat, gru_hidden, batch_first=True)
        self.gru_meso = nn.GRU(n_feat, gru_hidden, batch_first=True)
        self.gru_macro = nn.GRU(n_feat, gru_hidden, batch_first=True)
        if pooling == "attn":
            self.attn_micro = nn.Linear(gru_hidden, 1)
            self.attn_meso = nn.Linear(gru_hidden, 1)
            self.attn_macro = nn.Linear(gru_hidden, 1)

        fused = gru_hidden * 3
        self.head = nn.Sequential(
            nn.Linear(fused, head_h1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(head_h1, head_h2), nn.ReLU(),
        )
        self.dir_head = nn.Linear(head_h2, 1)
        self.mag_head = nn.Linear(head_h2, 1)
        self.vol_head = nn.Linear(head_h2, 1)

    @staticmethod
    def _attn_pool(seq_out: torch.Tensor, attn_layer: nn.Linear) -> torch.Tensor:
        scores = attn_layer(seq_out).squeeze(-1)
        weights = torch.softmax(scores, dim=1)
        return torch.sum(seq_out * weights.unsqueeze(-1), dim=1)

    def forward(self, x: torch.Tensor):
        bsz, _, n_feat = x.shape
        x_micro = x[:, -self.n_micro:, :]
        o_micro, h_micro = self.gru_micro(x_micro)
        if self.pooling == "attn":
            h_micro = self._attn_pool(o_micro, self.attn_micro)
        else:
            h_micro = h_micro[0]

        x_meso = x.reshape(bsz, self.n_meso, 3, n_feat).mean(2)
        o_meso, h_meso = self.gru_meso(x_meso)
        if self.pooling == "attn":
            h_meso = self._attn_pool(o_meso, self.attn_meso)
        else:
            h_meso = h_meso[0]

        x_macro = x.reshape(bsz, self.n_macro, 6, n_feat).mean(2)
        o_macro, h_macro = self.gru_macro(x_macro)
        if self.pooling == "attn":
            h_macro = self._attn_pool(o_macro, self.attn_macro)
        else:
            h_macro = h_macro[0]

        fused = torch.cat([h_micro, h_meso, h_macro], dim=1)
        h = self.head(fused)
        direction = torch.tanh(self.dir_head(h)).squeeze(-1)
        magnitude = torch.sigmoid(self.mag_head(h)).squeeze(-1)
        vol_pred = F_nn.softplus(self.vol_head(h)).squeeze(-1)
        return direction, magnitude, vol_pred


def predict_continuous(model: MultiScaleGRU, x_np: np.ndarray,
                       seq_len: int, batch_size: int = 256):
    model.eval()
    dirs, mags = [], []
    n_rows = len(x_np) - seq_len + 1
    with torch.no_grad():
        for start in range(0, n_rows, batch_size):
            end = min(start + batch_size, n_rows)
            seqs = np.stack([x_np[i:i + seq_len] for i in range(start, end)])
            xb = torch.tensor(seqs, dtype=torch.float32, device=DEVICE)
            d, m, _ = model(xb)
            dirs.append(d.cpu().numpy())
            mags.append(m.cpu().numpy())
    return np.concatenate(dirs), np.concatenate(mags)


def make_actions_continuous(dir_scores: np.ndarray, magnitudes: np.ndarray,
                            buy_dir_thr: float, sell_dir_thr: float,
                            mag_thr: float) -> np.ndarray:
    buy = (dir_scores > buy_dir_thr) & (magnitudes > mag_thr)
    sell = (dir_scores < -sell_dir_thr) & (magnitudes > mag_thr)
    return np.where(buy, "BUY", np.where(sell, "SELL", "HOLD"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data-start", default="2022-01-01")
    ap.add_argument("--min-val-trades", type=int, default=20)
    ap.add_argument("--dir-from", type=float, default=0.15)
    ap.add_argument("--dir-to", type=float, default=0.75)
    ap.add_argument("--dir-step", type=float, default=0.05)
    ap.add_argument("--buy-dir-from", type=float)
    ap.add_argument("--buy-dir-to", type=float)
    ap.add_argument("--buy-dir-step", type=float)
    ap.add_argument("--sell-dir-from", type=float)
    ap.add_argument("--sell-dir-to", type=float)
    ap.add_argument("--sell-dir-step", type=float)
    ap.add_argument("--mag-from", type=float, default=0.30)
    ap.add_argument("--mag-to", type=float, default=0.85)
    ap.add_argument("--mag-step", type=float, default=0.05)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    ckpt = torch.load(run_dir / "model_final.pt", map_location=DEVICE, weights_only=False)
    arch = ckpt["arch"]
    feature_cols = ckpt["feature_cols"]
    label_cfg = ckpt["label_cfg"]
    seq_len = int(ckpt["seq_len"])

    frame, _ = build_f1_frame(args.data_start, label_cfg)
    x = frame[feature_cols].to_numpy(dtype=np.float32)
    x = (x - np.array(ckpt["scaler_mean"], dtype=np.float32)) / np.array(ckpt["scaler_scale"], dtype=np.float32)

    model = MultiScaleGRU(
        n_feat=int(arch["n_feat"]),
        seq_len=int(arch["seq_len"]),
        gru_hidden=int(arch["gru_hidden"]),
        head_h1=int(arch["head_h1"]),
        head_h2=int(arch["head_h2"]),
        dropout=float(arch["dropout"]),
        pooling=str(arch.get("pooling", "last_hidden")),
    ).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])

    ts = pd.to_datetime(frame["timestamp"])
    recent_start = ts.max() - pd.Timedelta(days=RECENT_DAYS)
    split_frames = {
        "val": frame[(ts > TRAIN_END) & (ts <= VAL_END)].reset_index(drop=True),
        "test": frame[ts > VAL_END].reset_index(drop=True),
        "recent": frame[ts >= recent_start].reset_index(drop=True),
    }

    split_scores = {}
    split_prices = {}
    for name, split_df in split_frames.items():
        split_x = split_df[feature_cols].to_numpy(dtype=np.float32)
        split_x = (split_x - np.array(ckpt["scaler_mean"], dtype=np.float32)) / np.array(ckpt["scaler_scale"], dtype=np.float32)
        d_split, m_split = predict_continuous(model, split_x, seq_len)
        split_scores[name] = (d_split, m_split)
        split_prices[name] = split_df["close"].to_numpy()[seq_len - 1:]

    buy_dir_from = args.buy_dir_from if args.buy_dir_from is not None else args.dir_from
    buy_dir_to = args.buy_dir_to if args.buy_dir_to is not None else args.dir_to
    buy_dir_step = args.buy_dir_step if args.buy_dir_step is not None else args.dir_step
    sell_dir_from = args.sell_dir_from if args.sell_dir_from is not None else args.dir_from
    sell_dir_to = args.sell_dir_to if args.sell_dir_to is not None else args.dir_to
    sell_dir_step = args.sell_dir_step if args.sell_dir_step is not None else args.dir_step

    buy_dir_thrs = [round(x, 3) for x in np.arange(buy_dir_from, buy_dir_to + 1e-9, buy_dir_step)]
    sell_dir_thrs = [round(x, 3) for x in np.arange(sell_dir_from, sell_dir_to + 1e-9, sell_dir_step)]
    mag_thrs = [round(x, 3) for x in np.arange(args.mag_from, args.mag_to + 1e-9, args.mag_step)]

    rows = []
    for buy_dt in buy_dir_thrs:
        for sell_dt in sell_dir_thrs:
            for mt in mag_thrs:
                val_res = simulate_pnl(
                    make_actions_continuous(split_scores["val"][0], split_scores["val"][1], buy_dt, sell_dt, mt),
                    split_prices["val"],
                )
                test_res = simulate_pnl(
                    make_actions_continuous(split_scores["test"][0], split_scores["test"][1], buy_dt, sell_dt, mt),
                    split_prices["test"],
                )
                recent_res = simulate_pnl(
                    make_actions_continuous(split_scores["recent"][0], split_scores["recent"][1], buy_dt, sell_dt, mt),
                    split_prices["recent"],
                )
                rows.append((buy_dt, sell_dt, mt, selection_value(val_res, args.min_val_trades), val_res, test_res, recent_res))

    rows.sort(key=lambda row: row[3], reverse=True)

    print(f"\nEval {run_dir.name}")
    print(f"{'BuyDir':>7} {'SellDir':>7} {'MagThr':>7} {'ValScore':>10} {'TEST PnL':>10} {'TEST N':>6} {'TEST WR':>8} {'REC PnL':>10} {'REC N':>6}")
    print("-" * 108)
    for buy_dt, sell_dt, mt, score, _, test_res, recent_res in rows[:25]:
        print(
            f"{buy_dt:>7.3f} {sell_dt:>7.3f} {mt:>7.3f} {score:>10.3f} "
            f"${test_res['pnl']:>+8.2f} {test_res['n_trades']:>6} {test_res['win_rate']:>7.1f}% "
            f"${recent_res['pnl']:>+8.2f} {recent_res['n_trades']:>6}"
        )

    good = [row for row in rows if row[5]["pnl"] > 0 and row[6]["pnl"] >= 0]
    good_by_test = sorted(good, key=lambda row: row[5]["pnl"], reverse=True)
    good_by_recent = sorted(good, key=lambda row: (row[6]["n_trades"], row[5]["pnl"]), reverse=True)

    print("\nTOP_TEST_POSITIVE:")
    print(f"{'BuyDir':>7} {'SellDir':>7} {'MagThr':>7} {'TEST PnL':>10} {'TEST N':>6} {'TEST WR':>8} {'REC PnL':>10} {'REC N':>6}")
    print("-" * 92)
    for buy_dt, sell_dt, mt, _, _, test_res, recent_res in good_by_test[:20]:
        print(
            f"{buy_dt:>7.3f} {sell_dt:>7.3f} {mt:>7.3f} "
            f"${test_res['pnl']:>+8.2f} {test_res['n_trades']:>6} {test_res['win_rate']:>7.1f}% "
            f"${recent_res['pnl']:>+8.2f} {recent_res['n_trades']:>6}"
        )

    print("\nTOP_RECENT_LIVE:")
    print(f"{'BuyDir':>7} {'SellDir':>7} {'MagThr':>7} {'TEST PnL':>10} {'TEST N':>6} {'TEST WR':>8} {'REC PnL':>10} {'REC N':>6}")
    print("-" * 92)
    for buy_dt, sell_dt, mt, _, _, test_res, recent_res in good_by_recent[:20]:
        print(
            f"{buy_dt:>7.3f} {sell_dt:>7.3f} {mt:>7.3f} "
            f"${test_res['pnl']:>+8.2f} {test_res['n_trades']:>6} {test_res['win_rate']:>7.1f}% "
            f"${recent_res['pnl']:>+8.2f} {recent_res['n_trades']:>6}"
        )


if __name__ == "__main__":
    main()
