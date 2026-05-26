"""
Live runner for the v10 multi-symbol SOL model.

Default policy:
  checkpoint: first available fixed6050 live/exported checkpoint
  thresholds: BUY > 0.60, SELL > 0.50
  source: Binance public REST, 5m closed candles for BTCUSDT/ETHUSDT/SOLUSDT

Usage:
  python3 live_multisymbol_signal.py --once --bars 20
  python3 live_multisymbol_signal.py
  python3 live_multisymbol_signal.py --checkpoint /path/to/model_final.pt --once
"""
from __future__ import annotations

import argparse
import atexit
import contextlib
import importlib.util
import io
import json
import os
import re
import signal
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
ASSET_DIR = SCRIPT_DIR.parent
V9_PATH = SCRIPT_DIR / "v9_multisymbol_train.py"
PREFERRED_CKPT = ASSET_DIR / "checkpoints" / "live" / "v10_forward_quality_fixed6050_ep1" / "model_final.pt"
DEFAULT_LIVE_DIR = SCRIPT_DIR / "live_logs"
DEFAULT_LOG = DEFAULT_LIVE_DIR / "live_v10_fixed6050_signals.log"
DEFAULT_STATE = DEFAULT_LIVE_DIR / "live_v10_fixed6050_state.json"
DEFAULT_EVENTS_JSONL = DEFAULT_LIVE_DIR / "live_v10_fixed6050_events.jsonl"
DEFAULT_SESSION_JSON = DEFAULT_LIVE_DIR / "live_v10_fixed6050_session.json"

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
HOME = "SOLUSDT"
INTERVAL = "5m"
DEFAULT_LIMIT = 1000
DEFAULT_BUY_THR = 0.60
DEFAULT_SELL_THR = 0.50
SESSION_SCHEMA_VERSION = "live_v10_session_v1"
PROCESS_STARTED_AT = datetime.now(timezone.utc).replace(microsecond=0)
SESSION_ID = f"live_v10_fixed6050_{PROCESS_STARTED_AT.strftime('%Y%m%dT%H%M%SZ')}"
LAST_RUNTIME_CONFIG: dict | None = None

LOG_LINE_RE = re.compile(
    r"^\s*"
    r"(?P<bar_ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\s+"
    r"(?P<action>BUY|SELL|HOLD)\s+"
    r"close=(?P<close>[+-]?\d+(?:\.\d+)?)\s+"
    r"buy=(?P<buy>[+-]?\d+(?:\.\d+)?)\s+"
    r"sell=(?P<sell>[+-]?\d+(?:\.\d+)?)"
    r"(?:\s+event=(?P<event>[A-Z_]+))?"
    r"(?:\s+closed_pnl=(?P<closed_pnl>[+-]?\d+(?:\.\d+)?))?"
)


def discover_default_checkpoint() -> Path:
    if PREFERRED_CKPT.exists():
        return PREFERRED_CKPT
    candidates = sorted(
        (ASSET_DIR / "checkpoints").glob("v10_forward_quality_fixed6050*_COLAB/model_final.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return candidates[0]
    return PREFERRED_CKPT


def _load_v9_module():
    if not V9_PATH.exists():
        raise FileNotFoundError(f"No encuentro {V9_PATH}")

    spec = importlib.util.spec_from_file_location("v9_multisymbol_train_live", V9_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"No pude cargar spec para {V9_PATH}")

    old_env = {k: os.environ.get(k) for k in ("RUN_NAME", "OUT_DIR", "CACHE_DIR")}
    os.environ["RUN_NAME"] = "live_import_noop"
    os.environ["OUT_DIR"] = "/tmp/quantum_live_import_out"
    os.environ["CACHE_DIR"] = "/tmp/quantum_live_import_cache"
    mod = importlib.util.module_from_spec(spec)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            spec.loader.exec_module(mod)
    finally:
        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return mod


def fetch_klines(symbol: str, limit: int, closed_only: bool = True) -> pd.DataFrame:
    url = "https://api.binance.com/api/v3/klines"
    resp = requests.get(
        url,
        params={"symbol": symbol, "interval": INTERVAL, "limit": limit},
        timeout=15,
    )
    resp.raise_for_status()
    raw = resp.json()
    df = pd.DataFrame(raw, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "n_trades",
        "taker_buy_volume", "taker_buy_quote", "ignore",
    ])
    if df.empty:
        raise RuntimeError(f"Binance devolvio 0 velas para {symbol}")
    now_ms = int(time.time() * 1000)
    if closed_only:
        df = df[pd.to_numeric(df["close_time"], errors="coerce") <= now_ms].copy()
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    for col in ["open", "high", "low", "close", "volume", "taker_buy_volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["n_trades"] = pd.to_numeric(df["n_trades"], errors="coerce").fillna(0).astype(int)
    df["taker_sell_volume"] = df["volume"] - df["taker_buy_volume"]
    df["delta"] = df["taker_buy_volume"] - df["taker_sell_volume"]
    return df[[
        "timestamp", "open", "high", "low", "close", "volume", "n_trades",
        "taker_buy_volume", "taker_sell_volume", "delta",
    ]].dropna(subset=["timestamp", "close"]).sort_values("timestamp").reset_index(drop=True)


def fetch_aligned(limit: int, closed_only: bool) -> dict[str, pd.DataFrame]:
    frames = {sym: fetch_klines(sym, limit, closed_only=closed_only) for sym in SYMBOLS}
    common = set(frames[SYMBOLS[0]]["timestamp"])
    for sym in SYMBOLS[1:]:
        common &= set(frames[sym]["timestamp"])
    if not common:
        raise RuntimeError("No hay timestamps comunes entre BTC/ETH/SOL")
    common_sorted = sorted(common)
    out = {}
    for sym, df in frames.items():
        out[sym] = (
            df[df["timestamp"].isin(common_sorted)]
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
    return out


def _scaled_matrix(feats: pd.DataFrame, cols: list[str], mean, scale, name: str) -> np.ndarray:
    missing = [c for c in cols if c not in feats.columns]
    if missing:
        raise RuntimeError(f"Faltan features {name}: {missing[:8]}")
    arr = feats[cols].to_numpy(np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    mean = np.asarray(mean, dtype=np.float32)
    scale = np.asarray(scale, dtype=np.float32)
    return ((arr - mean) / np.where(scale < 1e-8, 1.0, scale)).astype(np.float32)


def build_live_tensors(v9, frames: dict[str, pd.DataFrame], ckpt: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    sol = frames["SOLUSDT"]
    btc = frames["BTCUSDT"]
    eth = frames["ETHUSDT"]

    sol_feats = v9.build_symbol_features(sol, include_temporal=True)
    btc_feats = v9.build_symbol_features(btc, include_temporal=False)
    eth_feats = v9.build_symbol_features(eth, include_temporal=False)
    cross_feats = v9.build_cross_features(sol_feats, btc_feats, eth_feats)
    sol_all = pd.concat([sol_feats, cross_feats], axis=1)

    x_sol = _scaled_matrix(sol_all, ckpt["sol_cols"], ckpt["sc_sol_mean"], ckpt["sc_sol_scale"], "SOL")
    x_btc = _scaled_matrix(btc_feats, ckpt["btc_cols"], ckpt["sc_btc_mean"], ckpt["sc_btc_scale"], "BTC")
    x_eth = _scaled_matrix(eth_feats, ckpt["eth_cols"], ckpt["sc_eth_mean"], ckpt["sc_eth_scale"], "ETH")

    market = pd.DataFrame({
        "timestamp": sol["timestamp"],
        "close": sol["close"].astype(float),
        "btc_close": btc["close"].astype(float),
        "eth_close": eth["close"].astype(float),
    })
    return x_sol, x_btc, x_eth, market


def build_model(v9, ckpt: dict, device: torch.device):
    arch = ckpt.get("arch", {})
    name = str(arch.get("name", "v10")).lower()
    if name == "v10":
        group_indices = arch.get("group_indices") or v9.build_sol_feature_groups(ckpt["sol_cols"])
        model = v9.V10QualityBase(
            n_sol=len(ckpt["sol_cols"]),
            n_btc=len(ckpt["btc_cols"]),
            n_eth=len(ckpt["eth_cols"]),
            seq_len=int(ckpt["seq_len"]),
            gru_h=int(arch.get("gru_h", 32)),
            n_heads=int(arch.get("n_heads", 4)),
            head_h=int(arch.get("head_h", 64)),
            dropout=float(arch.get("dropout", 0.10)),
            group_indices=group_indices,
        )
    elif name == "v9":
        model = v9.V9MultiSymbol(
            n_sol=len(ckpt["sol_cols"]),
            n_btc=len(ckpt["btc_cols"]),
            n_eth=len(ckpt["eth_cols"]),
            seq_len=int(ckpt["seq_len"]),
            gru_h=int(arch.get("gru_h", 32)),
            n_heads=int(arch.get("n_heads", 4)),
            head_h=int(arch.get("head_h", 64)),
            dropout=float(arch.get("dropout", 0.10)),
        )
    else:
        raise RuntimeError(f"Arquitectura no soportada: {name}")

    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def predict_scores(model, x_sol: np.ndarray, x_btc: np.ndarray, x_eth: np.ndarray,
                   seq_len: int, device: torch.device,
                   quality_infer: bool, ev_infer: bool,
                   bars: int) -> tuple[np.ndarray, np.ndarray]:
    n_windows = len(x_sol) - seq_len + 1
    if n_windows <= 0:
        raise RuntimeError(f"No hay suficientes barras para SEQ_LEN={seq_len}; recibidas {len(x_sol)}")
    start = max(0, n_windows - bars)
    idxs = range(start, n_windows)
    xs = torch.tensor(np.stack([x_sol[i:i + seq_len] for i in idxs]), dtype=torch.float32, device=device)
    xb = torch.tensor(np.stack([x_btc[i:i + seq_len] for i in idxs]), dtype=torch.float32, device=device)
    xe = torch.tensor(np.stack([x_eth[i:i + seq_len] for i in idxs]), dtype=torch.float32, device=device)
    out = model(xs, xb, xe)
    buy = torch.sigmoid(out[0])
    sell = torch.sigmoid(out[1])
    if quality_infer and len(out) >= 5:
        buy = buy * torch.sigmoid(out[3])
        sell = sell * torch.sigmoid(out[4])
    if ev_infer and len(out) >= 7:
        buy = buy * torch.sigmoid(out[5])
        sell = sell * torch.sigmoid(out[6])
    return buy.cpu().numpy(), sell.cpu().numpy()


def choose_action(buy_score: float, sell_score: float, buy_thr: float, sell_thr: float) -> str:
    buy_hit = buy_score > buy_thr
    sell_hit = sell_score > sell_thr
    if buy_hit and (not sell_hit or buy_score >= sell_score):
        return "BUY"
    if sell_hit:
        return "SELL"
    return "HOLD"


def _load_state(path: Path) -> dict:
    if not path.exists():
        return {"pos": 0, "entry_px": None, "entry_ts": None, "last_bar_ts": None, "realized_pnl": 0.0}
    try:
        return json.loads(path.read_text())
    except Exception:
        return {"pos": 0, "entry_px": None, "entry_ts": None, "last_bar_ts": None, "realized_pnl": 0.0}


def _save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, sort_keys=True))


def update_state(state: dict, action: str, bar_ts: str, close: float, fee: float = 0.0004) -> tuple[str, float | None]:
    if state.get("last_bar_ts") == bar_ts:
        return "DUPLICATE_BAR", None
    desired = 1 if action == "BUY" else (-1 if action == "SELL" else 0)
    pos = int(state.get("pos") or 0)
    event = "KEEP"
    closed_pnl = None

    if desired != pos:
        if pos != 0 and state.get("entry_px") is not None:
            entry_px = float(state["entry_px"])
            closed_pnl = pos * (close - entry_px) / entry_px * 1000.0 - 2.0 * fee * 1000.0
            state["realized_pnl"] = float(state.get("realized_pnl") or 0.0) + closed_pnl
            event = "CLOSE"
        if desired != 0:
            state["entry_px"] = close
            state["entry_ts"] = bar_ts
            event = "OPEN" if event == "KEEP" else "FLIP"
        else:
            state["entry_px"] = None
            state["entry_ts"] = None
        state["pos"] = desired

    state["last_bar_ts"] = bar_ts
    return event, closed_pnl


def format_row(ts, action, close, buy, sell, event=None, pnl=None) -> str:
    extra = ""
    if event:
        extra += f"  event={event}"
    if pnl is not None:
        extra += f"  closed_pnl={pnl:+.2f}"
    return f"  {ts:<19}  {action:<4}  close={close:.4f}  buy={buy:.4f}  sell={sell:.4f}{extra}"


def append_log(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def _float_or_none(value):
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    return float(value)


def _int_or_zero(value) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _state_snapshot(state: dict) -> dict:
    return {
        "pos": _int_or_zero(state.get("pos")),
        "entry_px": _float_or_none(state.get("entry_px")),
        "entry_ts": state.get("entry_ts"),
        "last_bar_ts": state.get("last_bar_ts"),
        "realized_pnl": _float_or_none(state.get("realized_pnl")) or 0.0,
    }


def load_checkpoint_metadata(ckpt_path: Path) -> dict:
    summary_path = ckpt_path.with_name("summary.json")
    metadata = {
        "checkpoint": str(ckpt_path),
        "checkpoint_dir": str(ckpt_path.parent),
        "summary_path": str(summary_path) if summary_path.exists() else None,
    }
    if not summary_path.exists():
        return metadata
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception as exc:
        metadata["summary_error"] = str(exc)
        return metadata

    for key in ("run_name", "version", "seed", "arch", "status"):
        if key in summary:
            metadata[key] = summary[key]
    if "test" in summary:
        metadata["test"] = summary["test"]
    if "recent" in summary:
        metadata["recent"] = summary["recent"]
    if "thresholds" in summary:
        metadata["thresholds"] = summary["thresholds"]
    return metadata


def append_event_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


def load_event_jsonl(path: Path) -> tuple[list[dict], list[dict]]:
    records = []
    decode_errors = []
    if not path.exists():
        return records, decode_errors
    for line_no, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
        text = line.strip()
        if not text:
            continue
        try:
            records.append(json.loads(text))
        except json.JSONDecodeError as exc:
            decode_errors.append({"line_no": line_no, "error": str(exc), "raw": text[:240]})
    return records, decode_errors


def dedupe_signals(records: list[dict]) -> list[dict]:
    by_ts = {}
    for rec in records:
        if rec.get("record_type", "signal") != "signal":
            continue
        bar_ts = rec.get("bar_ts")
        if not bar_ts:
            continue
        current = by_ts.get(bar_ts)
        if current is None:
            by_ts[bar_ts] = rec
            continue
        current_event = current.get("event")
        new_event = rec.get("event")
        if current_event == "DUPLICATE_BAR" and new_event != "DUPLICATE_BAR":
            by_ts[bar_ts] = rec
        elif current_event == new_event:
            by_ts[bar_ts] = rec
    return sorted(by_ts.values(), key=lambda r: str(r.get("bar_ts", "")))


def reconstruct_trades(signals: list[dict]) -> list[dict]:
    trades = []
    open_trade = None

    for rec in sorted(signals, key=lambda r: str(r.get("bar_ts", ""))):
        event = rec.get("event")
        action = rec.get("action")
        bar_ts = rec.get("bar_ts")
        close = _float_or_none(rec.get("close"))
        closed_pnl = _float_or_none(rec.get("closed_pnl"))

        if event == "OPEN":
            open_trade = {
                "direction": action,
                "entry_ts": bar_ts,
                "entry_px": close,
                "exit_ts": None,
                "exit_px": None,
                "closed_pnl": None,
                "status": "OPEN",
            }
        elif event == "CLOSE":
            if open_trade is None:
                trades.append({
                    "direction": "UNKNOWN",
                    "entry_ts": None,
                    "entry_px": None,
                    "exit_ts": bar_ts,
                    "exit_px": close,
                    "closed_pnl": closed_pnl,
                    "status": "CLOSED_WITHOUT_OPEN_IN_LOG",
                })
            else:
                open_trade.update({
                    "exit_ts": bar_ts,
                    "exit_px": close,
                    "closed_pnl": closed_pnl,
                    "status": "CLOSED",
                })
                trades.append(open_trade)
                open_trade = None
        elif event == "FLIP":
            if open_trade is None:
                trades.append({
                    "direction": "UNKNOWN",
                    "entry_ts": None,
                    "entry_px": None,
                    "exit_ts": bar_ts,
                    "exit_px": close,
                    "closed_pnl": closed_pnl,
                    "status": "CLOSED_WITHOUT_OPEN_IN_LOG",
                })
            else:
                open_trade.update({
                    "exit_ts": bar_ts,
                    "exit_px": close,
                    "closed_pnl": closed_pnl,
                    "status": "CLOSED",
                })
                trades.append(open_trade)
            open_trade = {
                "direction": action,
                "entry_ts": bar_ts,
                "entry_px": close,
                "exit_ts": None,
                "exit_px": None,
                "closed_pnl": None,
                "status": "OPEN",
            }

    if open_trade is not None:
        trades.append(open_trade)
    return trades


def build_session_payload(records: list[dict], decode_errors: list[dict], state: dict | None, config: dict | None) -> dict:
    signals = dedupe_signals(records)
    errors = [r for r in records if r.get("record_type") == "error"]
    trades = reconstruct_trades(signals)
    closed_trades = [t for t in trades if t.get("status") == "CLOSED"]
    open_trades = [t for t in trades if t.get("status") == "OPEN"]
    action_counts = Counter(str(r.get("action", "UNKNOWN")) for r in signals)
    event_counts = Counter(str(r.get("event", "UNKNOWN")) for r in signals)
    session_counts = Counter(str(r.get("session_id", "unknown")) for r in records)

    return {
        "schema_version": SESSION_SCHEMA_VERSION,
        "generated_at_utc": _utc_now_iso(),
        "process_started_at_utc": PROCESS_STARTED_AT.isoformat(),
        "current_session_id": SESSION_ID,
        "config": config or {},
        "state": _state_snapshot(state or {}),
        "summary": {
            "raw_records": len(records),
            "signals": len(signals),
            "errors": len(errors),
            "jsonl_decode_errors": len(decode_errors),
            "actions": dict(sorted(action_counts.items())),
            "events": dict(sorted(event_counts.items())),
            "sessions": dict(sorted(session_counts.items())),
            "first_bar_ts": signals[0].get("bar_ts") if signals else None,
            "last_bar_ts": signals[-1].get("bar_ts") if signals else None,
            "trades_total": len(trades),
            "trades_closed": len(closed_trades),
            "trades_open": len(open_trades),
            "realized_pnl": _float_or_none((state or {}).get("realized_pnl")) or 0.0,
        },
        "signals": signals,
        "trades": trades,
        "errors": errors,
        "jsonl_decode_errors": decode_errors,
    }


def write_session_json(events_path: Path, session_path: Path, state_path: Path, config: dict | None = None) -> dict:
    records, decode_errors = load_event_jsonl(events_path)
    state = _load_state(state_path)
    payload = build_session_payload(records, decode_errors, state, config)
    payload["source_files"] = {
        "events_jsonl": str(events_path),
        "state_json": str(state_path),
        "session_json": str(session_path),
    }
    _atomic_write_json(session_path, payload)
    return payload


def make_signal_record(args, ckpt_path: Path, ckpt_metadata: dict, row, action: str,
                       event: str | None, pnl: float | None, state: dict) -> dict:
    bar_ts = pd.Timestamp(row["timestamp"]).strftime("%Y-%m-%d %H:%M:%S")
    return {
        "record_type": "signal",
        "schema_version": SESSION_SCHEMA_VERSION,
        "session_id": SESSION_ID,
        "wall_ts_utc": _utc_now_iso(),
        "bar_ts": bar_ts,
        "symbol": HOME,
        "interval": INTERVAL,
        "closed_only": not bool(args.include_open_candle),
        "close": float(row["close"]),
        "btc_close": _float_or_none(row.get("btc_close")),
        "eth_close": _float_or_none(row.get("eth_close")),
        "buy_score": float(row["buy_score"]),
        "sell_score": float(row["sell_score"]),
        "buy_thr": float(args.buy_thr),
        "sell_thr": float(args.sell_thr),
        "action": action,
        "event": event,
        "closed_pnl": _float_or_none(pnl),
        "state_after": _state_snapshot(state),
        "pos_after": _int_or_zero(state.get("pos")),
        "entry_px_after": _float_or_none(state.get("entry_px")),
        "entry_ts_after": state.get("entry_ts"),
        "realized_pnl_after": _float_or_none(state.get("realized_pnl")) or 0.0,
        "checkpoint": str(ckpt_path),
        "checkpoint_metadata": ckpt_metadata,
    }


def make_error_record(exc: Exception) -> dict:
    return {
        "record_type": "error",
        "schema_version": SESSION_SCHEMA_VERSION,
        "session_id": SESSION_ID,
        "wall_ts_utc": _utc_now_iso(),
        "error_type": exc.__class__.__name__,
        "message": str(exc),
    }


def runtime_config(args, ckpt_path: Path | None = None, ckpt_metadata: dict | None = None) -> dict:
    return {
        "session_id": SESSION_ID,
        "symbols": SYMBOLS,
        "home_symbol": HOME,
        "interval": INTERVAL,
        "checkpoint": str(ckpt_path or Path(args.checkpoint).expanduser()),
        "checkpoint_metadata": ckpt_metadata or {},
        "buy_thr": float(args.buy_thr),
        "sell_thr": float(args.sell_thr),
        "limit": int(args.limit),
        "bars": int(args.bars),
        "device": str(args.device),
        "include_open_candle": bool(args.include_open_candle),
        "update_state": bool(args.update_state),
        "log_path": str(args.log_path),
        "state_path": str(args.state_path),
        "events_path": str(args.events_path),
        "session_path": str(args.session_path),
    }


def parse_text_log_line(line: str, line_no: int) -> dict | None:
    match = LOG_LINE_RE.match(line)
    if not match:
        return None
    gd = match.groupdict()
    return {
        "record_type": "signal",
        "schema_version": SESSION_SCHEMA_VERSION,
        "session_id": "recovered_text_log",
        "source": "text_log_recovery",
        "line_no": line_no,
        "bar_ts": gd["bar_ts"],
        "symbol": HOME,
        "interval": INTERVAL,
        "close": float(gd["close"]),
        "buy_score": float(gd["buy"]),
        "sell_score": float(gd["sell"]),
        "buy_thr": None,
        "sell_thr": None,
        "action": gd["action"],
        "event": gd.get("event") or "UNKNOWN",
        "closed_pnl": float(gd["closed_pnl"]) if gd.get("closed_pnl") is not None else None,
    }


def recover_text_log(log_path: Path, session_path: Path) -> dict:
    records = []
    skipped = []
    for line_no, line in enumerate(log_path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
        rec = parse_text_log_line(line, line_no)
        if rec is None:
            skipped.append({"line_no": line_no, "raw": line[:240]})
        else:
            records.append(rec)
    payload = build_session_payload(records, [], None, {"recovered_from": str(log_path)})
    payload["source_files"] = {
        "text_log": str(log_path),
        "session_json": str(session_path),
    }
    payload["recovery"] = {
        "parsed_lines": len(records),
        "skipped_lines": len(skipped),
        "skipped": skipped[:100],
    }
    _atomic_write_json(session_path, payload)
    return payload


def persist_signal_record(args, record: dict, config: dict) -> dict | None:
    if not args.json:
        return None
    append_event_jsonl(Path(args.events_path), record)
    return write_session_json(Path(args.events_path), Path(args.session_path), Path(args.state_path), config)


def persist_error_record(args, exc: Exception) -> None:
    if not args.json:
        return
    record = make_error_record(exc)
    append_event_jsonl(Path(args.events_path), record)
    write_session_json(
        Path(args.events_path),
        Path(args.session_path),
        Path(args.state_path),
        LAST_RUNTIME_CONFIG or runtime_config(args),
    )


def register_shutdown_snapshot(args) -> None:
    def _write_snapshot() -> None:
        if not args.json:
            return
        try:
            write_session_json(
                Path(args.events_path),
                Path(args.session_path),
                Path(args.state_path),
                LAST_RUNTIME_CONFIG or runtime_config(args),
            )
        except Exception:
            pass

    def _handle_signal(signum, _frame) -> None:
        _write_snapshot()
        raise SystemExit(128 + int(signum))

    atexit.register(_write_snapshot)
    for sig_name in ("SIGTERM", "SIGHUP"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            signal.signal(sig, _handle_signal)


def run_once(args) -> None:
    global LAST_RUNTIME_CONFIG

    ckpt_path = Path(args.checkpoint).expanduser()
    if not ckpt_path.exists():
        raise FileNotFoundError(
            "No encuentro el checkpoint live.\n"
            f"Esperado: {ckpt_path}\n"
            "Copia aqui el model_final.pt del run Colab fixed6050_ep1, o usa --checkpoint /ruta/model_final.pt"
        )

    device = torch.device(args.device)
    v9 = _load_v9_module()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    seq_len = int(ckpt["seq_len"])
    arch = ckpt.get("arch", {})
    quality_infer = bool(int(arch.get("quality_infer", 1)))
    ev_infer = bool(int(arch.get("ev_infer", 0)))
    model = build_model(v9, ckpt, device)
    ckpt_metadata = load_checkpoint_metadata(ckpt_path)
    config = runtime_config(args, ckpt_path, ckpt_metadata)
    LAST_RUNTIME_CONFIG = config

    frames = fetch_aligned(args.limit, closed_only=not args.include_open_candle)
    x_sol, x_btc, x_eth, market = build_live_tensors(v9, frames, ckpt)
    bars = max(1, int(args.bars))
    buy, sell = predict_scores(
        model, x_sol, x_btc, x_eth, seq_len, device,
        quality_infer=quality_infer, ev_infer=ev_infer, bars=bars,
    )
    scored = market.iloc[-len(buy):].copy().reset_index(drop=True)
    scored["buy_score"] = buy
    scored["sell_score"] = sell
    scored["action"] = [
        choose_action(float(b), float(s), args.buy_thr, args.sell_thr)
        for b, s in zip(buy, sell)
    ]

    print(f"RUN live v10 multi | checkpoint={ckpt_path}")
    print(f"thresholds: BUY>{args.buy_thr:.2f} SELL>{args.sell_thr:.2f} | bars={len(scored)} | closed_only={not args.include_open_candle}")
    print(f"{'timestamp':<21} {'act':<4} {'close':>10} {'buy':>8} {'sell':>8}")

    state = _load_state(Path(args.state_path))
    last_line = None
    last_record = None
    latest_ts = pd.Timestamp(scored.iloc[-1]["timestamp"]).strftime("%Y-%m-%d %H:%M:%S")
    for _, row in scored.iterrows():
        ts = pd.Timestamp(row["timestamp"]).strftime("%Y-%m-%d %H:%M:%S")
        action = str(row["action"])
        close = float(row["close"])
        b = float(row["buy_score"])
        s = float(row["sell_score"])
        event = pnl = None
        if args.update_state and ts == latest_ts:
            event, pnl = update_state(state, action, ts, close)
            last_record = make_signal_record(args, ckpt_path, ckpt_metadata, row, action, event, pnl, state)
        line = format_row(ts, action, close, b, s, event, pnl)
        print(line)
        last_line = line

    if args.update_state:
        _save_state(Path(args.state_path), state)
    if args.log and last_line and "event=DUPLICATE_BAR" not in last_line:
        append_log(Path(args.log_path), last_line)
    if args.json:
        if last_record is not None:
            persist_signal_record(args, last_record, config)
        else:
            write_session_json(Path(args.events_path), Path(args.session_path), Path(args.state_path), config)


def sleep_until_next_bar(delay_seconds: int) -> None:
    now = time.time()
    wait = 300.0 - (now % 300.0) + delay_seconds
    time.sleep(max(5.0, wait))


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=str(discover_default_checkpoint()))
    p.add_argument("--buy-thr", type=float, default=DEFAULT_BUY_THR)
    p.add_argument("--sell-thr", type=float, default=DEFAULT_SELL_THR)
    p.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    p.add_argument("--bars", type=int, default=1)
    p.add_argument("--once", action="store_true")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--include-open-candle", action="store_true")
    p.add_argument("--loop-delay", type=int, default=8)
    p.add_argument("--log", action="store_true", default=True)
    p.add_argument("--no-log", dest="log", action="store_false")
    p.add_argument("--log-path", default=str(DEFAULT_LOG))
    p.add_argument("--state-path", default=str(DEFAULT_STATE))
    p.add_argument("--json", action="store_true", default=True)
    p.add_argument("--no-json", dest="json", action="store_false")
    p.add_argument("--events-path", default=str(DEFAULT_EVENTS_JSONL))
    p.add_argument("--session-path", default=str(DEFAULT_SESSION_JSON))
    p.add_argument("--recover-log", default=None)
    p.add_argument("--update-state", action="store_true", default=True)
    p.add_argument("--no-state", dest="update_state", action="store_false")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.recover_log:
        payload = recover_text_log(Path(args.recover_log), Path(args.session_path))
        summary = payload["summary"]
        print(f"Recuperado: {summary['signals']} senales | trades={summary['trades_total']} | json={args.session_path}")
        return 0
    register_shutdown_snapshot(args)

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA no disponible; usando CPU.", file=sys.stderr)
        args.device = "cpu"

    if args.once:
        run_once(args)
        return 0

    print("Live loop iniciado. Ctrl+C para salir.")
    while True:
        try:
            run_once(args)
        except KeyboardInterrupt:
            if args.json:
                payload = write_session_json(
                    Path(args.events_path),
                    Path(args.session_path),
                    Path(args.state_path),
                    LAST_RUNTIME_CONFIG or runtime_config(args),
                )
                print(f"Sesion guardada: {args.session_path} ({payload['summary']['signals']} senales)")
            return 130
        except Exception as exc:
            stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{stamp}] ERROR live: {exc}", file=sys.stderr)
            persist_error_record(args, exc)
        sleep_until_next_bar(args.loop_delay)


if __name__ == "__main__":
    raise SystemExit(main())
