"""
config.py — Parámetros centrales de PROMETEUS2

Edita aquí (o sobreescribe via .env) antes de lanzar el bot.
"""
import os
from pathlib import Path

# ── API Keys (carga desde .env) ────────────────────────────────────────────────
BYBIT_API_KEY    = os.getenv("BYBIT_API_KEY", "")
BYBIT_API_SECRET = os.getenv("BYBIT_API_SECRET", "")
BYBIT_TESTNET    = os.getenv("BYBIT_TESTNET", "false").lower() == "true"

# ── Activos activos ────────────────────────────────────────────────────────────
# Cada entrada: (símbolo_bybit, símbolo_quantum, timeframe)
# Ampliar cuando se entrenen nuevos modelos.
ASSETS = [
    ("SOLUSDT", "SOL", "5m"),
]

# ── Modelo / señal ─────────────────────────────────────────────────────────────
SIGNAL_THRESHOLD  = 0.740   # confianza mínima para actuar (0.70–0.78)
SIGNAL_POLICY     = os.getenv("SIGNAL_POLICY", "fixed")  # fixed | extremes_v1 | margin_v1 | margin_ms_v1 | meta_v6a_aggr_side_v1 | meta_v6b_bal_side_v1 | meta_v6bd_ctx_v1 | meta_v6bd_ctx_aggr_v1
QUANTUM_MODEL_DIR = Path(__file__).parent.parent / "quantum"  # path a live_signal.py

# ── Gestión de capital ─────────────────────────────────────────────────────────
POSITION_USDT   = 30.0    # USDT por trade (margen, antes del apalancamiento)
LEVERAGE        = 5       # apalancamiento para futuros perpetuos

# ── TP / SL basados en ATR ────────────────────────────────────────────────────
ATR_PERIOD      = 14
TP_ATR_MULT     = 1.5     # TP = entry ± ATR × 1.5
SL_ATR_MULT     = 0.8     # SL = entry ∓ ATR × 0.8

# ── Trailing stop (DeterministicPositionManager) ───────────────────────────────
TRAIL_ATR_MULT  = 1.2     # ATR × 1.2 desde precio actual
TRAIL_MIN_ROI   = 0.5     # % ROI sobre margen para activar trailing
EMA_MIN_ROI     = 0.3     # % ROI para activar salida EMA

# ── Micro-profit trailing ──────────────────────────────────────────────────────
BREAKEVEN_ROI   = 2.5     # % ROI sobre margen → mover SL a entry
AUTO_PROFIT_ROI = 5.0     # % ROI sobre margen → cerrar posición automáticamente

# ── Cooldown entre trades ──────────────────────────────────────────────────────
COOLDOWN_CANDLES = 2      # velas de espera mínima después de cerrar posición

# ── Timing ────────────────────────────────────────────────────────────────────
CANDLE_SECONDS   = 300    # duración de una vela (5 min = 300s)
SIGNAL_OFFSET    = 8      # segundos después del cierre para pedir señal (API lag)
POSITION_POLL_S  = 30     # frecuencia de revisión de posición abierta

# ── Tamaño mínimo Bybit ────────────────────────────────────────────────────────
BYBIT_MIN_NOTIONAL = 5.2  # notional mínimo en USD

# ── Logging ────────────────────────────────────────────────────────────────────
LOG_DIR   = Path(__file__).parent / "data" / "logs"
STATE_DIR = Path(__file__).parent / "data" / "state"

# ── Dry run ────────────────────────────────────────────────────────────────────
DRY_RUN = os.getenv("DRY_RUN", "false").lower() == "true"

# ── Motor de ganancia (PPL) ────────────────────────────────────────────────────
# True  → ProfitEngine (PPL) para gestión dinámica de TP/SL con tarifas reales
# False → DeterministicPositionManager (trailing ATR + EMA simple)
USE_PPL = True
