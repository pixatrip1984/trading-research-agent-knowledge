"""
signal/bridge.py — Puente entre quantum/live_signal y PROMETEUS2.

Añade el directorio quantum al path en tiempo de importación para que
get_signal() sea accesible sin instalar el módulo.
"""
import sys
import logging
from pathlib import Path

import config

log = logging.getLogger(__name__)

# Insertar quantum/ al sys.path una sola vez
_quantum_path = str(config.QUANTUM_MODEL_DIR)
if _quantum_path not in sys.path:
    sys.path.insert(0, _quantum_path)

try:
    from live_signal import get_signal as _get_signal, load_ensemble, fetch_klines, run_inference
    _ENSEMBLE = None   # cargado bajo demanda (lazy)
except ImportError as e:
    raise ImportError(
        f"No se pudo importar live_signal desde {config.QUANTUM_MODEL_DIR}. "
        f"Verifica la ruta en config.QUANTUM_MODEL_DIR.\nError original: {e}"
    )


def _ensure_ensemble():
    global _ENSEMBLE
    if _ENSEMBLE is None:
        log.info("[Bridge] Cargando ensemble desde quantum/imitation_results …")
        _ENSEMBLE = load_ensemble()
        log.info(f"[Bridge] Ensemble cargado: {[v for v, *_ in _ENSEMBLE]}")
    return _ENSEMBLE


def get_quantum_signal(
    symbol: str,
    threshold: float = config.SIGNAL_THRESHOLD,
    interval: str = "5m",
    policy: str = config.SIGNAL_POLICY,
) -> dict:
    """
    Obtiene la señal del último bar para `symbol`.

    Retorna el dict completo de live_signal:
        {
            "timestamp":  str,
            "signal":     "BUY" | "SELL" | "HOLD",
            "action":     "BUY" | "SELL" | "HOLD",
            "confidence": float,
            "above_thr":  bool,
            "p_sell":     float,
            "p_hold":     float,
            "p_buy":      float,
            "close":      float,
        }
    """
    ensemble = _ensure_ensemble()
    df = fetch_klines(symbol, interval=interval, limit=600)
    results = run_inference(df, ensemble, threshold=threshold, n_bars=1, policy=policy)
    sig = results[0]
    log.debug(
        f"[Bridge] {symbol} → {sig['action']} "
        f"conf={sig['confidence']:.4f} thr={sig.get('applied_threshold', threshold):.4f} close={sig['close']:.4f}"
    )
    return sig


def signal_to_bybit_side(action: str) -> str | None:
    """Convierte acción del modelo → lado de Bybit. None si es HOLD."""
    return {"BUY": "Buy", "SELL": "Sell"}.get(action)
