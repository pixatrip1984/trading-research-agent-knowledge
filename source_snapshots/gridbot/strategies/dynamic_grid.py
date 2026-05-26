"""
DynamicGridStrategy — Grid bot con spacing adaptativo basado en ATR.

El grid se centra en el precio actual y se recentra automáticamente cuando
el precio se aleja más de `rebalance_threshold` × half_width del centro.

Spacing = ATR(atr_period) × atr_mult
  → se amplía en mercados volátiles, se estrecha en mercados tranquilos

Parámetros clave:
    n_levels            niveles en cada lado del centro (total = 2×n_levels órdenes)
    atr_period          ventana ATR en barras de 5m (14=70m, 48=4h, 144=12h)
    atr_mult            multiplicador de ATR para spacing
    lot_size            unidades por orden (SOL)
    max_inventory       inventario máximo permitido (unidades netas)
    rebalance_threshold fracción del half-width que dispara rebalanceo
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import pandas as pd
from backtest.engine import GridParams, run_backtest


@dataclass
class DynamicGridStrategy:
    n_levels:            int   = 5
    atr_period:          int   = 48
    atr_mult:            float = 1.0
    lot_size:            float = 1.0
    max_inventory:       float = 10.0
    rebalance_threshold: float = 0.5

    def to_params(self) -> GridParams:
        return GridParams(**asdict(self))

    def backtest(self, df: pd.DataFrame) -> dict:
        return run_backtest(df, self.to_params())

    def __str__(self):
        return (f"DynamicGrid(levels={self.n_levels}, "
                f"atr={self.atr_period}b×{self.atr_mult}, "
                f"lot={self.lot_size}, max_inv={self.max_inventory}, "
                f"rebal={self.rebalance_threshold})")
