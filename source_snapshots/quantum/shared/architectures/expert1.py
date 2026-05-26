"""
Iteración 1 (v2): Experto Nivel 1 sin apalancamiento.

Simulacion realista: equity en USD, sin apalancamiento, sin reinversion compuesta
agresiva. Cada operacion usa una fraccion fija del equity como notional.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

# ============================================================
# 1. CONFIGURACION
# ============================================================

CSV_PATH    = "/home/dell/space/quantum/SOLUSDT_5min_full.csv"
OUT_DIR     = Path("imitation_results")
OUT_DIR.mkdir(exist_ok=True)

START_DATE  = "2023-01-01"

# Reglas del experto (Nivel 1)
N_FORWARD   = 24      # 2h
X_THRESHOLD = 0.0090   # 0.7%

# Bybit Perpetual Futures
FEE_TAKER   = 0.00055  # 0.055% por lado

# Capital
INITIAL_CAPITAL = 400.0   # USD
POSITION_SIZE   = 120   # USD notional por operacion (fijo, sin compounding)


# ============================================================
# 2. CARGA Y RECORTE
# ============================================================

print("Cargando CSV...")
df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)
print(f"  Total velas originales: {len(df):,}")

df = df[df["timestamp"] >= START_DATE].reset_index(drop=True)
print(f"  Velas desde {START_DATE}: {len(df):,}")
print(f"  Rango: {df['timestamp'].min()} -> {df['timestamp'].max()}")


# ============================================================
# 3. EXPERTO NIVEL 1
# ============================================================

print(f"\nConstruyendo experto: N={N_FORWARD}, x={X_THRESHOLD*100:.2f}%")

close = df["close"].to_numpy()
high  = df["high"].to_numpy()
low   = df["low"].to_numpy()
N = len(df)

action = np.full(N, "HOLD", dtype=object)

for t in range(N - N_FORWARD):
    c = close[t]
    upper = c * (1 + X_THRESHOLD)
    lower = c * (1 - X_THRESHOLD)

    future_high = high[t+1 : t+1+N_FORWARD]
    future_low  = low[t+1  : t+1+N_FORWARD]

    hits_up   = np.where(future_high >= upper)[0]
    hits_down = np.where(future_low  <= lower)[0]

    first_up   = hits_up[0]   if len(hits_up)   > 0 else N_FORWARD + 1
    first_down = hits_down[0] if len(hits_down) > 0 else N_FORWARD + 1

    if first_up < first_down:
        action[t] = "BUY"
    elif first_down < first_up:
        action[t] = "SELL"

df["action_expert"] = action

counts = pd.Series(action).value_counts()
print("\nDistribucion de etiquetas:")
for k in ["BUY", "SELL", "HOLD"]:
    n = counts.get(k, 0)
    print(f"  {k:5s}: {n:>8,}  ({100*n/N:5.2f}%)")


# ============================================================
# 4. SIMULACION SIN APALANCAMIENTO
# ============================================================
# Cada operacion abre una posicion notional de POSITION_SIZE USD.
# PnL en USD = position * (exit_price - entry_price) / entry_price * POSITION_SIZE
# Comision en USD = FEE_TAKER * POSITION_SIZE (por lado)
# Equity se actualiza sumando/restando USD (NO se multiplica).
# ============================================================

print(f"\nSimulando PnL del experto (sin apalancamiento)...")
print(f"  Capital inicial:    ${INITIAL_CAPITAL:.2f}")
print(f"  Notional por trade: ${POSITION_SIZE:.2f}")
print(f"  Comision taker:     {FEE_TAKER*100:.3f}% por lado")

equity = INITIAL_CAPITAL
position = 0
entry_price = None
entry_t = None
equity_curve = np.zeros(N)
trades = []

for t in range(N):
    a = action[t]
    price = close[t]

    desired = position
    if a == "BUY":
        desired = +1
    elif a == "SELL":
        desired = -1

    if desired != position:
        if position != 0:
            pct_change = (price - entry_price) / entry_price
            gross_pnl_usd = position * pct_change * POSITION_SIZE
            fee_usd = 2 * FEE_TAKER * POSITION_SIZE
            net_pnl_usd = gross_pnl_usd - fee_usd
            equity += net_pnl_usd
            trades.append({
                "entry_t": entry_t, "exit_t": t,
                "entry_price": entry_price, "exit_price": price,
                "side": "LONG" if position == +1 else "SHORT",
                "gross_pnl_usd": gross_pnl_usd,
                "fee_usd": fee_usd,
                "net_pnl_usd": net_pnl_usd,
                "equity_after": equity,
            })

        if desired != 0:
            entry_price = price
            entry_t = t
        position = desired

    equity_curve[t] = equity

# Cierre forzado al final
if position != 0:
    price = close[-1]
    pct_change = (price - entry_price) / entry_price
    gross_pnl_usd = position * pct_change * POSITION_SIZE
    fee_usd = 2 * FEE_TAKER * POSITION_SIZE
    net_pnl_usd = gross_pnl_usd - fee_usd
    equity += net_pnl_usd
    trades.append({
        "entry_t": entry_t, "exit_t": N-1,
        "entry_price": entry_price, "exit_price": price,
        "side": "LONG" if position == +1 else "SHORT",
        "gross_pnl_usd": gross_pnl_usd,
        "fee_usd": fee_usd,
        "net_pnl_usd": net_pnl_usd,
        "equity_after": equity,
    })
    equity_curve[-1] = equity

trades_df = pd.DataFrame(trades)


# ============================================================
# 5. METRICAS
# ============================================================

print("\n" + "="*60)
print("RESULTADOS DEL EXPERTO (sin apalancamiento)")
print("="*60)

n_trades = len(trades_df)
final_equity = equity
total_return_usd = final_equity - INITIAL_CAPITAL
total_return_pct = (final_equity / INITIAL_CAPITAL - 1) * 100

print(f"\nOperaciones totales:    {n_trades:,}")
print(f"Capital inicial:        ${INITIAL_CAPITAL:,.2f}")
print(f"Capital final:          ${final_equity:,.2f}")
print(f"Ganancia neta:          ${total_return_usd:+,.2f}")
print(f"Retorno sobre capital:  {total_return_pct:+.2f}%")

if n_trades > 0:
    wins = trades_df[trades_df["net_pnl_usd"] > 0]
    losses = trades_df[trades_df["net_pnl_usd"] <= 0]
    win_rate = len(wins) / n_trades * 100
    avg_win = wins["net_pnl_usd"].mean() if len(wins) > 0 else 0
    avg_loss = losses["net_pnl_usd"].mean() if len(losses) > 0 else 0
    total_fees = trades_df["fee_usd"].sum()
    gross_pnl = trades_df["gross_pnl_usd"].sum()

    print(f"\nWin rate:               {win_rate:.2f}%")
    print(f"Ganancia media:         ${avg_win:+.3f} por trade")
    print(f"Perdida media:          ${avg_loss:+.3f} por trade")
    print(f"PnL bruto total:        ${gross_pnl:+,.2f}")
    print(f"Comisiones totales:     ${total_fees:,.2f}")
    print(f"Ratio fees/bruto:       {100*total_fees/abs(gross_pnl):.2f}%")

    peak = np.maximum.accumulate(equity_curve)
    dd = (equity_curve - peak)
    max_dd_usd = dd.min()
    max_dd_pct = (dd / peak).min() * 100
    print(f"\nMax drawdown:           ${max_dd_usd:,.2f}  ({max_dd_pct:.2f}%)")

    days = (df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]).days
    trades_per_day = n_trades / days
    pnl_per_day = total_return_usd / days
    print(f"\nPeriodo:                {days} dias")
    print(f"Trades por dia:         {trades_per_day:.2f}")
    print(f"PnL por dia:            ${pnl_per_day:+.2f}")


# ============================================================
# 6. GUARDADO Y PLOT
# ============================================================

out_csv = OUT_DIR / "dataset_with_expert.csv"
df.to_csv(out_csv, index=False)
print(f"\nDataset guardado: {out_csv}")

trades_csv = OUT_DIR / "expert_trades.csv"
trades_df.to_csv(trades_csv, index=False)
print(f"Trades guardados: {trades_csv}")

fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

axes[0].plot(df["timestamp"], close, color="gray", alpha=0.7, linewidth=0.5)
axes[0].set_ylabel("SOL price (USD)")
axes[0].set_title(f"SOLUSDT 5min - Experto Nivel 1 (N={N_FORWARD}, x={X_THRESHOLD*100:.1f}%)")
axes[0].grid(alpha=0.3)

axes[1].plot(df["timestamp"], equity_curve, color="green", linewidth=1)
axes[1].axhline(INITIAL_CAPITAL, color="black", linestyle="--", alpha=0.5)
axes[1].set_ylabel(f"Equity (USD)\nNotional fijo ${POSITION_SIZE:.0f}/trade")
axes[1].set_xlabel("Time")
axes[1].grid(alpha=0.3)

plt.tight_layout()
plot_path = OUT_DIR / "expert_equity_curve.png"
plt.savefig(plot_path, dpi=110)
print(f"Plot guardado:    {plot_path}")

print("\nListo.")
