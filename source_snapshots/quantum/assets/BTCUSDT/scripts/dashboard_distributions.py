"""
Dashboard: Distribuciones BTC 1h a través del tiempo
Conexión con el Teorema Central del Límite y secciones eficaces empíricas.

Genera un HTML interactivo con 4 paneles:
  1. CLT — cómo la distribución de retornos se normaliza al agregar N barras
  2. Distribución rolling — cómo cambia la distribución en ventanas de 90 días
  3. Secciones eficaces σ — P(BUY|vol_regime) y P(BUY|trend_regime) en el tiempo
  4. k_eff rolling — régimen de criticidad del mercado en el tiempo
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from pathlib import Path

# ─── Configuración ────────────────────────────────────────────────────────────
DATA_PATH = Path("/home/dell/space/quantum/assets/BTCUSDT/data/BTCUSDT_1h_20210101_20260425_binance.csv")
OUT_PATH  = Path("/home/dell/space/quantum/assets/BTCUSDT/scripts/dashboard_distributions.html")
X_THR     = 0.03    # 3% threshold para las etiquetas triple-barrier
N_FWD     = 24      # lookahead en barras

COLORS = {
    "buy":      "#00d4aa",
    "sell":     "#ff4d6d",
    "hold":     "#6c757d",
    "normal":   "#f4a261",
    "data":     "#4cc9f0",
    "keff":     "#7b2d8b",
    "critical": "#e63946",
    "bg":       "#0f1117",
    "grid":     "#2a2d3a",
    "text":     "#e0e0e0",
}

# ─── Carga de datos ────────────────────────────────────────────────────────────
print("Cargando datos...")
df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"]).dropna().reset_index(drop=True)
df["ret"] = df["close"].pct_change()
df["ret_24"] = df["close"].pct_change(24)
df["vol_24"] = df["ret"].abs().rolling(24).mean()
df["ret_168"] = df["close"].pct_change(168)
df["hour"] = df["timestamp"].dt.hour

# ─── Etiquetas triple-barrier (solo para el periodo de análisis) ──────────────
print("Calculando etiquetas triple-barrier...")
close = df["close"].values
high  = df["high"].values
low   = df["low"].values
N     = len(close)

labels = np.zeros(N, dtype=int)
for t in range(N - N_FWD):
    c = close[t]
    fu = high[t+1:t+1+N_FWD] >= c * (1 + X_THR)
    fd = low[t+1:t+1+N_FWD]  <= c * (1 - X_THR)
    first_u = np.where(fu)[0][0] if fu.any() else N_FWD + 1
    first_d = np.where(fd)[0][0] if fd.any() else N_FWD + 1
    if first_u < first_d:
        labels[t] = 1
    elif first_d < first_u:
        labels[t] = -1

df["label"] = labels

# ─── PANEL 1: Datos para CLT ──────────────────────────────────────────────────
print("Preparando panel CLT...")
N_VALUES = [1, 2, 4, 8, 24, 48, 168, 720]
clt_data = {}
for n in N_VALUES:
    agg = df["close"].pct_change(n).dropna().values * 100
    mu, sigma = np.mean(agg), np.std(agg)
    sk = stats.skew(agg)
    ku = stats.kurtosis(agg)   # excess kurtosis
    x_range = np.linspace(np.percentile(agg, 0.5), np.percentile(agg, 99.5), 300)
    normal_y = stats.norm.pdf(x_range, mu, sigma)
    clt_data[n] = {
        "data": agg, "mu": mu, "sigma": sigma,
        "skew": sk, "kurt": ku,
        "x_norm": x_range, "y_norm": normal_y,
        "label": f"{n}h" if n < 168 else (f"{n//24}d" if n < 720 else "30d"),
    }

# ─── PANEL 2: Distribución rolling por ventana de 90 días ─────────────────────
print("Preparando panel rolling (90d ventanas)...")
df_clean = df.dropna(subset=["ret_24", "vol_24", "ret_168"]).copy()
df_clean["ym"] = df_clean["timestamp"].dt.to_period("M")

months = sorted(df_clean["ym"].unique())
# Una ventana cada 2 meses, 3 meses de anchura
rolling_windows = []
step = 2
window_months = 3
for i in range(0, len(months) - window_months, step):
    m_start = months[i]
    m_end   = months[min(i + window_months - 1, len(months)-1)]
    mask = (df_clean["ym"] >= m_start) & (df_clean["ym"] <= m_end)
    chunk = df_clean[mask]["ret_24"].dropna().values * 100
    if len(chunk) < 50:
        continue
    mu, sigma = np.mean(chunk), np.std(chunk)
    sk = stats.skew(chunk)
    rolling_windows.append({
        "label": f"{m_start} → {m_end}",
        "data": chunk, "mu": mu, "sigma": sigma, "skew": sk,
        "price_mean": df_clean[mask]["close"].mean(),
    })

# ─── PANEL 3 & 4: Cross-sections y k_eff rolling ──────────────────────────────
print("Preparando secciones eficaces y k_eff...")
df_clean2 = df.dropna(subset=["vol_24", "ret_168"]).copy()
df_clean2 = df_clean2[df_clean2.index < N - N_FWD].copy()

vol_med = df_clean2["vol_24"].median()

# Rolling mensual
df_clean2["ym"] = df_clean2["timestamp"].dt.to_period("M")
months2 = sorted(df_clean2["ym"].unique())

ts_months, ts_pbuy, ts_psell, ts_phold, ts_keff = [], [], [], [], []
ts_pbuy_hvol, ts_pbuy_lvol = [], []
ts_price = []

for ym in months2:
    chunk = df_clean2[df_clean2["ym"] == ym]
    if len(chunk) < 100:
        continue
    pb = (chunk["label"] == 1).mean()
    ps = (chunk["label"] == -1).mean()
    ph = (chunk["label"] == 0).mean()
    keff = pb / ps if ps > 0.001 else np.nan
    hvol_mask = chunk["vol_24"] >= vol_med
    lvol_mask = chunk["vol_24"] <  vol_med
    pb_hv = (chunk[hvol_mask]["label"] == 1).mean() if hvol_mask.sum() > 20 else np.nan
    pb_lv = (chunk[lvol_mask]["label"] == 1).mean() if lvol_mask.sum() > 20 else np.nan
    ts_months.append(str(ym))
    ts_pbuy.append(pb); ts_psell.append(ps); ts_phold.append(ph)
    ts_keff.append(keff)
    ts_pbuy_hvol.append(pb_hv); ts_pbuy_lvol.append(pb_lv)
    ts_price.append(chunk["close"].mean())

# ─── BUILD HTML ───────────────────────────────────────────────────────────────
print("Construyendo dashboard...")

def dark_layout(title="", xtitle="", ytitle="", xrange=None, yrange=None):
    return dict(
        title=dict(text=title, font=dict(size=15, color=COLORS["text"])),
        paper_bgcolor=COLORS["bg"],
        plot_bgcolor="#1a1d2e",
        font=dict(color=COLORS["text"], size=11),
        xaxis=dict(
            title=xtitle, gridcolor=COLORS["grid"], zerolinecolor=COLORS["grid"],
            range=xrange,
        ),
        yaxis=dict(
            title=ytitle, gridcolor=COLORS["grid"], zerolinecolor=COLORS["grid"],
            range=yrange,
        ),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor=COLORS["grid"]),
        margin=dict(l=50, r=20, t=50, b=50),
    )

# ══════════════════════════════════════════════════════════════════
# FIGURA 1 — CLT
# ══════════════════════════════════════════════════════════════════
fig_clt = go.Figure()

n_bins = 80
first_n = N_VALUES[0]
for n in N_VALUES:
    d = clt_data[n]
    hist_vals, bin_edges = np.histogram(d["data"], bins=n_bins, density=True)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    visible = (n == first_n)
    fig_clt.add_trace(go.Bar(
        x=bin_centers, y=hist_vals,
        name=f"Retorno {d['label']}",
        marker_color=COLORS["data"], opacity=0.7,
        width=(bin_edges[1]-bin_edges[0]),
        visible=visible,
        showlegend=False,
    ))
    fig_clt.add_trace(go.Scatter(
        x=d["x_norm"], y=d["y_norm"],
        name=f"Normal ajustada",
        line=dict(color=COLORS["normal"], width=2.5),
        visible=visible,
        showlegend=False,
    ))

# Slider CLT
steps_clt = []
for i, n in enumerate(N_VALUES):
    d = clt_data[n]
    visibility = [False] * (len(N_VALUES) * 2)
    visibility[i*2]   = True
    visibility[i*2+1] = True
    step = dict(
        method="update",
        label=d["label"],
        args=[
            {"visible": visibility},
            {"title": {
                "text": (
                    f"CLT — Retornos acumulados en <b>{n} barras ({d['label']})</b><br>"
                    f"<span style='font-size:12px'>μ={d['mu']:.3f}%  "
                    f"σ={d['sigma']:.3f}%  "
                    f"asimetría={d['skew']:+.3f}  "
                    f"curtosis_exc={d['kurt']:+.3f}</span>"
                ),
                "font": {"size": 14, "color": COLORS["text"]},
            }},
        ],
    )
    steps_clt.append(step)

d0 = clt_data[first_n]
fig_clt.update_layout(
    **dark_layout(
        title=(
            f"CLT — Retornos acumulados en <b>1 barra (1h)</b><br>"
            f"<span style='font-size:12px'>μ={d0['mu']:.3f}%  "
            f"σ={d0['sigma']:.3f}%  "
            f"asimetría={d0['skew']:+.3f}  "
            f"curtosis_exc={d0['kurt']:+.3f}</span>"
        ),
        xtitle="Retorno acumulado (%)",
        ytitle="Densidad",
    ),
    sliders=[dict(
        active=0,
        steps=steps_clt,
        currentvalue=dict(
            prefix="Barras agregadas: ",
            font=dict(color=COLORS["text"], size=13),
        ),
        pad=dict(t=10),
        bgcolor=COLORS["grid"],
        activebgcolor=COLORS["data"],
        font=dict(color=COLORS["text"]),
    )],
    height=480,
    bargap=0,
)

# ══════════════════════════════════════════════════════════════════
# FIGURA 2 — Distribución rolling
# ══════════════════════════════════════════════════════════════════
fig_roll = go.Figure()

n_bins2 = 60
first_win = 0
for i, win in enumerate(rolling_windows):
    hist_vals, bin_edges = np.histogram(win["data"], bins=n_bins2, density=True)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    x_r = np.linspace(np.percentile(win["data"], 0.5), np.percentile(win["data"], 99.5), 300)
    y_r = stats.norm.pdf(x_r, win["mu"], win["sigma"])
    visible = (i == first_win)
    fig_roll.add_trace(go.Bar(
        x=bin_centers, y=hist_vals,
        marker_color=COLORS["buy"] if win["skew"] >= 0 else COLORS["sell"],
        opacity=0.65, width=(bin_edges[1]-bin_edges[0]),
        visible=visible, showlegend=False,
    ))
    fig_roll.add_trace(go.Scatter(
        x=x_r, y=y_r,
        line=dict(color=COLORS["normal"], width=2.5),
        visible=visible, showlegend=False,
    ))
    fig_roll.add_trace(go.Scatter(
        x=[win["mu"], win["mu"]],
        y=[0, max(hist_vals) * 1.05],
        mode="lines",
        line=dict(color="white", width=1.5, dash="dot"),
        visible=visible, showlegend=False,
    ))

steps_roll = []
for i, win in enumerate(rolling_windows):
    visibility = [False] * (len(rolling_windows) * 3)
    visibility[i*3] = True; visibility[i*3+1] = True; visibility[i*3+2] = True
    step = dict(
        method="update",
        label=win["label"][:7],
        args=[
            {"visible": visibility},
            {"title": {
                "text": (
                    f"<b>{win['label']}</b>  |  "
                    f"BTC≈${win['price_mean']:,.0f}<br>"
                    f"<span style='font-size:12px'>"
                    f"μ={win['mu']:+.3f}%  σ={win['sigma']:.3f}%  "
                    f"asimetría={win['skew']:+.3f}</span>"
                ),
                "font": {"size": 14, "color": COLORS["text"]},
            }},
        ],
    )
    steps_roll.append(step)

w0 = rolling_windows[0]
fig_roll.update_layout(
    **dark_layout(
        title=(
            f"<b>{w0['label']}</b>  |  BTC≈${w0['price_mean']:,.0f}<br>"
            f"<span style='font-size:12px'>"
            f"μ={w0['mu']:+.3f}%  σ={w0['sigma']:.3f}%  "
            f"asimetría={w0['skew']:+.3f}</span>"
        ),
        xtitle="Retorno 24h (%)",
        ytitle="Densidad",
    ),
    sliders=[dict(
        active=0,
        steps=steps_roll,
        currentvalue=dict(
            prefix="Ventana: ",
            font=dict(color=COLORS["text"], size=13),
        ),
        pad=dict(t=10),
        bgcolor=COLORS["grid"],
        activebgcolor=COLORS["buy"],
        font=dict(color=COLORS["text"]),
    )],
    height=480,
    bargap=0,
)

# ══════════════════════════════════════════════════════════════════
# FIGURA 3 — Cross-sections σ en el tiempo
# ══════════════════════════════════════════════════════════════════
fig_sigma = make_subplots(
    rows=2, cols=1, shared_xaxes=True,
    subplot_titles=[
        "P(BUY) y P(SELL) mensuales vs. precio BTC",
        "P(BUY) por régimen de volatilidad",
    ],
    vertical_spacing=0.12,
)

# Precio BTC (eje secundario)
fig_sigma.add_trace(go.Scatter(
    x=ts_months, y=ts_price,
    name="BTC precio", line=dict(color="#888", width=1, dash="dot"),
    opacity=0.4, yaxis="y3",
), row=1, col=1)

fig_sigma.add_trace(go.Scatter(
    x=ts_months, y=[v*100 for v in ts_pbuy],
    name="P(BUY) %", line=dict(color=COLORS["buy"], width=2),
    fill="tozeroy", fillcolor="rgba(0,212,170,0.1)",
), row=1, col=1)
fig_sigma.add_trace(go.Scatter(
    x=ts_months, y=[v*100 for v in ts_psell],
    name="P(SELL) %", line=dict(color=COLORS["sell"], width=2),
    fill="tozeroy", fillcolor="rgba(255,77,109,0.1)",
), row=1, col=1)

fig_sigma.add_trace(go.Scatter(
    x=ts_months, y=[v*100 if v is not None else None for v in ts_pbuy_hvol],
    name="P(BUY|vol_alta)", line=dict(color=COLORS["critical"], width=2),
), row=2, col=1)
fig_sigma.add_trace(go.Scatter(
    x=ts_months, y=[v*100 if v is not None else None for v in ts_pbuy_lvol],
    name="P(BUY|vol_baja)", line=dict(color=COLORS["data"], width=2),
), row=2, col=1)

fig_sigma.update_layout(
    paper_bgcolor=COLORS["bg"],
    plot_bgcolor="#1a1d2e",
    font=dict(color=COLORS["text"], size=11),
    title=dict(
        text="Secciones eficaces σ = P(label | régimen) a lo largo del tiempo",
        font=dict(size=15, color=COLORS["text"]),
    ),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
    height=560,
    yaxis=dict(title="P(label) %", gridcolor=COLORS["grid"], zerolinecolor=COLORS["grid"]),
    yaxis2=dict(title="P(BUY) %", gridcolor=COLORS["grid"]),
    xaxis2=dict(gridcolor=COLORS["grid"]),
    yaxis3=dict(overlaying="y", side="right", showgrid=False, title="BTC USD"),
    margin=dict(l=50, r=60, t=60, b=40),
)
fig_sigma.update_annotations(font=dict(color=COLORS["text"], size=12))

# ══════════════════════════════════════════════════════════════════
# FIGURA 4 — k_eff rolling
# ══════════════════════════════════════════════════════════════════
fig_keff = go.Figure()

fig_keff.add_hrect(
    y0=0.85, y1=1.15,
    fillcolor="rgba(255,255,0,0.05)",
    line_width=0,
    annotation_text="Zona crítica", annotation_position="top right",
    annotation_font_color="yellow",
)
fig_keff.add_hline(
    y=1.0, line_dash="dash",
    line_color=COLORS["critical"], line_width=2,
    annotation_text="k_eff = 1 (criticidad)",
    annotation_font_color=COLORS["critical"],
    annotation_position="top left",
)

# Relleno coloreado bajo/sobre la línea crítica
keff_arr = np.array([v if v and not np.isnan(v) else np.nan for v in ts_keff])
fig_keff.add_trace(go.Scatter(
    x=ts_months, y=list(keff_arr),
    mode="lines",
    line=dict(color=COLORS["keff"], width=2.5),
    name="k_eff mensual",
    fill="tozeroy",
    fillcolor="rgba(123,45,139,0.15)",
))

# Puntos supercríticos / subcríticos
sup_x = [ts_months[i] for i, v in enumerate(keff_arr) if not np.isnan(v) and v > 1.05]
sup_y = [v for v in keff_arr if not np.isnan(v) and v > 1.05]
sub_x = [ts_months[i] for i, v in enumerate(keff_arr) if not np.isnan(v) and v < 0.95]
sub_y = [v for v in keff_arr if not np.isnan(v) and v < 0.95]

fig_keff.add_trace(go.Scatter(
    x=sup_x, y=sup_y, mode="markers",
    marker=dict(color=COLORS["buy"], size=8, symbol="triangle-up"),
    name="Supercrítico (k>1.05)",
))
fig_keff.add_trace(go.Scatter(
    x=sub_x, y=sub_y, mode="markers",
    marker=dict(color=COLORS["sell"], size=8, symbol="triangle-down"),
    name="Subcrítico (k<0.95)",
))

fig_keff.update_layout(
    **dark_layout(
        title="k_eff = P(BUY)/P(SELL) — Factor de multiplicación de señales direccionales",
        xtitle="Mes",
        ytitle="k_eff",
        yrange=[0.4, 2.2],
    ),
    height=420,
)

# ══════════════════════════════════════════════════════════════════
# Exportar HTML completo
# ══════════════════════════════════════════════════════════════════
html_clt   = fig_clt.to_html(include_plotlyjs="cdn", full_html=False, div_id="fig_clt")
html_roll  = fig_roll.to_html(include_plotlyjs=False, full_html=False, div_id="fig_roll")
html_sigma = fig_sigma.to_html(include_plotlyjs=False, full_html=False, div_id="fig_sigma")
html_keff  = fig_keff.to_html(include_plotlyjs=False, full_html=False, div_id="fig_keff")

full_html = f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>BTC 1h — Distribuciones &amp; Secciones Eficaces</title>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      background: {COLORS['bg']};
      color: {COLORS['text']};
      font-family: 'Segoe UI', system-ui, sans-serif;
      padding: 24px;
    }}
    h1 {{
      font-size: 1.5rem;
      font-weight: 600;
      margin-bottom: 4px;
      color: {COLORS['data']};
    }}
    h2 {{
      font-size: 1.1rem;
      font-weight: 500;
      margin: 28px 0 8px;
      padding-left: 12px;
      border-left: 3px solid {COLORS['data']};
      color: {COLORS['text']};
    }}
    p.desc {{
      font-size: 0.85rem;
      color: #aaa;
      margin-bottom: 10px;
      line-height: 1.5;
    }}
    .panel {{
      background: #1a1d2e;
      border-radius: 10px;
      padding: 16px;
      margin-bottom: 24px;
      border: 1px solid {COLORS['grid']};
    }}
    .badge {{
      display: inline-block;
      background: {COLORS['grid']};
      border-radius: 4px;
      padding: 2px 8px;
      font-size: 0.75rem;
      margin-right: 6px;
      color: {COLORS['data']};
    }}
    .grid-2 {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 24px;
    }}
    @media (max-width: 900px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
  </style>
</head>
<body>

<h1>📊 BTC 1h — Distribuciones &amp; Secciones Eficaces (2021-2026)</h1>
<p class="desc">
  <span class="badge">X_THR=3%</span>
  <span class="badge">N_FWD=24h</span>
  <span class="badge">46,570 barras</span>
  Visualización de cómo evolucionan las distribuciones en el tiempo y su relación con el Teorema Central del Límite.
</p>

<div class="grid-2">
  <div class="panel">
    <h2>1 — Teorema Central del Límite</h2>
    <p class="desc">
      Mueve el deslizador para agregar N barras. Con N=1 la distribución tiene colas pesadas (exceso de curtosis).
      Al aumentar N, converge hacia una normal: la curtosis baja, la asimetría tiende a 0.
      El color de la barra de arriba cambia según la asimetría del período.
    </p>
    {html_clt}
  </div>

  <div class="panel">
    <h2>2 — Distribución del retorno 24h por ventana temporal</h2>
    <p class="desc">
      Desliza para ver cómo cambia la distribución de retornos de 24h en diferentes regímenes de mercado.
      Verde = asimetría positiva (sesgo alcista), Rojo = asimetría negativa (sesgo bajista).
      La curva naranja es el ajuste normal: qué tan bien funciona la aproximación en cada régimen.
    </p>
    {html_roll}
  </div>
</div>

<div class="panel">
  <h2>3 — Secciones eficaces σ = P(label | régimen) a lo largo del tiempo</h2>
  <p class="desc">
    Análogo a las secciones eficaces σ de la física nuclear: para cada barra, ¿cuál es la probabilidad
    de que en las próximas 24h el precio suba/baje 3%? Esta probabilidad varía con el régimen de mercado.
    Alta volatilidad ↔ más señales activas (mayor sección eficaz).
  </p>
  {html_sigma}
</div>

<div class="panel">
  <h2>4 — k_eff = Factor de multiplicación de señales</h2>
  <p class="desc">
    k_eff = P(BUY) / P(SELL) mensual. Cuando k_eff &gt; 1 el mercado está en régimen
    <b>supercrítico</b> (señales alcistas dominan — momentum). Cuando k_eff &lt; 1 es
    <b>subcrítico</b> (señales bajistas dominan). La zona amarilla es la región crítica donde el mercado no tiene dirección clara.
  </p>
  {html_keff}
</div>

</body>
</html>"""

OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
OUT_PATH.write_text(full_html, encoding="utf-8")
print(f"\nDashboard guardado en: {OUT_PATH}")
print(f"Abre en tu navegador: file://{OUT_PATH}")
