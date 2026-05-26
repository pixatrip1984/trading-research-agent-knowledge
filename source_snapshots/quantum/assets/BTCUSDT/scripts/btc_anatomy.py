"""
BTC Anatomy Dashboard — Obra de arte estadística
5 años de datos BTCUSDT 1h: distribuciones, medias, desviaciones, regímenes.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import gaussian_kde, skew as sp_skew, kurtosis as sp_kurt
from pathlib import Path

# ── Paleta ────────────────────────────────────────────────────────────────────
C = {
    "bg":      "#08090e",
    "panel":   "#0e1018",
    "border":  "#1c1f2e",
    "grid":    "#181a28",
    "btc":     "#f7931a",
    "btc2":    "#fbb347",
    "blue":    "#4cc9f0",
    "green":   "#00d4aa",
    "red":     "#ff4d6d",
    "purple":  "#9b5de5",
    "text":    "#f0f0fa",
    "dim":     "#5a5e78",
    "white":   "#ffffff",
}

DATA  = Path("/home/dell/space/quantum/assets/BTCUSDT/data/BTCUSDT_1h_20210101_20260425_binance.csv")
OUT   = Path("/home/dell/space/quantum/assets/BTCUSDT/scripts/btc_anatomy.html")

PERIODS = [
    {"label": "★  Histórico completo", "start": None,         "end": None,         "color": C["btc"]},
    {"label": "2021  —  Bull I",       "start": "2021-01-01", "end": "2021-12-31", "color": C["green"]},
    {"label": "2022  —  Bear",         "start": "2022-01-01", "end": "2022-12-31", "color": C["red"]},
    {"label": "2023  —  Rebote",       "start": "2023-01-01", "end": "2023-12-31", "color": C["blue"]},
    {"label": "2024-26  —  Bull II",   "start": "2024-01-01", "end": None,         "color": C["purple"]},
]

PANELS = [
    ("close",       "Precio",              "USD",   False),
    ("ret_1h",      "Retorno 1h",          "%",     True ),
    ("ret_24h",     "Retorno 24h",         "%",     True ),
    ("ret_7d",      "Retorno 7 días",      "%",     True ),
    ("volume_usd",  "Volumen USD",         "M USD", False),
    ("volume",      "Volumen BTC",         "BTC",   False),
    ("taker_ratio", "Taker Buy Ratio",     "%",     False),
    ("delta_pct",   "Presión Compradora",  "%",     True ),
    ("hl_range",    "Rango H-L",           "%",     False),
    ("vol_24",      "Volatilidad 24h",     "%",     False),
    ("n_trades",    "Trades / barra",      "k",     False),
    ("vwap_dev",    "Desviación VWAP",     "%",     True ),
]

# ── Carga ─────────────────────────────────────────────────────────────────────
print("Cargando y procesando datos...")
df = pd.read_csv(DATA, parse_dates=["timestamp"]).dropna().reset_index(drop=True)

df["ret_1h"]     = df["close"].pct_change() * 100
df["ret_24h"]    = df["close"].pct_change(24) * 100
df["ret_7d"]     = df["close"].pct_change(168) * 100
df["hl_range"]   = (df["high"] - df["low"]) / df["open"] * 100
df["taker_ratio"]= df["taker_buy_volume"] / df["volume"].replace(0, np.nan) * 100
df["delta_pct"]  = df["delta"] / df["volume"].replace(0, np.nan) * 100
df["vol_24"]     = df["ret_1h"].abs().rolling(24).mean()
df["vwap_dev"]   = (df["close"] - df["vwap"]) / df["vwap"].replace(0, np.nan) * 100
df["volume_usd"] = df["volume_usd"] / 1e6   # millones
df["n_trades"]   = df["n_trades"] / 1e3     # miles

# ── Helpers ───────────────────────────────────────────────────────────────────
def winsorize(arr, p=0.5):
    lo, hi = np.nanpercentile(arr, p), np.nanpercentile(arr, 100-p)
    return np.clip(arr, lo, hi)

def compute_kde(arr, n=400):
    arr = arr[np.isfinite(arr)]
    if len(arr) < 10:
        return np.array([]), np.array([])
    lo, hi = np.nanpercentile(arr, 0.5), np.nanpercentile(arr, 99.5)
    x = np.linspace(lo, hi, n)
    try:
        kde = gaussian_kde(arr, bw_method="scott")
        return x, kde(x)
    except Exception:
        return x, np.zeros(n)

def stats_str(arr):
    arr = arr[np.isfinite(arr)]
    if len(arr) < 5:
        return "—"
    return (f"μ = {np.mean(arr):,.3g}   σ = {np.std(arr):,.3g}   "
            f"Asim = {sp_skew(arr):+.2f}   Kurt = {sp_kurt(arr):+.2f}")

def get_slice(col_key, period):
    s, e = period["start"], period["end"]
    mask = pd.Series([True] * len(df))
    if s:
        mask &= df["timestamp"] >= pd.Timestamp(s, tz="UTC")
    if e:
        mask &= df["timestamp"] <= pd.Timestamp(e + " 23:59:59", tz="UTC")
    return winsorize(df.loc[mask, col_key].dropna().values)

# ── Pre-cálculo ───────────────────────────────────────────────────────────────
print("Pre-calculando KDE y estadísticas...")
precomp = {}
for pi, period in enumerate(PERIODS):
    precomp[pi] = {}
    for col, label, unit, centered in PANELS:
        arr = get_slice(col, period)
        x, y = compute_kde(arr)
        mu    = float(np.mean(arr)) if len(arr) else 0
        sigma = float(np.std(arr))  if len(arr) else 0
        precomp[pi][col] = {
            "x": x, "y": y, "mu": mu, "sigma": sigma,
            "arr": arr,
            "stats": stats_str(arr),
        }

# ── Figura 0: Price Chart ─────────────────────────────────────────────────────
print("Construyendo gráfico de precio...")
fig_price = make_subplots(
    rows=3, cols=1,
    row_heights=[0.6, 0.22, 0.18],
    shared_xaxes=True,
    vertical_spacing=0.03,
)

# Precio
fig_price.add_trace(go.Scatter(
    x=df["timestamp"], y=df["close"],
    mode="lines",
    line=dict(color=C["btc"], width=1.5),
    fill="tozeroy",
    fillcolor="rgba(247,147,26,0.06)",
    name="Precio BTC",
), row=1, col=1)

# Marcas de precio máximo y mínimo
idx_max = df["close"].idxmax()
idx_min = df["close"].idxmin()
for idx, sym, col_m in [(idx_max, "triangle-up", C["green"]), (idx_min, "triangle-down", C["red"])]:
    fig_price.add_trace(go.Scatter(
        x=[df.loc[idx,"timestamp"]], y=[df.loc[idx,"close"]],
        mode="markers+text",
        marker=dict(color=col_m, size=10, symbol=sym),
        text=[f"${df.loc[idx,'close']:,.0f}"],
        textposition="top center" if sym == "triangle-up" else "bottom center",
        textfont=dict(color=col_m, size=9),
        showlegend=False,
    ), row=1, col=1)

# Volatilidad 24h
df_v = df.dropna(subset=["vol_24"])
fig_price.add_trace(go.Scatter(
    x=df_v["timestamp"], y=df_v["vol_24"],
    mode="lines",
    line=dict(color=C["purple"], width=1),
    fill="tozeroy",
    fillcolor="rgba(155,93,229,0.15)",
    name="Volatilidad 24h (%)",
), row=2, col=1)

# Volumen USD
fig_price.add_trace(go.Bar(
    x=df["timestamp"], y=df["volume_usd"],
    marker_color=[C["green"] if r >= 0 else C["red"] for r in df["delta_pct"].fillna(0)],
    marker_line_width=0, opacity=0.7,
    name="Volumen M USD",
), row=3, col=1)

fig_price.update_layout(
    paper_bgcolor=C["bg"], plot_bgcolor=C["grid"],
    font=dict(color=C["text"], size=10),
    height=380,
    margin=dict(l=60, r=20, t=14, b=0),
    showlegend=False,
    hovermode="x unified",
    xaxis3=dict(gridcolor=C["border"], rangeslider=dict(visible=True, thickness=0.03)),
    yaxis =dict(title="Precio (USD)", gridcolor=C["border"], tickformat="$,.0f"),
    yaxis2=dict(title="Vol. 24h (%)", gridcolor=C["border"]),
    yaxis3=dict(title="Vol M USD",    gridcolor=C["border"]),
)

# ── Figura 1: 12 paneles de distribución ─────────────────────────────────────
print("Construyendo paneles de distribución...")
NROWS, NCOLS = 4, 3
N_PANELS = len(PANELS)
N_PER = 5  # traces por panel por período: KDE fill, KDE line, mean, σ_lo, σ_hi → 5

def panel_row_col(idx):
    return idx // NCOLS + 1, idx % NCOLS + 1

subplot_titles = [f"<b>{lbl}</b>" for _, lbl, _, _ in PANELS]

fig = make_subplots(
    rows=NROWS, cols=NCOLS,
    subplot_titles=subplot_titles,
    vertical_spacing=0.10,
    horizontal_spacing=0.06,
)

# Índice de traces: para período pi y panel j → base = pi * N_PANELS * N_PER + j * N_PER
TOTAL_TRACES = len(PERIODS) * N_PANELS * N_PER

def traces_for(pi, j):
    base = pi * N_PANELS * N_PER + j * N_PER
    return list(range(base, base + N_PER))

all_stats_annotations = []  # para cada período

for pi, period in enumerate(PERIODS):
    color = period["color"]
    fill_rgba = f"rgba({int(color[1:3],16)},{int(color[3:5],16)},{int(color[5:7],16)},0.18)"
    line_rgba = f"rgba({int(color[1:3],16)},{int(color[3:5],16)},{int(color[5:7],16)},0.85)"
    visible = (pi == 0)
    stats_ann = []  # anotaciones de stats para este período

    for j, (col, label, unit, centered) in enumerate(PANELS):
        row, rcol = panel_row_col(j)
        d = precomp[pi][col]
        x_kde, y_kde = d["x"], d["y"]
        mu, sigma = d["mu"], d["sigma"]

        if len(x_kde) == 0:
            for _ in range(N_PER):
                fig.add_trace(go.Scatter(x=[], y=[], visible=visible, showlegend=False), row=row, col=rcol)
            continue

        y_max = float(np.max(y_kde)) if len(y_kde) else 1

        # 1. KDE relleno
        fig.add_trace(go.Scatter(
            x=x_kde, y=y_kde,
            fill="tozeroy", fillcolor=fill_rgba,
            line=dict(width=0), mode="lines",
            visible=visible, showlegend=False,
            hoverinfo="skip",
        ), row=row, col=rcol)

        # 2. KDE línea
        fig.add_trace(go.Scatter(
            x=x_kde, y=y_kde,
            mode="lines",
            line=dict(color=line_rgba, width=2.2),
            visible=visible, showlegend=False,
            hovertemplate=f"%{{x:.3g}} {unit}<extra>{label}</extra>",
        ), row=row, col=rcol)

        # 3. Línea de media
        mu_y_idx = np.argmin(np.abs(x_kde - mu))
        mu_y = float(y_kde[mu_y_idx]) if len(y_kde) else y_max
        fig.add_trace(go.Scatter(
            x=[mu, mu], y=[0, mu_y * 1.05],
            mode="lines",
            line=dict(color=C["white"], width=1.8, dash="solid"),
            visible=visible, showlegend=False,
            hovertemplate=f"μ = {mu:.4g} {unit}<extra></extra>",
        ), row=row, col=rcol)

        # 4. Banda ±1σ izquierda
        x1lo, x1hi = mu - sigma, mu + sigma
        x_band = x_kde[(x_kde >= x1lo) & (x_kde <= x1hi)]
        y_band = y_kde[(x_kde >= x1lo) & (x_kde <= x1hi)]
        fig.add_trace(go.Scatter(
            x=np.concatenate([[x1lo], x_band, [x1hi]]),
            y=np.concatenate([[0], y_band, [0]]),
            fill="toself",
            fillcolor=f"rgba({int(color[1:3],16)},{int(color[3:5],16)},{int(color[5:7],16)},0.12)",
            line=dict(width=0), mode="lines",
            visible=visible, showlegend=False,
            hoverinfo="skip",
        ), row=row, col=rcol)

        # 5. Scatter placeholder (dummy) — para mantener N_PER=5 fijo
        fig.add_trace(go.Scatter(
            x=[], y=[], visible=visible, showlegend=False, hoverinfo="skip",
        ), row=row, col=rcol)

        # Anotación de stats para este panel en este período
        xref = f"x{'' if j==0 else j+1}"
        yref = f"y{'' if j==0 else j+1}"
        x_pos = float(np.nanpercentile(d["arr"], 98)) if len(d["arr"]) else 0
        stats_ann.append(dict(
            xref=xref, yref=yref,
            x=x_pos, y=y_max * 0.97,
            xanchor="right", yanchor="top",
            text=(f"<b>μ</b> = {mu:,.4g} {unit}<br>"
                  f"<b>σ</b> = {sigma:,.4g} {unit}"),
            showarrow=False,
            font=dict(size=9, color=C["dim"]),
            bgcolor="rgba(0,0,0,0)",
        ))

    all_stats_annotations.append(stats_ann)

# ── Subplot title annotations (base, sin stats) ───────────────────────────────
# Plotly pone los subplot_titles en layout.annotations.
# Las anotaciones de stats las agregamos después.
fig.update_layout(
    paper_bgcolor=C["bg"],
    plot_bgcolor=C["grid"],
    font=dict(color=C["text"], size=10),
    height=900,
    margin=dict(l=50, r=20, t=60, b=60),
    showlegend=False,
    hovermode="closest",
)
# Ejes de todos los subplots
for i in range(1, N_PANELS + 1):
    axis_key = "" if i == 1 else str(i)
    fig.update_layout(**{
        f"xaxis{axis_key}": dict(gridcolor=C["border"], zerolinecolor=C["border"],
                                  tickfont=dict(size=8)),
        f"yaxis{axis_key}": dict(gridcolor=C["border"], zerolinecolor=C["border"],
                                  showticklabels=False, title=""),
    })
for ann in fig.layout.annotations:
    ann.font.color = C["btc2"]
    ann.font.size  = 11

# ── Botones de período ────────────────────────────────────────────────────────
buttons = []
for pi, period in enumerate(PERIODS):
    vis = [False] * TOTAL_TRACES
    for j in range(N_PANELS):
        for idx in traces_for(pi, j):
            if idx < TOTAL_TRACES:
                vis[idx] = True

    # Construir lista completa de annotations: subplot titles + stats del período
    base_anns   = [ann.to_plotly_json() for ann in fig.layout.annotations]
    period_anns = base_anns + all_stats_annotations[pi]

    buttons.append(dict(
        label=period["label"],
        method="update",
        args=[
            {"visible": vis},
            {"annotations": period_anns,
             "title.text": (
                 f"<span style='color:{period['color']};font-size:14px'>"
                 f"BTC Anatomy — {period['label']}</span>"
             )},
        ],
    ))

# Inicializar con anotaciones del período 0
fig.update_layout(
    title=dict(
        text=(f"<span style='color:{C['btc']};font-size:14px'>"
              f"BTC Anatomy — Histórico completo (2021-2026)</span>"),
        x=0.5, xanchor="center",
        font=dict(size=14, color=C["btc"]),
    ),
    updatemenus=[dict(
        type="buttons",
        direction="right",
        x=0.5, xanchor="center",
        y=1.0, yanchor="bottom",
        showactive=True,
        bgcolor=C["panel"],
        bordercolor=C["border"],
        font=dict(color=C["text"], size=11),
        buttons=buttons,
        active=0,
        pad=dict(r=6, l=6, t=4, b=4),
    )],
    annotations=[ann.to_plotly_json() for ann in fig.layout.annotations] + all_stats_annotations[0],
)

# ── Tabla de estadísticas globales (HTML) ──────────────────────────────────────
print("Calculando tabla de estadísticas globales...")
rows_html = ""
for col, label, unit, _ in PANELS:
    arr = df[col].dropna().values
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        continue
    mu   = np.mean(arr)
    sig  = np.std(arr)
    mn   = np.min(arr)
    p25  = np.percentile(arr, 25)
    med  = np.median(arr)
    p75  = np.percentile(arr, 75)
    mx   = np.max(arr)
    sk   = sp_skew(arr)
    ku   = sp_kurt(arr)

    def fmt(v):
        if abs(v) >= 1e6:  return f"{v/1e6:.2f}M"
        if abs(v) >= 1e3:  return f"{v:,.0f}"
        if abs(v) >= 10:   return f"{v:.2f}"
        if abs(v) >= 0.1:  return f"{v:.4f}"
        return f"{v:.6f}"

    sk_color = C["green"] if sk > 0.2 else (C["red"] if sk < -0.2 else C["dim"])
    rows_html += f"""
    <tr>
      <td class="vname">{label}</td>
      <td class="unit">{unit}</td>
      <td class="stat">{fmt(mu)}</td>
      <td class="stat sig">{fmt(sig)}</td>
      <td class="stat dim">{fmt(mn)}</td>
      <td class="stat dim">{fmt(p25)}</td>
      <td class="stat">{fmt(med)}</td>
      <td class="stat dim">{fmt(p75)}</td>
      <td class="stat dim">{fmt(mx)}</td>
      <td class="stat" style="color:{sk_color}">{sk:+.3f}</td>
      <td class="stat dim">{ku:+.3f}</td>
    </tr>"""

# ── Exportar HTML ─────────────────────────────────────────────────────────────
print("Exportando HTML...")
html_price  = fig_price.to_html(include_plotlyjs="cdn", full_html=False, div_id="fig_price")
html_distrib = fig.to_html(include_plotlyjs=False, full_html=False, div_id="fig_distrib")

page = f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8">
  <title>BTC Anatomy 2021-2026</title>
  <style>
    *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
    :root {{
      --bg:     {C['bg']};
      --panel:  {C['panel']};
      --border: {C['border']};
      --btc:    {C['btc']};
      --btc2:   {C['btc2']};
      --text:   {C['text']};
      --dim:    {C['dim']};
      --green:  {C['green']};
      --red:    {C['red']};
    }}
    body {{
      background: var(--bg);
      color: var(--text);
      font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
      font-size: 13px;
      line-height: 1.5;
      padding: 0;
    }}

    /* ── Header ── */
    .hero {{
      background: linear-gradient(135deg, #0b0d15 0%, #0f1120 50%, #0b0d15 100%);
      border-bottom: 1px solid var(--border);
      padding: 28px 40px 20px;
      display: flex;
      align-items: flex-end;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 16px;
    }}
    .hero-left h1 {{
      font-size: 2.2rem;
      font-weight: 800;
      letter-spacing: -0.5px;
    }}
    .hero-left h1 .btc {{ color: var(--btc); }}
    .hero-left p {{
      color: var(--dim);
      font-size: 0.82rem;
      margin-top: 4px;
    }}
    .hero-badges {{
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      align-items: flex-end;
    }}
    .badge {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 6px 12px;
      font-size: 0.78rem;
      color: var(--btc2);
    }}
    .badge span {{ color: var(--text); font-weight: 600; display: block; font-size: 1rem; }}

    /* ── Sections ── */
    .section {{
      padding: 24px 32px;
      border-bottom: 1px solid var(--border);
    }}
    .section-title {{
      font-size: 0.7rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 2px;
      color: var(--dim);
      margin-bottom: 14px;
    }}
    .section-title::before {{
      content: "";
      display: inline-block;
      width: 3px;
      height: 12px;
      background: var(--btc);
      border-radius: 2px;
      margin-right: 8px;
      vertical-align: middle;
    }}

    /* ── Stats table ── */
    .tbl-wrap {{ overflow-x: auto; }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.8rem;
      font-variant-numeric: tabular-nums;
    }}
    thead th {{
      padding: 8px 12px;
      text-align: right;
      font-weight: 600;
      font-size: 0.7rem;
      text-transform: uppercase;
      letter-spacing: 1px;
      color: var(--dim);
      border-bottom: 1px solid var(--border);
    }}
    thead th:first-child, thead th:nth-child(2) {{ text-align: left; }}
    tbody tr {{ transition: background 0.15s; }}
    tbody tr:hover {{ background: var(--panel); }}
    tbody td {{ padding: 7px 12px; border-bottom: 1px solid rgba(255,255,255,0.03); }}
    td.vname {{ font-weight: 600; color: var(--btc2); white-space: nowrap; }}
    td.unit  {{ color: var(--dim); font-size: 0.72rem; }}
    td.stat  {{ text-align: right; color: var(--text); }}
    td.sig   {{ color: var(--btc); font-weight: 600; }}
    td.dim   {{ color: var(--dim); }}

    /* ── Chart containers ── */
    .chart-box {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
    }}

    /* ── Footer ── */
    footer {{
      text-align: center;
      padding: 16px;
      color: var(--dim);
      font-size: 0.72rem;
      border-top: 1px solid var(--border);
    }}
  </style>
</head>
<body>

<!-- ── Hero ── -->
<div class="hero">
  <div class="hero-left">
    <h1><span class="btc">₿</span> BTC Anatomy</h1>
    <p>BTCUSDT  ·  Velas de 1 hora  ·  Binance  ·  Enero 2021 – Abril 2026</p>
  </div>
  <div class="hero-badges">
    <div class="badge">Barras totales<span>46,570</span></div>
    <div class="badge">Período<span>~5.3 años</span></div>
    <div class="badge">Resolución<span>1 hora</span></div>
    <div class="badge">Variables<span>12</span></div>
  </div>
</div>

<!-- ── Precio ── -->
<div class="section">
  <p class="section-title">Señal vital — Precio, Volatilidad y Volumen</p>
  <div class="chart-box">
    {html_price}
  </div>
</div>

<!-- ── Tabla de estadísticas ── -->
<div class="section">
  <p class="section-title">Estadísticas descriptivas — Historial completo</p>
  <div class="tbl-wrap">
    <table>
      <thead>
        <tr>
          <th>Variable</th>
          <th>Unidad</th>
          <th>Media (μ)</th>
          <th>Desv. Est. (σ)</th>
          <th>Mínimo</th>
          <th>P25</th>
          <th>Mediana</th>
          <th>P75</th>
          <th>Máximo</th>
          <th>Asimetría</th>
          <th>Curtosis exc.</th>
        </tr>
      </thead>
      <tbody>
        {rows_html}
      </tbody>
    </table>
  </div>
</div>

<!-- ── Distribuciones ── -->
<div class="section">
  <p class="section-title">Distribuciones por régimen de mercado — usa los botones para cambiar período</p>
  <div class="chart-box">
    {html_distrib}
  </div>
</div>

<footer>
  BTCUSDT 1h · Fuente: Binance Vision · Generado {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}
</footer>

</body>
</html>"""

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(page, encoding="utf-8")
print(f"\n✓  Dashboard guardado en: {OUT}")
print(f"   Tamaño: {OUT.stat().st_size / 1024:.0f} KB")
print(f"   Abrir: file://{OUT}")
