"""
app.py — Selector de Proveedor Óptimo con Red Vial Real (OSMnx + Monte Carlo)
==============================================================================
Ejecutar localmente:
    pip install -r requirements.txt
    streamlit run app.py

Desplegar en Streamlit Cloud:
    1. Subir app.py y requirements.txt a un repositorio GitHub público
    2. Ir a share.streamlit.io → New app → seleccionar repo
    3. Main file path: app.py → Deploy

ADVERTENCIA DE TIEMPO:
    La descarga de la red vial de Bogotá toma 30-90 seg la primera vez.
    Streamlit la cachea en memoria para la sesión activa.
    En Streamlit Cloud, el cache se pierde si la app hiberna (sin actividad).

MODELO:
    Tiempo total = T_ruta(hora) + T_preparacion + T_carga_descarga
    Cada componente ~ Normal(media, sigma), truncado en 0.
    Monte Carlo combina las 3 fuentes (suma de distribuciones truncadas no tiene
    solución analítica cerrada simple).
    Decisión: score compuesto = 0.40*media + 0.35*P90 + 0.25*P(exceder_critico)
"""

import streamlit as st
import osmnx as ox
import networkx as nx
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import folium
from streamlit_folium import st_folium
from math import inf

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN STREAMLIT
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Ruta Óptima de Medicamentos",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# ESTILOS
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&display=swap');
  html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
  .main-title {
    font-family: 'DM Serif Display', serif;
    font-size: 2.2rem; color: #1a1a2e;
    margin-bottom: 0.2rem;
  }
  .sub-title { font-size: 0.95rem; color: #666; margin-bottom: 1.5rem; }
  .metric-card {
    background: #f8f9ff; border: 1px solid #e0e4f0;
    border-radius: 10px; padding: 1rem 1.2rem; margin-bottom: 0.8rem;
  }
  .metric-label { font-size: 0.72rem; color: #888; text-transform: uppercase;
    letter-spacing: 0.07em; margin-bottom: 0.2rem; }
  .metric-value { font-size: 1.7rem; font-weight: 600; color: #1a1a2e; }
  .metric-unit { font-size: 0.8rem; color: #888; margin-left: 0.2rem; }
  .winner-box {
    border-radius: 12px; padding: 1.2rem 1.6rem;
    border: 2px solid; margin: 1.2rem 0;
  }
  .green { background: #f0fdf4; border-color: #22c55e; }
  .yellow { background: #fffbeb; border-color: #f59e0b; }
  .warning-box {
    background: #fffbeb; border: 1px solid #f59e0b;
    border-radius: 8px; padding: 0.7rem 1rem;
    font-size: 0.83rem; color: #92400e; margin: 0.7rem 0;
  }
  .section-hdr {
    font-family: 'DM Serif Display', serif;
    font-size: 1.35rem; color: #1a1a2e;
    border-bottom: 2px solid #e5e7eb;
    padding-bottom: 0.4rem; margin: 1.8rem 0 1rem;
  }
  .cache-info {
    font-size: 0.78rem; color: #aaa;
    text-align: right; margin-top: -0.5rem; margin-bottom: 1rem;
  }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTES DEL MODELO
# ─────────────────────────────────────────────────────────────────────────────

VELOCIDADES = {
    "motorway": 60, "motorway_link": 50,
    "trunk": 50,    "trunk_link": 45,
    "primary": 40,  "primary_link": 35,
    "secondary": 30, "secondary_link": 25,
    "tertiary": 25, "tertiary_link": 20,
    "residential": 20,
    "living_street": 10,
    "unclassified": 20,
    "default": 25,
}

def factor_trafico(hora: int) -> float:
    if 7 <= hora <= 9:   return 1.5
    elif 17 <= hora <= 19: return 1.6
    elif 10 <= hora <= 16: return 1.2
    else:                  return 0.9


# ─────────────────────────────────────────────────────────────────────────────
# CARGA DE RED (CACHEADA)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(ttl=3600, show_spinner=False)
def cargar_red_bogota():
    """
    Descarga red vial de Bogotá desde OSM. Cacheada 1 hora.
    Primera carga: 30-90 segundos, ~400-600 MB RAM.
    """
    G = ox.graph_from_place("Bogotá, Colombia", network_type="drive")
    return _asignar_velocidades(G)


@st.cache_resource(ttl=3600, show_spinner=False)
def cargar_red_bbox(norte, sur, este, oeste):
    """Red de zona reducida. Usar si la ciudad completa excede la RAM."""
    G = ox.graph_from_bbox(norte, sur, este, oeste, network_type="drive")
    return _asignar_velocidades(G)


def _asignar_velocidades(G):
    for u, v, k, data in G.edges(data=True, keys=True):
        tipo = data.get("highway", "default")
        if isinstance(tipo, list):
            tipo = tipo[0]
        vel = VELOCIDADES.get(tipo, VELOCIDADES["default"])
        longitud = data.get("length", 50)
        G[u][v][k]["speed_kmh"] = vel
        G[u][v][k]["travel_time_base"] = (longitud / 1000) / vel * 3600
    return G


def aplicar_trafico(G, hora: int):
    """Copia del grafo con tiempos ajustados por tráfico. No modifica el cacheado."""
    ft = factor_trafico(hora)
    G2 = G.copy()
    for u, v, k, data in G2.edges(data=True, keys=True):
        G2[u][v][k]["travel_time"] = data.get("travel_time_base", 60) * ft
    return G2


# ─────────────────────────────────────────────────────────────────────────────
# RUTAS DIJKSTRA
# ─────────────────────────────────────────────────────────────────────────────

def calcular_ruta(G, lat_o, lon_o, lat_d, lon_d):
    """
    Ruta más corta en tiempo con Dijkstra.
    Retorna (nodos, tiempo_min, distancia_km).
    """
    n_o = ox.nearest_nodes(G, lon_o, lat_o)
    n_d = ox.nearest_nodes(G, lon_d, lat_d)
    if n_o == n_d:
        raise ValueError("Origen y destino caen en el mismo nodo de la red.")
    try:
        nodos = nx.shortest_path(G, n_o, n_d, weight="travel_time")
    except nx.NetworkXNoPath:
        raise ValueError("No existe ruta entre los puntos. Verifica que las coordenadas estén dentro del área cargada.")

    tiempo_s, dist_m = 0.0, 0.0
    for i in range(len(nodos) - 1):
        u, v = nodos[i], nodos[i + 1]
        mejor = min(G[u][v].values(), key=lambda d: d.get("travel_time", inf))
        tiempo_s += mejor.get("travel_time", 60)
        dist_m   += mejor.get("length", 0)

    return nodos, tiempo_s / 60, dist_m / 1000


def coords_ruta(G, nodos):
    return [(G.nodes[n]["y"], G.nodes[n]["x"]) for n in nodos]


# ─────────────────────────────────────────────────────────────────────────────
# MONTE CARLO
# ─────────────────────────────────────────────────────────────────────────────

def monte_carlo(t_ruta, std_ruta, std_prep=3.0, std_carga=1.5, n=5000, seed=42):
    """
    3 fuentes de variabilidad independientes:
      T_total = T_ruta + T_preparacion + T_carga_descarga
    La suma de normales truncadas en 0 no tiene forma cerrada → MC justificado.
    """
    rng = np.random.default_rng(seed)
    tr = np.maximum(rng.normal(t_ruta, std_ruta, n),   1.0)
    tp = np.maximum(rng.normal(5.0,    std_prep,  n),  0.5)
    tc = np.maximum(rng.normal(3.0,    std_carga,  n), 0.5)
    return tr + tp + tc


def metricas(sim, t_crit):
    return {
        "media":        float(np.mean(sim)),
        "std":          float(np.std(sim)),
        "p10":          float(np.percentile(sim, 10)),
        "mediana":      float(np.percentile(sim, 50)),
        "p90":          float(np.percentile(sim, 90)),
        "min":          float(np.min(sim)),
        "max":          float(np.max(sim)),
        "prob_exceder": float(np.mean(sim > t_crit) * 100),
    }


def elegir_ganador(ma, mb):
    """Score compuesto ponderado. Empate si diferencia < 3%."""
    sa = 0.40 * ma["media"] + 0.35 * ma["p90"] + 0.25 * ma["prob_exceder"]
    sb = 0.40 * mb["media"] + 0.35 * mb["p90"] + 0.25 * mb["prob_exceder"]
    diff = abs(sa - sb) / max(sa, sb) * 100
    if diff < 3: return "empate"
    return "A" if sa < sb else "B"


# ─────────────────────────────────────────────────────────────────────────────
# VISUALIZACIONES
# ─────────────────────────────────────────────────────────────────────────────

def mapa_folium(farm_lat, farm_lon, coords_a, coords_b, a_lat, a_lon, b_lat, b_lon):
    m = folium.Map(location=[farm_lat, farm_lon], zoom_start=12, tiles="CartoDB positron")
    if coords_a:
        folium.PolyLine(coords_a, color="#4f46e5", weight=4, opacity=0.85, tooltip="Ruta A").add_to(m)
    if coords_b:
        folium.PolyLine(coords_b, color="#f59e0b", weight=4, opacity=0.85, tooltip="Ruta B").add_to(m)
    folium.Marker([farm_lat, farm_lon], popup="Farmacia",
                  icon=folium.Icon(color="green", icon="plus-sign")).add_to(m)
    folium.Marker([a_lat, a_lon], popup="Proveedor A",
                  icon=folium.Icon(color="blue")).add_to(m)
    folium.Marker([b_lat, b_lon], popup="Proveedor B",
                  icon=folium.Icon(color="orange")).add_to(m)
    return m


def fig_histogramas(sim_a, sim_b, t_crit, ma, mb):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)
    fig.patch.set_facecolor("#f8f9ff")
    for ax, sim, color, nombre, m in [
        (axes[0], sim_a, "#4f46e5", "Proveedor A", ma),
        (axes[1], sim_b, "#f59e0b", "Proveedor B", mb),
    ]:
        ax.set_facecolor("#ffffff")
        ax.hist(sim, bins=60, color=color, alpha=0.75, edgecolor="white", linewidth=0.3)
        ax.axvline(t_crit,    color="#ef4444", ls="--", lw=1.8, label=f"Crítico: {t_crit} min")
        ax.axvline(m["media"], color=color,    ls=":",  lw=2.0, label=f"Media: {m['media']:.1f}")
        ax.axvline(m["p90"],   color="#1e1b4b",ls="-.", lw=1.5, label=f"P90: {m['p90']:.1f}")
        ax.set_title(nombre, fontsize=13, fontweight="bold")
        ax.set_xlabel("Tiempo de entrega (min)")
        ax.set_ylabel("Frecuencia")
        ax.legend(fontsize=8)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3, ls="--")
    plt.tight_layout(pad=2)
    return fig


def fig_cdf(sim_a, sim_b, t_crit):
    fig, ax = plt.subplots(figsize=(10, 4))
    fig.patch.set_facecolor("#f8f9ff")
    ax.set_facecolor("#ffffff")
    for sim, color, lbl in [(sim_a, "#4f46e5", "Proveedor A"), (sim_b, "#f59e0b", "Proveedor B")]:
        xs = np.sort(sim)
        ys = np.arange(1, len(xs)+1) / len(xs) * 100
        ax.plot(xs, ys, color=color, lw=2.5, label=lbl)
    ax.axvline(t_crit, color="#ef4444", ls="--", lw=1.8, label=f"Crítico: {t_crit} min")
    ax.axhline(90, color="#94a3b8", ls=":", lw=1.2, label="P90")
    ax.set_xlabel("Tiempo de entrega (minutos)")
    ax.set_ylabel("Probabilidad acumulada (%)")
    ax.set_title("Función de Distribución Acumulada (CDF)", fontweight="bold")
    ax.set_ylim(0, 100)
    ax.legend()
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(alpha=0.25, ls="--")
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# INTERFAZ
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<div>
  <div class="main-title">💊 Ruta Óptima de Medicamentos</div>
  <div class="sub-title">Red vial real (OSMnx · Bogotá) · Dijkstra · Simulación Monte Carlo · Sin APIs de pago</div>
</div>""", unsafe_allow_html=True)

st.markdown("""
<div class="warning-box">
  ⏳ <strong>Primera carga:</strong> La red vial de Bogotá tarda 30-90 seg.
  Se guarda en caché automáticamente para el resto de la sesión.
</div>""", unsafe_allow_html=True)

# ── SIDEBAR ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Parámetros")

    st.markdown("### 🏥 Farmacia (Bogotá)")
    farm_lat = st.number_input("Latitud",  value=4.6097, format="%.4f", key="fl")
    farm_lon = st.number_input("Longitud", value=-74.0817, format="%.4f", key="fo")

    st.markdown("---")
    st.markdown("### 🏭 Proveedor A")
    a_lat = st.number_input("Latitud",  value=4.6350, format="%.4f", key="al")
    a_lon = st.number_input("Longitud", value=-74.1050, format="%.4f", key="ao")
    std_a = st.slider("Variabilidad σ (min)", 1, 30, 6, key="sa",
                      help="Desviación estándar del tiempo de ruta")

    st.markdown("---")
    st.markdown("### 🏭 Proveedor B")
    b_lat = st.number_input("Latitud",  value=4.5800, format="%.4f", key="bl")
    b_lon = st.number_input("Longitud", value=-74.0600, format="%.4f", key="bo")
    std_b = st.slider("Variabilidad σ (min)", 1, 30, 14, key="sb",
                      help="Desviación estándar del tiempo de ruta")

    st.markdown("---")
    st.markdown("### ⏰ Condiciones")
    hora = st.slider("Hora del día", 0, 23, 8, format="%dh")
    ft_val = factor_trafico(hora)
    labels_ft = {1.5: "🔴 Pico mañana (×1.5)", 1.6: "🔴 Pico tarde (×1.6)",
                 1.2: "🟡 Intermedia (×1.2)",  0.9: "🟢 Fuera de pico (×0.9)"}
    st.info(labels_ft.get(ft_val, f"Factor: ×{ft_val}"))
    t_critico = st.slider("⏱️ Tiempo crítico (min)", 10, 180, 60)

    st.markdown("---")
    st.markdown("### 🔬 Simulación")
    n_iter   = st.select_slider("Iteraciones MC", options=[1000,2000,5000,10000], value=5000)
    std_prep  = st.slider("σ preparación pedido (min)", 0, 15, 3)
    std_carga = st.slider("σ carga/descarga (min)", 0, 10, 2)

    st.markdown("---")
    usar_bbox = st.checkbox(
        "Zona reducida (más rápido)",
        value=False,
        help="Solo descarga el área alrededor de las coordenadas. "
             "Recomendado si la RAM de Streamlit Cloud es insuficiente."
    )
    ejecutar = st.button("▶ Ejecutar simulación", use_container_width=True)


# ── LÓGICA PRINCIPAL ─────────────────────────────────────────────────────────
if ejecutar:

    # 1. Red vial
    with st.spinner("📡 Cargando red vial desde OpenStreetMap…"):
        try:
            if usar_bbox:
                lats = [farm_lat, a_lat, b_lat]; lons = [farm_lon, a_lon, b_lon]
                mg = 0.03
                G_base = cargar_red_bbox(max(lats)+mg, min(lats)-mg,
                                         max(lons)+mg, min(lons)-mg)
            else:
                G_base = cargar_red_bogota()
        except Exception as e:
            st.error(f"❌ Error al cargar red: {e}\nIntenta activar 'Zona reducida'.")
            st.stop()

    # 2. Aplicar tráfico
    G = aplicar_trafico(G_base, hora)

    # 3. Rutas Dijkstra
    with st.spinner("🔍 Calculando rutas con Dijkstra…"):
        errores = []
        try:
            nodos_a, t_ruta_a, dist_a = calcular_ruta(G, farm_lat, farm_lon, a_lat, a_lon)
            crds_a = coords_ruta(G, nodos_a)
        except ValueError as e:
            errores.append(f"Proveedor A: {e}"); t_ruta_a = dist_a = 0; crds_a = []; nodos_a = []

        try:
            nodos_b, t_ruta_b, dist_b = calcular_ruta(G, farm_lat, farm_lon, b_lat, b_lon)
            crds_b = coords_ruta(G, nodos_b)
        except ValueError as e:
            errores.append(f"Proveedor B: {e}"); t_ruta_b = dist_b = 0; crds_b = []; nodos_b = []

        for err in errores: st.warning(f"⚠️ {err}")
        if len(errores) == 2:
            st.error("No se pudo calcular ninguna ruta. Verifica las coordenadas.")
            st.stop()

    # 4. Monte Carlo
    with st.spinner("🎲 Simulación Monte Carlo…"):
        sim_a = monte_carlo(t_ruta_a, std_a, std_prep, std_carga, n_iter, seed=42)
        sim_b = monte_carlo(t_ruta_b, std_b, std_prep, std_carga, n_iter, seed=123)

    ma = metricas(sim_a, t_critico)
    mb = metricas(sim_b, t_critico)
    ganador = elegir_ganador(ma, mb)

    # ── KPIs ─────────────────────────────────────────────────────────────────
    st.markdown('<div class="section-hdr">📍 Parámetros del escenario</div>', unsafe_allow_html=True)
    c1,c2,c3,c4 = st.columns(4)
    for col, lbl, val, unit in [
        (c1, "Distancia Proveedor A", f"{dist_a:.2f}", "km"),
        (c2, "Distancia Proveedor B", f"{dist_b:.2f}", "km"),
        (c3, "Factor de tráfico",     f"×{ft_val}",    ""),
        (c4, "Iteraciones MC",        f"{n_iter:,}",   ""),
    ]:
        col.markdown(f"""<div class="metric-card">
          <div class="metric-label">{lbl}</div>
          <div class="metric-value">{val}<span class="metric-unit">{unit}</span></div>
        </div>""", unsafe_allow_html=True)

    c5,c6 = st.columns(2)
    c5.markdown(f"""<div class="metric-card">
      <div class="metric-label">⏱ Tiempo Dijkstra — Proveedor A</div>
      <div class="metric-value">{t_ruta_a:.1f}<span class="metric-unit">min</span></div>
    </div>""", unsafe_allow_html=True)
    c6.markdown(f"""<div class="metric-card">
      <div class="metric-label">⏱ Tiempo Dijkstra — Proveedor B</div>
      <div class="metric-value">{t_ruta_b:.1f}<span class="metric-unit">min</span></div>
    </div>""", unsafe_allow_html=True)

    # ── RECOMENDACIÓN ─────────────────────────────────────────────────────────
    st.markdown('<div class="section-hdr">🏆 Recomendación</div>', unsafe_allow_html=True)
    if ganador in ("A","B"):
        gm = ma if ganador=="A" else mb
        pm = mb if ganador=="A" else ma
        st.markdown(f"""<div class="winner-box green">
          <strong>✅ Proveedor {ganador} es la mejor opción</strong><br>
          <span style="color:#555;font-size:0.9rem;">
            Media: {gm['media']:.1f} vs {pm['media']:.1f} min ·
            P90: {gm['p90']:.1f} vs {pm['p90']:.1f} min ·
            Riesgo &gt;{t_critico} min: {gm['prob_exceder']:.1f}% vs {pm['prob_exceder']:.1f}%
          </span>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""<div class="winner-box yellow">
          <strong>⚖️ Empate técnico — diferencia &lt; 3%</strong><br>
          <span style="color:#666;font-size:0.9rem;">
            Considera: precio, historial de cumplimiento, condiciones de pago.
          </span>
        </div>""", unsafe_allow_html=True)

    if ma["prob_exceder"] > 40 and mb["prob_exceder"] > 40:
        st.markdown(f"""<div class="warning-box">
          ⚠️ <strong>Alerta:</strong> Ambos proveedores superan 40% de probabilidad
          de exceder el tiempo crítico ({t_critico} min).
          Considera un proveedor alternativo más cercano.
        </div>""", unsafe_allow_html=True)

    # ── TABLA ─────────────────────────────────────────────────────────────────
    st.markdown('<div class="section-hdr">📊 Tabla comparativa</div>', unsafe_allow_html=True)

    df = pd.DataFrame({
        "Métrica": [
            "T. ruta Dijkstra (min)", "T. promedio simulado (min)",
            "Desviación estándar (min)", "Percentil 10 (min)",
            "Mediana P50 (min)", "Percentil 90 (min)",
            "Tiempo mínimo (min)", "Tiempo máximo (min)",
            f"P(exceder {t_critico} min) %",
        ],
        "Proveedor A": [
            f"{t_ruta_a:.1f}", f"{ma['media']:.1f}", f"{ma['std']:.1f}",
            f"{ma['p10']:.1f}", f"{ma['mediana']:.1f}", f"{ma['p90']:.1f}",
            f"{ma['min']:.1f}", f"{ma['max']:.1f}", f"{ma['prob_exceder']:.1f}%",
        ],
        "Proveedor B": [
            f"{t_ruta_b:.1f}", f"{mb['media']:.1f}", f"{mb['std']:.1f}",
            f"{mb['p10']:.1f}", f"{mb['mediana']:.1f}", f"{mb['p90']:.1f}",
            f"{mb['min']:.1f}", f"{mb['max']:.1f}", f"{mb['prob_exceder']:.1f}%",
        ],
    })

    def color_tabla(row):
        styles = ["", "", ""]
        try:
            va = float(row["Proveedor A"].replace("%",""))
            vb = float(row["Proveedor B"].replace("%",""))
            if va < vb:
                styles[1] = "background-color:#dcfce7;font-weight:600;color:#166534"
                styles[2] = "background-color:#fef2f2;color:#991b1b"
            elif vb < va:
                styles[2] = "background-color:#dcfce7;font-weight:600;color:#166534"
                styles[1] = "background-color:#fef2f2;color:#991b1b"
        except ValueError: pass
        return styles

    st.dataframe(df.style.apply(color_tabla, axis=1), hide_index=True, use_container_width=True)

    # ── VISUALIZACIONES ───────────────────────────────────────────────────────
    st.markdown('<div class="section-hdr">📈 Visualizaciones</div>', unsafe_allow_html=True)

    tab_hist, tab_cdf, tab_mapa = st.tabs(["Histogramas", "CDF acumulada", "Mapa de rutas"])

    with tab_hist:
        st.pyplot(fig_histogramas(sim_a, sim_b, t_critico, ma, mb), use_container_width=True)
        st.caption("Distribución de tiempos simulados. Línea roja = tiempo crítico.")

    with tab_cdf:
        st.pyplot(fig_cdf(sim_a, sim_b, t_critico), use_container_width=True)
        st.caption("Curva más a la izquierda = proveedor más rápido y confiable.")

    with tab_mapa:
        if crds_a or crds_b:
            m = mapa_folium(farm_lat, farm_lon, crds_a, crds_b, a_lat, a_lon, b_lat, b_lon)
            st_folium(m, width=None, height=500, returned_objects=[])
            st.caption("🟣 Ruta A (azul) · 🟡 Ruta B (naranja) · Rutas viales reales de OSM con Dijkstra.")
        else:
            st.warning("No se calcularon rutas para mostrar.")

    # ── METODOLOGÍA ───────────────────────────────────────────────────────────
    with st.expander("📖 Metodología del modelo"):
        st.markdown(f"""
**Red vial:** OSMnx desde OpenStreetMap. Grafo dirigido.
~{G.number_of_nodes():,} nodos · ~{G.number_of_edges():,} aristas.

**Velocidades:** motorway 60 · trunk 50 · primary 40 · secondary 30 · tertiary 25 · residential 20 km/h.

**Factor de tráfico aplicado:** ×{ft_val} (hora {hora}:00).
Franjas: 7-9h → ×1.5 · 17-19h → ×1.6 · 10-16h → ×1.2 · resto → ×0.9.

**Dijkstra:** `networkx.shortest_path(weight="travel_time")`.

**Monte Carlo:** {n_iter:,} iteraciones.
T_total = T_ruta + T_preparación + T_carga  
Cada componente ~ Normal truncada en 0.
σ_ruta: {std_a} min (A) / {std_b} min (B) · σ_prep: {std_prep} · σ_carga: {std_carga} min.

**Criterio:** Score = 0.40·media + 0.35·P90 + 0.25·P(>{t_critico}). Empate si diff < 3%.

**Limitaciones:** Velocidades teóricas, no medidas. No modela semáforos ni incidentes puntuales.
        """)

    st.markdown("""<div style="font-size:0.75rem;color:#aaa;text-align:center;padding:1rem 0;">
      OSMnx · NetworkX (Dijkstra) · Monte Carlo · Folium · Streamlit · Sin APIs de pago
    </div>""", unsafe_allow_html=True)

else:
    st.markdown("""
    <div style="background:#f8f9ff;border:2px dashed #c7d2fe;border-radius:14px;
      padding:3rem;text-align:center;margin-top:2rem;">
      <div style="font-size:3rem;margin-bottom:1rem;">🗺️</div>
      <div style="font-family:'DM Serif Display',serif;font-size:1.5rem;color:#1a1a2e;margin-bottom:0.8rem;">
        Configura los parámetros y ejecuta la simulación
      </div>
      <div style="color:#666;font-size:0.9rem;max-width:520px;margin:0 auto;line-height:1.8;">
        Ingresa coordenadas en el panel izquierdo y presiona
        <strong>▶ Ejecutar simulación</strong>.<br>
        Primera ejecución: descarga la red vial de Bogotá desde OSM (30-90 seg).
      </div>
      <div style="margin-top:1.5rem;color:#6366f1;font-size:0.82rem;">
        Red vial OSMnx · Dijkstra · Monte Carlo · Folium · Sin APIs de pago
      </div>
    </div>""", unsafe_allow_html=True)
