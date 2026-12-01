import datetime as dt
import textwrap

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st

# ---------- Configuración ----------
st.set_page_config(page_title="Asteroides cercanos a la Tierra", layout="wide")

URL = "https://api.nasa.gov/neo/rest/v1/feed"
VENTANAS = 8  # cada ventana = 7 días (límite de la API)

GRIS, AZUL = "#B9C3D1", "#1C4C9A"
ORDEN_TAM = ["Pequeño (<50 m)", "Mediano (50-140 m)", "Grande (140-500 m)", "Muy grande (>500 m)"]


def titulo_alt(texto):
    return alt.TitleParams(textwrap.wrap(texto, 48), fontSize=13, anchor="start", limit=2000)


class ErrorAPI(Exception):
    pass


# ---------- Datos ----------
@st.cache_data(ttl=3600, show_spinner="Consultando la API de la NASA...")
def descargar(token: str, fin: str) -> pd.DataFrame:
    fin_d = dt.date.fromisoformat(fin)
    filas = []
    for i in range(VENTANAS):
        f_fin = fin_d - dt.timedelta(days=7 * i)
        f_ini = f_fin - dt.timedelta(days=6)
        try:
            r = requests.get(
                URL,
                params={"start_date": f_ini.isoformat(), "end_date": f_fin.isoformat(), "api_key": token},
                timeout=20,
            )
        except requests.RequestException:
            raise ErrorAPI("No se pudo conectar con la API de la NASA. Revisa tu conexión o intenta más tarde.")
        if r.status_code in (401, 403):
            raise ErrorAPI("La API rechazó el token (inválido o revocado). Revisa el valor en Secrets.")
        if r.status_code == 429:
            raise ErrorAPI("Se agotó el límite de peticiones de la API. Espera un rato e intenta de nuevo.")
        if r.status_code != 200:
            raise ErrorAPI(f"La API respondió con error {r.status_code}.")
        try:
            datos = r.json()["near_earth_objects"]
        except (ValueError, KeyError):
            raise ErrorAPI("La API devolvió una respuesta con formato inesperado.")
        for fecha, objetos in datos.items():
            for o in objetos:
                try:
                    ap = o["close_approach_data"][0]
                    filas.append(
                        {
                            "fecha": fecha,
                            "nombre": o["name"],
                            "diametro_m": (
                                o["estimated_diameter"]["meters"]["estimated_diameter_min"]
                                + o["estimated_diameter"]["meters"]["estimated_diameter_max"]
                            )
                            / 2,
                            "velocidad_kms": float(ap["relative_velocity"]["kilometers_per_second"]),
                            "distancia_lunar": float(ap["miss_distance"]["lunar"]),
                            "peligroso": bool(o["is_potentially_hazardous_asteroid"]),
                        }
                    )
                except (KeyError, IndexError, TypeError, ValueError):
                    continue  # registro incompleto: se descarta

    df = pd.DataFrame(filas)
    if df.empty:
        return df
    df["fecha"] = pd.to_datetime(df["fecha"])
    df = df.dropna().drop_duplicates(subset=["nombre", "fecha"])
    df["tamano"] = pd.cut(
        df["diametro_m"],
        bins=[0, 50, 140, 500, np.inf],
        labels=ORDEN_TAM,
        right=False,
    ).astype(str)
    return df


# ---------- Token ----------
try:
    TOKEN = st.secrets["mi_token"]
except Exception:
    st.error(
        "Falta el token. Agrégalo como `mi_token` en `.streamlit/secrets.toml` (local) "
        "o en la sección Secrets de Streamlit Cloud."
    )
    st.stop()

if not str(TOKEN).strip() or TOKEN == "AQUI_VA_TU_TOKEN":
    st.error("El token está vacío o sigue siendo el de ejemplo. Pon tu token real en Secrets.")
    st.stop()

# ---------- Carga ----------
try:
    df = descargar(str(TOKEN).strip(), dt.date.today().isoformat())
except ErrorAPI as e:
    st.error(str(e))
    st.stop()

if df.empty:
    st.warning("La API no devolvió registros utilizables.")
    st.stop()

# ---------- Barra lateral ----------
st.sidebar.header("Filtros")
f_min, f_max = df["fecha"].min().date(), df["fecha"].max().date()
rango = st.sidebar.date_input("Rango de fechas", value=(f_min, f_max), min_value=f_min, max_value=f_max)
tamanos = st.sidebar.multiselect(
    "Tamaño del asteroide",
    [t for t in ORDEN_TAM if t in df["tamano"].unique()],
    default=[t for t in ORDEN_TAM if t in df["tamano"].unique()],
)
solo_pel = st.sidebar.checkbox("Solo potencialmente peligrosos")
dist_max = st.sidebar.slider(
    "Distancia máxima (distancias lunares)", 1.0, float(np.ceil(df["distancia_lunar"].max())), float(np.ceil(df["distancia_lunar"].max()))
)

if not isinstance(rango, tuple) or len(rango) != 2:
    st.info("Selecciona fecha de inicio y de fin en la barra lateral.")
    st.stop()

v = df[
    (df["fecha"].dt.date >= rango[0])
    & (df["fecha"].dt.date <= rango[1])
    & (df["tamano"].isin(tamanos))
    & (df["distancia_lunar"] <= dist_max)
]
if solo_pel:
    v = v[v["peligroso"]]

st.title("Asteroides que pasan cerca de la Tierra")
st.caption("Fuente: NASA NeoWs (Near Earth Object Web Service)")

if v.empty:
    st.warning("No hay asteroides con los filtros elegidos. Amplía el rango o quita algún filtro.")
    st.stop()

# ---------- Indicadores ----------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Asteroides en la vista", f"{len(v):,}")
c2.metric("Potencialmente peligrosos", f"{v['peligroso'].mean() * 100:.1f}%")
c3.metric("Diámetro mediano", f"{v['diametro_m'].median():.0f} m")
c4.metric("Paso más cercano", f"{v['distancia_lunar'].min():.2f} dist. lunares")

# ---------- Gráficas ----------
g1, g2 = st.columns(2)

# 1) Distribución
with g1:
    bordes = np.logspace(np.log10(v["diametro_m"].min()), np.log10(v["diametro_m"].max() + 1e-9), 25)
    if bordes[0] == bordes[-1]:
        bordes = np.array([bordes[0] * 0.9, bordes[0] * 1.1])
    cuentas, _ = np.histogram(v["diametro_m"], bins=bordes)
    h = pd.DataFrame({"x0": bordes[:-1], "x1": bordes[1:], "n": cuentas})
    h["grande"] = h["x0"] >= 140
    pct_peq = (v["diametro_m"] < 100).mean() * 100
    titulo = f"{pct_peq:.0f}% mide menos de 100 m; el mayor llega a {v['diametro_m'].max():.0f} m (azul: ≥140 m)"
    ch = (
        alt.Chart(h)
        .mark_bar()
        .encode(
            x=alt.X("x0:Q", scale=alt.Scale(type="log"), title="Diámetro estimado (m, escala log)"),
            x2="x1:Q",
            y=alt.Y("n:Q", title="Número de asteroides"),
            y2=alt.datum(0),
            color=alt.condition("datum.grande", alt.value(AZUL), alt.value(GRIS)),
            tooltip=["x0", "x1", "n"],
        )
        .properties(title=titulo_alt(titulo), height=320)
    )
    st.altair_chart(ch, width="stretch")

# 2) Comparación
with g2:
    comp = v.groupby("tamano")["velocidad_kms"].median().reindex(ORDEN_TAM).dropna().reset_index()
    comp.columns = ["tamano", "vel"]
    top = comp.loc[comp["vel"].idxmax()]
    comp["top"] = comp["tamano"] == top["tamano"]
    titulo = f"Los asteroides «{top['tamano']}» son los más rápidos: {top['vel']:.1f} km/s de mediana"
    ch = (
        alt.Chart(comp)
        .mark_bar()
        .encode(
            x=alt.X("tamano:N", sort=ORDEN_TAM, title="Categoría de tamaño", axis=alt.Axis(labelAngle=-25, labelLimit=250)),
            y=alt.Y("vel:Q", title="Velocidad relativa mediana (km/s)"),
            color=alt.condition("datum.top", alt.value(AZUL), alt.value(GRIS)),
            tooltip=["tamano", alt.Tooltip("vel:Q", format=".1f")],
        )
        .properties(title=titulo_alt(titulo), height=320)
    )
    st.altair_chart(ch, width="stretch")

g3, g4 = st.columns(2)

# 3) Relación
with g3:
    if len(v) >= 3:
        rho = v["diametro_m"].corr(v["distancia_lunar"], method="spearman")
    else:
        rho = np.nan
    if np.isnan(rho):
        titulo = "Muy pocos datos para medir la relación tamaño-distancia"
    elif abs(rho) < 0.2:
        titulo = f"El tamaño casi no se relaciona con la distancia de paso (ρ = {rho:.2f})"
    else:
        titulo = f"Tamaño y distancia de paso se mueven {'juntos' if rho > 0 else 'en sentido contrario'} (ρ = {rho:.2f})"
    ch = (
        alt.Chart(v)
        .mark_circle(size=45, opacity=0.7)
        .encode(
            x=alt.X("distancia_lunar:Q", title="Distancia mínima (distancias lunares)"),
            y=alt.Y("diametro_m:Q", scale=alt.Scale(type="log"), title="Diámetro estimado (m, escala log)"),
            color=alt.Color(
                "peligroso:N",
                scale=alt.Scale(domain=[False, True], range=[GRIS, AZUL]),
                legend=alt.Legend(title="Potencialmente peligroso"),
            ),
            tooltip=["nombre", "fecha:T", "diametro_m", "distancia_lunar", "velocidad_kms"],
        )
        .properties(title=titulo_alt(titulo), height=320)
    )
    st.altair_chart(ch, width="stretch")

# 4) Evolución
with g4:
    dia = v.groupby("fecha").size().rename("n").reset_index()
    dia["media7"] = dia["n"].rolling(7, min_periods=1).mean()
    pico = dia.loc[dia["n"].idxmax()]
    titulo = f"El pico fue el {pico['fecha']:%d/%m/%Y} con {int(pico['n'])} asteroides en un día"
    base = alt.Chart(dia).encode(x=alt.X("fecha:T", title="Fecha de aproximación"))
    linea = base.mark_line(color=GRIS, point=True).encode(y=alt.Y("n:Q", title="Asteroides por día"))
    media = base.mark_line(color=AZUL, strokeWidth=3).encode(y="media7:Q")
    st.altair_chart(
        (linea + media).properties(title=titulo_alt(titulo), height=320),
        width="stretch",
    )
    st.caption("Gris: conteo diario · Azul: promedio móvil de 7 días")
