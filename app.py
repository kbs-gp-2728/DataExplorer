"""
Interfaz web de Data Explorer. Se ejecuta con: streamlit run app.py

Este archivo solo presenta: los cálculos están en src/. Streamlit lo ejecuta de
arriba abajo cada vez que el usuario cambia algo, por eso la lectura y la
limpieza, que son lo más lento, se guardan en caché.

Proceso:
1. El usuario sube un CSV o un Excel (y elige la hoja).
2. cargar_archivo() y limpiar().
3. detectar_roles(), con los roles que el usuario corrija en "Variables".
4. evaluar_calidad() y describir() usan esos roles.
5. Cada resultado se muestra en su pestaña.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.calidad import ResultadoCalidad, evaluar_calidad
from src.carga import ErrorCarga, cargar_archivo, leer_config_carga, listar_hojas
from src.estadistica import ResultadoEstadistica, describir
from src.graficos import ROLES_GRAFICABLES, ErrorGraficos, dispersion, graficar_columna, mapa_correlaciones
from src.limpieza import ErrorLimpieza, ResultadoLimpieza, limpiar
from src.roles import ErrorRoles, Rol, detectar_roles, leer_config_roles

FILAS_VISTA_PREVIA = 1000
ICONOS_GRAVEDAD = {"alta": "🔴 Alta", "media": "🟠 Media", "baja": "🟡 Baja"}
# Encabezados de las tablas: los de los módulos están pensados para el código.
TITULOS = {
    "columna": "Columna", "accion": "Acción", "cantidad": "Cantidad", "detalle": "Detalle",
    "fila": "Fila", "valor": "Valor", "motivo": "Motivo", "rol": "Rol", "nulos": "Nulos",
    "porcentaje_nulos": "% nulos", "distintos": "Valores distintos", "problema": "Problema",
    "gravedad": "Gravedad", "datos": "Datos", "media": "Media", "mediana": "Mediana",
    "desviacion": "Desviación", "minimo": "Mínimo", "q1": "Cuartil 1", "q3": "Cuartil 3",
    "maximo": "Máximo", "asimetria": "Asimetría", "curtosis": "Curtosis", "moda": "Moda",
    "cantidad_moda": "Casos de la moda", "porcentaje_moda": "% de la moda", "porcentaje": "%",
    "primera": "Primera", "ultima": "Última", "dias": "Días entre ambas",
}


# ==========================================================================
# Cálculos en caché
# ==========================================================================

# max_entries y ttl limitan la memoria: cada entrada guarda un dataset completo.
@st.cache_data(show_spinner="Leyendo el archivo...", max_entries=5, ttl=3600)
def _cargar(contenido: bytes, nombre: str, hoja: int | str) -> pd.DataFrame:
    return cargar_archivo(contenido, nombre, hoja)


@st.cache_data(show_spinner="Limpiando los datos...", max_entries=5, ttl=3600)
def _limpiar(df: pd.DataFrame) -> ResultadoLimpieza:
    return limpiar(df)


# ==========================================================================
# Ayudas de presentación
# ==========================================================================

def _numero(n: int) -> str:
    """Separa los miles con un espacio fino: 10 000."""
    return f"{n:,}".replace(",", " ")


def _tabla(df: pd.DataFrame, vacia: str) -> None:
    """Muestra una tabla con encabezados legibles, o un aviso si no tiene filas."""
    if df.empty:
        st.info(vacia)
        return
    df = df.rename(columns=TITULOS)
    for col in df.columns:
        if pd.api.types.is_object_dtype(df[col]):
            # Streamlit no admite mezclar textos y números en una misma columna.
            df[col] = df[col].map(lambda v: "" if pd.isna(v) else str(v))
    formatos = {
        col: st.column_config.NumberColumn(format="%.2f")
        for col in df.select_dtypes("float").columns
    } | {
        col: st.column_config.DateColumn(format="DD/MM/YYYY")
        for col in df.select_dtypes(["datetime", "datetimetz"]).columns
    }
    st.dataframe(df, hide_index=True, column_config=formatos)


def _metricas(valores: dict[str, str]) -> None:
    for espacio, (titulo, valor) in zip(st.columns(len(valores)), valores.items()):
        espacio.metric(titulo, valor)


def _grafico(figura) -> None:
    # theme=None conserva los colores elegidos en graficos.py.
    st.plotly_chart(figura, theme=None, config={"displaylogo": False})


# ==========================================================================
# Pestañas
# ==========================================================================

def _pestana_datos(datos: pd.DataFrame, nombre: str) -> None:
    _metricas({"Filas": _numero(len(datos)), "Columnas": _numero(datos.shape[1])})
    if len(datos) > FILAS_VISTA_PREVIA:
        st.caption(f"Se muestran las primeras {_numero(FILAS_VISTA_PREVIA)} filas. La descarga las incluye todas.")
    st.dataframe(datos.head(FILAS_VISTA_PREVIA), hide_index=True)
    st.download_button(
        "Descargar datos limpios (CSV)",
        # Con BOM ("utf-8-sig"), Excel reconoce las tildes.
        data=datos.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"{Path(nombre).stem}_limpio.csv",
        mime="text/csv",
        on_click="ignore",
    )


def _pestana_limpieza(original: pd.DataFrame, resultado: ResultadoLimpieza) -> None:
    _metricas({
        "Filas recibidas": _numero(len(original)),
        "Filas eliminadas": _numero(len(resultado.filas_eliminadas)),
        "Valores eliminados": _numero(len(resultado.irreparables)),
    })
    st.subheader("Cambios realizados")
    _tabla(resultado.cambios, "Los datos no necesitaron ningún cambio.")
    st.subheader("Valores eliminados")
    st.caption("No se pudieron interpretar. Su celda quedó vacía; el resto de la fila se conserva. "
               "Las filas se cuentan desde 0.")
    _tabla(resultado.irreparables, "No se eliminó ningún valor.")
    st.subheader("Filas eliminadas")
    _tabla(resultado.filas_eliminadas, "No se eliminó ninguna fila.")


def _pestana_variables(datos: pd.DataFrame, clave: str) -> pd.DataFrame:
    """Muestra los roles, permite corregirlos y devuelve los definitivos."""
    st.caption("El rol decide cómo se analiza cada columna. Si alguno no es correcto, cámbialo en la tabla.")
    detectados = detectar_roles(datos)
    editados = st.data_editor(
        detectados,
        hide_index=True,
        disabled=["columna", "motivo"],
        column_config={
            "columna": "Columna",
            "rol": st.column_config.SelectboxColumn("Rol", options=[r.value for r in Rol], required=True),
            "motivo": st.column_config.TextColumn("Por qué se detectó ese rol", width="large"),
        },
        # Con otro archivo la clave cambia, y las correcciones del anterior no se aplican.
        key=f"roles_{clave}",
    )
    cambiados = editados["rol"] != detectados["rol"]
    if not cambiados.any():
        return detectados
    correcciones = dict(zip(editados.loc[cambiados, "columna"], editados.loc[cambiados, "rol"]))
    asignados = {**leer_config_roles().get("asignados", {}), **correcciones}
    try:
        return detectar_roles(datos, {"asignados": asignados})
    except ErrorRoles as e:
        st.error(f"{e} Mientras no lo corrijas, se usan los roles detectados.")
        return detectados


def _pestana_calidad(calidad: ResultadoCalidad) -> None:
    r = calidad.resumen
    _metricas({
        "Celdas sin dato": f"{_numero(r['celdas_nulas'])} ({r['porcentaje_nulos']:g} %)",
        "Filas duplicadas": _numero(r["filas_duplicadas"]),
        "Avisos": _numero(len(calidad.problemas)),
    })
    st.caption("Describe los datos ya limpios: muestra lo que queda por revisar.")
    st.subheader("Qué conviene revisar")
    _tabla(calidad.problemas.assign(gravedad=calidad.problemas["gravedad"].map(ICONOS_GRAVEDAD)),
           "No se encontró ningún problema.")
    st.subheader("Columnas")
    _tabla(calidad.columnas, "No hay columnas.")


def _pestana_estadisticas(estadistica: ResultadoEstadistica) -> None:
    st.subheader("Columnas numéricas")
    _tabla(estadistica.numericas, "No hay columnas numéricas.")
    st.subheader("Columnas categóricas")
    _tabla(estadistica.categoricas, "No hay columnas categóricas.")
    if estadistica.frecuencias:
        columna = st.selectbox("Ver las frecuencias de", list(estadistica.frecuencias))
        _tabla(estadistica.frecuencias[columna], "La columna no tiene datos.")
    st.subheader("Fechas")
    _tabla(estadistica.fechas, "No hay columnas de fecha.")


def _pestana_graficos(datos: pd.DataFrame, roles: pd.DataFrame, estadistica: ResultadoEstadistica) -> None:
    rol_de = {f.columna: f.rol for f in roles.itertuples() if f.rol in ROLES_GRAFICABLES}
    if not rol_de:
        st.info("Ninguna columna tiene un rol que se pueda graficar.")
        return
    oscuro = st.context.theme.type == "dark"
    recortar = st.toggle(
        "Dejar fuera los valores atípicos", value=True,
        help="Un valor extremo, como una edad de 999, aplasta el resto del gráfico. Los datos no se modifican.",
    )

    st.subheader("Una columna")
    columna = st.selectbox("Columna", list(rol_de))
    try:
        _grafico(graficar_columna(datos[columna], rol_de[columna], recortar=recortar, oscuro=oscuro))
    except ErrorGraficos as e:
        st.info(str(e))

    st.subheader("Relación entre columnas numéricas")
    numericas = [col for col, rol in rol_de.items() if rol in (Rol.CONTINUA, Rol.DISCRETA)]
    if len(numericas) < 2:
        st.info("Se necesitan al menos dos columnas numéricas.")
        return
    _grafico(mapa_correlaciones(estadistica.correlaciones, oscuro))
    st.caption("Que dos columnas estén relacionadas no significa que una sea la causa de la otra. "
               "Los valores atípicos sí se incluyen en este cálculo.")
    izquierda, derecha = st.columns(2)
    x = izquierda.selectbox("Eje horizontal", numericas)
    y = derecha.selectbox("Eje vertical", [c for c in numericas if c != x])
    try:
        _grafico(dispersion(datos[x], datos[y], recortar=recortar, oscuro=oscuro))
    except ErrorGraficos as e:
        st.info(str(e))


# ==========================================================================
# Página
# ==========================================================================

def main() -> None:
    st.set_page_config(page_title="Data Explorer", page_icon="📊", layout="wide")
    st.title("Data Explorer")
    st.write("Sube un conjunto de datos y obtén un diagnóstico inicial, sin programar.")

    config = leer_config_carga()
    extensiones = config["extensiones_csv"] + config["extensiones_excel"]
    archivo = st.file_uploader(
        f"Archivo de datos ({', '.join(extensiones)})", type=extensiones, max_upload_size=config["tamano_max_mb"])
    if archivo is None:
        return

    contenido, hoja = archivo.getvalue(), 0
    try:
        if Path(archivo.name).suffix.lower() in config["extensiones_excel"]:
            hojas = listar_hojas(contenido)
            if len(hojas) > 1:
                hoja = st.selectbox("Hoja", hojas)
        original = _cargar(contenido, archivo.name, hoja)
        resultado = _limpiar(original)
    except (ErrorCarga, ErrorLimpieza) as e:
        st.error(str(e))
        return

    datos = resultado.datos
    pestanas = st.tabs(["Datos", "Limpieza", "Variables", "Calidad", "Estadísticas", "Gráficos"])
    with pestanas[0]:
        _pestana_datos(datos, archivo.name)
    with pestanas[1]:
        _pestana_limpieza(original, resultado)
    with pestanas[2]:
        roles = _pestana_variables(datos, f"{archivo.file_id}_{hoja}")
    estadistica = describir(datos, roles)
    with pestanas[3]:
        _pestana_calidad(evaluar_calidad(datos, roles))
    with pestanas[4]:
        _pestana_estadisticas(estadistica)
    with pestanas[5]:
        _pestana_graficos(datos, roles, estadistica)


main()
