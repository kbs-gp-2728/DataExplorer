"""
Módulo que prepara los resultados para mostrarlos en las pantallas.

Está entre los módulos de análisis y las plantillas HTML: recibe lo que
calculan calidad.py, estadistica.py y graficos.py, y devuelve tablas y textos
listos para leer. Aquí no se calcula nada nuevo sobre los datos.

No depende de Flask, así que se puede probar sin abrir la aplicación.
"""

from __future__ import annotations

import tomllib
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from src.calidad import ResultadoCalidad
from src.carga import RUTA_CONFIG
from src.estadistica import ResultadoEstadistica, describir
from src.graficos import ROLES_GRAFICABLES, dispersion, graficar_columna
from src.roles import Rol

PENDIENTE = "Próximamente"
NUMERICOS = (Rol.CONTINUA, Rol.DISCRETA)
CATEGORICOS = (Rol.CATEGORICA, Rol.BINARIA)

# Tipo de gráfico -> texto de su tarjeta cuando no se puede elegir.
# PENDIENTE: graficos.py todavía no dibuja cajas separadas ni barras agrupadas.
CATALOGO = {
    "Histograma": "Requiere 1 numérica",
    "Caja": PENDIENTE,
    "Barras": "Requiere 1 categórica",
    "Dispersión": "Requiere 2 numéricas",
    "Línea temporal": "Requiere fecha",
    "Barras agrupadas": PENDIENTE,
}


def leer_config_interfaz(ruta: Path | str = RUTA_CONFIG) -> dict:
    """Devuelve la sección [interfaz] de config.toml."""
    with open(ruta, "rb") as f:
        return tomllib.load(f)["interfaz"]


# ==========================================================================
# Formato
# ==========================================================================

def numero(n: int) -> str:
    """Separa los miles con un espacio fino: 10 000."""
    return f"{int(n):,}".replace(",", " ")


def formatear(valor: object) -> str:
    """Escribe un valor para que lo lea una persona."""
    if pd.isna(valor):
        return ""
    if isinstance(valor, bool):
        return "Sí" if valor else "No"
    if isinstance(valor, float):
        if valor.is_integer():
            return str(int(valor))
        # Con dos decimales, 0.0004 parecería cero.
        return f"{valor:.2f}" if abs(valor) >= 0.01 else f"{valor:.3g}"
    if isinstance(valor, datetime):
        return valor.strftime("%d/%m/%Y %H:%M" if valor.hour or valor.minute else "%d/%m/%Y")
    return str(valor)


def correlacion(valor: float) -> str:
    # Sumar 0 convierte "-0.00" en "0.00".
    return "sin datos" if pd.isna(valor) else f"{round(valor, 2) + 0:.2f}"


# ==========================================================================
# 1. Cargar
# ==========================================================================

def tipo_de_dato(serie: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(serie):
        return "Sí/No"
    if pd.api.types.is_datetime64_any_dtype(serie):
        return "Fecha"
    if pd.api.types.is_numeric_dtype(serie):
        return "Número entero" if (serie.dropna() % 1 == 0).all() else "Número decimal"
    return "Texto"


def estructura(datos: pd.DataFrame, roles: pd.DataFrame) -> list[dict]:
    """Una entrada por columna, con su tipo, rol y porcentaje de faltantes."""
    return [
        {"columna": r.columna, "tipo": tipo_de_dato(datos[r.columna]), "rol": r.rol, "motivo": r.motivo,
         "faltantes": f"{100 * datos[r.columna].isna().mean():.1f} %"}
        for r in roles.itertuples()
    ]


def resumen_archivo(datos: pd.DataFrame, roles: pd.DataFrame) -> dict[str, int]:
    return {
        "Filas": len(datos),
        "Columnas": datos.shape[1],
        "Columnas numéricas": int(roles["rol"].isin(NUMERICOS).sum()),
        "Columnas categóricas": int(roles["rol"].isin(CATEGORICOS).sum()),
        "Fechas": int((roles["rol"] == Rol.FECHA).sum()),
    }


# ==========================================================================
# 2. Diagnóstico
# ==========================================================================

def indicadores(calidad: ResultadoCalidad) -> dict[str, tuple[int, float]]:
    """Las cuatro cifras principales, como (cantidad, porcentaje)."""
    r, problemas = calidad.resumen, calidad.problemas
    constantes = int((calidad.columnas["rol"] == Rol.CONSTANTE).sum())
    otros = problemas[~problemas["problema"].isin(["Valores nulos", "Filas duplicadas", "Columna constante"])]
    inconsistentes = otros["columna"].nunique()
    return {
        "Valores faltantes": (r["celdas_nulas"], r["porcentaje_nulos"]),
        "Filas duplicadas": (r["filas_duplicadas"], round(100 * r["filas_duplicadas"] / r["filas"], 2)),
        "Columnas constantes": (constantes, round(100 * constantes / r["columnas"], 2)),
        "Columnas con inconsistencias": (inconsistentes, round(100 * inconsistentes / r["columnas"], 2)),
    }


def detalle_por_columna(calidad: ResultadoCalidad) -> pd.DataFrame:
    """Una fila por columna, con los problemas que encontró calidad.py."""
    filas = []
    for c in calidad.columnas.itertuples():
        problemas = calidad.problemas[calidad.problemas["columna"] == c.columna]
        # El porcentaje de nulos ya tiene su propia columna: no se repite como advertencia.
        avisos = [f"{p.problema}: {p.detalle}" for p in problemas.itertuples() if p.problema != "Valores nulos"]
        filas.append((c.columna, f"{c.porcentaje_nulos:g} %", c.distintos, ". ".join(avisos) or "—",
                      "Revisar" if len(problemas) else "Ninguna"))
    return pd.DataFrame(filas, columns=["Columna", "Faltantes", "Valores únicos", "Advertencia", "Acción sugerida"])


# ==========================================================================
# 3. Gráficos
# ==========================================================================

def columnas_con_rol(roles: pd.DataFrame, admitidos) -> list[str]:
    return roles.loc[roles["rol"].isin(list(admitidos)), "columna"].tolist()


def rol_de(roles: pd.DataFrame, columna: str) -> str:
    return roles.loc[roles["columna"] == columna, "rol"].iloc[0]


def tipos_compatibles(roles: pd.DataFrame, x: str, y: str | None) -> list[str]:
    """Tipos del catálogo que graficos.py puede dibujar con las variables elegidas."""
    rol = rol_de(roles, x)
    if rol in NUMERICOS:
        return ["Histograma", "Dispersión"] if y else ["Histograma"]
    if rol in CATEGORICOS:
        return ["Barras"]
    return ["Línea temporal"] if rol == Rol.FECHA else []


def dibujar(
    datos: pd.DataFrame, roles: pd.DataFrame, tipo: str, x: str, y: str | None, recortar: bool,
) -> go.Figure:
    """Figura del tipo elegido. Lanza ErrorGraficos si no hay datos que dibujar."""
    if tipo == "Dispersión":
        return dispersion(datos[x], datos[y], recortar=recortar)
    return graficar_columna(datos[x], rol_de(roles, x), recortar=recortar)


def estadisticos(datos: pd.DataFrame, roles: pd.DataFrame, columna: str) -> dict[str, str]:
    """Medidas principales de una columna, según su rol."""
    resumen = describir(datos[[columna]], roles[roles["columna"] == columna].reset_index(drop=True))
    if len(resumen.numericas):
        f = resumen.numericas.iloc[0]
        return {"Media": formatear(f.media), "Mediana": formatear(f.mediana),
                "Desviación estándar": formatear(f.desviacion), "Asimetría": formatear(f.asimetria)}
    if len(resumen.categoricas):
        f = resumen.categoricas.iloc[0]
        return {"Categorías": numero(f.distintos), "Más frecuente": f"{formatear(f.moda)} ({f.porcentaje_moda:g} %)"}
    if len(resumen.fechas):
        f = resumen.fechas.iloc[0]
        return {"Primera": formatear(f.primera), "Última": formatear(f.ultima), "Días entre ambas": numero(f.dias)}
    return {}


def validacion(roles: pd.DataFrame, x: str, y: str | None) -> list[str]:
    """Dice si cada variable elegida se puede graficar, según su rol."""
    mensajes = []
    for columna in [c for c in (x, y) if c]:
        rol = rol_de(roles, columna)
        mensajes.append(f"✔ {columna}: {rol}" if rol in ROLES_GRAFICABLES else f"✖ {columna}: {rol}, no se grafica")
    return mensajes


# ==========================================================================
# 4. Estadísticas
# ==========================================================================

def tabla_numericas(estadistica: ResultadoEstadistica, filas: int) -> pd.DataFrame:
    n = estadistica.numericas
    return pd.DataFrame({
        "Variable": n["columna"], "Media": n["media"], "Mediana": n["mediana"], "Desv. estándar": n["desviacion"],
        "Mínimo": n["minimo"], "Máximo": n["maximo"],
        "% faltantes": [f"{100 * (1 - d / filas):.1f} %" for d in n["datos"]],
    })


def tabla_frecuencias(frecuencias: pd.DataFrame, maximo: int) -> pd.DataFrame:
    """Categorías más frecuentes; las demás se reúnen en "Otros"."""
    filas = [(formatear(f.valor), f.cantidad, f"{f.porcentaje:.1f} %") for f in frecuencias.head(maximo).itertuples()]
    resto = frecuencias.iloc[maximo:]
    if len(resto):
        cantidad = int(resto["cantidad"].sum())
        porcentaje = 100 * cantidad / frecuencias["cantidad"].sum()
        filas.append((f"Otros ({len(resto)} categorías)", cantidad, f"{porcentaje:.1f} %"))
    return pd.DataFrame(filas, columns=["Categoría", "Frecuencia", "Porcentaje"])


def otras_medidas(estadistica: ResultadoEstadistica) -> list[pd.DataFrame]:
    """Medidas que no están en el prototipo: cuartiles, curtosis, modas y fechas."""
    n, c, f = estadistica.numericas, estadistica.categoricas, estadistica.fechas
    tablas = [
        pd.DataFrame({"Variable": n["columna"], "Datos": n["datos"], "Cuartil 1": n["q1"], "Cuartil 3": n["q3"],
                      "Asimetría": n["asimetria"], "Curtosis": n["curtosis"]}),
        pd.DataFrame({"Variable": c["columna"], "Datos": c["datos"], "Categorías": c["distintos"],
                      "Moda": c["moda"], "% de la moda": c["porcentaje_moda"]}),
        pd.DataFrame({"Variable": f["columna"], "Datos": f["datos"], "Primera": f["primera"],
                      "Última": f["ultima"], "Días entre ambas": f["dias"]}),
    ]
    return [t for t in tablas if len(t)]
