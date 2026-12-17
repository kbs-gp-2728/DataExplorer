"""
Módulo que calcula las estadísticas descriptivas de los datos.

Punto de entrada: describir(df, roles). Se usa después de src/roles.py:

    datos = limpiar(cargar_archivo("datos.csv")).datos
    estadistica = describir(datos, detectar_roles(datos))
    estadistica.numericas              # media, mediana, cuartiles... por columna
    estadistica.categoricas            # valores distintos y moda por columna
    estadistica.frecuencias["ciudad"]  # cuántas veces aparece cada valor
    estadistica.fechas                 # primera, última y días entre ambas
    estadistica.correlaciones          # matriz entre columnas numéricas

El rol decide qué se calcula en cada columna:
- Numérica continua o discreta: medidas de centro, dispersión y forma.
- Categórica o binaria: frecuencias y moda, aunque sus valores sean números
  (el promedio de un código no significa nada).
- Fecha: periodo que cubre.
- Identificador, texto libre y constante: nada; describirlos no aporta.

Criterios:
- El DataFrame recibido nunca se modifica.
- Los nulos no se cuentan ni se rellenan. "datos" indica cuántos valores se
  usaron, y los porcentajes se calculan sobre ellos.
- Los infinitos se excluyen: uno solo impide calcular la media.
- Los atípicos sí se incluyen, porque pueden ser reales. calidad.py los señala.
- Lo que no se puede calcular (la desviación de un solo dato) queda nulo.
- No se redondea: de eso se encarga quien muestre los resultados.

Las opciones están en la sección [estadistica] de config.toml.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.calidad import _ejemplos, _porcentaje
from src.carga import RUTA_CONFIG
from src.roles import Rol, detectar_roles


class ErrorEstadistica(ValueError):
    """Error con un mensaje pensado para mostrarse directamente al usuario."""


@dataclass
class ResultadoEstadistica:
    """Estadísticas agrupadas por tipo de columna. Los porcentajes van de 0 a 100.

    Si no hay columnas de un tipo, su tabla (o diccionario) queda vacía.
    """

    numericas: pd.DataFrame
    categoricas: pd.DataFrame
    frecuencias: dict[str, pd.DataFrame]
    fechas: pd.DataFrame
    correlaciones: pd.DataFrame


# ==========================================================================
# Configuración
# ==========================================================================

CLAVES_CONFIG = {"metodo_correlacion", "min_pares_correlacion"}
METODOS_CORRELACION = ["pearson", "spearman"]


def leer_config_estadistica(ruta: Path | str = RUTA_CONFIG) -> dict:
    """Devuelve la sección [estadistica] de config.toml."""
    with open(ruta, "rb") as f:
        return tomllib.load(f).get("estadistica", {})


def _preparar_config(cambios: dict | None) -> dict:
    """Une config.toml con los ajustes recibidos y comprueba que sea válida."""
    config = {**leer_config_estadistica(), **(cambios or {})}
    faltan = CLAVES_CONFIG - config.keys()
    if faltan:
        raise ErrorEstadistica(f"Faltan opciones en [estadistica] de config.toml: {', '.join(sorted(faltan))}.")
    if config["metodo_correlacion"] not in METODOS_CORRELACION:
        raise ErrorEstadistica(
            f"Método de correlación '{config['metodo_correlacion']}' no válido. "
            f"Métodos admitidos: {', '.join(METODOS_CORRELACION)}."
        )
    return config


# ==========================================================================
# Cálculos por tipo de columna
# ==========================================================================

COLUMNAS_NUMERICAS = [
    "columna", "datos", "media", "mediana", "desviacion", "minimo", "q1", "q3", "maximo",
    "asimetria", "curtosis",
]
COLUMNAS_CATEGORICAS = ["columna", "datos", "distintos", "moda", "cantidad_moda", "porcentaje_moda"]
COLUMNAS_FECHAS = ["columna", "datos", "primera", "ultima", "dias"]


def _numeros_finitos(serie: pd.Series) -> pd.Series:
    """Convierte a float, con los infinitos como nulos y las mismas filas."""
    valores = serie.to_numpy(dtype=float, na_value=np.nan)
    return pd.Series(np.where(np.isfinite(valores), valores, np.nan), index=serie.index, name=serie.name)


def _describir_numerica(valores: pd.Series) -> tuple:
    """Una fila de COLUMNAS_NUMERICAS.

    La desviación es la muestral (n - 1). La curtosis es la de exceso: 0 en una
    distribución normal, positiva si hay más valores extremos que en ella.
    """
    q1, mediana, q3 = valores.quantile([0.25, 0.5, 0.75])
    return (
        valores.name, int(valores.count()), valores.mean(), mediana, valores.std(),
        valores.min(), q1, q3, valores.max(), valores.skew(), valores.kurt(),
    )


def _contar_frecuencias(serie: pd.Series) -> pd.DataFrame:
    """Tabla valor, cantidad y porcentaje, del valor más frecuente al menos."""
    conteo = serie.dropna().value_counts()
    # El tipo "category" de pandas también cuenta las categorías sin ningún caso.
    conteo = conteo[conteo > 0]
    total = int(conteo.sum())
    return pd.DataFrame({
        "valor": conteo.index,
        "cantidad": conteo.to_numpy(),
        "porcentaje": [_porcentaje(n, total) for n in conteo],
    })


def _describir_categorica(nombre: str, frecuencias: pd.DataFrame) -> tuple:
    """Una fila de COLUMNAS_CATEGORICAS."""
    if frecuencias.empty:
        return nombre, 0, 0, "", 0, 0.0
    total, mayor = int(frecuencias["cantidad"].sum()), int(frecuencias["cantidad"].max())
    # Puede haber empate: mostrar una sola moda haría creer que es la única.
    modas = frecuencias.loc[frecuencias["cantidad"] == mayor, "valor"].tolist()
    return nombre, total, len(frecuencias), _ejemplos(modas), mayor, _porcentaje(mayor, total)


def _describir_fecha(serie: pd.Series) -> tuple:
    """Una fila de COLUMNAS_FECHAS."""
    primera, ultima = serie.min(), serie.max()
    return serie.name, int(serie.count()), primera, ultima, (ultima - primera).days


def _correlacionar(numericas: list[pd.Series], config: dict) -> pd.DataFrame:
    """Matriz de correlaciones, de -1 a 1; vacía si no hay dos columnas que comparar.

    Cada par usa las filas en que ambas columnas tienen dato.
    """
    if len(numericas) < 2:
        return pd.DataFrame()
    return pd.concat(numericas, axis=1).corr(
        method=config["metodo_correlacion"], min_periods=config["min_pares_correlacion"]
    )


# ==========================================================================
# Punto de entrada
# ==========================================================================

def describir(
    df: pd.DataFrame, roles: pd.DataFrame | None = None, config: dict | None = None
) -> ResultadoEstadistica:
    """Calcula las estadísticas de cada columna según su rol, sin modificar el DataFrame.

    roles: la tabla de detectar_roles(); si falta, se calcula aquí.
    config: opciones que reemplazan a las de [estadistica] en config.toml.

    Lanza ErrorEstadistica si no hay datos, si los roles son de otras columnas
    o si la configuración no es válida.
    """
    if not isinstance(df, pd.DataFrame):
        raise ErrorEstadistica(f"Se esperaba un DataFrame y se recibió: {type(df).__name__}.")
    if df.empty:
        raise ErrorEstadistica("No hay datos para describir.")
    config = _preparar_config(config)
    if roles is None:
        roles = detectar_roles(df)
    if list(roles["columna"]) != list(df.columns):
        raise ErrorEstadistica("Los roles no corresponden a las columnas de los datos. Vuelve a detectarlos.")

    numericas, fechas, frecuencias = [], [], {}
    for col, rol in zip(roles["columna"], roles["rol"]):
        if rol in (Rol.CONTINUA, Rol.DISCRETA):
            numericas.append(_numeros_finitos(df[col]))
        elif rol in (Rol.CATEGORICA, Rol.BINARIA):
            frecuencias[col] = _contar_frecuencias(df[col])
        elif rol == Rol.FECHA:
            fechas.append(_describir_fecha(df[col]))

    return ResultadoEstadistica(
        numericas=pd.DataFrame([_describir_numerica(s) for s in numericas], columns=COLUMNAS_NUMERICAS),
        categoricas=pd.DataFrame(
            [_describir_categorica(col, f) for col, f in frecuencias.items()], columns=COLUMNAS_CATEGORICAS),
        frecuencias=frecuencias,
        fechas=pd.DataFrame(fechas, columns=COLUMNAS_FECHAS),
        correlaciones=_correlacionar(numericas, config),
    )
