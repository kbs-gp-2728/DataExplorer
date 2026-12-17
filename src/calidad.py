"""
Módulo que diagnostica la calidad de los datos.

Punto de entrada: evaluar_calidad(df, roles). Se usa después de src/roles.py:

    datos = limpiar(cargar_archivo("datos.csv")).datos
    calidad = evaluar_calidad(datos, detectar_roles(datos))
    calidad.resumen     # totales: filas, columnas, nulos y duplicados
    calidad.columnas    # por columna: rol, nulos y valores distintos
    calidad.problemas   # qué revisar, del más grave al más leve

Revisiones:
1. Valores nulos en cada columna.
2. Filas duplicadas.
3. Identificadores repetidos en filas que no son iguales.
4. Valores atípicos, solo en columnas numéricas (no en códigos ni categorías).
5. Categorías con muy pocos casos: suelen ser erratas o sinónimos sin unir.
6. Columnas con un único valor.

Criterios:
- Solo informa: no modifica ni elimina nada. Un valor extremo puede ser real.
- Describe el DataFrame que recibe. Con los datos ya limpios muestra lo que
  queda por revisar; lo que se corrigió está en el resultado de limpiar().

Los umbrales están en la sección [calidad] de config.toml.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.carga import RUTA_CONFIG
from src.roles import Rol, detectar_roles


class ErrorCalidad(ValueError):
    """Error con un mensaje pensado para mostrarse directamente al usuario."""


@dataclass
class ResultadoCalidad:
    """Diagnóstico completo. Los porcentajes van de 0 a 100."""

    resumen: dict[str, int | float]
    columnas: pd.DataFrame
    problemas: pd.DataFrame


# De más a menos grave: este orden se usa para ordenar los problemas.
GRAVEDADES = ["alta", "media", "baja"]
# Cuántos valores de ejemplo se muestran en el detalle de un problema.
MAX_EJEMPLOS = 5


# ==========================================================================
# Configuración
# ==========================================================================

CLAVES_CONFIG = {
    "nulos_media", "nulos_alta", "umbral_identificador",
    "factor_atipicos", "min_valores_atipicos", "proporcion_categoria_rara",
}


def leer_config_calidad(ruta: Path | str = RUTA_CONFIG) -> dict:
    """Devuelve la sección [calidad] de config.toml."""
    with open(ruta, "rb") as f:
        return tomllib.load(f).get("calidad", {})


def _preparar_config(cambios: dict | None) -> dict:
    """Une config.toml con los ajustes recibidos y comprueba que esté completa."""
    config = {**leer_config_calidad(), **(cambios or {})}
    faltan = CLAVES_CONFIG - config.keys()
    if faltan:
        raise ErrorCalidad(f"Faltan opciones en [calidad] de config.toml: {', '.join(sorted(faltan))}.")
    return config


# ==========================================================================
# Revisiones
#
# Cada una devuelve None si todo está bien, o (problema, cantidad, gravedad,
# detalle).
# ==========================================================================

Problema = tuple[str, int, str, str]


def _porcentaje(parte: int, total: int) -> float:
    return round(100 * parte / total, 2) if total else 0.0


def _ejemplos(valores: list) -> str:
    """Escribe los primeros valores: "999, -1, 150 y 3 más"."""
    textos = [f"{v:g}" if isinstance(v, float) else str(v) for v in valores[:MAX_EJEMPLOS]]
    resto = len(valores) - len(textos)
    return ", ".join(textos) + (f" y {resto} más" if resto > 0 else "")


def _revisar_nulos(serie: pd.Series, config: dict) -> Problema | None:
    nulos = int(serie.isna().sum())
    if not nulos:
        return None
    proporcion = nulos / len(serie)
    if proporcion > config["nulos_alta"]:
        gravedad = "alta"
    else:
        gravedad = "media" if proporcion > config["nulos_media"] else "baja"
    return "Valores nulos", nulos, gravedad, f"{nulos} de {len(serie)} filas sin dato"


def _revisar_duplicados(repetidas: pd.Series, hay_identificador: bool) -> Problema | None:
    cantidad = int(repetidas.sum())
    if not cantidad:
        return None
    if hay_identificador:
        return "Filas duplicadas", cantidad, "media", "Filas idénticas a otra anterior"
    # Igual que en limpieza.py: sin identificador, dos filas iguales pueden ser dos casos reales.
    return ("Filas duplicadas", cantidad, "baja",
            "Filas idénticas a otra anterior; sin un identificador, podrían ser registros distintos")


def _revisar_identificador(serie: pd.Series, repetidas: pd.Series, config: dict) -> Problema | None:
    # Las filas idénticas ya se informan como duplicadas; aquí interesan los
    # identificadores que aparecen con datos distintos.
    valores = serie[~repetidas].dropna()
    conteo = valores.value_counts()
    # Si se repite mucho no es un error, sino una referencia a otra tabla: el
    # id_cliente de una lista de ventas aparece una vez por cada compra.
    if conteo.empty or len(conteo) / len(valores) < config["umbral_identificador"]:
        return None
    varios = conteo.index[conteo > 1].tolist()
    if not varios:
        return None
    return ("Identificadores repetidos", len(varios), "alta",
            f"Aparecen en varias filas con datos distintos: {_ejemplos(varios)}")


def limites_habituales(valores: pd.Series, config: dict) -> tuple[float, float] | None:
    """Rango fuera del cual un número es atípico (método IQR); None si no hay base para decidir.

    Se usan cuartiles y no media y desviación porque un solo 999 infla ambas
    y puede terminar ocultándose a sí mismo.
    """
    finitos = valores[np.isfinite(valores)]
    if len(finitos) < config["min_valores_atipicos"]:
        return None
    q1, q3 = finitos.quantile([0.25, 0.75])
    # Si la mitad central es un único valor, todo lo demás parecería atípico.
    if q1 == q3:
        return None
    margen = config["factor_atipicos"] * (q3 - q1)
    return q1 - margen, q3 + margen


def _revisar_atipicos(serie: pd.Series, config: dict) -> Problema | None:
    """Señala valores muy alejados de la mitad central de los datos."""
    valores = serie.dropna().astype(float)
    limites = limites_habituales(valores, config)
    if limites is None:
        return None
    minimo, maximo = limites
    fuera = valores[(valores < minimo) | (valores > maximo)]
    if fuera.empty:
        return None
    # Primero los ejemplos más alejados, que son los más sospechosos.
    distancia = (fuera - valores[np.isfinite(valores)].median()).abs().sort_values(ascending=False)
    ejemplos = fuera[distancia.index].unique().tolist()
    return ("Valores atípicos", len(fuera), "media",
            f"Fuera de lo habitual [{minimo:.4g}, {maximo:.4g}]: {_ejemplos(ejemplos)}")


def _revisar_categorias(serie: pd.Series, config: dict) -> Problema | None:
    conteo = serie.value_counts()
    raras = conteo[conteo / conteo.sum() < config["proporcion_categoria_rara"]]
    if raras.empty:
        return None
    return ("Categorías con pocos casos", int(raras.sum()), "baja",
            f"Pueden ser errores, sinónimos o casos reales poco frecuentes: {_ejemplos(raras.index.tolist())}")


def _revisar_constante(serie: pd.Series) -> Problema | None:
    # Una columna sin ningún dato ya se informa como nula al 100 %.
    if serie.nunique() != 1:
        return None
    valor = serie.dropna().iloc[0]
    return "Columna constante", int(serie.notna().sum()), "baja", f"Su único valor es {valor}: no aporta al análisis"


def _revisar_columna(serie: pd.Series, rol: str, repetidas: pd.Series, config: dict) -> list[Problema]:
    """Aplica a una columna las revisiones que corresponden a su rol."""
    encontrados = [_revisar_nulos(serie, config)]
    if rol == Rol.IDENTIFICADOR:
        encontrados.append(_revisar_identificador(serie, repetidas, config))
    elif rol in (Rol.CONTINUA, Rol.DISCRETA):
        encontrados.append(_revisar_atipicos(serie, config))
    elif rol == Rol.CATEGORICA:
        encontrados.append(_revisar_categorias(serie, config))
    elif rol == Rol.CONSTANTE:
        encontrados.append(_revisar_constante(serie))
    return [p for p in encontrados if p]


# ==========================================================================
# Punto de entrada
# ==========================================================================

def evaluar_calidad(
    df: pd.DataFrame, roles: pd.DataFrame | None = None, config: dict | None = None
) -> ResultadoCalidad:
    """Diagnostica el DataFrame sin modificarlo.

    roles: la tabla de detectar_roles(); si falta, se calcula aquí.
    config: opciones que reemplazan a las de [calidad] en config.toml.

    Lanza ErrorCalidad si no hay datos o si los roles son de otras columnas.
    """
    if not isinstance(df, pd.DataFrame):
        raise ErrorCalidad(f"Se esperaba un DataFrame y se recibió: {type(df).__name__}.")
    if df.empty:
        raise ErrorCalidad("No hay datos para evaluar.")
    config = _preparar_config(config)
    if roles is None:
        roles = detectar_roles(df)
    if list(roles["columna"]) != list(df.columns):
        raise ErrorCalidad("Los roles no corresponden a las columnas de los datos. Vuelve a detectarlos.")

    repetidas = df.duplicated()
    problemas = []
    if duplicados := _revisar_duplicados(repetidas, Rol.IDENTIFICADOR in set(roles["rol"])):
        problemas.append(("(filas)", *duplicados))
    columnas = []
    for col, rol in zip(roles["columna"], roles["rol"]):
        serie = df[col]
        nulos = int(serie.isna().sum())
        columnas.append((col, rol, nulos, _porcentaje(nulos, len(df)), int(serie.nunique())))
        problemas += [(col, *p) for p in _revisar_columna(serie, rol, repetidas, config)]

    tabla = pd.DataFrame(problemas, columns=["columna", "problema", "cantidad", "gravedad", "detalle"])
    # Por gravedad y, dentro de ella, los que afectan a más datos primero.
    orden = tabla["gravedad"].map(GRAVEDADES.index)
    tabla = (
        tabla.assign(_orden=orden)
        .sort_values(["_orden", "cantidad"], ascending=[True, False], kind="stable")
        .drop(columns="_orden")
        .reset_index(drop=True)
    )

    total_nulos = int(df.isna().sum().sum())
    resumen = {
        "filas": len(df),
        "columnas": df.shape[1],
        "celdas_nulas": total_nulos,
        "porcentaje_nulos": _porcentaje(total_nulos, df.size),
        "filas_duplicadas": int(repetidas.sum()),
    }
    return ResultadoCalidad(
        resumen=resumen,
        columnas=pd.DataFrame(columnas, columns=["columna", "rol", "nulos", "porcentaje_nulos", "distintos"]),
        problemas=tabla,
    )
