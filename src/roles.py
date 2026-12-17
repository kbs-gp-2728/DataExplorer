"""
Módulo que decide el rol de cada columna, es decir, cómo debe analizarse.

Punto de entrada: detectar_roles(df). Se usa después de src/limpieza.py:

    resultado = limpiar(cargar_archivo("datos.csv"))
    roles = detectar_roles(resultado.datos)   # tabla: columna, rol, motivo

El tipo de dato no basta para saber qué análisis tiene sentido: "semestre" y
"promedio" son números, pero el primero clasifica y el segundo mide; un código
y un nombre son texto, pero solo el código identifica registros.

Proceso (gana la primera regla que se cumple):
1. Constante: no tiene datos o todos sus valores son iguales.
2. Fecha.
3. Binaria: dos valores posibles (Sí/No, 0/1...).
4. Identificador: códigos que distinguen registros.
5. Números: categórica si parecen códigos (1, 2, 3...), discreta o continua.
6. Texto: categórica si hay pocos valores que se repiten; si no, texto libre.

Criterios:
- El DataFrame recibido nunca se modifica.
- Cada decisión incluye su motivo, para poder mostrarlo en la interfaz.
- Hay casos que los datos no permiten distinguir (un número de hijos de 0 a 5
  es igual a una categoría codificada): el usuario puede fijar el rol.

Los umbrales y listas están en la sección [roles] de config.toml.
"""

from __future__ import annotations

import re
import tomllib
from enum import StrEnum
from pathlib import Path

import pandas as pd

from src.carga import RUTA_CONFIG, parece_codigo
from src.limpieza import _clave, _por_columna


class ErrorRoles(ValueError):
    """Error con un mensaje pensado para mostrarse directamente al usuario."""


class Rol(StrEnum):
    """Roles posibles. Al ser StrEnum, Rol.FECHA == "fecha" es True."""

    IDENTIFICADOR = "identificador"
    CONTINUA = "numérica continua"
    DISCRETA = "numérica discreta"
    CATEGORICA = "categórica"
    BINARIA = "binaria"
    FECHA = "fecha"
    TEXTO = "texto libre"
    CONSTANTE = "constante"


# ==========================================================================
# Configuración
# ==========================================================================

CLAVES_CONFIG = {
    "umbral_identificador", "nombres_identificador", "min_filas_secuencia",
    "umbral_codigos", "umbral_enteros", "max_codigos_categoria",
    "cobertura_codigos", "max_categorias", "max_proporcion_categorias",
}


def leer_config_roles(ruta: Path | str = RUTA_CONFIG) -> dict:
    """Devuelve la sección [roles] de config.toml."""
    with open(ruta, "rb") as f:
        return tomllib.load(f).get("roles", {})


def _preparar_config(cambios: dict | None) -> dict:
    """Une config.toml con los ajustes recibidos y comprueba que esté completa."""
    config = {**leer_config_roles(), **(cambios or {})}
    faltan = CLAVES_CONFIG - config.keys()
    if faltan:
        raise ErrorRoles(f"Faltan opciones en [roles] de config.toml: {', '.join(sorted(faltan))}.")
    return config


# ==========================================================================
# Pistas
# ==========================================================================

def _nombre_de_identificador(nombre: object, config: dict) -> bool:
    """True si alguna palabra del nombre es "id", "cédula", "código"...

    Se comparan palabras completas: "id_cliente" e "idCliente" cuentan, pero
    "unidad" o "idioma" no.
    """
    separado = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(nombre))
    palabras = re.findall(r"[a-z]+", _clave(separado))
    return not {_clave(n) for n in config["nombres_identificador"]}.isdisjoint(palabras)


def _es_codigo(texto: str) -> bool:
    """True para "EST-00123", "0102345678" o un correo; False para "Ana Celi"."""
    if parece_codigo(texto):
        return True
    return " " not in texto and any(c.isdigit() or c == "@" for c in texto)


def _son_codigos_de_categoria(valores: pd.Series, config: dict) -> bool:
    """True si los números parecen etiquetas: 1, 2, 3... o 0, 1, 2...

    Se miran solo los valores más frecuentes, hasta cubrir casi todos los
    datos: así un 99 o un -2 mal digitado no cambia el rol. Exigir que sean
    seguidos y empiecen en 0 o 1 evita confundirlos con edades o años.
    """
    frecuencias = valores.value_counts(normalize=True)
    # Cuenta los valores necesarios para alcanzar la cobertura, incluido el que la alcanza.
    n = int((frecuencias.cumsum() < config["cobertura_codigos"]).sum()) + 1
    if n > config["max_codigos_categoria"] or n / len(valores) > config["max_proporcion_categorias"]:
        return False
    habituales = sorted(frecuencias.index[:n])
    return habituales[0] in (0, 1) and habituales == list(range(int(habituales[0]), int(habituales[0]) + n))


# ==========================================================================
# Reglas
# ==========================================================================

def _rol_numerico(valores: pd.Series, distintos: int, nombre_id: bool, config: dict) -> tuple[Rol, str]:
    enteros = valores % 1 == 0
    if enteros.mean() < config["umbral_enteros"]:
        return Rol.CONTINUA, "Números con decimales"

    unicos = distintos / len(valores) >= config["umbral_identificador"]
    if nombre_id:
        if unicos or distintos > config["max_categorias"]:
            return Rol.IDENTIFICADOR, "Números enteros y el nombre indica un identificador"
        return Rol.CATEGORICA, f"El nombre indica un código y solo hay {distintos} valores distintos"
    # Ser únicos no basta: un sueldo o una población también pueden serlo. Sin
    # la pista del nombre se exige además una numeración de filas (1, 2, 3...).
    if (
        distintos == len(valores) >= config["min_filas_secuencia"]
        and valores.min() in (0, 1)
        and valores.max() - valores.min() + 1 == len(valores)
    ):
        return Rol.IDENTIFICADOR, "Numeración consecutiva sin repetidos"
    if _son_codigos_de_categoria(valores[enteros], config):
        return Rol.CATEGORICA, "Pocos números enteros seguidos desde 0 o 1: parecen códigos de categoría"
    return Rol.DISCRETA, "Números enteros"


def _rol_texto(textos: pd.Series, distintos: int, nombre_id: bool, config: dict) -> tuple[Rol, str]:
    proporcion = distintos / len(textos)
    muchos = proporcion >= config["umbral_identificador"] or distintos > config["max_categorias"]
    if muchos and nombre_id:
        return Rol.IDENTIFICADOR, "El nombre indica un identificador y tiene muchos valores distintos"
    if muchos and textos.map(_es_codigo).mean() >= config["umbral_codigos"]:
        return Rol.IDENTIFICADOR, "Códigos con muchos valores distintos"
    if distintos <= config["max_categorias"] and proporcion <= config["max_proporcion_categorias"]:
        return Rol.CATEGORICA, f"Texto con {distintos} valores distintos que se repiten"
    return Rol.TEXTO, f"Texto con {distintos} valores distintos, demasiados para ser categorías"


def _rol_columna(serie: pd.Series, config: dict) -> tuple[Rol, str]:
    """Devuelve (rol, motivo) de una columna."""
    valores = serie.dropna()
    es_fecha = pd.api.types.is_datetime64_any_dtype(serie)
    es_booleano = pd.api.types.is_bool_dtype(serie)
    es_numero = pd.api.types.is_numeric_dtype(serie) and not es_booleano
    if not (es_fecha or es_booleano or es_numero):
        valores = valores.astype(str)

    distintos = valores.nunique()
    if distintos == 0:
        return Rol.CONSTANTE, "No tiene ningún dato"
    if distintos == 1:
        return Rol.CONSTANTE, "Todos sus valores son iguales"
    if es_fecha:
        return Rol.FECHA, "Columna de fechas"
    if es_booleano:
        return Rol.BINARIA, "Valores verdadero/falso"
    # Con dos valores que no se repiten ("Ana", "Luis") no se puede afirmar que
    # sean los únicos posibles. Dos decimales distintos son mediciones.
    repetidos = distintos / len(valores) <= config["max_proporcion_categorias"]
    if distintos == 2 and repetidos and not (es_numero and (valores % 1 != 0).any()):
        return Rol.BINARIA, "Solo tiene dos valores distintos"

    nombre_id = _nombre_de_identificador(serie.name, config)
    regla = _rol_numerico if es_numero else _rol_texto
    return regla(valores, distintos, nombre_id, config)


def _validar_asignado(serie: pd.Series, rol: object) -> Rol:
    """Comprueba que el rol pedido por el usuario exista y sirva para esos datos."""
    try:
        rol = Rol(rol)
    except ValueError:
        raise ErrorRoles(f"Rol '{rol}' no válido para '{serie.name}'. Roles admitidos: {', '.join(Rol)}.") from None
    es_numero = pd.api.types.is_numeric_dtype(serie) and not pd.api.types.is_bool_dtype(serie)
    if rol in (Rol.CONTINUA, Rol.DISCRETA) and not es_numero:
        raise ErrorRoles(f"'{serie.name}' no puede ser '{rol}': no contiene números.")
    if rol == Rol.FECHA and not pd.api.types.is_datetime64_any_dtype(serie):
        raise ErrorRoles(f"'{serie.name}' no puede ser '{rol}': no contiene fechas.")
    maximo = {Rol.BINARIA: 2, Rol.CONSTANTE: 1}.get(rol)
    if maximo and serie.nunique() > maximo:
        raise ErrorRoles(f"'{serie.name}' no puede ser '{rol}': tiene {serie.nunique()} valores distintos.")
    return rol


# ==========================================================================
# Punto de entrada
# ==========================================================================

def detectar_roles(df: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    """Devuelve una tabla con una fila por columna: "columna", "rol" y "motivo".

    config: opciones que reemplazan a las de [roles] en config.toml. Además de
    las de ese archivo admite "asignados", con los roles que fija el usuario:
        {"asignados": {"hijos": "numérica discreta"}}

    Lanza ErrorRoles si no hay datos o si un rol asignado no es posible.
    """
    if not isinstance(df, pd.DataFrame):
        raise ErrorRoles(f"Se esperaba un DataFrame y se recibió: {type(df).__name__}.")
    if df.empty:
        raise ErrorRoles("No hay datos para detectar roles.")
    if not df.columns.is_unique:
        raise ErrorRoles("Hay columnas con el mismo nombre. Limpia los datos antes de detectar roles.")
    config = _preparar_config(config)
    asignados = _por_columna(config.get("asignados", {}), df.columns)

    filas = []
    for col in df.columns:
        if col in asignados:
            rol, motivo = _validar_asignado(df[col], asignados[col]), "Asignado por el usuario"
        else:
            rol, motivo = _rol_columna(df[col], config)
        filas.append((col, rol.value, motivo))
    return pd.DataFrame(filas, columns=["columna", "rol", "motivo"])
