"""
Módulo de limpieza y normalización de un DataFrame de cualquier origen.

Punto de entrada: limpiar(df). Se usa después de src/carga.py:

    df = cargar_archivo("datos.csv")
    resultado = limpiar(df)
    resultado.datos              # DataFrame limpio
    resultado.cambios            # qué se hizo, por columna, y a cuántos valores
    resultado.irreparables       # valores eliminados, con su fila y columna
    resultado.filas_eliminadas   # filas eliminadas y el motivo

Proceso (cada paso es una función independiente):
1. Nombres de columna: sin espacios sobrantes, vacíos ni repetidos.
2. Texto: repara tildes rotas (mojibake), caracteres invisibles y espacios.
3. Nulos escritos como texto ("N/A", "-", "sin dato"...) -> nulo real.
4. Encabezados repetidos entre los datos, filas y columnas vacías -> fuera.
5. Equivalencias indicadas en la configuración (opcional).
6. Tipo de cada columna: booleano, número, fecha o texto. Solo se convierte si
   casi todos sus valores encajan; los que no encajan son irreparables.
7. Categorías: une variantes ("loja", "LOJA.", "Qito").
8. Rangos válidos indicados en la configuración (opcional).
9. Filas con casi todo nulo y filas duplicadas -> fuera.

Criterios:
- El DataFrame recibido nunca se modifica.
- Un valor irreparable se elimina dejando la celda nula, no borrando la fila:
  el resto de sus datos sigue siendo válido.
- No se inventan datos: los nulos no se rellenan con medias ni modas.
- Ante la duda no se toca. Es peor alterar un dato bueno que dejar uno sucio.

Los umbrales y listas están en la sección [limpieza] de config.toml.
"""

from __future__ import annotations

import html
import re
import tomllib
import unicodedata
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from numbers import Number
from pathlib import Path

import numpy as np
import pandas as pd

from src.carga import RUTA_CONFIG, parece_codigo


class ErrorLimpieza(ValueError):
    """Error con un mensaje pensado para mostrarse directamente al usuario."""


# ==========================================================================
# Resultado y registro de cambios
# ==========================================================================

@dataclass
class ResultadoLimpieza:
    """Datos limpios y el detalle de todo lo que se cambió.

    La columna "fila" es la posición en el DataFrame original, desde 0.
    """

    datos: pd.DataFrame
    cambios: pd.DataFrame
    irreparables: pd.DataFrame
    filas_eliminadas: pd.DataFrame


@dataclass
class _Registro:
    """Acumula los cambios durante la limpieza. Nada se altera sin anotarse."""

    cambios: list[tuple] = field(default_factory=list)
    irreparables: list[tuple] = field(default_factory=list)
    filas: list[tuple] = field(default_factory=list)

    def cambio(self, columna: str, accion: str, cantidad: int, detalle: str = "") -> None:
        if cantidad:
            self.cambios.append((columna, accion, int(cantidad), detalle))

    def eliminar_valores(self, originales: pd.Series, motivo: str) -> None:
        self.irreparables += [(fila, originales.name, valor, motivo) for fila, valor in originales.items()]
        self.cambio(originales.name, "Valores eliminados", len(originales), motivo)

    def eliminar_filas(self, filas: pd.Index, motivo: str) -> None:
        self.filas += [(fila, motivo) for fila in filas]
        self.cambio("(filas)", "Filas eliminadas", len(filas), motivo)

    def resultado(self, datos: pd.DataFrame) -> ResultadoLimpieza:
        return ResultadoLimpieza(
            datos=datos,
            cambios=pd.DataFrame(self.cambios, columns=["columna", "accion", "cantidad", "detalle"]),
            irreparables=pd.DataFrame(self.irreparables, columns=["fila", "columna", "valor", "motivo"]),
            filas_eliminadas=pd.DataFrame(self.filas, columns=["fila", "motivo"]),
        )


# ==========================================================================
# Configuración
# ==========================================================================

CLAVES_CONFIG = {
    "nulos_texto", "umbral_tipo", "umbral_booleano", "verdaderos", "falsos",
    "verdaderos_afines", "falsos_afines", "unidades", "max_proporcion_codigos",
    "dia_primero", "anio_min", "anio_max", "max_categorias",
    "max_proporcion_categorias", "corregir_erratas", "errata_largo_min",
    "errata_frecuencia_min", "max_nulos_fila", "eliminar_duplicados",
    "umbral_identificador",
}


def leer_config_limpieza(ruta: Path | str = RUTA_CONFIG) -> dict:
    """Devuelve la sección [limpieza] de config.toml."""
    with open(ruta, "rb") as f:
        return tomllib.load(f).get("limpieza", {})


def _preparar_config(cambios: dict | None) -> dict:
    """Une config.toml con los ajustes recibidos y comprueba que esté completa."""
    config = {**leer_config_limpieza(), **(cambios or {})}
    faltan = CLAVES_CONFIG - config.keys()
    if faltan:
        raise ErrorLimpieza(f"Faltan opciones en [limpieza] de config.toml: {', '.join(sorted(faltan))}.")
    for columna, rango in config.get("rangos", {}).items():
        if not isinstance(rango, (list, tuple)) or len(rango) != 2:
            raise ErrorLimpieza(f"El rango de '{columna}' debe tener la forma [mínimo, máximo].")
    return config


# ==========================================================================
# Texto
# ==========================================================================

# Caracteres que aparecen al leer los bytes 0x80-0xBF con cp1252 o latin-1.
_CONT = "[\x80-\xbf" + "".join(
    re.escape(bytes([b]).decode("cp1252", errors="ignore")) for b in range(0x80, 0xA0)
) + "]"
# Secuencias típicas de UTF-8 mal leído: "Ã³" (ó), "â€™" (’). Se limita a estos
# inicios para no confundirlas con texto correcto como "CAFÉ»".
_MOJIBAKE = re.compile(f"[ÂÃ]{_CONT}|[âï]{_CONT}{{2}}|ð{_CONT}{{3}}")
_INVISIBLES = re.compile("[\x00-\x08\x0e-\x1b\x7f-\x84\x86-\x9f­​‎‏‪-‮⁠﻿]")
# Símbolos sueltos al final ("Ana Celi#"). Exige 3 letras antes para respetar "C#".
_BASURA_FINAL = re.compile(r"(?<=[^\W\d_]{3})[\s#*@~^|]+$")
_SOLO_SIGNOS = re.compile(r"[-_.?–—]+")


def _byte_original(caracter: str) -> bytes:
    try:
        return caracter.encode("cp1252")
    except UnicodeEncodeError:
        return caracter.encode("latin-1")


def _reparar_mojibake(texto: str) -> str:
    """Convierte 'ComputaciÃ³n' en 'Computación'."""
    def decodificar(m: re.Match) -> str:
        try:
            return b"".join(map(_byte_original, m.group())).decode("utf-8")
        except UnicodeError:
            return m.group()

    # Dos pasadas: hay textos que pasaron dos veces por la codificación equivocada.
    for _ in range(2):
        texto = _MOJIBAKE.sub(decodificar, texto)
    return texto


def normalizar_texto(texto: str) -> str:
    """Repara codificación, caracteres invisibles, espacios y símbolos finales."""
    if "&" in texto:
        texto = html.unescape(texto)
    # El mojibake va antes que los invisibles: la "í" rota contiene un guion
    # invisible (U+00AD) y, si se quitara primero, ya no se podría reparar.
    texto = _reparar_mojibake(texto)
    texto = _INVISIBLES.sub("", unicodedata.normalize("NFC", texto))
    texto = " ".join(texto.split())
    return _BASURA_FINAL.sub("", texto)


def _clave(texto: object) -> str:
    """Forma de comparar textos: sin mayúsculas, tildes ni puntuación exterior."""
    sin_tildes = "".join(
        c for c in unicodedata.normalize("NFD", str(texto).casefold()) if not unicodedata.combining(c)
    )
    return " ".join(sin_tildes.split()).strip(".,;: ") or str(texto)


def _es_texto(serie: pd.Series) -> pd.Series:
    return serie.map(lambda v: isinstance(v, str)).astype(bool)


def _es_tipo_mixto(serie: pd.Series) -> bool:
    """True si la columna puede contener texto (no es ya número, fecha o booleano)."""
    return pd.api.types.is_object_dtype(serie) or pd.api.types.is_string_dtype(serie)


def _mapear_textos(serie: pd.Series, funcion: Callable[[str], object]) -> tuple[pd.Series, int]:
    """Aplica la función a los textos y devuelve la serie y cuántos cambiaron."""
    mascara = _es_texto(serie)
    textos = serie[mascara]
    # Se calcula una vez por valor distinto: en columnas con muchas
    # repeticiones es mucho más rápido que recorrer cada fila.
    mapa = {t: funcion(t) for t in textos.unique()}
    cambiados = sum(n for t, n in textos.value_counts().items() if mapa[t] != t)
    if cambiados:
        serie = serie.copy()
        serie[mascara] = pd.Series([mapa[t] for t in textos], index=textos.index, dtype=object)
    return serie, cambiados


def _celda_simple(valor: object) -> object:
    """Deja solo tipos conocidos; cualquier otro objeto (hora, lista...) pasa a texto."""
    # Un infinito o un número complejo no sirven para calcular: como texto, el
    # paso de tipos los trata como irreparables si la columna es numérica.
    if isinstance(valor, complex) or (isinstance(valor, float) and np.isinf(valor)):
        return str(valor)
    if isinstance(valor, (str, Number, np.bool_, date, pd.Timestamp)):
        return valor
    if valor is None or valor is pd.NaT or valor is pd.NA:
        return None
    return str(valor)


# ==========================================================================
# Estructura: columnas, filas y nulos
# ==========================================================================

def limpiar_nombres_columnas(nombres: list) -> list[str]:
    """Devuelve nombres limpios, no vacíos y únicos, en el mismo orden."""
    usados: set[str] = set()
    limpios = []
    for i, nombre in enumerate(nombres, start=1):
        base = " ".join(map(str, nombre)) if isinstance(nombre, tuple) else str(nombre)
        base = normalizar_texto(base)
        # pandas llama "Unnamed: 3" a las columnas sin encabezado.
        if not base or base.lower() == "nan" or re.fullmatch(r"Unnamed: \d+", base):
            base = f"columna_{i}"
        unico, n = base, 2
        while unico in usados:
            unico, n = f"{base}_{n}", n + 1
        usados.add(unico)
        limpios.append(unico)
    return limpios


def _paso_nombres(df: pd.DataFrame, registro: _Registro) -> pd.DataFrame:
    nuevos = limpiar_nombres_columnas(list(df.columns))
    for viejo, nuevo in zip(df.columns, nuevos):
        registro.cambio(nuevo, "Columna renombrada", int(viejo != nuevo), f"{viejo!r} -> {nuevo!r}")
    df = df.copy()
    df.columns = nuevos
    # Con filas numeradas de 0 a N-1 el registro siempre señala la fila original.
    return df.reset_index(drop=True)


def _paso_textos_y_nulos(df: pd.DataFrame, config: dict, registro: _Registro) -> pd.DataFrame:
    nulos = {str(n).strip().casefold() for n in config["nulos_texto"]}

    def a_nulo(texto: str) -> object:
        vacio = not texto or texto.casefold() in nulos or _SOLO_SIGNOS.fullmatch(texto)
        return None if vacio else texto

    for col in df.columns:
        if isinstance(df[col].dtype, pd.CategoricalDtype):
            df[col] = df[col].astype(object)
        if pd.api.types.is_float_dtype(df[col]):
            # Un infinito (p. ej. de una división entre cero) rompe medias y gráficas.
            infinitos = df[col].isin([np.inf, -np.inf])
            if infinitos.any():
                registro.eliminar_valores(df.loc[infinitos, col], "Valor infinito")
                df[col] = df[col].mask(infinitos)
            continue
        if not _es_tipo_mixto(df[col]):
            continue
        serie = df[col].astype(object).map(_celda_simple).astype(object)
        serie, n = _mapear_textos(serie, normalizar_texto)
        registro.cambio(col, "Texto normalizado", n, "Espacios, codificación y caracteres extraños")
        serie, n = _mapear_textos(serie, a_nulo)
        registro.cambio(col, "Nulos unificados", n, "Textos como 'N/A', '-' o vacíos")
        df[col] = serie
    return df


def _paso_estructura(df: pd.DataFrame, registro: _Registro) -> pd.DataFrame:
    """Elimina encabezados repetidos, columnas vacías y filas vacías."""
    # Al unir varios CSV es común que el encabezado quede repetido entre los datos.
    if df.shape[1] > 1:
        repetida = pd.Series(True, index=df.index)
        for col in df.columns:
            repetida &= df[col].astype(object).map(lambda v, c=col: isinstance(v, str) and v == c).astype(bool)
        registro.eliminar_filas(df.index[repetida], "Encabezado repetido")
        df = df[~repetida]

    vacias = df.columns[df.isna().all()]
    for col in vacias:
        registro.cambio(col, "Columna eliminada", 1, "Sin ningún dato")
    df = df.drop(columns=vacias)

    sin_datos = df.isna().all(axis=1)
    registro.eliminar_filas(df.index[sin_datos], "Fila vacía")
    return df[~sin_datos].copy()


# ==========================================================================
# Booleanos
# ==========================================================================

def _a_booleanos(serie: pd.Series, config: dict) -> pd.Series | None:
    """Convierte Sí/No, True/False, S/N... o devuelve None si no es booleana."""
    basicos = {_clave(v): True for v in config["verdaderos"]} | {_clave(v): False for v in config["falsos"]}
    afines = {_clave(v): True for v in config["verdaderos_afines"]}
    afines |= {_clave(v): False for v in config["falsos_afines"]}

    def clave(valor: object) -> str:
        # 1 y 1.0 (Excel) deben compararse igual que "1".
        if isinstance(valor, Number) and not isinstance(valor, (bool, np.bool_)) and valor == int(valor):
            valor = int(valor)
        return _clave(valor)

    claves = serie.dropna().map(clave)
    presentes = set(claves)
    # Solo 0 y 1: se deja como número; si es binaria lo decide roles.py.
    # Solo "Aprobado"/"Reprobado": se conserva la etiqueta, que dice más que True.
    if not (presentes & basicos.keys()) - {"0", "1"}:
        return None
    convertidos = claves.map(basicos | afines)
    if convertidos.notna().mean() <= config["umbral_booleano"] or convertidos.nunique() < 2:
        return None
    return convertidos.reindex(serie.index).astype("boolean")


# ==========================================================================
# Números
# ==========================================================================

_NUMERO = re.compile(
    r"(?P<par>\()?\s*(?P<s1>[-+])?\s*(?P<pre>[$€£¥]|US\$|USD|EUR)?\s*(?P<s2>[-+])?\s*"
    r"(?P<num>\d[\d.,]*|[.,]\d+)(?P<exp>[eE][-+]?\d+)?\s*(?P<suf>[^\d()]*)(?(par)\))",
)
_ORDINALES = {"°", "º", "ª", "ro", "er", "do", "to", "vo", "mo", "no", "st", "nd", "rd", "th"}
_MONEDAS = {"$": "usd", "us$": "usd", "usd": "usd", "€": "eur", "eur": "eur", "£": "gbp", "¥": "jpy"}
_PALABRAS = {
    palabra: str(valor)
    for valor, palabra in enumerate(
        "cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince "
        "dieciseis diecisiete dieciocho diecinueve veinte veintiuno veintidos veintitres veinticuatro "
        "veinticinco veintiseis veintisiete veintiocho veintinueve treinta".split()
    )
} | {"cuarenta": "40", "cincuenta": "50", "sesenta": "60", "setenta": "70", "ochenta": "80",
     "noventa": "90", "cien": "100"}


def _clave_unidad(unidad: str) -> str:
    # Una sola letra distingue mayúsculas: "5 g" son gramos, pero "5G" no.
    if len(unidad) == 1:
        return unidad
    clave = _clave(unidad)
    return clave[:-1] if len(clave) > 2 and clave.endswith("s") else clave


def _partir_numero(texto: str, unidades: set[str]) -> tuple[str, str, str, str] | None:
    """Separa un texto en (signo, dígitos, exponente, unidad); None si no es número."""
    palabra = _PALABRAS.get(_clave(texto))
    if palabra:
        return "", palabra, "", ""
    texto = texto.replace("−", "-")
    # Espacio o apóstrofo como separador de miles: "1 234 567", "1'234".
    texto = re.sub(r"(?<=\d)[ '’](?=\d{3}(?!\d))", "", texto)
    m = _NUMERO.fullmatch(texto)
    if not m:
        return None
    sufijo = m["suf"].strip()
    moneda = _MONEDAS.get((m["pre"] or sufijo).lower())
    if m["pre"] and sufijo:
        return None
    if moneda:
        unidad = moneda
    elif not sufijo or sufijo.lower().strip(".") in _ORDINALES:
        unidad = ""
    elif _clave_unidad(sufijo) in unidades:
        unidad = _clave_unidad(sufijo)
    else:
        return None
    # En contabilidad, (120) significa -120.
    negativo = bool(m["par"]) or "-" in (m["s1"], m["s2"])
    return "-" if negativo else "", m["num"], m["exp"] or "", unidad


def _pista_separadores(num: str) -> dict[str, str]:
    """Indica qué papel cumplen '.' y ',' cuando el número no deja dudas."""
    if "." in num and "," in num:
        decimal = max(".,", key=num.rfind)
        return {decimal: "decimal", "," if decimal == "." else ".": "miles"}
    sep = next((s for s in ".," if s in num), None)
    if sep is None or re.fullmatch(rf"[1-9]\d{{0,2}}\{sep}\d{{3}}", num):
        return {}  # Sin separador, o ambiguo: "1,234" puede ser 1.234 o 1234.
    return {sep: "miles" if num.count(sep) > 1 else "decimal"}


def _papel_separadores(numeros: Counter) -> dict[str, str | None]:
    """Decide el papel de '.' y ',' mirando toda la columna.

    Un "1,234" aislado es ambiguo, pero si en la misma columna hay un "8,5" la
    coma es decimal. Sin pistas, la coma separa miles y el punto decimales. Si
    las pistas se contradicen, el valor ambiguo queda sin resolver (None).
    """
    votos = {".": set(), ",": set()}
    for num in numeros:
        for sep, papel in _pista_separadores(num).items():
            votos[sep].add(papel)
    por_defecto = {".": "decimal", ",": "miles"}
    return {s: (v.pop() if len(v) == 1 else None if v else por_defecto[s]) for s, v in votos.items()}


def _valor_numerico(num: str, papeles: dict[str, str | None]) -> float | None:
    papeles = {**papeles, **_pista_separadores(num)}
    decimal = next((s for s in ".," if s in num and papeles[s] == "decimal"), None)
    if any(s in num and papeles[s] is None for s in ".,"):
        return None
    entero, _, fraccion = num.rpartition(decimal) if decimal else (num, "", "")
    if "." in entero or "," in entero:
        # Los miles deben ir en grupos de tres; "1.2.3" o "12,34,5" no son números.
        if not re.fullmatch(r"\d{1,3}([.,])\d{3}(?:\1\d{3})*", entero):
            return None
        entero = re.sub(r"[.,]", "", entero)
    if not fraccion.isdigit() and fraccion:
        return None
    return float(f"{entero or 0}.{fraccion or 0}")


def _a_numeros(serie: pd.Series, config: dict) -> tuple[pd.Series, str] | None:
    """Devuelve (números, unidad) o None si la columna no es numérica."""
    valores = serie.dropna()
    textos = valores[_es_texto(valores)]
    conteo = Counter(textos)
    codigos = sum(n for t, n in conteo.items() if parece_codigo(t))
    if codigos / len(valores) > config["max_proporcion_codigos"]:
        return None

    unidades = {_clave_unidad(u) for u in config["unidades"]}
    partes = {t: _partir_numero(t, unidades) for t in conteo}
    partes = {t: p for t, p in partes.items() if p}
    # Solo se acepta la unidad más usada: quitarla sin más en "5 kg" y "500 g"
    # daría 5 y 500, que no son comparables.
    por_unidad = Counter()
    for t, p in partes.items():
        if p[3]:
            por_unidad[p[3]] += conteo[t]
    unidad = por_unidad.most_common(1)[0][0] if por_unidad else ""
    partes = {t: p for t, p in partes.items() if p[3] in ("", unidad)}

    papeles = _papel_separadores(Counter(p[1] for p in partes.values()))
    mapa = {}
    for t, (signo, num, exponente, _) in partes.items():
        numero = _valor_numerico(num, papeles)
        if numero is not None:
            mapa[t] = float(f"{signo}{numero!r}") * float(f"1{exponente or 'e0'}")

    def convertir(valor: object) -> float:
        if isinstance(valor, str):
            return mapa.get(valor, np.nan)
        # Los números que ya venían como tales (Excel) se respetan tal cual.
        es_numero = isinstance(valor, Number) and not isinstance(valor, (bool, np.bool_))
        return float(valor) if es_numero else np.nan

    numeros = valores.map(convertir).astype(float).replace([np.inf, -np.inf], np.nan)
    if numeros.notna().mean() <= config["umbral_tipo"]:
        return None
    # En el registro se muestra la unidad como está escrita en la configuración.
    nombre_unidad = next((u for u in config["unidades"] if _clave_unidad(u) == unidad), unidad)
    return numeros.reindex(serie.index), nombre_unidad


def _enteros_si_posible(serie: pd.Series) -> pd.Series:
    """Pasa a int64 si no hay nulos ni decimales (con nulos, pandas necesita float)."""
    if serie.notna().all() and (serie % 1 == 0).all() and serie.abs().max() < 2**53:
        return serie.astype("int64")
    return serie


# ==========================================================================
# Fechas
# ==========================================================================

_HORA = (
    r"(?:[T ,]+(?P<h>\d{1,2}):(?P<mi>\d{2})(?::(?P<s>\d{2})(?:[.,]\d+)?)?"
    r"\s*(?P<ap>[ap])?(?:\.?\s?m\.?)?\s*(?:Z|UTC|[-+]\d{2}:?\d{2})?)?"
)
_FORMATOS_FECHA = {
    "amd": re.compile(r"(?P<a>\d{4})([-/. ])(?P<m>\d{1,2})\2(?P<d>\d{1,2})" + _HORA, re.I),
    "compacta": re.compile(r"(?P<a>(?:19|20)\d{2})(?P<m>\d{2})(?P<d>\d{2})"),
    "ambigua": re.compile(r"(?P<x>\d{1,2})(?P<sep>[-/. ])(?P<y>\d{1,2})(?P=sep)(?P<a>\d{4}|\d{2})" + _HORA, re.I),
    "dia_mes": re.compile(
        r"(?:[^\W\d]+,?\s+)?(?P<d>\d{1,2})[-/. ]*(?:de\s+)?(?P<mes>[^\W\d]{3,})\.?[-/., ]*(?:del?\s+)?"
        r"(?P<a>\d{4}|\d{2})" + _HORA, re.I),
    "mes_dia": re.compile(
        r"(?:[^\W\d]+,\s+)?(?P<mes>[^\W\d]{3,})\.?\s+(?P<d>\d{1,2})(?:st|nd|rd|th)?,?\s+(?P<a>\d{4})" + _HORA, re.I),
    "excel": re.compile(r"(?P<serie>\d{5})(?:\.\d+)?"),
}
_MESES = [
    ("enero", 1), ("january", 1), ("febrero", 2), ("february", 2), ("marzo", 3), ("march", 3),
    ("abril", 4), ("april", 4), ("mayo", 5), ("junio", 6), ("june", 6), ("julio", 7), ("july", 7),
    ("agosto", 8), ("august", 8), ("septiembre", 9), ("setiembre", 9), ("september", 9),
    ("octubre", 10), ("october", 10), ("noviembre", 11), ("november", 11), ("diciembre", 12), ("december", 12),
]


def _numero_mes(nombre: str) -> int | None:
    """Acepta el nombre completo o abreviado, en español o inglés."""
    clave = _clave(nombre)
    return next((n for mes, n in _MESES if len(clave) >= 3 and mes.startswith(clave)), None)


def _reconocer_fecha(texto: str) -> tuple[str, dict] | None:
    for formato, patron in _FORMATOS_FECHA.items():
        m = patron.fullmatch(texto)
        if m:
            return formato, m.groupdict()
    return None


def _orden_dia_mes(reconocidas: dict, conteo: Counter, dia_primero: bool) -> dict[str, bool]:
    """Decide, por separador, si 03/04/2022 es 3 de abril o 4 de marzo.

    Las fechas con un número mayor que 12 no dejan dudas (25/04 solo puede ser
    día/mes) y sirven para interpretar las demás con el mismo separador.
    """
    votos = Counter()
    for texto, (formato, p) in reconocidas.items():
        if formato == "ambigua":
            x, y = int(p["x"]), int(p["y"])
            if x > 12 >= y:
                votos[p["sep"]] += conteo[texto]
            elif y > 12 >= x:
                votos[p["sep"]] -= conteo[texto]
    return {sep: votos[sep] > 0 if votos[sep] else dia_primero for sep in "-/. "}


def _construir_fecha(formato: str, p: dict, orden: dict[str, bool], config: dict) -> datetime | None:
    """Arma la fecha; None si no existe (31/02/2022) o su año no es razonable."""
    try:
        if formato == "excel":
            # Excel guarda las fechas como días transcurridos desde el 30/12/1899.
            fecha = datetime(1899, 12, 30) + timedelta(days=int(p["serie"]))
        else:
            anio = int(p["a"])
            if anio < 100:
                anio += 2000 if anio < 69 else 1900
            if formato == "ambigua":
                x, y = int(p["x"]), int(p["y"])
                dia_primero = orden[p["sep"]]
                # Un número mayor que 12 no puede ser el mes: manda sobre el orden general.
                if x > 12 or y > 12:
                    dia_primero = x > 12
                dia, mes = (x, y) if dia_primero else (y, x)
            else:
                dia = int(p["d"])
                mes = _numero_mes(p["mes"]) if "mes" in p else int(p["m"])
            hora = int(p.get("h") or 0)
            if p.get("ap"):
                hora = hora % 12 + (12 if p["ap"].lower() == "p" else 0)
            fecha = datetime(anio, mes, dia, hora, int(p.get("mi") or 0), int(p.get("s") or 0))
    except (ValueError, TypeError):
        return None
    return fecha if config["anio_min"] <= fecha.year <= config["anio_max"] else None


def _a_fechas(serie: pd.Series, config: dict) -> pd.Series | None:
    """Convierte una columna con uno o varios formatos de fecha, o devuelve None.

    No basta con pd.to_datetime(errors="coerce"): deduce un único formato del
    primer valor y anula todas las fechas escritas de otra manera.
    """
    def a_texto(valor: object) -> str:
        if isinstance(valor, (date, pd.Timestamp)):
            return valor.strftime("%Y-%m-%d %H:%M:%S")
        if isinstance(valor, float) and valor.is_integer():
            return str(int(valor))
        return str(valor)

    textos = serie.dropna().map(a_texto)
    conteo = Counter(textos)
    reconocidas = {t: r for t in conteo if (r := _reconocer_fecha(t))}
    # 20220105 o 44562 solo se aceptan como fecha si la mayoría de la columna
    # tiene un formato de fecha claro; solos podrían ser códigos o cantidades.
    claras = sum(conteo[t] for t, (formato, _) in reconocidas.items() if formato not in ("compacta", "excel"))
    if claras / len(textos) <= 0.5:
        return None
    orden = _orden_dia_mes(reconocidas, conteo, config["dia_primero"])
    mapa = {t: _construir_fecha(formato, p, orden, config) for t, (formato, p) in reconocidas.items()}
    fechas = pd.to_datetime(textos.map(mapa), errors="coerce")
    if fechas.notna().mean() <= config["umbral_tipo"]:
        return None
    return fechas.reindex(serie.index)


# ==========================================================================
# Categorías
# ==========================================================================

def _a_una_edicion(a: str, b: str) -> bool:
    """True si se pasa de a hasta b con un solo error de tecleo.

    Cuenta una letra de más, de menos, cambiada o dos vecinas intercambiadas.
    """
    if abs(len(a) - len(b)) > 1 or a == b:
        return False
    i = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    if len(a) == len(b):
        return a[i + 1:] == b[i + 1:] or (a[i:i + 2] == b[i:i + 2][::-1] and a[i + 2:] == b[i + 2:])
    corta, larga = sorted((a, b), key=len)
    return corta[i:] == larga[i + 1:]


def _corregir_erratas(conteo: Counter, config: dict) -> dict[str, str]:
    """Asocia cada clave poco frecuente con la frecuente de la que parece errata."""
    correcciones = {}
    for rara, n in conteo.items():
        # Condiciones estrictas para no unir palabras distintas: solo letras,
        # misma inicial y final (evita Paul/Paula o legal/ilegal), mucha
        # diferencia de frecuencia y un único candidato posible.
        candidatas = [
            c for c, total in conteo.items()
            if total >= n * config["errata_frecuencia_min"]
            and len(c) >= config["errata_largo_min"]
            and rara.replace(" ", "").isalpha() and c.replace(" ", "").isalpha()
            and rara[0] == c[0] and rara[-1] == c[-1]
            and _a_una_edicion(rara, c)
        ]
        if len(candidatas) == 1:
            correcciones[rara] = candidatas[0]
    return correcciones


def unificar_categorias(serie: pd.Series, config: dict) -> tuple[pd.Series, int, str]:
    """Une las variantes de escritura en la forma más frecuente.

    Devuelve (serie, valores cambiados, detalle). No toca columnas con muchos
    valores distintos (nombres, comentarios): ahí no hay categorías que unir.
    """
    formas = Counter(serie[_es_texto(serie)])
    grupos = Counter()
    for forma, n in formas.items():
        grupos[_clave(forma)] += n
    total = sum(formas.values())
    if not total or len(grupos) > config["max_categorias"] or (
        len(grupos) / total > config["max_proporcion_categorias"]
    ):
        return serie, 0, ""

    erratas = _corregir_erratas(grupos, config) if config["corregir_erratas"] else {}
    # Forma elegida por grupo: la más frecuente; si empatan, la que no está
    # toda en mayúsculas o minúsculas, y después la que conserva las tildes.
    elegida: dict[str, str] = {}
    def prioridad(forma: str) -> tuple:
        return formas[forma], not (forma.isupper() or forma.islower()), not forma.isascii(), forma

    for forma in sorted(formas, key=prioridad, reverse=True):
        elegida.setdefault(_clave(forma), forma)

    def unificar(texto: str) -> str:
        clave = _clave(texto)
        return elegida[erratas.get(clave, clave)]

    serie, n = _mapear_textos(serie, unificar)
    detalle = ", ".join(f"{f!r} -> {unificar(f)!r}" for f in formas if unificar(f) != f)
    return serie, n, detalle


# ==========================================================================
# Pasos por columna
# ==========================================================================

def _por_columna(opciones: dict, columnas: pd.Index) -> dict:
    """Asocia las opciones por columna sin exigir mayúsculas ni tildes exactas."""
    claves = {_clave(c): c for c in columnas}
    return {claves[_clave(c)]: v for c, v in opciones.items() if _clave(c) in claves}


def _paso_equivalencias(df: pd.DataFrame, config: dict, registro: _Registro) -> pd.DataFrame:
    for col, grupos in _por_columna(config.get("equivalencias", {}), df.columns).items():
        mapa = {_clave(v): final for final, variantes in grupos.items() for v in [final, *variantes]}
        serie = df[col].astype(object)
        nueva = serie.map(lambda v: v if pd.isna(v) else mapa.get(_clave(v), v)).astype(object)
        cambiados = (nueva != serie) & serie.notna()
        registro.cambio(col, "Equivalencias aplicadas", cambiados.sum(), "Definidas en la configuración")
        df[col] = nueva
    return df


def _paso_tipos(df: pd.DataFrame, config: dict, registro: _Registro) -> pd.DataFrame:
    for col in df.columns:
        original = df[col]
        if not _es_tipo_mixto(original) or original.isna().all():
            continue
        unidad = ""
        # El orden importa: "1"/"0" mezclados con "Sí"/"No" son booleanos, y
        # 20220105 en una columna de números es un número.
        if (nueva := _a_booleanos(original, config)) is not None:
            tipo = "booleano"
        elif (numeros := _a_numeros(original, config)) is not None:
            tipo, (nueva, unidad) = "número", numeros
        elif (nueva := _a_fechas(original, config)) is not None:
            tipo = "fecha"
        else:
            df[col] = _como_texto(original)
            continue
        perdidos = original[original.notna() & nueva.isna()]
        registro.eliminar_valores(perdidos, f"No se puede interpretar como {tipo}")
        detalle = tipo + (f"; unidad retirada: {unidad}" if unidad else "")
        registro.cambio(col, "Tipo convertido", nueva.notna().sum(), detalle)
        df[col] = nueva
    return df


def _como_texto(serie: pd.Series) -> pd.Series:
    """Deja la columna solo con texto, para no mezclar 5 con "5"."""
    def convertir(valor: object) -> object:
        if pd.isna(valor):
            return None
        if isinstance(valor, float) and valor.is_integer():
            return str(int(valor))
        return str(valor)

    return serie.map(convertir).astype(object)


def _paso_categorias(df: pd.DataFrame, config: dict, registro: _Registro) -> pd.DataFrame:
    for col in df.columns:
        if _es_tipo_mixto(df[col]):
            df[col], n, detalle = unificar_categorias(df[col], config)
            registro.cambio(col, "Categorías unificadas", n, detalle)
    return df


def _paso_rangos(df: pd.DataFrame, config: dict, registro: _Registro) -> pd.DataFrame:
    """Elimina valores fuera del rango indicado.

    Los límites los da el usuario: ningún programa puede saber por sí solo que
    una edad de 999 es imposible y un precio de 999 no.
    """
    for col, (minimo, maximo) in _por_columna(config.get("rangos", {}), df.columns).items():
        es_fecha = pd.api.types.is_datetime64_any_dtype(df[col])
        es_numero = pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col])
        if not (es_fecha or es_numero):
            registro.cambio(col, "Rango no aplicado", 1, "La columna no es numérica ni de fechas")
            continue
        try:
            if es_fecha:
                minimo, maximo = pd.Timestamp(minimo), pd.Timestamp(maximo)
            fuera = df[col].notna() & ~df[col].between(minimo, maximo)
        except (ValueError, TypeError):
            raise ErrorLimpieza(f"El rango de '{col}' no corresponde al tipo de la columna.") from None
        registro.eliminar_valores(df.loc[fuera, col], f"Fuera del rango [{minimo}, {maximo}]")
        df[col] = df[col].mask(fuera)
    return df


def _paso_filas(df: pd.DataFrame, config: dict, registro: _Registro) -> pd.DataFrame:
    """Elimina filas casi vacías y duplicados exactos."""
    casi_vacias = df.isna().mean(axis=1) > config["max_nulos_fila"]
    registro.eliminar_filas(df.index[casi_vacias], "Casi todos sus valores son nulos")
    df = df[~casi_vacias]

    repetidas = df.duplicated()
    if not config["eliminar_duplicados"] or not repetidas.any():
        return df
    # Sin una columna que identifique cada registro, dos filas iguales pueden ser
    # dos casos reales (dos personas de 20 años de Loja): borrarlas falsearía los conteos.
    if (df.nunique() / len(df)).max() < config["umbral_identificador"]:
        registro.cambio("(filas)", "Duplicados conservados", repetidas.sum(),
                        "No hay una columna identificadora: podrían ser registros distintos")
        return df
    registro.eliminar_filas(df.index[repetidas], "Fila duplicada")
    return df[~repetidas]


def _ajustar_tipos_finales(df: pd.DataFrame) -> pd.DataFrame:
    """Elige el tipo de pandas más simple para cada columna ya limpia."""
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_float_dtype(df[col]):
            df[col] = _enteros_si_posible(df[col])
        elif df[col].dtype == "boolean" and df[col].notna().all():
            df[col] = df[col].astype(bool)
        elif pd.api.types.is_object_dtype(df[col]):
            df[col] = df[col].infer_objects()
    return df


# ==========================================================================
# Punto de entrada
# ==========================================================================

def limpiar(df: pd.DataFrame, config: dict | None = None) -> ResultadoLimpieza:
    """Limpia y normaliza cualquier DataFrame, sin modificar el original.

    config: opciones que reemplazan a las de [limpieza] en config.toml. Además
    de las de ese archivo admite, por columna:
      - "rangos": {"edad": [15, 100]}
      - "equivalencias": {"genero": {"Femenino": ["F", "Mujer"]}}

    Lanza ErrorLimpieza si no hay datos o si nada es aprovechable.
    """
    if not isinstance(df, pd.DataFrame):
        raise ErrorLimpieza(f"Se esperaba un DataFrame y se recibió: {type(df).__name__}.")
    if df.empty:
        raise ErrorLimpieza("No hay datos para limpiar.")
    config = _preparar_config(config)
    registro = _Registro()

    datos = _paso_nombres(df, registro)
    datos = _paso_textos_y_nulos(datos, config, registro)
    datos = _paso_estructura(datos, registro)
    if datos.empty:
        raise ErrorLimpieza("El archivo no contiene ningún dato aprovechable.")
    datos = _paso_equivalencias(datos, config, registro)
    datos = _paso_tipos(datos, config, registro)
    datos = _paso_categorias(datos, config, registro)
    datos = _paso_rangos(datos, config, registro)
    datos = _paso_filas(datos, config, registro)
    if datos.empty:
        raise ErrorLimpieza("Después de la limpieza no quedó ninguna fila aprovechable.")

    datos = _ajustar_tipos_finales(datos.reset_index(drop=True))
    datos.attrs = dict(df.attrs)
    return registro.resultado(datos)
