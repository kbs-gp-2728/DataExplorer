"""


Módulo de carga de archivos CSV y Excel (.xlsx) a un DataFrame de pandas.

Proceso:
1. cargar_archivo() recibe el archivo: una ruta, bytes o un objeto con read()
   (como el UploadedFile de Streamlit).
2. _obtener_bytes_y_nombre() lo convierte siempre a (bytes, nombre), para que
   el resto del código trabaje con una sola forma de entrada.
3. validar_extension() decide si es CSV o Excel según la extensión.
4. validar_tamano() rechaza archivos vacíos o más grandes que el máximo.
5. Según el tipo:
   - CSV: leer_csv() detecta la codificación (detectar_codificacion), el
     separador (detectar_separador) y el separador decimal, y lo lee con pandas.
   - Excel: leer_excel() comprueba que sea un ZIP válido, que la hoja exista
     y la lee con openpyxl.
   En ambos, las cédulas, teléfonos y códigos se conservan como texto para no
   perder ceros iniciales ni dígitos (parece_codigo).
6. Si el resultado no tiene filas o columnas, se rechaza.

Todos los errores se lanzan como ErrorCarga, con un mensaje en español listo
para mostrarse al usuario en la interfaz. Los límites (tamaño, extensiones,
codificaciones, separadores) se leen de la sección [carga] de config.toml, así
que se cambian sin tocar el código.


"""

from __future__ import annotations

import csv
import io
import re
import tomllib
from collections import Counter
from pathlib import Path
from typing import BinaryIO

import pandas as pd

# Ruta a config.toml calculada desde este archivo (src/ -> raíz del proyecto);
# así funciona sin importar desde qué carpeta se ejecute la app o pytest.
RUTA_CONFIG = Path(__file__).resolve().parent.parent / "config.toml"
# Los 4 bytes con que empieza todo ZIP. Un .xlsx es un ZIP por dentro, así que
# sirve para detectar archivos con extensión .xlsx que en realidad no lo son.
FIRMA_ZIP = b"PK\x03\x04"


# Hereda de ValueError para que el código que ya captura ValueError lo atrape,
# y tener un tipo propio permite a la app distinguir errores "del usuario"
# (archivo mal formado) de errores del programa.
class ErrorCarga(ValueError):
    """Error con un mensaje pensado para mostrarse directamente al usuario."""


def leer_config_carga(ruta: Path | str = RUTA_CONFIG) -> dict:
    """Devuelve la sección [carga] de config.toml."""
    # tomllib exige abrir en modo binario ("rb"); es la librería estándar de
    # Python 3.11+, por eso no hace falta instalar nada para leer TOML.
    with open(ruta, "rb") as f:
        return tomllib.load(f)["carga"]


def _obtener_bytes_y_nombre(archivo, nombre: str | None) -> tuple[bytes, str]:
    """Convierte cualquier entrada admitida en (bytes, nombre del archivo)."""
    if isinstance(archivo, (str, Path)):
        ruta = Path(archivo)
        if not ruta.is_file():
            raise ErrorCarga(f"No se encontró el archivo: {ruta}")
        return ruta.read_bytes(), nombre or ruta.name
    if isinstance(archivo, (bytes, bytearray)):
        # Sin nombre no hay extensión, y sin extensión no se sabe si es CSV o Excel.
        if not nombre:
            raise ErrorCarga("Falta el nombre del archivo para identificar su formato.")
        return bytes(archivo), nombre
    if hasattr(archivo, "read"):
        nombre = nombre or getattr(archivo, "name", None)
        if not nombre:
            raise ErrorCarga("Falta el nombre del archivo para identificar su formato.")
        # Vuelve al inicio: si el archivo ya se leyó antes (Streamlit lo hace al
        # mostrarlo), read() devolvería vacío y parecería un archivo sin datos.
        if hasattr(archivo, "seek"):
            archivo.seek(0)
        return archivo.read(), str(nombre)
    raise ErrorCarga(f"Tipo de entrada no admitido: {type(archivo).__name__}")


def validar_extension(nombre: str, config: dict) -> str:
    """Devuelve 'csv' o 'excel' según la extensión, o lanza ErrorCarga."""
    # .lower() para aceptar DATOS.CSV o Notas.XLSX igual que en minúsculas.
    ext = Path(nombre).suffix.lower()
    if ext in config["extensiones_csv"]:
        return "csv"
    if ext in config["extensiones_excel"]:
        return "excel"
    admitidas = ", ".join(config["extensiones_csv"] + config["extensiones_excel"])
    if not ext:
        raise ErrorCarga(f"El archivo '{nombre}' no tiene extensión. Formatos admitidos: {admitidas}.")
    raise ErrorCarga(f"Formato '{ext}' no admitido. Formatos admitidos: {admitidas}.")


def validar_tamano(n_bytes: int, config: dict) -> None:
    """Rechaza archivos vacíos o que superan tamano_max_mb de config.toml."""
    if n_bytes == 0:
        raise ErrorCarga("El archivo está vacío.")
    maximo_mb = config["tamano_max_mb"]
    # Se compara en bytes (1 MB = 1024 * 1024 bytes) para no perder precisión.
    if n_bytes > maximo_mb * 1024 * 1024:
        tam_mb = n_bytes / (1024 * 1024)
        raise ErrorCarga(
            f"El archivo pesa {tam_mb:.1f} MB y supera el máximo permitido de {maximo_mb} MB."
        )


def detectar_codificacion(contenido: bytes, codificaciones: list[str]) -> str:
    """Devuelve la primera codificación de la lista que decodifica sin errores."""
    # El orden de la lista importa: utf-8-sig va primero porque es la más
    # estricta (falla si los bytes no son UTF-8 válido) y latin-1 va al final
    # porque decodifica cualquier cosa, así que funciona como último recurso.
    for cod in codificaciones:
        try:
            contenido.decode(cod)
            return cod
        except UnicodeDecodeError:
            continue
    raise ErrorCarga(
        "No se pudo determinar la codificación del CSV. Guárdelo como UTF-8 e inténtelo de nuevo."
    )


def detectar_separador(texto: str, separadores: list[str], lineas_muestra: int) -> str:
    """Elige el separador que produce el número de columnas más constante (y mayor que 1).

    Si ningún candidato da más de una columna, el archivo tiene una sola columna
    y se devuelve el primer separador de la lista.
    """
    # Solo se analizan las primeras líneas no vacías: basta para decidir y evita
    # recorrer un archivo de muchos MB.
    lineas = [l for l in texto.splitlines()[:lineas_muestra] if l.strip()]
    mejor, mejor_puntaje = separadores[0], (0.0, 0)
    for sep in separadores:
        # Se usa csv.reader (no un simple split) para respetar las comillas:
        # en "Pérez, Ana" la coma de dentro no cuenta como separador.
        conteos = [len(fila) for fila in csv.reader(lineas, delimiter=sep)]
        if not conteos:
            continue
        columnas, frecuencia = Counter(conteos).most_common(1)[0]
        if columnas < 2:
            continue
        # Puntaje = (proporción de filas con el mismo número de columnas, columnas).
        # Gana el separador más regular; si empatan, el que da más columnas.
        # Así "Ana;8,5" elige ';' aunque la coma también aparezca.
        puntaje = (frecuencia / len(conteos), columnas)
        if puntaje > mejor_puntaje:
            mejor, mejor_puntaje = sep, puntaje
    return mejor


def parece_codigo(valor: object) -> bool:
    """True si el texto es una cédula, teléfono o código que no debe ser número.

    Como número, "0102345678" perdería el cero inicial, y con más de 15 dígitos
    un decimal de 64 bits ya no puede guardar todas las cifras.
    """
    if not isinstance(valor, str):
        return False
    digitos = valor.replace(" ", "")
    return bool(re.fullmatch(r"\+?0\d+", digitos)) or (digitos.isdigit() and len(digitos) > 15)


def _conservar_codigos_csv(df: pd.DataFrame, texto: str, opciones: dict) -> pd.DataFrame:
    """Recupera como texto las columnas de códigos que pandas leyó como números."""
    numericas = [i for i, tipo in enumerate(df.dtypes) if pd.api.types.is_numeric_dtype(tipo)]
    # Búsqueda rápida previa: la segunda lectura solo se hace si en el archivo
    # hay algún número que empiece en 0 (sin ser decimal) o muy largo.
    posible = re.search(r"(?<![\d.\-/:])0\d|\d{16}", texto)
    if not numericas or not posible:
        return df
    crudo = pd.read_csv(io.StringIO(texto), dtype=object, **opciones)
    for i in numericas:
        # Basta un código: dejar texto no pierde nada, y limpieza.py lo convierte
        # a número si resulta ser un caso aislado.
        if crudo.iloc[:, i].map(parece_codigo).any():
            df[df.columns[i]] = crudo.iloc[:, i].infer_objects()
    return df


def _inferir_tipos_excel(df: pd.DataFrame) -> pd.DataFrame:
    """Asigna el tipo de cada columna leída sin convertir, respetando los códigos."""
    for col in df.columns:
        serie = df[col].infer_objects()
        es_texto = serie.map(lambda v: isinstance(v, str))
        es_booleano = serie.map(lambda v: isinstance(v, bool))
        if es_texto.any() and not es_booleano.any() and not serie.map(parece_codigo).any():
            # Números guardados como texto en Excel ("5"): se convierten solo si
            # toda la columna es numérica.
            try:
                serie = pd.to_numeric(serie)
            except (ValueError, TypeError):
                pass
        df[col] = serie
    return df


def leer_csv(contenido: bytes, config: dict) -> pd.DataFrame:
    """Lee un CSV detectando codificación, separador y separador decimal."""
    # Un byte nulo en el inicio indica un archivo binario (imagen, Excel, etc.)
    # renombrado a .csv; mejor rechazarlo con un mensaje claro que con basura.
    if b"\x00" in contenido[:8192]:
        raise ErrorCarga("El archivo no parece un CSV de texto (contiene datos binarios).")
    codificacion = detectar_codificacion(contenido, config["codificaciones"])
    texto = contenido.decode(codificacion)
    if not texto.strip():
        raise ErrorCarga("El archivo CSV no contiene datos.")
    sep = detectar_separador(texto, config["separadores"], config["lineas_muestra"])
    # Excel en español guarda los CSV con ';' y usa la coma como decimal (8,5);
    # sin esto, las notas se leerían como texto en lugar de números.
    opciones = {"sep": sep, "decimal": "," if sep == ";" else "."}
    try:
        df = pd.read_csv(io.StringIO(texto), **opciones)
        df = _conservar_codigos_csv(df, texto, opciones)
    except pd.errors.EmptyDataError:
        raise ErrorCarga("El archivo CSV no contiene datos.") from None
    except pd.errors.ParserError as e:
        # "from None" oculta la traza interna de pandas: el usuario solo ve el
        # mensaje en español.
        raise ErrorCarga(
            f"El CSV tiene filas con distinto número de columnas (separador detectado: {sep!r}). "
            f"Detalle: {e}"
        ) from None
    # df.attrs guarda metadatos junto al DataFrame, para mostrarlos luego en la app.
    df.attrs.update(codificacion=codificacion, separador=sep)
    return df


def _abrir_excel(contenido: bytes) -> pd.ExcelFile:
    """Abre un .xlsx sin leer sus hojas, o lanza ErrorCarga si no es válido."""
    # Comprobación rápida antes de llamar a openpyxl: si no empieza como ZIP,
    # no es un .xlsx (por ejemplo, un CSV con la extensión cambiada).
    if not contenido.startswith(FIRMA_ZIP):
        raise ErrorCarga("El archivo no es un Excel .xlsx válido (puede estar dañado o tener otra extensión).")
    try:
        return pd.ExcelFile(io.BytesIO(contenido), engine="openpyxl")
    # Se captura Exception porque un ZIP corrupto o un XML inválido lanzan
    # errores de tipos muy distintos según la librería interna que falle.
    except Exception as e:
        raise ErrorCarga(f"No se pudo leer el archivo Excel (¿está dañado?): {e}") from None


def listar_hojas(contenido: bytes) -> list[str]:
    """Devuelve los nombres de las hojas de un .xlsx, para que el usuario elija."""
    return _abrir_excel(contenido).sheet_names


def leer_excel(contenido: bytes, hoja: int | str = 0) -> pd.DataFrame:
    """Lee una hoja de un .xlsx (por índice o por nombre)."""
    libro = _abrir_excel(contenido)
    hojas = libro.sheet_names
    # La hoja puede pedirse por nombre ("Notas") o por posición (0, 1, ...).
    existe = hoja in hojas if isinstance(hoja, str) else 0 <= hoja < len(hojas)
    if not existe:
        raise ErrorCarga(f"No se encontró la hoja {hoja!r}. Hojas disponibles: {', '.join(hojas)}.")
    try:
        # dtype=object evita que pandas convierta "0102345678" en 102345678.
        df = _inferir_tipos_excel(pd.read_excel(libro, sheet_name=hoja, dtype=object))
    except Exception as e:
        raise ErrorCarga(f"No se pudo leer la hoja {hoja!r} del Excel: {e}") from None
    df.attrs.update(hoja=hoja)
    return df


def cargar_archivo(
    archivo: str | Path | bytes | BinaryIO,
    nombre: str | None = None,
    hoja: int | str = 0,
    config: dict | None = None,
) -> pd.DataFrame:
    """Carga un CSV o un Excel .xlsx y devuelve un DataFrame.

    archivo: ruta, bytes u objeto con read() (p. ej. UploadedFile de Streamlit).
    nombre: nombre del archivo; obligatorio si archivo son bytes sin nombre.
    hoja: hoja a leer en Excel (índice o nombre). Por defecto, la primera.
    config: sección [carga]; si es None se lee de config.toml.
    """
    # Permitir pasar config permite a las pruebas usar otros límites
    # (por ejemplo, un tamaño máximo diminuto) sin modificar config.toml.
    config = config or leer_config_carga()
    contenido, nombre = _obtener_bytes_y_nombre(archivo, nombre)
    # Primero las validaciones baratas (extensión y tamaño) y después la
    # lectura, que es lo costoso: un archivo inválido se rechaza sin leerlo.
    tipo = validar_extension(nombre, config)
    validar_tamano(len(contenido), config)
    df = leer_csv(contenido, config) if tipo == "csv" else leer_excel(contenido, hoja)
    # Un archivo con solo encabezado se lee sin error, pero no sirve para explorar.
    if df.shape[1] == 0 or df.shape[0] == 0:
        raise ErrorCarga("El archivo no contiene filas de datos (solo encabezado o vacío).")
    return df
