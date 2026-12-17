"""
/***

Pruebas automáticas de src/carga.py (se ejecutan con: pytest).

Proceso:
1. El fixture config() lee la sección [carga] real de config.toml, para que
   las pruebas usen los mismos valores que la aplicación.
2. Cada prueba crea su archivo de prueba en una carpeta temporal (tmp_path)
   con escribir() o excel_bytes(), llama a la función y comprueba el resultado.
3. Bloques de pruebas:
   - Detección de separador: , ; tabulación | y casos difíciles (coma decimal,
     comas dentro de comillas, una sola columna).
   - Detección de codificación: UTF-8 con y sin BOM, cp1252 y el error cuando
     ninguna codificación sirve.
   - Cargas correctas de CSV: distintas codificaciones, separadores,
     extensión en mayúsculas, desde objeto archivo y desde bytes.
   - Cargas correctas de Excel: hoja por defecto, por nombre y hoja inexistente.
   - Errores: archivo inexistente, extensión no admitida, vacío, solo
     encabezado, demasiado grande, filas inconsistentes, binario, .xlsx falso
     o corrupto, y entradas inválidas.

Las pruebas de error verifican, además del tipo ErrorCarga, parte del mensaje
(match=...), porque ese mensaje es lo que verá el usuario.

***/
"""

import io

import pandas as pd
import pytest

from src.carga import (
    ErrorCarga,
    cargar_archivo,
    detectar_codificacion,
    detectar_separador,
    leer_config_carga,
    listar_hojas,
)


# Fixture: pytest la ejecuta y pasa su resultado a cada prueba que tenga un
# parámetro llamado "config"; evita repetir la lectura de config.toml.
@pytest.fixture
def config():
    return leer_config_carga()


def escribir(tmp_path, nombre, contenido: bytes):
    # tmp_path es una carpeta temporal que pytest crea y borra en cada prueba,
    # así las pruebas no ensucian el proyecto ni dependen de archivos reales.
    ruta = tmp_path / nombre
    ruta.write_bytes(contenido)
    return ruta


# parametrize ejecuta la misma prueba una vez por cada par (texto, esperado).
@pytest.mark.parametrize(
    "texto, esperado",
    [
        ("a,b,c\n1,2,3\n4,5,6\n", ","),
        ("a;b;c\n1;2;3\n4;5;6\n", ";"),
        ("a\tb\tc\n1\t2\t3\n", "\t"),
        ("a|b|c\n1|2|3\n", "|"),
        # Caso trampa: hay comas (decimales), pero el separador real es ';'.
        ("nombre;nota\nAna;8,5\nLuis;7,25\n", ";"),
        # Caso trampa: las comas dentro de comillas no deben contar como columnas.
        ('nombre,ciudad\n"Pérez, Ana",Loja\n"Ruiz, Luis",Quito\n', ","),
    ],
)
def test_detectar_separador(texto, esperado, config):
    assert detectar_separador(texto, config["separadores"], config["lineas_muestra"]) == esperado


def test_detectar_separador_una_columna(config):
    assert detectar_separador("nombre\nAna\nLuis\n", config["separadores"], 50) == ","


@pytest.mark.parametrize(
    "contenido, esperado",
    [
        ("año,ñandú\n".encode("utf-8-sig"), "utf-8-sig"),
        # UTF-8 sin BOM también se detecta como "utf-8-sig", porque esa
        # codificación acepta ambos casos y es la primera de la lista.
        ("año,ñandú\n".encode("utf-8"), "utf-8-sig"),
        ("año,ñandú\n".encode("cp1252"), "cp1252"),
    ],
)
def test_detectar_codificacion(contenido, esperado, config):
    assert detectar_codificacion(contenido, config["codificaciones"]) == esperado


def test_detectar_codificacion_sin_candidatas():
    with pytest.raises(ErrorCarga, match="codificación"):
        detectar_codificacion("ñ".encode("latin-1"), ["utf-8"])


def test_cargar_csv_coma(tmp_path):
    ruta = escribir(tmp_path, "d.csv", b"id,nota\n1,8.5\n2,9.0\n")
    df = cargar_archivo(ruta)
    assert list(df.columns) == ["id", "nota"]
    assert df.shape == (2, 2)
    assert df.attrs["separador"] == ","


def test_cargar_csv_punto_y_coma_con_decimal_coma_y_latin(tmp_path):
    # Simula un CSV guardado por Excel en español: cp1252, ';' y coma decimal.
    contenido = "nombre;nota\nNúñez;8,5\nPeña;7,25\n".encode("cp1252")
    df = cargar_archivo(escribir(tmp_path, "d.csv", contenido))
    assert df["nombre"].tolist() == ["Núñez", "Peña"]
    assert df["nota"].tolist() == [8.5, 7.25]
    assert df.attrs["separador"] == ";"
    assert df.attrs["codificacion"] == "cp1252"


def test_cargar_csv_utf8_con_bom_no_ensucia_encabezado(tmp_path):
    # Si el BOM no se quitara, la primera columna se llamaría "﻿año".
    df = cargar_archivo(escribir(tmp_path, "d.csv", "año,valor\n2024,1\n".encode("utf-8-sig")))
    assert list(df.columns) == ["año", "valor"]


def test_cargar_csv_extension_mayusculas(tmp_path):
    df = cargar_archivo(escribir(tmp_path, "DATOS.CSV", b"a,b\n1,2\n"))
    assert df.shape == (1, 2)


def test_cargar_desde_objeto_archivo():
    buffer = io.BytesIO(b"a;b\n1;2\n")
    # Imita el UploadedFile de Streamlit, que tiene .name y .read().
    buffer.name = "subido.csv"
    # Deja el puntero al final para comprobar que cargar_archivo hace seek(0).
    buffer.read()
    df = cargar_archivo(buffer)
    assert df.shape == (1, 2)


def test_cargar_desde_bytes_con_nombre():
    df = cargar_archivo(b"a,b\n1,2\n", nombre="x.csv")
    assert df.shape == (1, 2)


def excel_bytes(hojas: dict[str, pd.DataFrame]) -> bytes:
    # Genera un .xlsx en memoria con una hoja por cada DataFrame del diccionario,
    # para no guardar archivos Excel de prueba en el repositorio.
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as w:
        for nombre, df in hojas.items():
            df.to_excel(w, sheet_name=nombre, index=False)
    return buffer.getvalue()


def test_cargar_excel(tmp_path):
    original = pd.DataFrame({"id": [1, 2], "carrera": ["TI", "Derecho"]})
    df = cargar_archivo(escribir(tmp_path, "d.xlsx", excel_bytes({"Hoja1": original})))
    # Compara columnas, tipos y valores: lo leído debe ser idéntico a lo escrito.
    pd.testing.assert_frame_equal(df, original)


def test_cargar_excel_hoja_por_nombre(tmp_path):
    contenido = excel_bytes({"A": pd.DataFrame({"x": [1]}), "B": pd.DataFrame({"y": [2]})})
    df = cargar_archivo(escribir(tmp_path, "d.xlsx", contenido), hoja="B")
    assert list(df.columns) == ["y"]


def test_listar_hojas():
    assert listar_hojas(excel_bytes({"Uno": pd.DataFrame({"a": [1]}), "Dos": pd.DataFrame({"b": [2]})})) == ["Uno", "Dos"]
    with pytest.raises(ErrorCarga, match="no es un Excel"):
        listar_hojas(b"a,b\n1,2\n")


def test_cargar_excel_hoja_inexistente(tmp_path):
    contenido = excel_bytes({"A": pd.DataFrame({"x": [1]})})
    ruta = escribir(tmp_path, "d.xlsx", contenido)
    with pytest.raises(ErrorCarga, match="Hojas disponibles: A"):
        cargar_archivo(ruta, hoja="Z")
    with pytest.raises(ErrorCarga, match="No se encontró la hoja 3"):
        cargar_archivo(ruta, hoja=3)


def test_archivo_inexistente(tmp_path):
    with pytest.raises(ErrorCarga, match="No se encontró el archivo"):
        cargar_archivo(tmp_path / "no_existe.csv")


# .xls queda rechazado mientras config.toml solo admita .xlsx (decisión pendiente).
@pytest.mark.parametrize("nombre", ["datos.txt", "datos.json", "datos.xls"])
def test_extension_no_admitida(tmp_path, nombre):
    with pytest.raises(ErrorCarga, match="no admitido"):
        cargar_archivo(escribir(tmp_path, nombre, b"a,b\n1,2\n"))


def test_sin_extension(tmp_path):
    with pytest.raises(ErrorCarga, match="no tiene extensión"):
        cargar_archivo(escribir(tmp_path, "datos", b"a,b\n1,2\n"))


def test_archivo_vacio(tmp_path):
    with pytest.raises(ErrorCarga, match="vacío"):
        cargar_archivo(escribir(tmp_path, "d.csv", b""))


def test_csv_solo_espacios(tmp_path):
    with pytest.raises(ErrorCarga, match="no contiene datos"):
        cargar_archivo(escribir(tmp_path, "d.csv", b"\n  \n"))


def test_csv_solo_encabezado(tmp_path):
    with pytest.raises(ErrorCarga, match="no contiene filas"):
        cargar_archivo(escribir(tmp_path, "d.csv", b"a,b,c\n"))


def test_tamano_excedido(tmp_path, config):
    # Copia la configuración con un máximo de ~105 bytes para probar el límite
    # sin tener que crear un archivo de 50 MB.
    config = {**config, "tamano_max_mb": 0.0001}
    ruta = escribir(tmp_path, "d.csv", b"a,b\n" + b"1,2\n" * 100)
    with pytest.raises(ErrorCarga, match="supera el máximo"):
        cargar_archivo(ruta, config=config)


def test_csv_filas_inconsistentes(tmp_path):
    with pytest.raises(ErrorCarga, match="distinto número de columnas"):
        cargar_archivo(escribir(tmp_path, "d.csv", b"a,b\n1,2\n3,4\n5,6,7,8\n"))


def test_csv_binario(tmp_path):
    with pytest.raises(ErrorCarga, match="binarios"):
        cargar_archivo(escribir(tmp_path, "d.csv", b"\x00\x01\x02PK\x03\x04"))


def test_xlsx_que_en_realidad_es_texto(tmp_path):
    with pytest.raises(ErrorCarga, match="no es un Excel .xlsx válido"):
        cargar_archivo(escribir(tmp_path, "d.xlsx", b"a,b\n1,2\n"))


def test_xlsx_zip_corrupto(tmp_path):
    # Empieza con la firma ZIP correcta pero el resto es basura: pasa el primer
    # filtro y debe fallar al abrirlo con openpyxl.
    with pytest.raises(ErrorCarga, match="dañado"):
        cargar_archivo(escribir(tmp_path, "d.xlsx", b"PK\x03\x04" + b"basura" * 20))


def test_bytes_sin_nombre():
    with pytest.raises(ErrorCarga, match="Falta el nombre"):
        cargar_archivo(b"a,b\n1,2\n")


def test_tipo_de_entrada_invalido():
    with pytest.raises(ErrorCarga, match="Tipo de entrada no admitido"):
        cargar_archivo(12345)


def test_error_carga_es_value_error():
    assert issubclass(ErrorCarga, ValueError)


CODIGOS = {"cedula": ["0102345678", "1104567890"], "largo": ["12345678901234567", None], "n": [1, 2]}


def test_csv_conserva_ceros_iniciales_y_codigos_largos():
    df = cargar_archivo(b"cedula;largo;n;nota\n0102345678;12345678901234567;1;0,5\n1104567890;;2;8,25\n", nombre="x.csv")
    assert df["cedula"].tolist() == CODIGOS["cedula"]
    assert df["largo"].iloc[0] == "12345678901234567" and pd.isna(df["largo"].iloc[1])
    # Las demás columnas siguen siendo números.
    assert df["n"].tolist() == [1, 2] and df["nota"].tolist() == [0.5, 8.25]


def test_excel_conserva_ceros_iniciales_y_codigos_largos():
    df = cargar_archivo(excel_bytes({"A": pd.DataFrame(CODIGOS)}), nombre="x.xlsx")
    assert df["cedula"].tolist() == CODIGOS["cedula"]
    assert df["largo"].iloc[0] == "12345678901234567" and pd.isna(df["largo"].iloc[1])
    assert df["n"].dtype == "int64"


def test_excel_convierte_numeros_guardados_como_texto():
    df = cargar_archivo(excel_bytes({"A": pd.DataFrame({"n": ["5", "7.5"]})}), nombre="x.xlsx")
    assert df["n"].tolist() == [5, 7.5]
