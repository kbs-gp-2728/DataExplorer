"""
Pruebas automáticas de src/limpieza.py (se ejecutan con: pytest).

Hay dos grupos igual de importantes:
- Lo que SÍ debe corregirse: texto, nulos, números, fechas, booleanos,
  categorías, filas y columnas.
- Lo que NO debe tocarse: códigos con ceros, categorías parecidas pero
  distintas, unidades mezcladas, duplicados legítimos...
"""

import io
from datetime import datetime, time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.carga import cargar_archivo
from src.limpieza import ErrorLimpieza, limpiar, limpiar_nombres_columnas, normalizar_texto

DATASETS = Path(__file__).resolve().parent.parent / "datasets"


def columna(valores, **config):
    """Limpia una sola columna. El id evita que se eliminen filas en la prueba."""
    df = pd.DataFrame({"id": [f"r{i}x" for i in range(len(valores))], "c": pd.Series(valores, dtype=object)})
    return limpiar(df, {"max_nulos_fila": 1.0, **config}).datos["c"]


def lista(serie):
    return [None if pd.isna(v) else v for v in serie]


# ---------------------------------------------------------------- texto

@pytest.mark.parametrize("sucio, limpio", [
    ("  Ana   Celi\t", "Ana Celi"),
    ("ComputaciÃ³n", "Computación"),
    ("PsicologÃ\xada", "Psicología"),
    ("Psicologí\xada", "Psicología"),
    ("itâ€™s", "it’s"),
    ("\ufeffnombre\u200b", "nombre"),
    ("Ana\xa0Celi", "Ana Celi"),
    ("Pérez &amp; Hijos", "Pérez & Hijos"),
    ("Ana Celi#", "Ana Celi"),
    ("Jose\u0301", "José"),
])
def test_normalizar_texto_repara(sucio, limpio):
    assert normalizar_texto(sucio) == limpio


@pytest.mark.parametrize("texto", ["C#", "C++", "A+", "SÃO PAULO", "«CAFÉ»", "a@b.com", "AT&T", "日本語", "👍"])
def test_normalizar_texto_respeta(texto):
    assert normalizar_texto(texto) == texto


def test_nombres_de_columnas():
    assert limpiar_nombres_columnas([" edad ", "edad", "Unnamed: 2", "", 2024, "aÃ±o"]) == [
        "edad", "edad_2", "columna_3", "columna_4", "2024", "año"]


def test_nulos_como_texto():
    s = columna(["hola", "N/A", "null", " - ", "", "?", "sin dato", "#¡VALOR!", "adiós"])
    assert lista(s) == ["hola"] + [None] * 7 + ["adiós"]


# --------------------------------------------------------------- números

def test_numeros_con_formatos_mezclados():
    s = columna(["20"] * 20 + ["21 años", "veinte", "3°", "7ro", "8,5", "(4)", "−2", "1e3"])
    assert lista(s)[20:] == [21, 20, 3, 7, 8.5, -4, -2, 1000]


@pytest.mark.parametrize("valores, esperado", [
    (["1,234.50", "2,000", "15"], [1234.5, 2000, 15]),        # inglés
    (["1.234,50", "2.000", "15"], [1234.5, 2000, 15]),        # español
    (["8,5", "7,125", "9"], [8.5, 7.125, 9]),                 # coma decimal por contexto
    (["1.234.567", "2.500"], [1234567, 2500]),
    (["$ 1,200.00", "$300", "45"], [1200, 300, 45]),
    (["15%", "20 %"], [15, 20]),
    (["1 234 567", "10"], [1234567, 10]),
    (["0,125", "0,5"], [0.125, 0.5]),
])
def test_separadores_decimales_y_de_miles(valores, esperado):
    assert lista(columna(valores)) == esperado


def test_numeros_de_excel_no_se_reinterpretan():
    # 1.234 ya es un número: el contexto "2.000,5" no debe convertirlo en 1234.
    assert lista(columna([1.234, "2.000,5", 3]))[:2] == [1.234, 2000.5]


def test_valor_no_numerico_se_elimina_y_se_registra():
    df = pd.DataFrame({"id": [f"r{i}x" for i in range(20)], "n": ["5"] * 19 + ["abc"]})
    r = limpiar(df, {"max_nulos_fila": 1.0})
    assert len(r.datos) == 20 and pd.isna(r.datos["n"].iloc[19])
    assert r.irreparables.loc[0, ["fila", "columna", "valor"]].tolist() == [19, "n", "abc"]


@pytest.mark.parametrize("valores", [
    ["0102345678", "1104567890", "0912345678"],   # cédulas
    ["12345678901234567890", "12345678901234567891"],
    ["3A", "4B", "5A"],
    ["5 kg", "500 g", "3 kg", "200 g"],           # unidades distintas
    ["EST-001", "EST-002"],
    ["192.168.1.1", "10.0.0.1"],
    ["4G", "5G", "5G"],
    ["10-20", "20-30"],
])
def test_no_se_convierte_a_numero(valores):
    assert lista(columna(valores)) == valores


def test_infinito_en_columna_mixta():
    assert lista(columna([1, "2"] * 10 + [float("inf")]))[-2:] == [2, None]


def test_infinitos_se_eliminan():
    assert lista(limpiar(pd.DataFrame({"x": [1.5, np.inf, 2.5], "y": [1, 2, 3]})).datos["x"]) == [1.5, None, 2.5]


# ---------------------------------------------------------------- fechas

@pytest.mark.parametrize("texto", [
    "2022-01-05", "2022/1/5", "05/01/2022", "05.01.2022", "05-Jan-2022", "5 de enero de 2022", "5 ene 2022",
    "January 5, 2022", "05/01/22", "2022-01-05T00:00:00Z", "2022/01/05 00:00", "miércoles, 5 de enero de 2022",
])
def test_formatos_de_fecha(texto):
    assert columna([texto, texto]).iloc[0] == pd.Timestamp(2022, 1, 5)


def test_fechas_mezcladas_con_compactas_y_de_excel():
    s = columna(["2022-01-05"] * 3 + ["20220105", 44566, datetime(2022, 1, 5)])
    assert (s == pd.Timestamp(2022, 1, 5)).all()


def test_orden_dia_mes_se_deduce_por_separador():
    s = columna(["01/02/2022", "25/02/2022", "01-02-2022", "02-25-2022"])
    assert [(f.day, f.month) for f in s] == [(1, 2), (25, 2), (2, 1), (25, 2)]


def test_fechas_imposibles_se_eliminan():
    s = columna(["2022-01-05"] * 40 + ["31/02/2022", "2023-13-01", "00/00/0000", "ayer"])
    assert pd.api.types.is_datetime64_any_dtype(s) and s.isna().sum() == 4


def test_hora_pm():
    assert columna(["05/01/2022 3:30 p.m."] * 2).iloc[0] == pd.Timestamp(2022, 1, 5, 15, 30)


def test_numeros_de_ocho_digitos_no_son_fechas():
    assert lista(columna(["20220105", "20220106"])) == [20220105, 20220106]


# ------------------------------------------------------------- booleanos

def test_booleanos_mezclados():
    s = columna(["Sí", "si", 1, "True", "Aprobado", "No", "0", "False", "Reprobado", None])
    assert lista(s) == [True] * 5 + [False] * 4 + [None]


@pytest.mark.parametrize("valores", [
    ["Aprobado", "Reprobado"] * 3,
    ["N", "S", "E", "O"] * 3,                       # puntos cardinales
    ["Sí"] * 9 + ["No"] * 9 + ["A veces"] * 2,      # tercera respuesta válida
])
def test_no_se_convierte_a_booleano(valores):
    assert lista(columna(valores)) == valores


def test_ceros_y_unos_siguen_siendo_numeros():
    assert lista(columna(["0", "1", "1"])) == [0, 1, 1]


# ------------------------------------------------------------ categorías

def test_categorias_se_unifican():
    s = columna(["Quito"] * 20 + ["Loja"] * 10 + ["quito", "QUITO ", "Quito.", "Qito", "Qiuto", "LOJA"])
    assert s.value_counts().to_dict() == {"Quito": 25, "Loja": 11}


@pytest.mark.parametrize("frecuente, rara", [
    ("Paula", "Paul"), ("legal", "ilegal"), ("completo", "incompleto"), ("casada", "casado"),
    ("hipertensión", "hipotensión"), ("Australia", "Austria"), ("Grupo A1", "Grupo A2"), ("A+", "A-"),
])
def test_categorias_parecidas_no_se_unen(frecuente, rara):
    assert columna([frecuente] * 30 + [rara] * 2).nunique() == 2


def test_texto_libre_no_se_unifica():
    nombres = ["Ana Celi", "ANA CELI", "Luis Peña", "Eva Ruiz"]
    assert lista(columna(nombres)) == nombres


def test_columna_mixta_queda_solo_con_texto():
    assert lista(columna(["azul", 5, 7.0, 2.5, time(8, 30)])) == ["azul", "5", "7", "2.5", "08:30:00"]


# ------------------------------------------------- reglas configurables

def test_rangos_y_equivalencias():
    df = pd.DataFrame({"id": list("abcd"), "Edad": ["20", "999", "-1", "30"], "Género": ["F", "mujer", "Femenino", "M"]})
    r = limpiar(df, {"rangos": {"edad": [0, 120]}, "equivalencias": {"genero": {"Femenino": ["F", "Mujer"]}}})
    assert lista(r.datos["Edad"]) == [20, None, None, 30]
    assert lista(r.datos["Género"]) == ["Femenino"] * 3 + ["M"]
    assert r.irreparables["valor"].tolist() == [999, -1]


@pytest.mark.parametrize("rango", [[1], "x", ["a", "b"]])
def test_rango_invalido(rango):
    with pytest.raises(ErrorLimpieza, match="rango"):
        limpiar(pd.DataFrame({"e": [1, 2]}), {"rangos": {"e": rango}})


# -------------------------------------------------------- filas y columnas

def test_filas_y_columnas_vacias_y_encabezado_repetido():
    df = pd.DataFrame({"a": ["x", "a", None, "y"], "b": ["1", "b", " ", "2"], "v": [None, "v", "", None]})
    r = limpiar(df)
    assert r.datos.to_dict("list") == {"a": ["x", "y"], "b": [1, 2]}
    assert dict(zip(r.filas_eliminadas.fila, r.filas_eliminadas.motivo)) == {
        1: "Encabezado repetido", 2: "Fila vacía"}


def test_duplicados_solo_se_eliminan_si_hay_identificador():
    con_id = pd.DataFrame({"id": [*range(50), 3], "c": ["x"] * 51})
    assert len(limpiar(con_id).datos) == 50
    sin_id = pd.DataFrame({"edad": [20, 20, 21, 20], "ciudad": ["Loja"] * 4})
    r = limpiar(sin_id)
    assert len(r.datos) == 4 and "Duplicados conservados" in set(r.cambios["accion"])


def test_fila_casi_vacia_se_elimina():
    df = pd.DataFrame({c: ["dato", "otro", None] for c in "abcdef"})
    df.loc[2, "a"] = "solo"
    assert limpiar(df).filas_eliminadas["motivo"].tolist() == ["Casi todos sus valores son nulos"]


def test_columnas_con_el_mismo_nombre():
    assert list(limpiar(pd.DataFrame([[1, "a"], [2, "b"]], columns=["x", "x"])).datos) == ["x", "x_2"]


# --------------------------------------------------------------- general

def test_no_modifica_el_original():
    df = pd.DataFrame({" a ": [" x ", "N/A", "y"], "b": ["1", "2", "3"]})
    copia = df.copy(deep=True)
    limpiar(df)
    pd.testing.assert_frame_equal(df, copia)


@pytest.mark.parametrize("entrada", [None, [1, 2], pd.DataFrame(), pd.DataFrame({"a": []}),
                                     pd.DataFrame({"a": [None, "N/A", " "]})])
def test_entradas_sin_datos(entrada):
    with pytest.raises(ErrorLimpieza):
        limpiar(entrada)


def test_tipos_de_pandas_poco_comunes():
    df = pd.DataFrame({
        "cat": pd.Categorical(["a ", "b", "a"]), "ent": pd.array([1, None, 3], dtype="Int64"),
        "bool": [True, False, True], "fecha": pd.to_datetime(["2022-01-01", None, "2022-01-03"], utc=True),
        "lista": [[1], {"k": 2}, None], "dur": pd.to_timedelta([1, 2, 3], unit="h"),
    }, index=[7, 7, 9])
    assert len(limpiar(df).datos) == 3


def test_datos_aleatorios_no_provocan_errores():
    # Mezcla al azar piezas problemáticas: cualquier excepción no prevista falla.
    piezas = ["", " ", "-", "0", "1,2,3", "1.2.3", ".", ",", "(", "(5", "5)", "$", "%", "1e999", "99999", "00000",
              "31/02/2022", "5 de x de 2022", "ene", "Ã", "â€", "\x00", "²", "٣", "½", "NaN", "inf", "=1+1", "ß", "İ",
              "'", '"', "Sí", "no", 5, -1.5, True, None, float("inf"), 10**30, datetime(2022, 1, 1), pd.NaT, 1 + 2j]
    for semilla in range(300):
        rng = np.random.default_rng(semilla)
        elegidas = rng.choice(len(piezas), size=rng.integers(1, 6))
        df = pd.DataFrame({c: pd.Series([piezas[i] for i in rng.choice(elegidas, 8)], dtype=object) for c in "ab"})
        try:
            assert len(limpiar(df).datos) <= 8
        except ErrorLimpieza:
            pass


def test_csv_de_otro_origen_de_principio_a_fin():
    texto = "Producto;Precio;Fecha venta\nPan;1,50;05/01/2022\n leche ;$2,25;25/01/2022\nQueso;N/D;2022-02-01\n"
    r = limpiar(cargar_archivo(io.BytesIO(texto.encode("cp1252")), nombre="v.csv"), {"nulos_texto": ["n/d"]})
    assert lista(r.datos["Precio"]) == [1.5, 2.25, None]
    assert r.datos["Producto"].tolist() == ["Pan", "leche", "Queso"]
    assert r.datos["Fecha venta"].tolist()[1] == pd.Timestamp(2022, 1, 25)


@pytest.mark.parametrize("archivo", ["estudiantes_sucio.csv", "estudiantes_sucio.xlsx"])
def test_dataset_sucio(archivo):
    r = limpiar(cargar_archivo(DATASETS / archivo))
    d = r.datos
    assert (r.filas_eliminadas["motivo"] == "Fila duplicada").sum() == 150 and len(d) == 9850
    for col in ["edad", "semestre", "horas_estudio_semana", "promedio"]:
        assert pd.api.types.is_numeric_dtype(d[col])
    assert pd.api.types.is_datetime64_any_dtype(d["fecha_matricula"])
    assert d["aprobado"].dtype == "boolean"
    assert d["ciudad"].nunique() == 9
    # Limpiar algo ya limpio no debe cambiar nada.
    pd.testing.assert_frame_equal(limpiar(d).datos, d)
