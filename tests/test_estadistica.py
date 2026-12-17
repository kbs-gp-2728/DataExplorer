"""
Pruebas automáticas de src/estadistica.py (se ejecutan con: pytest).

Los resultados se comparan con valores calculados a mano. También se comprueba
que cada columna reciba solo el análisis que corresponde a su rol.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.carga import cargar_archivo
from src.estadistica import ErrorEstadistica, describir
from src.limpieza import limpiar
from src.roles import detectar_roles

DATASETS = Path(__file__).resolve().parent.parent / "datasets"


def describir_como(df, asignados, **config):
    """Describe fijando los roles, para no depender de cómo se detectan."""
    df = pd.DataFrame(df)
    return describir(df, detectar_roles(df, {"asignados": asignados}), config)


def numerica(valores, **config):
    """Estadísticas de una sola columna numérica."""
    return describir_como({"c": valores}, {"c": "numérica continua"}, **config).numericas.iloc[0]


# ---------------------------------------------------------------- numéricas

def test_medidas_numericas():
    n = numerica([2, 4, 4, 4, 5, 5, 7, 9])
    assert n["datos"] == 8
    assert n["media"] == 5
    assert n["mediana"] == 4.5
    assert n["desviacion"] == pytest.approx((32 / 7) ** 0.5)  # muestral: n - 1
    assert (n["minimo"], n["q1"], n["q3"], n["maximo"]) == (2, 4, 5.5, 9)


def test_forma_de_la_distribucion():
    simetrica = numerica([1, 2, 3, 4, 5])
    assert simetrica["asimetria"] == pytest.approx(0)
    assert simetrica["curtosis"] == pytest.approx(-1.2)
    assert numerica([1, 1, 1, 2, 2, 3, 20])["asimetria"] > 1
    assert numerica([-20, 1, 2, 2, 3, 3, 3])["asimetria"] < -1


@pytest.mark.parametrize("valores", [
    [1.0, None, 3.0],
    [1.0, np.inf, 3.0, -np.inf],
    pd.array([1, None, 3], dtype="Int64"),
])
def test_nulos_e_infinitos_no_cuentan(valores):
    n = numerica(valores)
    assert (n["datos"], n["media"], n["minimo"], n["maximo"]) == (2, 2, 1, 3)


def test_lo_que_no_se_puede_calcular_queda_nulo():
    n = numerica([5.0, None])
    assert n["media"] == 5
    assert n[["desviacion", "asimetria", "curtosis"]].isna().all()


# ---------------------------------------------------------------- categóricas

def test_frecuencias_y_moda():
    r = describir_como({"ciudad": ["Loja", "Quito", "Loja", None, "Loja"]}, {"ciudad": "categórica"})
    # El porcentaje es sobre los 4 datos, no sobre las 5 filas.
    assert r.frecuencias["ciudad"].values.tolist() == [["Loja", 3, 75.0], ["Quito", 1, 25.0]]
    assert r.categoricas.values.tolist() == [["ciudad", 4, 2, "Loja", 3, 75.0]]


def test_moda_con_empate_muestra_todas():
    r = describir_como({"c": ["a", "b", "a", "b", "z"]}, {"c": "categórica"})
    assert r.categoricas["moda"].iloc[0] == "a, b"


def test_los_codigos_se_cuentan_y_no_se_promedian():
    r = describir(pd.DataFrame({"semestre": [1, 2, 3, 3] * 5, "activo": [True, False, True, True] * 5}))
    assert r.numericas.empty
    assert set(r.frecuencias) == {"semestre", "activo"}
    assert r.frecuencias["activo"]["cantidad"].tolist() == [15, 5]


def test_categorias_sin_casos_no_aparecen():
    serie = pd.Series(pd.Categorical(["a", "b", "a", "b"], categories=["a", "b", "nunca"]))
    r = describir_como({"c": serie}, {"c": "categórica"})
    assert r.frecuencias["c"]["valor"].tolist() == ["a", "b"]


def test_categorica_sin_datos():
    r = describir_como({"c": [None, None]}, {"c": "categórica"})
    assert r.categoricas.values.tolist() == [["c", 0, 0, "", 0, 0.0]]


# ---------------------------------------------------------------- fechas

def test_fechas():
    r = describir(pd.DataFrame({"f": pd.to_datetime(["2024-03-01", None, "2024-02-01", "2024-02-10"])}))
    f = r.fechas.iloc[0]
    assert (f["datos"], f["dias"]) == (3, 29)  # 2024 es bisiesto
    assert (f["primera"], f["ultima"]) == (pd.Timestamp("2024-02-01"), pd.Timestamp("2024-03-01"))


def test_fechas_sin_datos():
    r = describir_como({"f": pd.to_datetime([None, None])}, {"f": "fecha"})
    assert r.fechas["datos"].iloc[0] == 0
    assert r.fechas[["primera", "ultima", "dias"]].isna().all(axis=None)


# ---------------------------------------------------------------- correlaciones

NUMERICAS = {"x": "numérica continua", "y": "numérica continua"}


def test_correlacion_inversa():
    x = [i + 0.5 for i in range(20)]
    r = describir_como({"x": x, "y": [-2 * v for v in x]}, NUMERICAS)
    assert r.correlaciones.loc["x", "y"] == pytest.approx(-1)


def test_metodo_de_correlacion():
    x = [i + 0.5 for i in range(20)]
    df = {"x": x, "y": [v ** 5 for v in x]}  # siempre crece, pero no en línea recta
    assert describir_como(df, NUMERICAS).correlaciones.loc["x", "y"] == pytest.approx(1)
    pearson = describir_como(df, NUMERICAS, metodo_correlacion="pearson").correlaciones.loc["x", "y"]
    assert pearson == pytest.approx(np.corrcoef(df["x"], df["y"])[0, 1])
    assert pearson < 0.95


def test_correlacion_con_pocos_pares_queda_vacia():
    # Cada columna tiene 15 datos, pero solo coinciden en 5 filas.
    x = [i + 0.5 for i in range(25)]
    df = {"x": x[:15] + [None] * 10, "y": [None] * 10 + x[10:]}
    assert np.isnan(describir_como(df, NUMERICAS).correlaciones.loc["x", "y"])
    assert describir_como(df, NUMERICAS, min_pares_correlacion=5).correlaciones.loc["x", "y"] == pytest.approx(1)


def test_una_sola_numerica_no_tiene_correlaciones():
    assert describir(pd.DataFrame({"x": [1.5, 2.5, 3.5]})).correlaciones.empty


# ---------------------------------------------------------------- resultado

def test_columnas_que_no_se_describen():
    r = describir(pd.DataFrame({
        "id": [f"A{i}" for i in range(30)],
        "nombre": [f"Persona {'x' * i} Celi" for i in range(30)],
        "pais": ["Ecuador"] * 30,
    }))
    assert r.numericas.empty and r.categoricas.empty and r.fechas.empty and r.correlaciones.empty
    assert r.frecuencias == {}
    assert "media" in r.numericas.columns  # vacía, pero con sus encabezados


def test_usa_los_roles_recibidos():
    df = pd.DataFrame({"hijos": [0, 1, 2, 3] * 5})
    assert describir(df).numericas.empty
    assert describir_como(df, {"hijos": "numérica discreta"}).numericas["media"].iloc[0] == 1.5


def test_no_modifica_el_original():
    df = pd.DataFrame({"a": [1.5, np.inf, None, 2.5], "b": ["x", None, "y", "x"]})
    copia = df.copy(deep=True)
    describir(df)
    pd.testing.assert_frame_equal(df, copia)


@pytest.mark.parametrize("entrada", [None, [1, 2], pd.DataFrame(), pd.DataFrame({"a": []})])
def test_entradas_invalidas(entrada):
    with pytest.raises(ErrorEstadistica):
        describir(entrada)


def test_roles_de_otros_datos():
    roles = detectar_roles(pd.DataFrame({"a": [1, 2]}))
    with pytest.raises(ErrorEstadistica, match="no corresponden"):
        describir(pd.DataFrame({"b": [1, 2]}), roles)


def test_metodo_de_correlacion_invalido():
    with pytest.raises(ErrorEstadistica, match="pearson, spearman"):
        describir(pd.DataFrame({"a": [1, 2]}), config={"metodo_correlacion": "otro"})


@pytest.mark.parametrize("archivo", ["estudiantes_sucio.csv", "estudiantes_sucio.xlsx"])
def test_dataset_sucio(archivo):
    datos = limpiar(cargar_archivo(DATASETS / archivo)).datos
    r = describir(datos)
    assert set(r.numericas["columna"]) == {"edad", "horas_estudio_semana", "promedio"}
    assert set(r.frecuencias) == {
        "genero", "carrera", "ciudad", "nivel_socioeconomico", "semestre", "aprobado"}
    assert r.fechas["columna"].tolist() == ["fecha_matricula"]
    for col, tabla in r.frecuencias.items():
        assert tabla["cantidad"].sum() == datos[col].notna().sum()
        assert tabla["porcentaje"].sum() == pytest.approx(100, abs=0.5)
    # El dataset se generó con más estudio -> mejor promedio.
    assert r.correlaciones.loc["horas_estudio_semana", "promedio"] > 0.3
