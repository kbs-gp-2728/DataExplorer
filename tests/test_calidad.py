"""
Pruebas automáticas de src/calidad.py (se ejecutan con: pytest).

Se comprueba tanto que los problemas se detecten como que no haya falsas
alarmas: datos correctos no deben generar ningún aviso.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.calidad import ErrorCalidad, evaluar_calidad
from src.carga import cargar_archivo
from src.limpieza import limpiar
from src.roles import detectar_roles

DATASETS = Path(__file__).resolve().parent.parent / "datasets"


def problemas(df, **config):
    """Diccionario {(columna, problema): fila de la tabla de problemas}."""
    tabla = evaluar_calidad(pd.DataFrame(df), config=config).problemas
    return {(p.columna, p.problema): p for p in tabla.itertuples()}


def test_datos_correctos_no_generan_avisos():
    df = {
        "id": [f"A{i}" for i in range(100)],
        "edad": [18, 19, 20, 21, 25] * 20,
        "ciudad": ["Loja", "Quito", "Cuenca", "Loja"] * 25,
    }
    assert problemas(df) == {}


# ---------------------------------------------------------------- nulos

@pytest.mark.parametrize("nulos, gravedad", [(1, "baja"), (5, "baja"), (6, "media"), (30, "media"), (31, "alta")])
def test_gravedad_de_los_nulos(nulos, gravedad):
    valores = [None] * nulos + [1.5 + i for i in range(100 - nulos)]
    p = problemas({"c": valores})["c", "Valores nulos"]
    assert (p.cantidad, p.gravedad) == (nulos, gravedad)


def test_columna_sin_datos_solo_se_informa_como_nula():
    p = problemas({"a": [1.5, 2.5, 3.5], "b": [None] * 3})
    assert list(p) == [("b", "Valores nulos")]


# ---------------------------------------------------------------- duplicados e identificadores

def test_filas_duplicadas():
    n = [*range(50), 0, 0]  # 50 registros y el primero repetido dos veces
    p = problemas({"id": [f"A{i}" for i in n], "x": [i + 0.5 for i in n]})
    assert p["(filas)", "Filas duplicadas"].cantidad == 2
    assert p["(filas)", "Filas duplicadas"].gravedad == "media"
    # Las filas idénticas no se cuentan otra vez como identificador repetido.
    assert ("id", "Identificadores repetidos") not in p


def test_duplicadas_sin_identificador_son_leves():
    p = problemas({"edad": [20, 20, 21, 22], "nota": [7.5, 7.5, 8.5, 9.5]})
    assert p["(filas)", "Filas duplicadas"].gravedad == "baja"


def test_identificador_repetido_con_datos_distintos():
    ids = [f"A{i}" for i in range(99)] + ["A0"]
    p = problemas({"id": ids, "x": [i + 0.5 for i in range(100)]})["id", "Identificadores repetidos"]
    assert (p.cantidad, p.gravedad) == (1, "alta")
    assert p.detalle.endswith(": A0")


def test_referencia_a_otra_tabla_no_es_un_problema():
    ids = [f"C{i}" for i in range(60)] * 3
    assert problemas({"id_cliente": ids, "x": [i + 0.5 for i in range(180)]}) == {}


# ---------------------------------------------------------------- atípicos

def test_atipicos():
    p = problemas({"edad": [18, 19, 20, 21, 22] * 20 + [999, -50]})["edad", "Valores atípicos"]
    assert p.cantidad == 2
    assert p.detalle.endswith(": 999, -50")  # primero el más alejado


def test_infinito_es_atipico():
    p = problemas({"x": [1.5, 2.5, 3.5, 4.5] * 5 + [np.inf]})
    assert p["x", "Valores atípicos"].cantidad == 1


@pytest.mark.parametrize("valores", [
    [18, 19, 20, 999],  # muy pocos datos
    [7.5] * 50 + [8.5, 9.5],  # la mitad central es un único valor
])
def test_atipicos_sin_base_para_decidir(valores):
    assert ("x", "Valores atípicos") not in problemas({"x": valores})


def test_atipicos_con_enteros_que_admiten_nulos():
    valores = pd.array([18, 19, 20, 21, None] * 10 + [999], dtype="Int64")
    assert problemas({"edad": valores})["edad", "Valores atípicos"].cantidad == 1


def test_codigos_no_se_evaluan_como_atipicos():
    ids = [100 + i for i in range(50)] + [9_999_999]
    assert problemas({"id": ids}) == {}


# ---------------------------------------------------------------- categorías y constantes

def test_categorias_raras():
    valores = ["Loja"] * 150 + ["Quito"] * 100 + ["Lojaa"]
    p = problemas({"ciudad": valores, "x": [i + 0.5 for i in range(251)]})
    p = p["ciudad", "Categorías con pocos casos"]
    assert p.cantidad == 1 and p.detalle.endswith(": Lojaa")


def test_constante():
    p = problemas({"pais": ["Ecuador"] * 5, "x": [1.5, 2.5, 3.5, 4.5, 5.5]})
    assert "Ecuador" in p["pais", "Columna constante"].detalle


# ---------------------------------------------------------------- resultado

def test_resumen_y_columnas():
    r = evaluar_calidad(pd.DataFrame({"a": [1.5, None, 3.5, 4.5], "b": ["x y", "z w", "u v", "s t"]}))
    assert r.resumen == {
        "filas": 4, "columnas": 2, "celdas_nulas": 1, "porcentaje_nulos": 12.5, "filas_duplicadas": 0}
    assert r.columnas.values.tolist() == [
        ["a", "numérica continua", 1, 25.0, 3], ["b", "texto libre", 0, 0.0, 4]]


def test_problemas_ordenados_por_gravedad():
    df = pd.DataFrame({"a": [None] + [1.5 + i for i in range(99)], "b": [None] * 50 + [1.5 + i for i in range(50)]})
    assert evaluar_calidad(df).problemas["gravedad"].tolist() == ["alta", "baja"]


def test_usa_los_roles_recibidos():
    df = pd.DataFrame({"nota": [1, 2, 3, 4] * 50 + [99], "x": [i + 0.5 for i in range(201)]})
    roles = detectar_roles(df, {"asignados": {"nota": "numérica discreta"}})
    assert evaluar_calidad(df).problemas["problema"].tolist() == ["Categorías con pocos casos"]
    assert evaluar_calidad(df, roles).problemas["problema"].tolist() == ["Valores atípicos"]


def test_no_modifica_el_original():
    df = pd.DataFrame({"a": [1.5, 2.5, None], "b": ["x", None, "y"]})
    copia = df.copy(deep=True)
    evaluar_calidad(df)
    pd.testing.assert_frame_equal(df, copia)


@pytest.mark.parametrize("entrada", [None, [1, 2], pd.DataFrame(), pd.DataFrame({"a": []})])
def test_entradas_invalidas(entrada):
    with pytest.raises(ErrorCalidad):
        evaluar_calidad(entrada)


def test_roles_de_otros_datos():
    roles = detectar_roles(pd.DataFrame({"a": [1, 2]}))
    with pytest.raises(ErrorCalidad):
        evaluar_calidad(pd.DataFrame({"b": [1, 2]}), roles)


@pytest.mark.parametrize("archivo", ["estudiantes_sucio.csv", "estudiantes_sucio.xlsx"])
def test_dataset_sucio(archivo):
    original = cargar_archivo(DATASETS / archivo)
    assert evaluar_calidad(original).resumen["filas_duplicadas"] == 150

    r = evaluar_calidad(limpiar(original).datos)
    assert r.resumen["filas_duplicadas"] == 0
    p = {(f.columna, f.problema): f for f in r.problemas.itertuples()}
    assert 90 <= p["id_estudiante", "Identificadores repetidos"].cantidad <= 100
    assert "999" in p["edad", "Valores atípicos"].detalle
    assert "105" in p["promedio", "Valores atípicos"].detalle
    assert "Guayakil" in p["ciudad", "Categorías con pocos casos"].detalle
    assert "Compu" in p["carrera", "Categorías con pocos casos"].detalle
    assert "-2" in p["semestre", "Categorías con pocos casos"].detalle
