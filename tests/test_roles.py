"""
Pruebas automáticas de src/roles.py (se ejecutan con: pytest).

Además de los roles esperados, se comprueban los casos que se confunden con
facilidad: edades y códigos, sueldos únicos e identificadores, nombres y códigos.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.carga import cargar_archivo
from src.limpieza import limpiar
from src.roles import ErrorRoles, Rol, detectar_roles

DATASETS = Path(__file__).resolve().parent.parent / "datasets"


def rol(valores, nombre="c", **config):
    """Rol detectado para una sola columna."""
    return detectar_roles(pd.DataFrame({nombre: valores}), config)["rol"].iloc[0]


# ---------------------------------------------------------------- números

@pytest.mark.parametrize("valores, esperado", [
    ([1.5, 2.25, 3.1, 4.0] * 5, Rol.CONTINUA),
    ([18, 19, 20, 21, 22] * 5, Rol.DISCRETA),
    ([2019, 2020, 2021] * 5, Rol.DISCRETA),
    ([1, 2, 3, 4, 5] * 5, Rol.CATEGORICA),
    ([0, 1, 2] * 5, Rol.CATEGORICA),
    (list(range(1, 14)) * 5, Rol.DISCRETA),  # supera max_codigos_categoria
    ([1, 2, 3, 4, 5], Rol.DISCRETA),  # sin repetirse no hay evidencia de categorías
    ([0, 1] * 5, Rol.BINARIA),
    ([0.5, 1.5] * 5, Rol.CONTINUA),
])
def test_numeros(valores, esperado):
    assert rol(valores) == esperado


def test_numeros_con_nulos():
    assert rol([1, 2, 3, None] * 5) == Rol.CATEGORICA
    assert rol(pd.array([18, 19, 20, None] * 5, dtype="Int64")) == Rol.DISCRETA


def test_valores_mal_digitados_no_cambian_el_rol():
    assert rol([1, 2, 3, 4] * 50 + [99, -2, 2.5]) == Rol.CATEGORICA
    assert rol([18, 19, 20, 21] * 50 + [999, -1, 17.5]) == Rol.DISCRETA


# ---------------------------------------------------------------- identificadores

def test_identificador_numerico():
    assert rol(range(1, 31)) == Rol.IDENTIFICADOR
    assert rol([5021, 7710, 9034], "id_cliente") == Rol.IDENTIFICADOR


def test_enteros_unicos_sin_pista_no_son_identificador():
    assert rol([i * 137 + 400 for i in range(30)], "sueldo") == Rol.DISCRETA
    assert rol(range(1990, 2020), "anio") == Rol.DISCRETA


@pytest.mark.parametrize("nombre, es_id", [
    ("ID", True), ("idCliente", True), ("Código", True), ("CEDULA", True), ("cliente_id", True),
    ("unidad", False), ("idioma", False), ("Humedad", False),
])
def test_nombre_de_identificador_por_palabra_completa(nombre, es_id):
    valores = [i * 137 + 400 for i in range(30)]
    assert (rol(valores, nombre) == Rol.IDENTIFICADOR) is es_id


def test_codigo_repetido_de_pocos_valores_es_categoria():
    assert rol([101, 205, 309] * 10, "id_sucursal") == Rol.CATEGORICA


def test_identificador_de_texto():
    assert rol([f"EST-{i:05}" for i in range(30)]) == Rol.IDENTIFICADOR
    assert rol([f"01023{i:05}" for i in range(30)]) == Rol.IDENTIFICADOR
    assert rol([f"EST-{i:05}" for i in range(60)] * 5) == Rol.IDENTIFICADOR


# ---------------------------------------------------------------- texto y otros

def test_texto():
    assert rol(["Loja", "Quito", "Cuenca", None] * 5) == Rol.CATEGORICA
    assert rol(["Sí", "No", "No"] * 5) == Rol.BINARIA
    assert rol(["Ana Celi", "Luis Peña", "Eva Torres"]) == Rol.TEXTO
    assert rol(["Ana", "Luis"]) == Rol.TEXTO
    assert rol(pd.Categorical(["a", "b", "c"] * 5)) == Rol.CATEGORICA


def test_booleanos_y_fechas():
    assert rol([True, False, True]) == Rol.BINARIA
    assert rol(pd.array([True, False, None], dtype="boolean")) == Rol.BINARIA
    assert rol(pd.date_range("2024-01-01", periods=5)) == Rol.FECHA


@pytest.mark.parametrize("valores", [[7] * 5, ["x"] * 5, [True] * 5, [None] * 5, [np.nan, 3.0]])
def test_constantes(valores):
    assert rol(valores) == Rol.CONSTANTE


# ---------------------------------------------------------------- roles asignados

def test_rol_asignado():
    df = pd.DataFrame({"Número de hijos": [0, 1, 2] * 5})
    asignados = {"numero de hijos": "numérica discreta", "otra": "fecha"}
    r = detectar_roles(df, {"asignados": asignados})
    assert r.iloc[0].tolist() == ["Número de hijos", "numérica discreta", "Asignado por el usuario"]


@pytest.mark.parametrize("asignado", ["inventado", "numérica continua", "fecha", "binaria", "constante"])
def test_rol_asignado_imposible(asignado):
    with pytest.raises(ErrorRoles):
        rol(["a", "b", "c"] * 5, asignados={"c": asignado})


# ---------------------------------------------------------------- general

def test_no_modifica_el_original():
    df = pd.DataFrame({"a": [1, 2, None], "b": ["x", None, "y"]})
    copia = df.copy(deep=True)
    detectar_roles(df)
    pd.testing.assert_frame_equal(df, copia)


@pytest.mark.parametrize("entrada", [
    None, [1, 2], pd.DataFrame(), pd.DataFrame({"a": []}), pd.DataFrame([[1, 2]], columns=["a", "a"]),
])
def test_entradas_invalidas(entrada):
    with pytest.raises(ErrorRoles):
        detectar_roles(entrada)


@pytest.mark.parametrize("archivo", ["estudiantes_sucio.csv", "estudiantes_sucio.xlsx"])
def test_dataset_sucio(archivo):
    """Roles esperados según datasets/ERRORES_DATASETS.md."""
    datos = limpiar(cargar_archivo(DATASETS / archivo)).datos
    r = detectar_roles(datos)
    assert dict(zip(r["columna"], r["rol"])) == {
        "id_estudiante": Rol.IDENTIFICADOR,
        "nombre": Rol.TEXTO,
        "genero": Rol.CATEGORICA,
        "edad": Rol.DISCRETA,
        "fecha_matricula": Rol.FECHA,
        "carrera": Rol.CATEGORICA,
        "ciudad": Rol.CATEGORICA,
        "nivel_socioeconomico": Rol.CATEGORICA,
        "semestre": Rol.CATEGORICA,
        "horas_estudio_semana": Rol.CONTINUA,
        "promedio": Rol.CONTINUA,
        "aprobado": Rol.BINARIA,
    }
    assert r["motivo"].str.len().gt(0).all()
