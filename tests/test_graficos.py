"""
Pruebas automáticas de src/graficos.py (se ejecutan con: pytest).

No comparan imágenes: comprueban que las cantidades dibujadas sean las de los
datos y que, si algo queda fuera del gráfico, se avise.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.carga import cargar_archivo
from src.estadistica import describir
from src.graficos import ROLES_GRAFICABLES, ErrorGraficos, dispersion, graficar_columna, mapa_correlaciones
from src.limpieza import limpiar
from src.roles import Rol, detectar_roles

DATASETS = Path(__file__).resolve().parent.parent / "datasets"


def graficar(valores, rol, nombre="c", **opciones):
    return graficar_columna(pd.Series(valores, name=nombre), rol, **opciones)


def barras(figura):
    return next(t for t in figura.data if t.type == "bar")


def nota(figura):
    return figura.layout.title.subtitle.text


# ---------------------------------------------------------------- numéricas

def test_histograma_de_enteros_tiene_una_barra_por_valor():
    b = barras(graficar([18, 18, 19, 21], Rol.DISCRETA))
    assert list(b.x) == [18, 19, 20, 21]
    assert list(b.y) == [2, 1, 0, 1]
    assert list(b.customdata) == ["18", "19", "20", "21"]


def test_un_decimal_suelto_no_rompe_las_barras_de_enteros():
    b = barras(graficar([17, 18, 18, 17.5, 19], Rol.DISCRETA))
    assert (list(b.x), list(b.y)) == ([17, 18, 19], [1, 3, 1])


def test_histograma_agrupa_enteros_por_igual():
    b = barras(graficar(list(range(100)), Rol.DISCRETA, config={"max_intervalos": 20}))
    assert set(b.y) == {5}
    assert b.customdata[0] == "0 a 4"


@pytest.mark.parametrize("valores", [
    list(np.random.default_rng(0).normal(size=500)),
    [1.5] * 20 + [2.5],
    [0.1, 1e12],
    [2.5],
    [1.5, None, np.inf, 3.25],
])
def test_histograma_cuenta_todos_los_datos(valores):
    b = barras(graficar(valores, Rol.CONTINUA, recortar=False))
    assert sum(b.y) == np.isfinite(pd.Series(valores, dtype=float)).sum()
    assert len(b.y) <= 40


def test_recortar_deja_fuera_los_atipicos_y_lo_avisa():
    valores = [18, 19, 20, 21, 22] * 10 + [999]
    recortado, completo = graficar(valores, Rol.DISCRETA), graficar(valores, Rol.DISCRETA, recortar=False)
    assert sum(barras(recortado).y) == 50
    assert "atípicos fuera del gráfico: 1" in nota(recortado)
    assert sum(barras(completo).y) == 51
    assert "fuera" not in nota(completo)


# ---------------------------------------------------------------- categóricas

def test_barras_por_frecuencia():
    f = graficar(["b", "a", "a", None], Rol.CATEGORICA)
    assert list(f.layout.yaxis.ticktext) == ["a", "b"]
    assert list(barras(f).x) == [2, 1]


def test_codigos_en_su_orden():
    f = graficar([3, 3, 3, 1, 2, 2, None], Rol.CATEGORICA)
    assert list(f.layout.yaxis.ticktext) == ["1", "2", "3"]


def test_booleanos_en_espanol():
    assert list(graficar([True, False, True], Rol.BINARIA).layout.yaxis.ticktext) == ["Sí", "No"]


def test_las_categorias_que_no_caben_se_suman():
    f = graficar(list("aaabbcde"), Rol.CATEGORICA, config={"max_barras": 2})
    assert list(f.layout.yaxis.ticktext) == ["a", "b", "Otras 3 categorías"]
    assert list(barras(f).x) == [3, 2, 3]


def test_nombres_largos_parecidos_no_se_funden():
    largo = "Facultad de Ciencias Exactas y Naturales "
    f = graficar([largo + "A", largo + "B"], Rol.CATEGORICA)
    assert len(set(barras(f).y)) == 2
    assert barras(f).customdata[0][0] == largo + "A"


def test_el_html_de_los_datos_no_se_interpreta():
    f = graficar(["<b>x</b>", "y"], Rol.CATEGORICA, nombre="<i>c</i>")
    assert f.layout.yaxis.ticktext[0] == "&lt;b&gt;x&lt;/b&gt;"
    assert "<i>" not in f.layout.title.text


# ---------------------------------------------------------------- fechas

@pytest.mark.parametrize("fechas, unidad, periodos", [
    (["2024-01-01", "2024-01-04"], "día", 4),
    (["2023-01-15", "2024-01-15"], "mes", 13),
    (["2000-01-01", "2024-01-01"], "año", 25),
])
def test_periodo_segun_la_duracion(fechas, unidad, periodos):
    f = graficar(pd.to_datetime(fechas), Rol.FECHA)
    assert f"por {unidad}" in nota(f)
    # Los periodos sin registros aparecen con 0.
    assert len(f.data[0].y) == periodos
    assert sum(f.data[0].y) == 2


def test_fecha_atipica_se_recorta():
    fechas = list(pd.date_range("2024-01-01", periods=40)) + [pd.Timestamp("2099-01-01")]
    f = graficar(fechas, Rol.FECHA)
    assert sum(f.data[0].y) == 40 and "gráfico: 1" in nota(f)


def test_fechas_con_zona_horaria():
    assert sum(graficar(pd.date_range("2024-01-01", periods=3, tz="UTC"), Rol.FECHA).data[0].y) == 3


# ---------------------------------------------------------------- relaciones

def test_dispersion_usa_filas_completas():
    f = dispersion(pd.Series([1.0, 2.0, None], name="x"), pd.Series([5.0, None, 7.0], name="y"))
    assert (list(f.data[0].x), list(f.data[0].y)) == ([1], [5])


def test_dispersion_avisa_de_la_muestra():
    x = pd.Series(range(100), name="x")
    f = dispersion(x, x, config={"max_puntos": 30})
    assert len(f.data[0].x) == 30 and "muestra al azar de 30" in nota(f)


def test_dispersion_sin_filas_en_comun():
    with pytest.raises(ErrorGraficos, match="mismas filas"):
        dispersion(pd.Series([1.0, None], name="x"), pd.Series([None, 1.0], name="y"))


def test_mapa_de_correlaciones():
    f = mapa_correlaciones(pd.DataFrame([[1, np.nan], [np.nan, 1]], index=["a", "b"], columns=["a", "b"]))
    assert list(f.data[0].text[0]) == ["1.00", ""]
    with pytest.raises(ErrorGraficos, match="dos columnas"):
        mapa_correlaciones(pd.DataFrame())


# ---------------------------------------------------------------- general

def test_no_modifica_el_original():
    df = pd.DataFrame({"a": [1.5, None, np.inf], "b": ["x", "y", None]})
    copia = df.copy(deep=True)
    graficar_columna(df["a"], Rol.CONTINUA)
    graficar_columna(df["b"], Rol.CATEGORICA)
    pd.testing.assert_frame_equal(df, copia)


@pytest.mark.parametrize("entrada, rol", [
    ([1, 2], Rol.CONTINUA),
    (pd.Series(["a"], name="c"), Rol.TEXTO),
    (pd.Series([None, None], name="c"), Rol.CATEGORICA),
    (pd.Series([np.inf], name="c"), Rol.CONTINUA),
])
def test_entradas_invalidas(entrada, rol):
    with pytest.raises(ErrorGraficos):
        graficar_columna(entrada, rol)


@pytest.mark.parametrize("oscuro", [False, True])
def test_dataset_sucio(oscuro):
    datos = limpiar(cargar_archivo(DATASETS / "estudiantes_sucio.csv")).datos
    roles = detectar_roles(datos)
    graficables = roles[roles["rol"].isin(ROLES_GRAFICABLES)]
    assert len(graficables) == 10
    for fila in graficables.itertuples():
        graficar_columna(datos[fila.columna], fila.rol, oscuro=oscuro).to_json()
    mapa_correlaciones(describir(datos, roles).correlaciones, oscuro).to_json()
    dispersion(datos["horas_estudio_semana"], datos["promedio"], oscuro=oscuro).to_json()
