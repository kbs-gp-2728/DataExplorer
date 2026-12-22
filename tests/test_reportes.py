"""
Pruebas automáticas de src/reportes.py (se ejecutan con: pytest).

Se comprueba que cada sección y formato contengan lo esperado, que las
advertencias acompañen a los resultados y que ningún dato del archivo se
ejecute al abrir el reporte.
"""

import io
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

from src.carga import cargar_archivo
from src.graficos import graficar_columna
from src.limpieza import limpiar
from src.reportes import (
    FORMATOS, SECCIONES, ErrorReportes, Grafico, documentar_limitaciones, generar_html, generar_reporte,
)
from src.calidad import evaluar_calidad
from src.roles import detectar_roles

DATASETS = Path(__file__).resolve().parent.parent / "datasets"


def preparar(df):
    limpieza = limpiar(df)
    return limpieza, detectar_roles(limpieza.datos)


def ejemplo():
    return pd.DataFrame({
        "id": [f"A{i}" for i in range(30)],
        "nota": [i + 0.5 for i in range(30)],
        "edad": [20 + i % 9 for i in range(30)],
        "grupo": ["a", "b", "c"] * 10,
        "dia": pd.date_range("2024-01-01", periods=30),
    })


def html(df=None, secciones=SECCIONES, graficos=(), **opciones):
    limpieza, roles = preparar(ejemplo() if df is None else df)
    return generar_html("datos.csv", limpieza, roles, secciones, graficos, **opciones)


def libro(df=None, secciones=SECCIONES, graficos=()):
    limpieza, roles = preparar(ejemplo() if df is None else df)
    reporte = generar_reporte("datos.csv", limpieza, roles, secciones, "xlsx", graficos)
    return openpyxl.load_workbook(io.BytesIO(reporte.contenido))


def un_grafico():
    return Grafico("Histograma: nota", graficar_columna(ejemplo()["nota"], "numérica continua"))


# ---------------------------------------------------------------- HTML

def test_html_con_todas_las_secciones():
    pagina = html(graficos=[un_grafico()])
    for titulo in ["1. Columnas analizadas", "2. Resumen de calidad", "3. Estadísticas descriptivas",
                   "4. Gráficos agregados al reporte", "5. Documentación de limitaciones"]:
        assert f"<h2>{titulo}</h2>" in pagina
    assert "<h3>Histograma: nota</h3>" in pagina and "Plotly.newPlot" in pagina


def test_html_solo_con_las_secciones_elegidas():
    pagina = html(secciones=["limitaciones"])
    assert "<h2>2. Documentación de limitaciones</h2>" in pagina
    assert "Estadísticas descriptivas" not in pagina and "Plotly" not in pagina


def test_las_secciones_siguen_su_orden_aunque_se_pidan_en_otro():
    pagina = html(secciones=["limitaciones", "calidad"])
    assert pagina.index("Resumen de calidad") < pagina.index("Documentación de limitaciones")


def test_html_se_abre_sin_internet():
    pagina = html(secciones=["graficos"], graficos=[un_grafico()])
    assert "<script src=" not in pagina and len(pagina) > 1_000_000


def test_vista_previa_carga_la_libreria_desde_la_aplicacion():
    pagina = html(secciones=["graficos"], graficos=[un_grafico()], plotly_js="/plotly.js")
    assert '<script src="/plotly.js"></script>' in pagina and len(pagina) < 200_000


def test_sin_graficos_lo_explica():
    assert "No se agregó ningún gráfico" in html(secciones=["graficos"])


def test_html_incluye_advertencias_y_cambios_de_limpieza():
    df = ejemplo()
    df["edad"] = df["edad"].astype(object)
    df.loc[0, "edad"], df.loc[1, "edad"] = 999, "veinte años y algo"
    pagina = html(df, secciones=["calidad"])
    assert "Valores atípicos" in pagina and "999" in pagina
    assert "Valores eliminados" in pagina


def test_los_datos_no_se_ejecutan_como_html():
    malo = "</script><script>alert(1)</script>"
    df = pd.DataFrame({malo: [malo, "b", "c"] * 10, "x": [i + 0.5 for i in range(30)]})
    figura = graficar_columna(df[malo], "categórica")
    limpieza, roles = preparar(df)
    pagina = generar_html(malo + ".csv", limpieza, roles, SECCIONES, [Grafico(malo, figura)])
    assert "<script>alert" not in pagina


def test_maximo_de_graficos():
    pagina = html(secciones=["graficos"], graficos=[un_grafico()] * 5, config={"max_graficos": 2})
    assert pagina.count("<h3>Histograma: nota</h3>") == 2


# ---------------------------------------------------------------- Excel

def test_excel_con_todas_las_secciones():
    df = ejemplo()
    df["grupo"] = df["grupo"].astype(object)
    df.loc[0, "grupo"] = "N/A"  # deja algo que advertir y un cambio en la limpieza
    hojas = libro(df, graficos=[un_grafico()]).sheetnames
    assert hojas == ["Resumen", "Columnas", "Advertencias", "Limpieza", "Numéricas", "Categóricas", "Frecuencias",
                     "Fechas", "Correlaciones", "Gráficos", "Limitaciones"]


def test_excel_omite_hojas_vacias_y_secciones_no_elegidas():
    df = pd.DataFrame({"grupo": ["a", "b", "c"] * 10})
    assert libro(df, secciones=["estadisticas"]).sheetnames == ["Resumen", "Columnas", "Categóricas", "Frecuencias"]


def test_excel_conserva_los_valores_sin_redondear():
    hoja = libro(secciones=["estadisticas"])["Numéricas"]
    filas = list(hoja.values)
    media = filas[1][filas[0].index("Media")]
    assert filas[1][0] == "nota" and media == pytest.approx(15.0)


def test_excel_incluye_todas_las_frecuencias():
    df = pd.DataFrame({"grupo": [f"g{i % 15}" for i in range(60)]})
    hoja = libro(df, secciones=["estadisticas"])["Frecuencias"]
    assert hoja.max_row == 16  # encabezado + 15 categorías, aunque el HTML muestre 10


def test_formulas_del_archivo_se_guardan_como_texto():
    df = pd.DataFrame({"formula": ["=1+1", "=HYPERLINK(\"http://x\")", "+5"] * 10, "x": [i + 0.5 for i in range(30)]})
    hoja = libro(df, secciones=["estadisticas"])["Frecuencias"]
    celdas = [c for fila in hoja.iter_rows() for c in fila]
    assert not any(c.data_type == "f" for c in celdas)
    assert "=1+1" in [c.value for c in celdas]


# ---------------------------------------------------------------- limitaciones

def test_limitaciones_segun_los_datos():
    df = pd.concat([ejemplo(), ejemplo().head(1)], ignore_index=True)
    limpieza, roles = preparar(df)
    roles.loc[roles["columna"] == "edad", "motivo"] = "Asignado por el usuario"
    textos = " ".join(documentar_limitaciones(limpieza, roles, evaluar_calidad(limpieza.datos, roles)))
    assert "Se eliminó 1 fila por este motivo: fila duplicada" in textos
    assert "fijó a mano el rol de: edad" in textos
    assert "id" in textos and "Spearman" in textos


def test_limitaciones_no_mencionan_lo_que_no_ocurrio():
    limpieza, roles = preparar(ejemplo())
    textos = " ".join(documentar_limitaciones(limpieza, roles, evaluar_calidad(limpieza.datos, roles)))
    assert "Se elimin" not in textos and "fijó a mano" not in textos and "atípicos" not in textos


# ---------------------------------------------------------------- general

@pytest.mark.parametrize("formato", FORMATOS)
def test_nombre_y_tipo_del_archivo(formato):
    limpieza, roles = preparar(ejemplo())
    reporte = generar_reporte("notas 2024.xlsx", limpieza, roles, ["calidad"], formato)
    assert reporte.nombre_archivo == f"notas 2024_reporte.{formato}"
    assert reporte.contenido and reporte.tipo_mime


@pytest.mark.parametrize("secciones, formato", [([], "html"), (["otra"], "html"), (["calidad"], "pdf")])
def test_eleccion_invalida(secciones, formato):
    limpieza, roles = preparar(ejemplo())
    with pytest.raises(ErrorReportes):
        generar_reporte("datos.csv", limpieza, roles, secciones, formato)


def test_no_modifica_los_datos():
    limpieza, roles = preparar(ejemplo())
    copia = limpieza.datos.copy(deep=True)
    generar_reporte("datos.csv", limpieza, roles, SECCIONES, "xlsx")
    pd.testing.assert_frame_equal(limpieza.datos, copia)


@pytest.mark.parametrize("archivo", ["estudiantes_sucio.csv", "estudiantes_sucio.xlsx"])
def test_dataset_sucio(archivo):
    limpieza = limpiar(cargar_archivo(DATASETS / archivo))
    roles = detectar_roles(limpieza.datos)
    pagina = generar_html(archivo, limpieza, roles, SECCIONES)
    assert "Identificadores repetidos" in pagina and "Se eliminaron 150 filas" in pagina
    reporte = generar_reporte(archivo, limpieza, roles, SECCIONES, "xlsx")
    assert "Limitaciones" in openpyxl.load_workbook(io.BytesIO(reporte.contenido)).sheetnames
