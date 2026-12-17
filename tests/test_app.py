"""
Pruebas automáticas de app.py (se ejecutan con: pytest).

AppTest ejecuta la aplicación sin navegador. Se comprueba que cada tipo de
archivo se muestre sin fallos y que los errores lleguen como mensajes.
"""

import io
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

RAIZ = Path(__file__).resolve().parent.parent


def abrir(nombre=None, contenido=b""):
    app = AppTest.from_file(str(RAIZ / "app.py"), default_timeout=60).run()
    if nombre:
        app.file_uploader[0].set_value((nombre, contenido, "application/octet-stream")).run()
    assert not app.exception
    return app


def csv(**columnas):
    return pd.DataFrame(columnas).to_csv(index=False).encode()


def metricas(app):
    return {m.label: m.value for m in app.metric}


def test_sin_archivo_solo_pide_uno():
    app = abrir()
    assert len(app.file_uploader) == 1
    assert len(app.tabs) == 0


@pytest.mark.parametrize("nombre", ["estudiantes_sucio.csv", "estudiantes_sucio.xlsx"])
def test_dataset_sucio(nombre):
    app = abrir(nombre, (RAIZ / "datasets" / nombre).read_bytes())
    assert [t.label for t in app.tabs] == ["Datos", "Limpieza", "Variables", "Calidad", "Estadísticas", "Gráficos"]
    assert metricas(app)["Filas recibidas"] == "10 000"
    assert metricas(app)["Columnas"] == "12"
    assert not app.error


def test_error_de_carga_se_muestra():
    app = abrir("datos.csv", b"a,b\n")
    assert "no contiene filas" in app.error[0].value
    assert len(app.tabs) == 0


def test_excel_falso_se_muestra_como_error():
    assert "no es un Excel" in abrir("datos.xlsx", b"a,b\n1,2\n").error[0].value


def test_elegir_hoja():
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer) as w:
        pd.DataFrame({"a": ["x", "y"]}).to_excel(w, sheet_name="Uno", index=False)
        pd.DataFrame({"a": ["x"], "b": ["y"], "c": ["z"]}).to_excel(w, sheet_name="Dos", index=False)
    app = abrir("libro.xlsx", buffer.getvalue())
    assert metricas(app)["Columnas"] == "1"
    app.selectbox[0].set_value("Dos").run()
    assert not app.exception
    assert metricas(app)["Columnas"] == "3"


def test_datos_sin_columnas_graficables():
    app = abrir("datos.csv", csv(nombre=[f"Ana {'x' * i} Celi" for i in range(20)]))
    assert any("Ninguna columna" in i.value for i in app.info)


def test_cada_columna_se_puede_graficar():
    app = abrir("datos.csv", csv(
        nota=[i + 0.5 for i in range(30)], edad=[20 + i % 9 for i in range(30)], grupo=["a", "b", "c"] * 10,
        dia=pd.date_range("2024-01-01", periods=30).strftime("%Y-%m-%d")))
    for columna in ["nota", "edad", "grupo", "dia"]:
        next(s for s in app.selectbox if s.label == "Columna").set_value(columna).run()
        assert not app.exception
