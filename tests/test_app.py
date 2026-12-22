"""
Pruebas automáticas de app.py y src/vistas.py (se ejecutan con: pytest).

El cliente de pruebas de Flask hace las peticiones sin navegador. Se comprueba
que cada pantalla se muestre, que lo elegido se conserve y que los errores
lleguen como mensajes.
"""

import io
import json
import re
from pathlib import Path

import pandas as pd
import pytest

import app as web
from src import vistas

DATASETS = Path(__file__).resolve().parent.parent / "datasets"
RUTAS = ["/cargar", "/diagnostico", "/graficos", "/estadisticas", "/reporte"]


@pytest.fixture
def cliente():
    web.app.config["TESTING"] = True
    web.ANALISIS.clear()
    return web.app.test_client()


def csv(**columnas):
    return pd.DataFrame(columnas).to_csv(index=False).encode()


def ejemplo():
    return csv(
        nota=[i + 0.5 for i in range(30)], edad=[20 + i % 9 for i in range(30)], grupo=["a", "b", "c"] * 10,
        dia=pd.date_range("2024-01-01", periods=30).strftime("%Y-%m-%d"))


def ver(cliente, ruta):
    respuesta = cliente.get(ruta)
    assert respuesta.status_code == 200
    return respuesta.get_data(as_text=True)


def enviar(cliente, ruta, **campos):
    respuesta = cliente.post(ruta, data=campos, follow_redirects=True)
    assert respuesta.status_code == 200
    return respuesta.get_data(as_text=True)


def subir(cliente, nombre, contenido):
    return enviar(cliente, "/subir", archivo=(io.BytesIO(contenido), nombre))


def tarjeta(pagina, tipo):
    """Etiqueta <input> de un tipo del catálogo."""
    return re.search(rf'<input type="radio" name="tipo" value="{tipo}"[^>]*>', pagina).group()


def figura(pagina):
    return json.loads(re.search(r'id="figura">(.*?)</script>', pagina, re.S).group(1))


# ---------------------------------------------------------------- cargar

def test_sin_archivo_solo_se_puede_cargar(cliente):
    pagina = ver(cliente, "/cargar")
    assert 'type="file"' in pagina
    assert 'href="/graficos"' not in pagina
    for ruta in RUTAS[1:]:
        assert cliente.get(ruta).location == "/cargar"


def test_dataset_de_ejemplo(cliente):
    assert "<h1>estudiantes_sucio.csv</h1>" in enviar(cliente, "/ejemplo")


@pytest.mark.parametrize("nombre", ["estudiantes_sucio.csv", "estudiantes_sucio.xlsx"])
def test_todas_las_pantallas_con_el_dataset_sucio(cliente, nombre):
    assert "Columnas: 12" in subir(cliente, nombre, (DATASETS / nombre).read_bytes())
    for ruta in RUTAS:
        assert 'class="error"' not in ver(cliente, ruta)


@pytest.mark.parametrize("nombre, contenido, mensaje", [
    ("datos.csv", b"a,b\n", "no contiene filas"),
    ("datos.xlsx", b"a,b\n1,2\n", "no es un Excel"),
    ("datos.txt", b"a", "no admitido"),
    ("", b"", "Elige un archivo"),
])
def test_error_de_carga_se_muestra_y_permite_reintentar(cliente, nombre, contenido, mensaje):
    assert mensaje in subir(cliente, nombre, contenido)
    assert "<h1>bien.csv</h1>" in subir(cliente, "bien.csv", ejemplo())


def test_archivo_demasiado_grande(cliente, monkeypatch):
    monkeypatch.setattr(web, "MAX_PETICION", 100)
    assert "supera el máximo" in subir(cliente, "datos.csv", ejemplo())


def test_elegir_hoja(cliente):
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer) as w:
        pd.DataFrame({"a": ["x", "y"]}).to_excel(w, sheet_name="Uno", index=False)
        pd.DataFrame({"a": ["x"], "b": ["y"], "c": ["z"]}).to_excel(w, sheet_name="Dos", index=False)
        pd.DataFrame().to_excel(w, sheet_name="Vacía", index=False)
    assert "Columnas: 1<" in subir(cliente, "libro.xlsx", buffer.getvalue())
    assert "Columnas: 3<" in enviar(cliente, "/hoja", hoja="Dos")
    # Una hoja que no se puede leer avisa y deja abierta la anterior.
    pagina = enviar(cliente, "/hoja", hoja="Vacía")
    assert 'class="error"' in pagina and "Columnas: 3<" in pagina


def test_primera_hoja_vacia_permite_elegir_otra(cliente):
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer) as w:
        pd.DataFrame().to_excel(w, sheet_name="Vacía", index=False)
        pd.DataFrame({"a": ["x", "y"]}).to_excel(w, sheet_name="Datos", index=False)
    pagina = subir(cliente, "libro.xlsx", buffer.getvalue())
    assert 'class="error"' in pagina and "<option>Datos" in pagina
    assert cliente.get("/diagnostico").location == "/cargar"
    assert "Columnas: 1<" in enviar(cliente, "/hoja", hoja="Datos")


def test_corregir_un_rol(cliente):
    subir(cliente, "datos.csv", ejemplo())
    assert "Columnas categóricas: 1<" in ver(cliente, "/cargar")
    assert "Columnas categóricas: 2<" in enviar(cliente, "/rol", columna=1, rol="categórica")
    assert "disabled" not in tarjeta(enviar(cliente, "/graficos", x="edad"), "Barras")


@pytest.mark.parametrize("campos", [{"columna": 2, "rol": "fecha"}, {"columna": 0, "rol": "inventado"}, {"columna": 0}])
def test_rol_imposible_se_rechaza(cliente, campos):
    subir(cliente, "datos.csv", ejemplo())
    assert 'class="error"' in enviar(cliente, "/rol", **campos)


@pytest.mark.parametrize("columna", [99, -1, "x"])
def test_columna_inexistente_se_ignora(cliente, columna):
    subir(cliente, "datos.csv", ejemplo())
    assert "Columnas: 4" in enviar(cliente, "/rol", columna=columna, rol="fecha")


def test_descargar_datos_limpios(cliente):
    subir(cliente, "año 1.csv", ejemplo())
    respuesta = cliente.get("/datos-limpios")
    assert respuesta.data.startswith(b"\xef\xbb\xbfnota,edad")
    assert "attachment" in respuesta.headers["Content-Disposition"]


# ---------------------------------------------------------------- seguridad y sesiones

def test_los_datos_no_se_ejecutan_como_html(cliente):
    malo = "</script><script>alert(1)</script>"
    contenido = csv(**{malo: [malo, "b"] * 10, "otra": ["x", "y"] * 10})
    subir(cliente, "<img src=x>.csv", contenido)
    for ruta in RUTAS:
        pagina = ver(cliente, ruta)
        assert "<script>alert" not in pagina and "<img" not in pagina
    assert figura(ver(cliente, "/graficos"))["data"]


def test_cada_usuario_ve_su_archivo(cliente):
    otro = web.app.test_client()
    subir(cliente, "uno.csv", ejemplo())
    subir(otro, "dos.csv", ejemplo())
    assert "<h1>uno.csv</h1>" in ver(cliente, "/cargar")
    assert "<h1>dos.csv</h1>" in ver(otro, "/cargar")


def test_se_olvida_el_archivo_mas_antiguo(cliente):
    subir(cliente, "uno.csv", ejemplo())
    for _ in range(web.CONFIG["max_sesiones"]):
        subir(web.app.test_client(), "otro.csv", ejemplo())
    assert len(web.ANALISIS) == web.CONFIG["max_sesiones"]
    assert "ya no está en memoria" in cliente.get("/graficos", follow_redirects=True).get_data(as_text=True)


def test_cerrar_y_abrir_otro_olvida_el_analisis(cliente):
    subir(cliente, "datos.csv", ejemplo())
    enviar(cliente, "/graficos", x="grupo", tipo="Barras", generar="si")
    assert 'type="file"' in enviar(cliente, "/cerrar")
    assert not web.ANALISIS
    subir(cliente, "otro.csv", csv(z=[1.5, 2.5, 3.5] * 5))
    assert "<h2>Histograma: z</h2>" in ver(cliente, "/graficos")


# ---------------------------------------------------------------- gráficos y estadísticas

@pytest.mark.parametrize("x, y, tipo", [
    ("nota", "", "Histograma"), ("edad", "", "Histograma"), ("grupo", "", "Barras"), ("dia", "", "Línea temporal"),
    ("nota", "edad", "Dispersión")])
def test_cada_tipo_se_puede_generar(cliente, x, y, tipo):
    subir(cliente, "datos.csv", ejemplo())
    pagina = enviar(cliente, "/graficos", x=x, y=y, tipo=tipo, generar="si")
    assert f"<h2>{tipo}: {x}</h2>" in pagina
    assert "checked" in tarjeta(pagina, tipo)
    assert figura(pagina)["data"]


def test_cambiar_variable_actualiza_el_catalogo_sin_dibujar(cliente):
    subir(cliente, "datos.csv", ejemplo())
    assert "disabled" in tarjeta(ver(cliente, "/graficos"), "Barras")
    pagina = enviar(cliente, "/graficos", x="grupo", tipo="Histograma")
    assert "checked" in tarjeta(pagina, "Barras") and "disabled" in tarjeta(pagina, "Histograma")
    assert "<h2>Histograma: nota</h2>" in pagina and "Cambiaste la selección" in pagina


def test_seleccion_invalida_no_falla(cliente):
    subir(cliente, "datos.csv", ejemplo())
    assert "<h2>Histograma: nota</h2>" in enviar(
        cliente, "/graficos", x="no_existe", y="grupo", tipo="Caja", generar="si")
    assert "<table>" in ver(cliente, "/estadisticas?variable=no_existe")


def test_datos_sin_columnas_graficables(cliente):
    subir(cliente, "datos.csv", csv(nombre=[f"Ana {'x' * i} Celi" for i in range(20)]))
    for ruta in RUTAS:
        ver(cliente, ruta)
    assert "no se puede graficar" in ver(cliente, "/graficos")


def test_lo_pendiente_esta_desactivado(cliente):
    subir(cliente, "datos.csv", ejemplo())
    pagina = ver(cliente, "/diagnostico")
    for texto in ["Eliminar duplicados", "Imputar faltantes", "Convertir tipo"]:
        assert re.search(rf"<button[^>]* disabled>{texto}</button>", pagina)
    assert all("disabled" in tarjeta(ver(cliente, "/graficos"), t) for t in ["Caja", "Barras agrupadas"])


# ---------------------------------------------------------------- reporte

def test_reporte_muestra_todas_las_secciones_y_la_vista_previa(cliente):
    subir(cliente, "datos.csv", ejemplo())
    pagina = ver(cliente, "/reporte")
    assert pagina.count('name="seccion"') == 4 and pagina.count("checked") == 5
    assert 'sandbox="allow-scripts"' in pagina
    vista = ver(cliente, "/reporte/vista?seccion=calidad&formato=html")
    assert "Resumen de calidad" in vista and "Estadísticas descriptivas" not in vista


@pytest.mark.parametrize("formato, inicio", [("html", b"<!doctype html>"), ("xlsx", b"PK")])
def test_descargar_reporte(cliente, formato, inicio):
    subir(cliente, "año 1.csv", ejemplo())
    respuesta = cliente.get(f"/reporte/descargar?seccion=calidad&seccion=limitaciones&formato={formato}")
    assert respuesta.status_code == 200 and respuesta.data.startswith(inicio)
    assert f"_reporte.{formato}" in respuesta.headers["Content-Disposition"]


def test_reporte_sin_secciones_no_se_descarga(cliente):
    subir(cliente, "datos.csv", ejemplo())
    respuesta = cliente.get("/reporte/descargar?formato=html", follow_redirects=True)
    assert "Elige al menos una sección" in respuesta.get_data(as_text=True)
    assert "Elige al menos una sección" in ver(cliente, "/reporte?formato=html")


def test_seccion_desconocida_no_se_ejecuta_en_la_vista_previa(cliente):
    subir(cliente, "datos.csv", ejemplo())
    vista = ver(cliente, "/reporte/vista?seccion=<script>alert(1)</script>&formato=html")
    assert "<script>alert" not in vista and "no válida" in vista


def test_agregar_y_quitar_graficos_del_reporte(cliente):
    subir(cliente, "datos.csv", ejemplo())
    enviar(cliente, "/graficos", x="grupo", tipo="Barras", generar="si")
    pagina = enviar(cliente, "/graficos/agregar")
    assert re.search(r"<button[^>]* disabled>Agregado al reporte</button>", pagina)
    enviar(cliente, "/graficos/agregar")  # el mismo gráfico no se agrega dos veces
    assert web.ANALISIS[next(iter(web.ANALISIS))].para_reporte == [("Barras", "grupo", None, False)]
    assert "Barras: grupo" in ver(cliente, "/reporte")
    assert "<h3>Barras: grupo</h3>" in ver(cliente, "/reporte/vista?seccion=graficos&formato=html")
    assert "Ninguno." in enviar(cliente, "/reporte/quitar", grafico=0)


def test_grafico_que_ya_no_es_posible_se_omite(cliente):
    subir(cliente, "datos.csv", ejemplo())
    enviar(cliente, "/graficos", x="nota", tipo="Histograma", generar="si")
    enviar(cliente, "/graficos/agregar")
    enviar(cliente, "/rol", columna=0, rol="categórica")
    vista = ver(cliente, "/reporte/vista?seccion=graficos&formato=html")
    assert "No se agregó ningún gráfico" in vista


# ---------------------------------------------------------------- vistas

@pytest.mark.parametrize("valor, esperado", [
    (None, ""), (True, "Sí"), (3.0, "3"), (2.345, "2.35"), (0.0004, "0.0004"), (float("inf"), "inf"),
    (pd.Timestamp("2024-01-05"), "05/01/2024"), (pd.NaT, "")])
def test_formatear(valor, esperado):
    assert vistas.formatear(valor) == esperado


def test_frecuencias_reune_el_resto_en_otros():
    frecuencias = pd.DataFrame({"valor": list("abcd"), "cantidad": [4, 3, 2, 1], "porcentaje": [40, 30, 20, 10.0]})
    tabla = vistas.tabla_frecuencias(frecuencias, maximo=2)
    assert tabla["Categoría"].tolist() == ["a", "b", "Otros (2 categorías)"]
    assert tabla["Frecuencia"].sum() == 10


def test_puntos_de_correlacion():
    assert [vistas.correlacion(v) for v in (-0.001, 0.534, float("nan"))] == ["0.00", "0.53", "sin datos"]
