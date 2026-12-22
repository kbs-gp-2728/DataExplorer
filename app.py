"""
Servidor web de Data Explorer. Se ejecuta con: python app.py

Cada pantalla del prototipo tiene una ruta aquí y una plantilla en templates/:

    /cargar -> /diagnostico -> /graficos -> /estadisticas -> /reporte

Reparto del trabajo:
- src/            cálculos (no saben nada de la web)
- src/vistas.py   prepara los resultados para mostrarlos
- app.py          recibe las peticiones y elige la plantilla
- templates/      HTML
- static/         CSS y el poco JavaScript necesario

Cómo se recuerda el archivo abierto: el navegador guarda en una cookie solo un
identificador al azar, y los datos quedan en la memoria del servidor (ANALISIS).
No se escriben en el disco, y se pierden al cerrar la aplicación.

Las acciones que cambian algo (subir, corregir un rol...) llegan por POST y
terminan en una redirección: así, recargar la página no las repite.

Lo que el prototipo muestra pero aún no tiene módulo en src/ está desactivado y
marcado con PENDIENTE: las correcciones, los gráficos de caja y de barras
agrupadas, el p-valor y las advertencias de cálculo.
"""

from __future__ import annotations

import io
import secrets
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path
from threading import Lock

import pandas as pd
import plotly
from flask import (Flask, Response, flash, g, redirect, render_template, request, send_file, send_from_directory,
                   session, url_for)
from markupsafe import Markup, escape

from src import vistas
from src.calidad import evaluar_calidad
from src.carga import ErrorCarga, cargar_archivo, leer_config_carga, listar_hojas
from src.estadistica import describir
from src.graficos import ROLES_GRAFICABLES, ErrorGraficos
from src.limpieza import ErrorLimpieza, ResultadoLimpieza, limpiar
from src.reportes import FORMATOS, SECCIONES, ErrorReportes, Grafico, generar_html, generar_reporte, leer_config_reportes
from src.roles import ErrorRoles, Rol, detectar_roles, leer_config_roles

EJEMPLO = Path(__file__).parent / "datasets" / "estudiantes_sucio.csv"
PANTALLAS = {"cargar": "Cargar", "diagnostico": "Diagnóstico", "graficos": "Gráficos",
             "estadisticas": "Estadísticas", "reporte": "Reporte"}
CONFIG = vistas.leer_config_interfaz()
CONFIG_CARGA = leer_config_carga()
CONFIG_REPORTES = leer_config_reportes()
# El formulario pesa algo más que el archivo que lleva dentro. El límite exacto lo aplica carga.py.
MAX_PETICION = (CONFIG_CARGA["tamano_max_mb"] + 1) * 1024 * 1024

app = Flask(__name__)
app.config.update(
    # Firma la cookie. Puede cambiar en cada arranque, porque los datos tampoco se conservan.
    SECRET_KEY=secrets.token_hex(32),
    # Otra página web no puede enviar formularios en nombre del usuario.
    SESSION_COOKIE_SAMESITE="Lax",
    MAX_CONTENT_LENGTH=MAX_PETICION,
)
app.add_template_filter(vistas.formatear, "valor")
app.add_template_filter(vistas.numero, "numero")
app.add_template_filter(vistas.correlacion, "correlacion")


# ==========================================================================
# Estado
# ==========================================================================

@dataclass
class Analisis:
    """Todo lo que se recuerda del archivo que abrió un usuario."""
    nombre: str
    hojas: list[str] = field(default_factory=list)
    hoja: str | int = 0
    contenido: bytes = b""  # Solo se conserva si hay otras hojas que abrir.
    limpieza: ResultadoLimpieza | None = None
    roles_usuario: dict[str, str] = field(default_factory=dict)
    # Pantalla de gráficos: lo elegido en el panel y lo que se dibujó (tipo, x, y, recortar).
    tipo: str | None = None
    x: str | None = None
    y: str | None = None
    recortar: bool = True
    generado: tuple | None = None
    categorica: str | None = None
    # Gráficos que el usuario agregó al reporte, con la misma forma que "generado".
    para_reporte: list[tuple] = field(default_factory=list)

    @property
    def datos(self) -> pd.DataFrame:
        return self.limpieza.datos

    def roles(self) -> pd.DataFrame:
        """Roles detectados más los que corrigió el usuario."""
        fijos = leer_config_roles().get("asignados", {})
        return detectar_roles(self.datos, {"asignados": {**fijos, **self.roles_usuario}})


ANALISIS: OrderedDict[str, Analisis] = OrderedDict()
# Flask atiende varias peticiones a la vez: el candado evita que dos cambien ANALISIS juntas.
_candado = Lock()


def _guardar(analisis: Analisis) -> None:
    with _candado:
        ANALISIS.pop(session.get("id"), None)
        session["id"] = secrets.token_hex(16)
        ANALISIS[session["id"]] = analisis
        while len(ANALISIS) > CONFIG["max_sesiones"]:
            ANALISIS.popitem(last=False)


def _analisis_actual() -> Analisis | None:
    with _candado:
        actual = ANALISIS.get(session.get("id"))
        if actual:
            # El usado más recientemente pasa al final: el primero es el que se olvida.
            ANALISIS.move_to_end(session["id"])
        return actual


def con_datos(vista):
    """Deja pasar a una pantalla solo si hay un archivo abierto."""
    @wraps(vista)
    def envoltura(*args, **kwargs):
        g.analisis = _analisis_actual()
        if g.analisis is None or g.analisis.limpieza is None:
            if "id" in session and g.analisis is None:
                session.clear()
                flash("El archivo ya no está en memoria. Vuelve a cargarlo.")
            return redirect(url_for("cargar"))
        return vista(*args, **kwargs)
    return envoltura


@app.before_request
def _rechazar_peticion_enorme():
    if (request.content_length or 0) <= MAX_PETICION:
        return None
    # Hay que recibir el envío completo, sin guardarlo: si se corta a la mitad, el
    # navegador muestra "conexión perdida" en lugar del mensaje.
    entrada, faltan = request.environ["wsgi.input"], request.content_length
    while faltan > 0 and (trozo := entrada.read(min(faltan, 1024 * 1024))):
        faltan -= len(trozo)
    flash(f"El archivo supera el máximo permitido de {CONFIG_CARGA['tamano_max_mb']} MB.")
    return redirect(url_for("cargar"))


@app.context_processor
def _comunes() -> dict:
    """Variables que usa la cabecera en todas las pantallas."""
    actual = _analisis_actual()
    return {"pantallas": PANTALLAS, "hay_datos": bool(actual and actual.limpieza), "PENDIENTE": vistas.PENDIENTE}


# ==========================================================================
# 1. Cargar
# ==========================================================================

def _abrir_hoja(analisis: Analisis, contenido: bytes, hoja: str | int) -> None:
    """Lee y limpia una hoja. Si falla, el análisis queda como estaba."""
    analisis.limpieza = limpiar(cargar_archivo(contenido, analisis.nombre, hoja))
    analisis.hoja = hoja


def _abrir(nombre: str, contenido: bytes) -> None:
    """Abre un archivo, o deja un mensaje de error para mostrarlo."""
    analisis = Analisis(nombre)
    try:
        if Path(nombre).suffix.lower() in CONFIG_CARGA["extensiones_excel"]:
            analisis.hojas = listar_hojas(contenido)
            analisis.hoja = analisis.hojas[0]
        if len(analisis.hojas) > 1:
            analisis.contenido = contenido
        _abrir_hoja(analisis, contenido, analisis.hoja)
    except (ErrorCarga, ErrorLimpieza) as e:
        flash(str(e))
        # Si el libro tiene más hojas, el usuario puede probar con otra.
        if len(analisis.hojas) < 2:
            return
    _guardar(analisis)


@app.get("/")
def inicio():
    return redirect(url_for("cargar"))


@app.get("/cargar")
def cargar():
    analisis = _analisis_actual()
    if analisis is None:
        extensiones = CONFIG_CARGA["extensiones_csv"] + CONFIG_CARGA["extensiones_excel"]
        return render_template("cargar.html", extensiones=extensiones, maximo=CONFIG_CARGA["tamano_max_mb"],
                               hay_ejemplo=EJEMPLO.is_file())
    if analisis.limpieza is None:
        return render_template("archivo.html", analisis=analisis)
    datos, roles = analisis.datos, analisis.roles()
    return render_template(
        "archivo.html", analisis=analisis, datos=datos, estructura=vistas.estructura(datos, roles),
        opciones_rol=[r.value for r in Rol], muestra=datos.head(CONFIG["filas_muestra"]),
        resumen=vistas.resumen_archivo(datos, roles))


@app.post("/subir")
def subir():
    archivo = request.files.get("archivo")
    if archivo is None or not archivo.filename:
        flash("Elige un archivo.")
    else:
        _abrir(archivo.filename, archivo.read())
    return redirect(url_for("cargar"))


@app.post("/ejemplo")
def ejemplo():
    _abrir(EJEMPLO.name, EJEMPLO.read_bytes())
    return redirect(url_for("cargar"))


@app.post("/cerrar")
def cerrar():
    with _candado:
        ANALISIS.pop(session.get("id"), None)
    session.clear()
    return redirect(url_for("cargar"))


@app.post("/hoja")
def cambiar_hoja():
    anterior, hoja = _analisis_actual(), request.form.get("hoja")
    if anterior and hoja in anterior.hojas:
        # Uno nuevo: los roles y gráficos elegidos eran de la hoja anterior.
        nuevo = Analisis(anterior.nombre, anterior.hojas, contenido=anterior.contenido)
        try:
            _abrir_hoja(nuevo, anterior.contenido, hoja)
            _guardar(nuevo)
        except (ErrorCarga, ErrorLimpieza) as e:
            flash(str(e))
    return redirect(url_for("cargar"))


@app.post("/rol")
@con_datos
def corregir_rol():
    """Guarda el rol elegido para una columna, si es posible con sus datos."""
    datos, i = g.analisis.datos, request.form.get("columna", type=int)
    if i is None or not 0 <= i < datos.shape[1]:
        return redirect(url_for("cargar"))
    columna, rol = datos.columns[i], request.form.get("rol")
    try:
        detectar_roles(datos[[columna]], {"asignados": {columna: rol}})
        g.analisis.roles_usuario[columna] = rol
    except ErrorRoles as e:
        flash(str(e))
        return redirect(url_for("cargar"))
    # El ancla devuelve al usuario a la fila que estaba editando.
    return redirect(url_for("cargar", _anchor=f"columna-{i}"))


@app.get("/datos-limpios")
@con_datos
def descargar_datos():
    # Con BOM ("utf-8-sig"), Excel reconoce las tildes.
    contenido = g.analisis.datos.to_csv(index=False).encode("utf-8-sig")
    return send_file(io.BytesIO(contenido), mimetype="text/csv", as_attachment=True,
                     download_name=f"{Path(g.analisis.nombre).stem}_limpio.csv")


# ==========================================================================
# 2. Diagnóstico
# ==========================================================================

@app.get("/diagnostico")
@con_datos
def diagnostico():
    calidad, limpieza = evaluar_calidad(g.analisis.datos, g.analisis.roles()), g.analisis.limpieza
    return render_template(
        "diagnostico.html", indicadores=vistas.indicadores(calidad), detalle=vistas.detalle_por_columna(calidad),
        limpieza=limpieza, max_filas=CONFIG["max_filas_registro"])


# ==========================================================================
# 3. Gráficos
# ==========================================================================

def _ajustar_seleccion(analisis: Analisis, roles: pd.DataFrame) -> list[str]:
    """Corrige lo elegido si ya no es posible y devuelve los tipos compatibles."""
    a, numericas = analisis, vistas.columnas_con_rol(roles, vistas.NUMERICOS)
    if a.x not in roles["columna"].tolist():
        # Empieza por una columna que se pueda graficar, no por el identificador.
        graficables = numericas + vistas.columnas_con_rol(roles, ROLES_GRAFICABLES)
        a.x = graficables[0] if graficables else roles["columna"].iloc[0]
    if a.y == a.x or a.y not in numericas:
        a.y = None
    compatibles = vistas.tipos_compatibles(roles, a.x, a.y)
    if a.tipo not in compatibles:
        a.tipo = compatibles[0] if compatibles else None
    # Un cambio de rol puede invalidar el gráfico que se estaba viendo.
    if a.generado and a.generado[0] not in vistas.tipos_compatibles(roles, *a.generado[1:3]):
        a.generado = None
    if a.generado is None and a.tipo:
        a.generado = (a.tipo, a.x, a.y, a.recortar)
    return compatibles


def _figura_json(figura) -> Markup:
    # Sin ningún "<", un dato como "</script>" no puede cerrar la etiqueta que lo contiene.
    return Markup(figura.to_json().replace("<", "\\u003c"))


@app.get("/graficos")
@con_datos
def graficos():
    a, roles = g.analisis, g.analisis.roles()
    compatibles = _ajustar_seleccion(a, roles)
    figura, error, medidas = None, "", {}
    if a.generado:
        medidas = vistas.estadisticos(a.datos, roles, a.generado[1])
        try:
            figura = _figura_json(vistas.dibujar(a.datos, roles, *a.generado))
        except ErrorGraficos as e:
            error = str(e)
    return render_template(
        "graficos.html", analisis=a, catalogo=vistas.CATALOGO, compatibles=compatibles,
        columnas=roles["columna"].tolist(),
        numericas=[c for c in vistas.columnas_con_rol(roles, vistas.NUMERICOS) if c != a.x],
        figura=figura, error=error, medidas=medidas, validacion=vistas.validacion(roles, a.x, a.y),
        motivo=roles.loc[roles["columna"] == a.x, "motivo"].iloc[0],
        sin_generar=a.tipo and a.generado != (a.tipo, a.x, a.y, a.recortar),
        en_reporte=a.generado in a.para_reporte, max_graficos=CONFIG_REPORTES["max_graficos"])


@app.post("/graficos")
@con_datos
def elegir_grafico():
    """Llega al cambiar una variable (actualiza el catálogo) o al pulsar "Generar gráfico"."""
    a, formulario = g.analisis, request.form
    a.x, a.y, a.tipo = formulario.get("x"), formulario.get("y") or None, formulario.get("tipo")
    a.recortar = "recortar" in formulario
    _ajustar_seleccion(a, a.roles())
    if "generar" in formulario and a.tipo:
        a.generado = (a.tipo, a.x, a.y, a.recortar)
    return redirect(url_for("graficos"))


@app.post("/graficos/agregar")
@con_datos
def agregar_al_reporte():
    a = g.analisis
    if a.generado and a.generado not in a.para_reporte and len(a.para_reporte) < CONFIG_REPORTES["max_graficos"]:
        a.para_reporte.append(a.generado)
    return redirect(url_for("graficos"))


@app.get("/plotly.js")
def plotly_js():
    """Librería que dibuja los gráficos. Viene con plotly: no hace falta internet."""
    return send_from_directory(Path(plotly.__file__).parent / "package_data", "plotly.min.js", max_age=86400)


# ==========================================================================
# 4. Estadísticas
# ==========================================================================

@app.get("/estadisticas")
@con_datos
def estadisticas():
    a = g.analisis
    estadistica = describir(a.datos, a.roles())
    categoricas = list(estadistica.frecuencias)
    a.categorica = request.args.get("variable", a.categorica)
    if a.categorica not in categoricas:
        a.categorica = categoricas[0] if categoricas else None
    frecuencias = None
    if a.categorica:
        frecuencias = vistas.tabla_frecuencias(estadistica.frecuencias[a.categorica], CONFIG["max_categorias"])
    return render_template(
        "estadisticas.html", numericas=vistas.tabla_numericas(estadistica, len(a.datos)), categoricas=categoricas,
        elegida=a.categorica, frecuencias=frecuencias, correlaciones=estadistica.correlaciones,
        otras=vistas.otras_medidas(estadistica))


# ==========================================================================
# 5. Reporte
# ==========================================================================

def _titulo_grafico(tipo: str, x: str, y: str | None) -> str:
    return f"{tipo}: {x}" + (f" y {y}" if y else "")


def _graficos_del_reporte(a: Analisis, roles: pd.DataFrame) -> list[Grafico]:
    """Dibuja los gráficos agregados. Se omite el que ya no es posible (por un cambio de rol)."""
    graficos = []
    for tipo, x, y, recortar in a.para_reporte:
        if tipo not in vistas.tipos_compatibles(roles, x, y):
            continue
        try:
            graficos.append(Grafico(_titulo_grafico(tipo, x, y), vistas.dibujar(a.datos, roles, tipo, x, y, recortar)))
        except ErrorGraficos:
            continue
    return graficos


def _eleccion_reporte() -> tuple[list[str], str]:
    """Secciones y formato elegidos en el formulario; la primera vez, todas las secciones y HTML."""
    if "formato" not in request.args:
        return list(SECCIONES), "html"
    return request.args.getlist("seccion"), request.args["formato"]


@app.get("/reporte")
@con_datos
def reporte():
    secciones, formato = _eleccion_reporte()
    return render_template(
        "reporte.html", secciones=SECCIONES, elegidas=secciones, formatos=FORMATOS, formato=formato,
        graficos=[_titulo_grafico(*grafico[:3]) for grafico in g.analisis.para_reporte])


@app.get("/reporte/vista")
@con_datos
def vista_reporte():
    """El reporte en HTML, dentro de la vista previa. La librería de gráficos se pide aparte."""
    a, roles = g.analisis, g.analisis.roles()
    secciones, _ = _eleccion_reporte()
    try:
        pagina = generar_html(a.nombre, a.limpieza, roles, secciones, _graficos_del_reporte(a, roles),
                              plotly_js=url_for("plotly_js"))
    except ErrorReportes as e:
        pagina = f'<p style="font-family: sans-serif">{escape(str(e))}</p>'
    return Response(pagina, mimetype="text/html")


@app.get("/reporte/descargar")
@con_datos
def descargar_reporte():
    a, roles = g.analisis, g.analisis.roles()
    secciones, formato = _eleccion_reporte()
    try:
        archivo = generar_reporte(a.nombre, a.limpieza, roles, secciones, formato, _graficos_del_reporte(a, roles))
    except ErrorReportes as e:
        flash(str(e))
        return redirect(url_for("reporte", seccion=secciones, formato=formato))
    return send_file(io.BytesIO(archivo.contenido), mimetype=archivo.tipo_mime, as_attachment=True,
                     download_name=archivo.nombre_archivo)


@app.post("/reporte/quitar")
@con_datos
def quitar_del_reporte():
    i = request.form.get("grafico", type=int)
    if i is not None and 0 <= i < len(g.analisis.para_reporte):
        g.analisis.para_reporte.pop(i)
    return redirect(url_for("reporte"))


if __name__ == "__main__":
    print(f"Data Explorer: abre http://localhost:{CONFIG['puerto']} en el navegador")
    # Solo acepta conexiones de este equipo.
    app.run(host="127.0.0.1", port=CONFIG["puerto"])
