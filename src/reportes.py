"""
Módulo que arma el reporte descargable del análisis.

Punto de entrada: generar_reporte(). Se usa al final, con todo lo anterior:

    limpieza = limpiar(cargar_archivo("datos.csv"))
    roles = detectar_roles(limpieza.datos)
    reporte = generar_reporte("datos.csv", limpieza, roles, ["calidad", "limitaciones"], "html")
    reporte.contenido        # bytes listos para descargar
    reporte.nombre_archivo   # "datos_reporte.html"

Secciones (SECCIONES): resumen de calidad con sus advertencias, estadísticas
descriptivas, gráficos elegidos por el usuario y limitaciones del análisis.
Siempre se incluye una portada con el archivo, la fecha y las columnas.

Formatos (FORMATOS):
- HTML: un solo archivo que se abre sin internet, con los gráficos
  interactivos. Desde el navegador se puede imprimir o guardar como PDF.
- Excel: una hoja por tabla, con los valores sin redondear para seguir
  trabajando con ellos. Los gráficos no se incluyen: Excel no puede mostrar
  los de Plotly.

Criterios:
- No calcula nada nuevo: reúne lo que dan calidad.py y estadistica.py.
- Las advertencias van siempre junto a los resultados, no solo las cifras.
- Ningún dato del archivo se ejecuta: en HTML todo el texto se escapa y en
  Excel un texto como "=SUMA(A1)" se guarda como texto, no como fórmula.
- No depende de Flask, así que se puede probar sin abrir la aplicación.

Las opciones están en la sección [reportes] de config.toml.
"""

from __future__ import annotations

import io
import tomllib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from src.calidad import ResultadoCalidad, evaluar_calidad
from src.carga import RUTA_CONFIG
from src.estadistica import ResultadoEstadistica, describir, leer_config_estadistica
from src.limpieza import ResultadoLimpieza, leer_config_limpieza
from src.roles import Rol
from src.vistas import correlacion, formatear


class ErrorReportes(ValueError):
    """Error con un mensaje pensado para mostrarse directamente al usuario."""


SECCIONES = {
    "calidad": "Resumen de calidad (incluye advertencias)",
    "estadisticas": "Estadísticas descriptivas",
    "graficos": "Gráficos agregados al reporte",
    "limitaciones": "Documentación de limitaciones",
}
FORMATOS = {"html": "HTML", "xlsx": "Excel (.xlsx)"}
# Acciones de limpieza que cambian el valor de una celda. "Tipo convertido" no cuenta:
# un "7,5" que pasa a 7.5 es el mismo dato.
CORRECCIONES = ["Texto normalizado", "Nulos unificados", "Equivalencias aplicadas", "Categorías unificadas",
                "Valores eliminados"]
TIPOS_MIME = {
    "html": "text/html; charset=utf-8",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}


@dataclass
class Grafico:
    """Un gráfico elegido en la pantalla de gráficos."""

    titulo: str
    figura: go.Figure


@dataclass
class Reporte:
    """Archivo listo para descargar."""

    contenido: bytes
    tipo_mime: str
    nombre_archivo: str


# ==========================================================================
# Configuración
# ==========================================================================

CLAVES_CONFIG = {"titulo", "max_frecuencias", "max_graficos"}


def leer_config_reportes(ruta: Path | str = RUTA_CONFIG) -> dict:
    """Devuelve la sección [reportes] de config.toml."""
    with open(ruta, "rb") as f:
        return tomllib.load(f).get("reportes", {})


def _preparar_config(cambios: dict | None) -> dict:
    """Une config.toml con los ajustes recibidos y comprueba que esté completa."""
    config = {**leer_config_reportes(), **(cambios or {})}
    faltan = CLAVES_CONFIG - config.keys()
    if faltan:
        raise ErrorReportes(f"Faltan opciones en [reportes] de config.toml: {', '.join(sorted(faltan))}.")
    return config


def _validar(secciones: Iterable[str], formato: str) -> list[str]:
    """Devuelve las secciones en el orden de SECCIONES, o lanza ErrorReportes."""
    pedidas = set(secciones)
    desconocidas = pedidas - SECCIONES.keys()
    if desconocidas:
        raise ErrorReportes(f"Sección no válida: {', '.join(sorted(desconocidas))}.")
    if not pedidas:
        raise ErrorReportes("Elige al menos una sección para el reporte.")
    if formato not in FORMATOS:
        raise ErrorReportes(f"Formato '{formato}' no válido. Formatos admitidos: {', '.join(FORMATOS.values())}.")
    return [s for s in SECCIONES if s in pedidas]


# ==========================================================================
# Contenido común a los dos formatos
# ==========================================================================

@dataclass
class _Contenido:
    nombre: str
    fecha: datetime
    columnas: pd.DataFrame
    resumen: dict[str, str]
    calidad: ResultadoCalidad
    limpieza: pd.DataFrame
    estadistica: ResultadoEstadistica
    limitaciones: list[str]


def documentar_limitaciones(
    limpieza: ResultadoLimpieza, roles: pd.DataFrame, calidad: ResultadoCalidad
) -> list[str]:
    """Explica qué no hace el análisis y qué puede afectar a los resultados.

    Solo menciona lo que ocurre en estos datos: si nada se eliminó, no lo dice.
    """
    textos = [
        "Los valores faltantes no se rellenaron con medias ni modas: cada estadística usa solo los datos "
        "disponibles de su columna (columna «Datos» de las tablas).",
    ]
    irreparables = len(limpieza.irreparables)
    if irreparables:
        if irreparables == 1:
            valores = "1 valor no se pudo interpretar con el tipo de su columna y quedó vacío"
        else:
            valores = f"{irreparables} valores no se pudieron interpretar con el tipo de su columna y quedaron vacíos"
        textos.append(f"Durante la limpieza, {valores}. Están en el registro de la limpieza.")
    for motivo, cantidad in limpieza.filas_eliminadas["motivo"].value_counts().items():
        filas = "Se eliminó 1 fila" if cantidad == 1 else f"Se eliminaron {cantidad} filas"
        textos.append(f"{filas} por este motivo: {motivo.lower()}.")
    conservados = limpieza.cambios[limpieza.cambios["accion"] == "Duplicados conservados"]
    if len(conservados):
        textos.append(
            f"Se conservaron {int(conservados['cantidad'].sum())} filas repetidas porque no hay una columna "
            "que identifique cada registro: podrían ser casos distintos.")

    asignados = roles.loc[roles["motivo"] == "Asignado por el usuario", "columna"].tolist()
    textos.append(
        "El rol de cada columna (numérica, categórica, fecha...) se detectó automáticamente a partir de sus "
        "valores y decide qué se calcula."
        + (f" El usuario fijó a mano el rol de: {', '.join(map(str, asignados))}." if asignados else ""))
    sin_describir = roles.loc[roles["rol"].isin([Rol.IDENTIFICADOR, Rol.TEXTO, Rol.CONSTANTE]), "columna"].tolist()
    if sin_describir:
        textos.append(
            "No se calculan estadísticas de identificadores, texto libre ni columnas constantes: "
            f"{', '.join(map(str, sin_describir))}.")

    atipicos = calidad.problemas.loc[calidad.problemas["problema"] == "Valores atípicos", "columna"].tolist()
    if atipicos:
        textos.append(
            "Las estadísticas incluyen los valores atípicos señalados en el resumen de calidad "
            f"({', '.join(map(str, atipicos))}). No se eliminaron porque pueden ser reales; si son errores, "
            "conviene definir rangos válidos y repetir el análisis.")
    if not leer_config_limpieza().get("rangos"):
        textos.append(
            "No se definieron rangos válidos ([limpieza.rangos] en config.toml): valores imposibles, como una "
            "edad negativa, pueden seguir en los datos.")

    metodo = leer_config_estadistica().get("metodo_correlacion", "")
    textos.append(
        f"Las correlaciones usan el método de {metodo.capitalize()}. Miden asociación entre dos variables, "
        "no causalidad.")
    return textos


def _preparar(nombre: str, limpieza: ResultadoLimpieza, roles: pd.DataFrame) -> _Contenido:
    datos = limpieza.datos
    calidad = evaluar_calidad(datos, roles)
    columnas = calidad.columnas.merge(roles[["columna", "motivo"]], on="columna", how="left")
    r = calidad.resumen
    resumen = {
        "Archivo": nombre,
        "Filas": str(r["filas"]),
        "Columnas": str(r["columnas"]),
        "Celdas vacías": f"{r['celdas_nulas']} ({r['porcentaje_nulos']:g} %)",
        "Filas duplicadas": str(r["filas_duplicadas"]),
        "Valores corregidos en la limpieza": str(
            int(limpieza.cambios.loc[limpieza.cambios["accion"].isin(CORRECCIONES), "cantidad"].sum())),
        "Filas eliminadas en la limpieza": str(len(limpieza.filas_eliminadas)),
    }
    return _Contenido(
        nombre=nombre,
        fecha=datetime.now(),
        columnas=columnas,
        resumen=resumen,
        calidad=calidad,
        limpieza=limpieza.cambios,
        estadistica=describir(datos, roles),
        limitaciones=documentar_limitaciones(limpieza, roles, calidad),
    )


# Tablas con los encabezados en español. Cada función recibe el contenido y
# devuelve un DataFrame (vacío si no hay nada que mostrar).

def _tabla_columnas(c: _Contenido) -> pd.DataFrame:
    t = c.columnas
    return pd.DataFrame({"Columna": t["columna"], "Rol": t["rol"], "Por qué": t["motivo"], "Faltantes": t["nulos"],
                         "% faltantes": t["porcentaje_nulos"], "Valores distintos": t["distintos"]})


def _tabla_problemas(c: _Contenido) -> pd.DataFrame:
    p = c.calidad.problemas
    return pd.DataFrame({"Columna": p["columna"], "Problema": p["problema"], "Gravedad": p["gravedad"],
                         "Cantidad": p["cantidad"], "Detalle": p["detalle"]})


def _tabla_limpieza(c: _Contenido) -> pd.DataFrame:
    t = c.limpieza
    return pd.DataFrame({"Columna": t["columna"], "Acción": t["accion"], "Cantidad": t["cantidad"],
                         "Detalle": t["detalle"]})


def _tabla_numericas(c: _Contenido) -> pd.DataFrame:
    n = c.estadistica.numericas
    return pd.DataFrame({
        "Variable": n["columna"], "Datos": n["datos"], "Media": n["media"], "Mediana": n["mediana"],
        "Desv. estándar": n["desviacion"], "Mínimo": n["minimo"], "Cuartil 1": n["q1"], "Cuartil 3": n["q3"],
        "Máximo": n["maximo"], "Asimetría": n["asimetria"], "Curtosis": n["curtosis"]})


def _tabla_categoricas(c: _Contenido) -> pd.DataFrame:
    t = c.estadistica.categoricas
    return pd.DataFrame({"Variable": t["columna"], "Datos": t["datos"], "Categorías": t["distintos"],
                         "Moda": t["moda"], "Casos de la moda": t["cantidad_moda"],
                         "% de la moda": t["porcentaje_moda"]})


def _tabla_fechas(c: _Contenido) -> pd.DataFrame:
    f = c.estadistica.fechas
    return pd.DataFrame({"Variable": f["columna"], "Datos": f["datos"], "Primera": f["primera"],
                         "Última": f["ultima"], "Días entre ambas": f["dias"]})


def _tabla_frecuencias(c: _Contenido, maximo: int | None) -> pd.DataFrame:
    """Todas las variables en una tabla; con máximo, solo sus categorías más frecuentes."""
    partes = []
    for columna, f in c.estadistica.frecuencias.items():
        f = f if maximo is None else f.head(maximo)
        partes.append(pd.DataFrame({"Variable": columna, "Categoría": f["valor"], "Frecuencia": f["cantidad"],
                                    "Porcentaje": f["porcentaje"]}))
    return pd.concat(partes, ignore_index=True) if partes else pd.DataFrame()


# ==========================================================================
# HTML
# ==========================================================================

ESTILOS = """
body { max-width: 1100px; margin: 0 auto; padding: 32px; color: #1e1e1e;
       font: 15px/1.5 system-ui, "Segoe UI", sans-serif; }
h1 { margin: 0 0 4px; font-size: 28px; }
h2 { margin: 40px 0 12px; padding-bottom: 6px; border-bottom: 2px solid #4d627f; font-size: 21px; }
h3 { margin: 24px 0 8px; font-size: 17px; }
.detalle { color: #6b6b6b; font-size: 13px; }
.aviso { padding: 10px 14px; border-left: 4px solid #4d627f; background: #efefef; }
.tabla { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; margin-bottom: 8px; font-size: 13px; }
th { padding: 7px 10px; background: #efefef; text-align: left; white-space: nowrap; }
.matriz thead th { text-align: right; }
td { padding: 6px 10px; border-bottom: 1px solid #ddd; vertical-align: top; }
td.numero { text-align: right; white-space: nowrap; }
.alta { color: #a3261b; font-weight: 600; }
dl { display: grid; grid-template-columns: max-content 1fr; gap: 4px 16px; margin: 16px 0; }
dt { font-weight: 600; }
dd { margin: 0; }
.grafico { min-height: 420px; margin-bottom: 24px; page-break-inside: avoid; }
li { margin-bottom: 6px; }
@media print { body { padding: 0; } h2 { page-break-after: avoid; } .tabla { overflow: visible; } }
"""


def _celda(valor: object) -> str:
    es_numero = isinstance(valor, (int, float)) and not isinstance(valor, bool)
    clase = ' class="numero"' if es_numero else ""
    if isinstance(valor, int) and not isinstance(valor, bool):
        texto = str(valor)
    else:
        texto = formatear(valor)
    return f"<td{clase}>{escape(texto)}</td>"


def _tabla_html(tabla: pd.DataFrame, vacia: str = "Nada que mostrar.") -> str:
    if tabla.empty:
        return f'<p class="detalle">{escape(vacia)}</p>'
    encabezado = "".join(f"<th>{escape(str(c))}</th>" for c in tabla.columns)
    filas = []
    for fila in tabla.itertuples(index=False):
        celdas = "".join(_celda(v.item() if hasattr(v, "item") else v) for v in fila)
        # Las advertencias graves se distinguen también sin color, por la palabra "alta".
        filas.append(f"<tr>{celdas}</tr>".replace("<td>alta</td>", '<td class="alta">alta</td>'))
    return f'<div class="tabla"><table><thead><tr>{encabezado}</tr></thead><tbody>{"".join(filas)}</tbody></table></div>'


def _matriz_html(correlaciones: pd.DataFrame) -> str:
    if correlaciones.empty:
        return '<p class="detalle">Se necesitan al menos dos columnas numéricas.</p>'
    encabezado = "<th></th>" + "".join(f"<th>{escape(str(c))}</th>" for c in correlaciones.columns)
    filas = "".join(
        f"<tr><th>{escape(str(i))}</th>" + "".join(f'<td class="numero">{correlacion(v)}</td>' for v in fila) + "</tr>"
        for i, fila in zip(correlaciones.index, correlaciones.to_numpy()))
    return f'<div class="tabla matriz"><table><thead><tr>{encabezado}</tr></thead><tbody>{filas}</tbody></table></div>'


def _grafico_html(grafico: Grafico, numero: int) -> str:
    # Sin ningún "<", un dato como "</script>" no puede cerrar la etiqueta que lo contiene.
    figura = grafico.figura.to_json().replace("<", "\\u003c")
    return (
        f"<h3>{escape(grafico.titulo)}</h3>"
        f'<div class="grafico" id="grafico-{numero}"></div>'
        f'<script type="application/json" id="figura-{numero}">{figura}</script>'
    )


DIBUJAR = """
for (const datos of document.querySelectorAll('script[id^="figura-"]')) {
  const figura = JSON.parse(datos.textContent);
  const destino = document.getElementById(datos.id.replace("figura", "grafico"));
  Plotly.newPlot(destino, figura.data, figura.layout, {responsive: true, displaylogo: false});
}
"""


def _seccion_html(seccion: str, c: _Contenido, graficos: Sequence[Grafico], config: dict) -> str:
    if seccion == "calidad":
        return (
            f"<h3>Advertencias</h3>{_tabla_html(_tabla_problemas(c), 'No se encontraron problemas de calidad.')}"
            '<p class="detalle">Gravedad alta: conviene resolverlo antes de analizar. Media: revisar. Baja: '
            "informativo.</p>"
            f"<h3>Cambios hechos en la limpieza</h3>{_tabla_html(_tabla_limpieza(c), 'No fue necesario cambiar nada.')}"
        )
    if seccion == "estadisticas":
        maximo = config["max_frecuencias"]
        return (
            f"<h3>Variables numéricas</h3>{_tabla_html(_tabla_numericas(c), 'No hay columnas numéricas.')}"
            f"<h3>Variables categóricas</h3>{_tabla_html(_tabla_categoricas(c), 'No hay columnas categóricas.')}"
            f"<h3>Frecuencias</h3>{_tabla_html(_tabla_frecuencias(c, maximo), 'No hay columnas categóricas.')}"
            f'<p class="detalle">Hasta {maximo} categorías por variable, de la más frecuente a la menos. '
            "El reporte en Excel las incluye todas.</p>"
            f"<h3>Fechas</h3>{_tabla_html(_tabla_fechas(c), 'No hay columnas de fechas.')}"
            f"<h3>Correlaciones</h3>{_matriz_html(c.estadistica.correlaciones)}"
        )
    if seccion == "graficos":
        if not graficos:
            return ('<p class="aviso">No se agregó ningún gráfico. En la pantalla de gráficos, pulsa '
                    "«Agregar al reporte» en los que quieras incluir.</p>")
        return "".join(_grafico_html(g, i) for i, g in enumerate(graficos, start=1))
    return "<ul>" + "".join(f"<li>{escape(t)}</li>" for t in c.limitaciones) + "</ul>"


def _html(c: _Contenido, secciones: list[str], graficos: Sequence[Grafico], config: dict,
          plotly_js: bool | str) -> str:
    resumen = "".join(f"<dt>{escape(k)}</dt><dd>{escape(v)}</dd>" for k, v in c.resumen.items())
    cuerpo = "".join(
        f"<h2>{i}. {escape(SECCIONES[s].split(' (')[0])}</h2>{_seccion_html(s, c, graficos, config)}"
        for i, s in enumerate(secciones, start=2))
    guiones = ""
    if "graficos" in secciones and graficos:
        # True: la librería va dentro del archivo, que así se abre sin internet. Un texto: su dirección.
        libreria = f"<script>{get_plotlyjs()}</script>" if plotly_js is True else f'<script src="{escape(plotly_js)}"></script>'
        guiones = f"{libreria}<script>{DIBUJAR}</script>"
    titulo = escape(config["titulo"])
    return (
        f'<!doctype html><html lang="es"><head><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{titulo} · {escape(c.nombre)}</title><style>{ESTILOS}</style></head><body>"
        f"<h1>{titulo}</h1>"
        f'<p class="detalle">Generado el {c.fecha:%d/%m/%Y a las %H:%M} con Data Explorer.</p>'
        f"<dl>{resumen}</dl>"
        f"<h2>1. Columnas analizadas</h2>{_tabla_html(_tabla_columnas(c))}"
        f"{cuerpo}{guiones}</body></html>"
    )


# ==========================================================================
# Excel
# ==========================================================================

def _hojas_excel(c: _Contenido, secciones: list[str], graficos: Sequence[Grafico]) -> dict[str, pd.DataFrame]:
    """Nombre de la hoja -> tabla. Excel admite nombres de hasta 31 caracteres."""
    portada = pd.DataFrame(
        [("Reporte generado", c.fecha.strftime("%d/%m/%Y %H:%M")), *c.resumen.items()], columns=["Dato", "Valor"])
    hojas = {"Resumen": portada, "Columnas": _tabla_columnas(c)}
    if "calidad" in secciones:
        hojas["Advertencias"] = _tabla_problemas(c)
        hojas["Limpieza"] = _tabla_limpieza(c)
    if "estadisticas" in secciones:
        hojas["Numéricas"] = _tabla_numericas(c)
        hojas["Categóricas"] = _tabla_categoricas(c)
        hojas["Frecuencias"] = _tabla_frecuencias(c, None)
        hojas["Fechas"] = _tabla_fechas(c)
        if not c.estadistica.correlaciones.empty:
            hojas["Correlaciones"] = c.estadistica.correlaciones.rename_axis("Variable").reset_index()
    if "graficos" in secciones:
        hojas["Gráficos"] = pd.DataFrame({
            "Gráfico agregado": [g.titulo for g in graficos],
            "Nota": "Excel no puede mostrar estos gráficos: están en el reporte HTML.",
        })
    if "limitaciones" in secciones:
        hojas["Limitaciones"] = pd.DataFrame({"Limitación": c.limitaciones})
    return {nombre: tabla for nombre, tabla in hojas.items() if not tabla.empty}


def _excel(c: _Contenido, secciones: list[str], graficos: Sequence[Grafico]) -> bytes:
    salida = io.BytesIO()
    with pd.ExcelWriter(salida, engine="openpyxl") as libro:
        for nombre, tabla in _hojas_excel(c, secciones, graficos).items():
            tabla.to_excel(libro, sheet_name=nombre, index=False)
            hoja = libro.sheets[nombre]
            hoja.freeze_panes = "A2"
            for columna in hoja.columns:
                for celda in columna:
                    # openpyxl guarda como fórmula todo texto que empieza con "=". Un dato del
                    # archivo nunca debe ejecutarse al abrir el reporte.
                    if celda.data_type == "f":
                        celda.data_type = "s"
                largo = max(len(str(celda.value)) for celda in columna if celda.value is not None)
                hoja.column_dimensions[columna[0].column_letter].width = min(largo + 2, 60)
    return salida.getvalue()


# ==========================================================================
# Punto de entrada
# ==========================================================================

def generar_html(
    nombre: str, limpieza: ResultadoLimpieza, roles: pd.DataFrame, secciones: Iterable[str],
    graficos: Sequence[Grafico] = (), config: dict | None = None, plotly_js: bool | str = True,
) -> str:
    """Reporte en HTML, como texto. La aplicación lo usa también como vista previa.

    plotly_js: True incluye la librería de gráficos dentro del archivo (unos
    3,5 MB, para abrirlo sin internet); un texto es la dirección desde la que
    cargarla, como "/plotly.js" en la vista previa.
    """
    config = _preparar_config(config)
    secciones = _validar(secciones, "html")
    return _html(_preparar(nombre, limpieza, roles), secciones, graficos[: config["max_graficos"]], config,
                 plotly_js)


def generar_reporte(
    nombre: str, limpieza: ResultadoLimpieza, roles: pd.DataFrame, secciones: Iterable[str], formato: str,
    graficos: Sequence[Grafico] = (), config: dict | None = None,
) -> Reporte:
    """Arma el reporte del análisis en el formato pedido ("html" o "xlsx").

    nombre: nombre del archivo analizado. limpieza: el resultado de limpiar().
    roles: la tabla de detectar_roles() de los datos limpios. secciones: claves
    de SECCIONES. graficos: los elegidos por el usuario, en orden.

    Lanza ErrorReportes si las secciones o el formato no son válidos.
    """
    config = _preparar_config(config)
    secciones = _validar(secciones, formato)
    graficos = graficos[: config["max_graficos"]]
    contenido = _preparar(nombre, limpieza, roles)
    if formato == "html":
        datos = _html(contenido, secciones, graficos, config, True).encode("utf-8")
    else:
        datos = _excel(contenido, secciones, graficos)
    return Reporte(datos, TIPOS_MIME[formato], f"{Path(nombre).stem or 'datos'}_reporte.{formato}")
