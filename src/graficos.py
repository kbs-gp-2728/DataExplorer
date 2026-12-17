"""
Módulo que dibuja los datos con Plotly.

Punto de entrada: graficar_columna(serie, rol). Se usa después de src/roles.py:

    figura = graficar_columna(datos["edad"], "numérica discreta")
    figura = mapa_correlaciones(describir(datos, roles).correlaciones)
    figura = dispersion(datos["horas"], datos["promedio"])

El rol decide el gráfico:
- Numérica continua o discreta: histograma, con un diagrama de caja encima.
- Categórica o binaria: barras horizontales.
- Fecha: línea con la cantidad de registros por día, mes o año.
- Identificador, texto libre y constante: ninguno (ver ROLES_GRAFICABLES).

Criterios:
- Los datos recibidos nunca se modifican.
- Un solo 999 aplastaría el resto del gráfico. Por eso recortar=True deja fuera
  los valores atípicos (los mismos que señala calidad.py) y lo avisa siempre
  bajo el título: nunca se ocultan datos en silencio.
- Se envían al navegador los resultados ya calculados y no todas las filas,
  para que los gráficos respondan igual con archivos grandes.
- El color no es el único medio para entender un gráfico: hay ejes, valores y
  detalle al pasar el cursor. Los tonos se distinguen con daltonismo.

Los límites están en la sección [graficos] de config.toml.
"""

from __future__ import annotations

import html
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.calidad import leer_config_calidad, limites_habituales
from src.carga import RUTA_CONFIG
from src.estadistica import _contar_frecuencias, _numeros_finitos
from src.roles import Rol


class ErrorGraficos(ValueError):
    """Error con un mensaje pensado para mostrarse directamente al usuario."""


ROLES_GRAFICABLES = [Rol.CONTINUA, Rol.DISCRETA, Rol.CATEGORICA, Rol.BINARIA, Rol.FECHA]


# ==========================================================================
# Configuración
# ==========================================================================

CLAVES_CONFIG = {"max_intervalos", "max_barras", "max_periodos", "max_puntos"}


def leer_config_graficos(ruta: Path | str = RUTA_CONFIG) -> dict:
    """Devuelve la sección [graficos] de config.toml."""
    with open(ruta, "rb") as f:
        return tomllib.load(f).get("graficos", {})


def _preparar_config(cambios: dict | None) -> dict:
    """Une config.toml con los ajustes recibidos y comprueba que esté completa."""
    config = {**leer_config_graficos(), **(cambios or {})}
    faltan = CLAVES_CONFIG - config.keys()
    if faltan:
        raise ErrorGraficos(f"Faltan opciones en [graficos] de config.toml: {', '.join(sorted(faltan))}.")
    return config


# ==========================================================================
# Estilo
# ==========================================================================

# Cada modo tiene sus propios tonos: los del claro pierden contraste en el oscuro.
COLORES = {
    False: {"serie": "#257de0", "relleno": "rgba(37,125,224,0.10)", "resto": "#9c9c9c", "texto": "#191919",
            "secundario": "#666666", "rejilla": "#e7e7e7", "eje": "#c2c2c2", "fondo": "#ffffff",
            "negativo": "#ec4647", "neutro": "#efefef"},
    True: {"serie": "#338ced", "relleno": "rgba(51,140,237,0.10)", "resto": "#777777", "texto": "#efefef",
           "secundario": "#9c9c9c", "rejilla": "#303030", "eje": "#474747", "fondo": "#191919",
           "negativo": "#eb6263", "neutro": "#383838"},
}
MAX_LARGO_ETIQUETA = 28


def _texto(valor: object, largo: int | None = None) -> str:
    """Prepara un valor para mostrarlo: sin HTML activo y, si se pide, abreviado."""
    if isinstance(valor, (bool, np.bool_)):
        texto = "Sí" if valor else "No"
    elif isinstance(valor, (float, np.floating)):
        texto = f"{valor:g}"
    else:
        texto = str(valor)
    if largo and len(texto) > largo:
        texto = texto[:largo - 1] + "…"
    # Plotly interpreta etiquetas como <b>; un dato que las contenga debe verse tal cual.
    return html.escape(texto, quote=False)


def _con_estilo(figura: go.Figure, titulo: str, nota: str, oscuro: bool, alto: int) -> go.Figure:
    """Aplica el aspecto común. La nota aparece bajo el título."""
    c = COLORES[oscuro]
    figura.update_layout(
        title={"text": titulo, "subtitle": {"text": nota, "font": {"color": c["secundario"], "size": 13}},
               "font": {"color": c["texto"], "size": 17}, "x": 0, "xref": "paper",
               "y": 1, "yref": "container", "yanchor": "top", "pad": {"t": 14}},
        font={"family": 'system-ui, -apple-system, "Segoe UI", sans-serif', "color": c["secundario"], "size": 13},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        height=alto, margin={"l": 10, "r": 30, "t": 80, "b": 50}, showlegend=False,
        hoverlabel={"bgcolor": c["fondo"], "bordercolor": c["eje"], "font": {"color": c["texto"]}},
        # Igual que en las tablas: punto decimal y espacio fino en los miles.
        separators=".\u202f",
    )
    figura.update_xaxes(gridcolor=c["rejilla"], linecolor=c["eje"], zeroline=False, automargin=True)
    figura.update_yaxes(gridcolor=c["rejilla"], linecolor=c["eje"], zeroline=False, automargin=True)
    return figura


def _recortar(valores: pd.Series) -> tuple[pd.Series, str]:
    """Quita los atípicos y devuelve también la nota que lo avisa."""
    limites = limites_habituales(valores, leer_config_calidad())
    if limites is None:
        return valores, ""
    dentro = valores[valores.between(*limites)]
    fuera = len(valores) - len(dentro)
    return dentro, f" · atípicos fuera del gráfico: {fuera}" if fuera else ""


# ==========================================================================
# Numéricas
# ==========================================================================

def _intervalos(valores: np.ndarray, es_discreta: bool, maximo: int) -> np.ndarray:
    """Bordes de las barras del histograma."""
    menor, mayor = valores.min(), valores.max()
    if es_discreta:
        # Un 17.5 suelto entre edades enteras se cuenta en la barra del 18.
        menor, mayor = np.floor(menor + 0.5), np.floor(mayor + 0.5)
        # Con enteros, cada barra cubre la misma cantidad de valores; si no, unas
        # sumarían dos edades y otras una, y aparecerían picos que no existen.
        ancho = np.ceil((mayor - menor + 1) / maximo)
        cantidad = int(np.ceil((mayor - menor + 1) / ancho))
        return menor - 0.5 + ancho * np.arange(cantidad + 1)
    if menor == mayor:
        return np.array([menor - 0.5, mayor + 0.5])
    # Regla de Freedman-Diaconis; la de Sturges si la mitad central no varía.
    q1, q3 = np.quantile(valores, [0.25, 0.75])
    ancho = 2 * (q3 - q1) / len(valores) ** (1 / 3)
    cantidad = (mayor - menor) / ancho if ancho > 0 else np.log2(len(valores)) + 1
    return np.linspace(menor, mayor, int(np.clip(np.ceil(cantidad), 1, maximo)) + 1)


def _histograma(serie: pd.Series, es_discreta: bool, config: dict, recortar: bool, oscuro: bool) -> go.Figure:
    valores = _numeros_finitos(serie).dropna()
    total = len(valores)
    nota = ""
    if recortar:
        valores, nota = _recortar(valores)
    numeros = valores.to_numpy()
    bordes = _intervalos(numeros, es_discreta, config["max_intervalos"])
    cantidades, _ = np.histogram(numeros, bordes)
    ancho = bordes[1] - bordes[0]
    centros = (bordes[:-1] + bordes[1:]) / 2
    # En los enteros los bordes son 17.5 y 18.5, pero al usuario se le dice "18".
    if es_discreta:
        rangos = [_texto(a + 0.5) if ancho == 1 else f"{a + 0.5:g} a {b - 0.5:g}" for a, b in zip(bordes, bordes[1:])]
    else:
        rangos = [f"{a:.4g} a {b:.4g}" for a, b in zip(bordes, bordes[1:])]

    c = COLORES[oscuro]
    figura = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.16, 0.84], vertical_spacing=0.03)
    q1, mediana, q3 = np.quantile(numeros, [0.25, 0.5, 0.75])
    # Los bigotes llegan al último dato a menos de 1,5 rangos intercuartílicos.
    cerca = numeros[(numeros >= q1 - 1.5 * (q3 - q1)) & (numeros <= q3 + 1.5 * (q3 - q1))]
    figura.add_trace(go.Box(
        q1=[q1], median=[mediana], q3=[q3], lowerfence=[cerca.min()], upperfence=[cerca.max()], y=[0],
        orientation="h", line={"color": c["serie"], "width": 2}, fillcolor=c["relleno"], hoverinfo="skip",
    ), row=1, col=1)
    # El detalle va en un punto invisible: el de la caja muestra cinco etiquetas en inglés.
    figura.add_trace(go.Scatter(
        x=[mediana], y=[0], mode="markers", marker={"size": 30, "opacity": 0}, hovertemplate=(
            f"Mediana: {mediana:.4g}<br>Mitad central: {q1:.4g} a {q3:.4g}<extra></extra>"),
    ), row=1, col=1)
    figura.add_trace(go.Bar(
        x=centros, y=cantidades, width=ancho * 0.94, customdata=rangos, marker={"color": c["serie"], "cornerradius": 4},
        hovertemplate="%{customdata}<br>%{y:,} registros<extra></extra>",
    ), row=2, col=1)
    _con_estilo(figura, _texto(serie.name), f"{total} datos{nota}", oscuro, 430)
    figura.update_yaxes(visible=False, row=1, col=1)
    figura.update_xaxes(showgrid=False, row=1, col=1)
    figura.update_xaxes(title_text=_texto(serie.name), showgrid=False, showline=True, row=2, col=1)
    figura.update_yaxes(title_text="Registros", rangemode="tozero", row=2, col=1)
    return figura


# ==========================================================================
# Categóricas
# ==========================================================================

def _barras(serie: pd.Series, config: dict, oscuro: bool) -> go.Figure:
    tabla = _contar_frecuencias(serie)
    total, distintos = int(tabla["cantidad"].sum()), len(tabla)
    resto = tabla.iloc[config["max_barras"]:]
    tabla = tabla.iloc[:config["max_barras"]]
    # Los códigos (semestre 1, 2, 3...) tienen un orden propio; el resto, por frecuencia.
    es_codigo = pd.api.types.is_numeric_dtype(serie) and not pd.api.types.is_bool_dtype(serie)
    if es_codigo:
        tabla = tabla.sort_values("valor")

    c = COLORES[oscuro]
    etiquetas = [_texto(v, MAX_LARGO_ETIQUETA) for v in tabla["valor"]]
    completas = [_texto(v) for v in tabla["valor"]]
    cantidades = tabla["cantidad"].tolist()
    colores = [c["serie"]] * len(tabla)
    if len(resto):
        etiquetas.append(f"Otras {len(resto)} categorías")
        completas.append(etiquetas[-1])
        cantidades.append(int(resto["cantidad"].sum()))
        colores.append(c["resto"])
    # Posiciones numéricas y no las etiquetas: dos textos abreviados igual se fundirían.
    posiciones = list(range(len(cantidades)))
    figura = go.Figure(go.Bar(
        x=cantidades, y=posiciones, orientation="h", marker={"color": colores, "cornerradius": 4},
        text=cantidades, texttemplate="%{x:,}", textposition="outside", cliponaxis=False,
        textfont={"color": c["texto"]}, width=0.7,
        customdata=[[nombre, 100 * n / total] for nombre, n in zip(completas, cantidades)],
        hovertemplate="%{customdata[0]}<br>%{x:,} registros (%{customdata[1]:.1f} %)<extra></extra>",
    ))
    _con_estilo(figura, _texto(serie.name), f"{total} datos · {distintos} categorías", oscuro, 130 + 32 * len(cantidades))
    figura.update_yaxes(tickvals=posiciones, ticktext=etiquetas, autorange="reversed", showgrid=False)
    figura.update_xaxes(title_text="Registros", rangemode="tozero", range=[0, max(cantidades) * 1.12])
    return figura


# ==========================================================================
# Fechas
# ==========================================================================

def _linea_tiempo(serie: pd.Series, config: dict, recortar: bool, oscuro: bool) -> go.Figure:
    fechas = serie.dropna().reset_index(drop=True)
    if fechas.dt.tz is not None:
        fechas = fechas.dt.tz_localize(None)
    total, nota = len(fechas), ""
    if recortar:
        # Como días, para buscar fechas atípicas (2099) igual que con los números.
        dias = (fechas - fechas.min()) / pd.Timedelta(days=1)
        dentro, nota = _recortar(dias)
        fechas = fechas[dentro.index]

    dias = (fechas.max() - fechas.min()).days + 1
    if dias <= config["max_periodos"]:
        periodo, nombre, formato = "D", "día", "%d/%m/%Y"
    elif dias / 30.4 <= config["max_periodos"]:
        periodo, nombre, formato = "M", "mes", "%m/%Y"
    else:
        periodo, nombre, formato = "Y", "año", "%Y"
    conteo = fechas.dt.to_period(periodo).value_counts()
    # Un periodo sin registros vale 0; sin él, la línea lo saltaría como si hubiera datos.
    conteo = conteo.reindex(pd.period_range(conteo.index.min(), conteo.index.max(), freq=periodo), fill_value=0)

    c = COLORES[oscuro]
    figura = go.Figure(go.Scatter(
        x=conteo.index.to_timestamp(), y=conteo.to_numpy(), fill="tozeroy", fillcolor=c["relleno"],
        mode="lines+markers" if len(conteo) <= 31 else "lines",
        line={"color": c["serie"], "width": 2}, marker={"size": 8, "color": c["serie"]},
        customdata=conteo.index.strftime(formato),
        hovertemplate="%{customdata}<br>%{y:,} registros<extra></extra>",
    ))
    _con_estilo(figura, _texto(serie.name), f"{total} datos, por {nombre}{nota}", oscuro, 400)
    figura.update_layout(hovermode="x")
    # Sin formato propio, Plotly escribe los meses en inglés.
    figura.update_xaxes(showgrid=False, showline=True, tickformat=formato)
    figura.update_yaxes(title_text="Registros", rangemode="tozero")
    return figura


# ==========================================================================
# Relaciones entre columnas
# ==========================================================================

def mapa_correlaciones(correlaciones: pd.DataFrame, oscuro: bool = False) -> go.Figure:
    """Mapa de calor de la matriz que devuelve describir(); azul si es directa y rojo si es inversa."""
    if correlaciones.empty:
        raise ErrorGraficos("Se necesitan al menos dos columnas numéricas para comparar.")
    c = COLORES[oscuro]
    nombres = [_texto(n) for n in correlaciones.columns]
    posiciones = list(range(len(nombres)))
    valores = correlaciones.to_numpy()
    # Con muchas columnas los números no caben; quedan al pasar el cursor.
    # Sumar 0 convierte "-0.00" en "0.00".
    textos = [["" if np.isnan(v) or len(nombres) > 12 else f"{round(v, 2) + 0:.2f}" for v in fila] for fila in valores]
    figura = go.Figure(go.Heatmap(
        z=valores, x=posiciones, y=posiciones, zmin=-1, zmax=1, xgap=2, ygap=2,
        colorscale=[[0, c["negativo"]], [0.5, c["neutro"]], [1, c["serie"]]],
        text=textos, texttemplate="%{text}", hoverongaps=False,
        customdata=[[f"{a} y {b}" for a in nombres] for b in nombres],
        hovertemplate="%{customdata}<br>Correlación: %{z:.2f}<extra></extra>",
        colorbar={"outlinewidth": 0, "thickness": 12, "tickvals": [-1, -0.5, 0, 0.5, 1]},
    ))
    nota = "1 = crecen juntas · 0 = sin relación · -1 = una crece y la otra baja"
    _con_estilo(figura, "Correlaciones", nota, oscuro, min(900, 200 + 55 * len(nombres)))
    abreviados = [_texto(n, MAX_LARGO_ETIQUETA) for n in correlaciones.columns]
    figura.update_xaxes(tickvals=posiciones, ticktext=abreviados, showgrid=False)
    figura.update_yaxes(tickvals=posiciones, ticktext=abreviados, showgrid=False, autorange="reversed")
    return figura


def dispersion(
    x: pd.Series, y: pd.Series, config: dict | None = None, recortar: bool = True, oscuro: bool = False
) -> go.Figure:
    """Relación entre dos columnas numéricas: un punto por fila con ambos datos."""
    config = _preparar_config(config)
    # Nombres fijos: si x e y son la misma columna, sus nombres chocarían.
    pares = pd.DataFrame({"x": _numeros_finitos(x), "y": _numeros_finitos(y)}).dropna()
    if pares.empty:
        raise ErrorGraficos(f"'{x.name}' y '{y.name}' no tienen datos en las mismas filas.")
    total, nota = len(pares), ""
    if recortar:
        dentro = pd.Series(True, index=pares.index)
        for col in pares:
            limites = limites_habituales(pares[col], leer_config_calidad())
            if limites:
                dentro &= pares[col].between(*limites)
        if 0 < dentro.sum() < total:
            pares = pares[dentro]
            nota = f" · filas con atípicos fuera del gráfico: {total - len(pares)}"
    if len(pares) > config["max_puntos"]:
        # Semilla fija: el gráfico no debe cambiar cada vez que se vuelve a dibujar.
        pares = pares.sample(config["max_puntos"], random_state=0)
        nota += f" · muestra al azar de {len(pares)}"

    c = COLORES[oscuro]
    nombre_x, nombre_y = _texto(x.name), _texto(y.name)
    figura = go.Figure(go.Scattergl(
        x=pares["x"], y=pares["y"], mode="markers", marker={"size": 8, "color": c["serie"], "opacity": 0.35},
        # Los nombres van en el texto y no en la plantilla, donde "%{" tiene significado.
        text=[f"{nombre_x}: {a:.4g}<br>{nombre_y}: {b:.4g}" for a, b in zip(pares["x"], pares["y"])],
        hoverinfo="text",
    ))
    _con_estilo(figura, f"{nombre_y} según {nombre_x}", f"{total} filas con ambos datos{nota}", oscuro, 460)
    figura.update_xaxes(title_text=nombre_x)
    figura.update_yaxes(title_text=nombre_y)
    return figura


# ==========================================================================
# Punto de entrada
# ==========================================================================

def graficar_columna(
    serie: pd.Series, rol: str, config: dict | None = None, recortar: bool = True, oscuro: bool = False
) -> go.Figure:
    """Dibuja una columna con el gráfico que corresponde a su rol.

    rol: el que asigna detectar_roles().
    config: opciones que reemplazan a las de [graficos] en config.toml.
    recortar: deja fuera los valores atípicos, avisándolo en el gráfico.
    oscuro: usa los colores para fondo oscuro.

    Lanza ErrorGraficos si la columna no tiene datos o su rol no se grafica.
    """
    if not isinstance(serie, pd.Series):
        raise ErrorGraficos(f"Se esperaba una columna y se recibió: {type(serie).__name__}.")
    if rol not in ROLES_GRAFICABLES:
        raise ErrorGraficos(f"Las columnas con rol '{rol}' no se grafican.")
    config = _preparar_config(config)
    es_numerica = rol in (Rol.CONTINUA, Rol.DISCRETA)
    if (_numeros_finitos(serie) if es_numerica else serie).notna().sum() == 0:
        raise ErrorGraficos(f"'{serie.name}' no tiene datos para graficar.")
    if es_numerica:
        return _histograma(serie, rol == Rol.DISCRETA, config, recortar, oscuro)
    if rol == Rol.FECHA:
        return _linea_tiempo(serie, config, recortar, oscuro)
    return _barras(serie, config, oscuro)
