"""
/***

Generador de datasets "sucios" de estudiantes para probar la aplicación.

Uso:
    python generar_datasets_sucios.py [carpeta_salida]

Proceso:
1. generar(seed) crea 10 000 filas "limpias" con 12 columnas y relaciones
   realistas entre ellas (más horas de estudio -> mejor promedio, mayor edad
   -> semestre más alto, aprobado si promedio >= 7, etc.).
2. Después "ensucia" los datos a propósito, columna por columna: variantes de
   escritura, mayúsculas, espacios, tildes rotas (mojibake), formatos de fecha
   mezclados, números escritos como texto, valores imposibles, nulos escritos
   de muchas formas, IDs mal formados y filas duplicadas.
3. Mezcla el orden de las filas para que los errores no queden agrupados.
4. main() guarda un CSV (semilla 2026) y un XLSX (semilla 2027). Al usar
   semillas distintas, los dos archivos no son copias uno del otro.

Con la misma semilla el resultado es siempre idéntico, así que los archivos
se pueden regenerar en cualquier equipo. El detalle de cada error introducido
está en ERRORES_DATASETS.md.

***/
"""
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

N = 10_000

# Valor correcto -> lista de formas "sucias" en que se puede escribir.
# Incluye errores reales de captura: mayúsculas, espacios, typos y mojibake
# ("ComputaciÃ³n" es lo que sale al leer UTF-8 como si fuera latin-1).
CARRERAS = {
    "Computación": ["Computación", "computacion", "COMPUTACIÓN", "Computacion ", "ComputaciÃ³n", "Compu"],
    "Medicina": ["Medicina", "medicina", " MEDICINA", "Medicína"],
    "Derecho": ["Derecho", "derecho", "DERECHO ", "Derecho."],
    "Administración": ["Administración", "administracion", "Adm. Empresas", "AdministraciÃ³n"],
    "Arquitectura": ["Arquitectura", "arquitectura ", "ARQUITECTURA", "Arqitectura"],
    "Psicología": ["Psicología", "psicologia", "Psicologí­a", "PSICOLOGIA"],
}
CIUDADES = {
    "Loja": ["Loja", "loja", " Loja ", "LOJA", "Loja."],
    "Quito": ["Quito", "quito", "QUITO ", "Qito"],
    "Guayaquil": ["Guayaquil", "guayaquil", "Guayakil", "GYE"],
    "Cuenca": ["Cuenca", "cuenca ", "CUENCA"],
    "Zamora": ["Zamora", "zamora", "Zamora-Chinchipe"],
    "Machala": ["Machala", "machala ", "MACHALA"],
}
NOMBRES = ["José", "María", "Luis", "Ana", "Carlos", "Lucía", "Andrés", "Sofía", "Pedro", "Valentina",
           "Jorge", "Camila", "Diego", "Isabel", "Mateo", "Daniela", "Iñaki", "Renée", "Begoña", "Joaquín"]
APELLIDOS = ["Pérez", "González", "Rodríguez", "Jaramillo", "Ordóñez", "Castillo", "Muñoz", "Ávila",
             "Torres", "Romero", "Peña", "Celi", "Armijos", "Valarezo", "Ludeña", "Cueva"]
# Formas en que la gente escribe "no hay dato"; la app deberá reconocerlas como nulos.
NULOS_TEXTO = ["", "N/A", "null", "NULL", "-", "?", "NaN", "sin dato", "  "]


def generar(seed: int) -> pd.DataFrame:
    # Generador aleatorio con semilla fija: misma semilla -> mismos datos siempre.
    rng = np.random.default_rng(seed)

    # Edad ~ normal(21, 2.5) recortada a 17-35 años.
    edad = rng.normal(21, 2.5, N).clip(17, 35).round().astype(int)
    # El semestre depende de la edad (+ ruido) para crear una relación edad -> semestre.
    semestre = np.clip(((edad - 17) * 0.9 + rng.normal(1, 1.3, N)).round(), 1, 10).astype(int)
    nivel = rng.choice(["Bajo", "Medio", "Alto"], N, p=[0.35, 0.45, 0.20])
    # Distribución gamma: horas siempre positivas y con cola a la derecha (pocos estudian mucho).
    horas = rng.gamma(4, 3.2, N).clip(0, 60)
    bono = pd.Series(nivel).map({"Bajo": -0.3, "Medio": 0.0, "Alto": 0.35}).to_numpy()
    # Fórmula del promedio: base + efecto de las horas + efecto del nivel + ruido.
    # Crea las correlaciones horas -> promedio y nivel -> promedio que la app debería encontrar.
    promedio = (5.2 + 0.11 * horas + bono + rng.normal(0, 0.9, N)).clip(0, 10)
    aprobado = promedio >= 7.0
    carrera = rng.choice(list(CARRERAS), N, p=[0.25, 0.18, 0.15, 0.17, 0.12, 0.13])
    ciudad = rng.choice(list(CIUDADES), N, p=[0.38, 0.18, 0.16, 0.12, 0.09, 0.07])
    genero = rng.choice(["Masculino", "Femenino", "Otro"], N, p=[0.48, 0.49, 0.03])
    inicio = date(2019, 1, 1)
    fecha = [inicio + timedelta(days=int(d)) for d in rng.integers(0, 6 * 365, N)]
    nombres = [f"{rng.choice(NOMBRES)} {rng.choice(APELLIDOS)}" for _ in range(N)]

    # Las columnas numéricas se pasan a "object" para poder meter texto en ellas
    # después ("20 años", "8,5"); con tipo int/float pandas no lo permitiría.
    df = pd.DataFrame({
        "id_estudiante": [f"EST-{i:05d}" for i in range(1, N + 1)],
        "nombre": nombres,
        "genero": genero,
        "edad": edad.astype(object),
        "fecha_matricula": fecha,
        "carrera": carrera,
        "ciudad": ciudad,
        "nivel_socioeconomico": nivel,
        "semestre": semestre.astype(object),
        "horas_estudio_semana": horas.round(1).astype(object),
        "promedio": promedio.round(2).astype(object),
        "aprobado": aprobado.astype(object),
    })

    # Devuelve una máscara que marca cada fila con probabilidad p; se usa en
    # todo el ensuciado para elegir qué filas se alteran.
    def idx(p):
        return rng.random(N) < p

    # Nombres: espacios extra, mayúsculas, minúsculas, mojibake, símbolos y dobles espacios.
    m = idx(0.15); df.loc[m, "nombre"] = ["  " + s + " " for s in df.loc[m, "nombre"]]
    m = idx(0.08); df.loc[m, "nombre"] = df.loc[m, "nombre"].str.upper()
    m = idx(0.05); df.loc[m, "nombre"] = df.loc[m, "nombre"].str.lower()
    m = idx(0.04); df.loc[m, "nombre"] = df.loc[m, "nombre"].str.replace("é", "Ã©").str.replace("ñ", "Ã±").str.replace("á", "Ã¡")
    m = idx(0.03); df.loc[m, "nombre"] = df.loc[m, "nombre"] + rng.choice(["#", "*", "@", "!!", "\t", "..."], m.sum())
    m = idx(0.02); df.loc[m, "nombre"] = df.loc[m, "nombre"].str.replace(" ", "  ")

    # Género: cada fila se reescribe con una codificación al azar (M, Hombre, F, Mujer...).
    mapa_gen = {"Masculino": ["M", "m", "Masculino", "masculino ", "Hombre", "H", "MASC"],
                "Femenino": ["F", "f", "Femenino", " femenino", "Mujer", "FEM"],
                "Otro": ["Otro", "otro", "O", "No binario"]}
    df["genero"] = [rng.choice(mapa_gen[g]) for g in df["genero"]]

    # Edad: valores imposibles, texto con unidades, números en palabras y decimales.
    m = idx(0.01); df.loc[m, "edad"] = rng.choice([-1, 0, 150, 999, 2], m.sum())
    m = idx(0.01); df.loc[m, "edad"] = [f"{v} años" for v in df.loc[m, "edad"]]
    m = idx(0.005); df.loc[m, "edad"] = rng.choice(["veinte", "diecinueve", "veintidós"], m.sum())
    m = idx(0.01); df.loc[m, "edad"] = [f"{float(v) + 0.5}" if isinstance(v, (int, np.integer)) else v for v in df.loc[m, "edad"]]

    # Fechas: cada fila se escribe con un formato elegido al azar según "pesos",
    # para probar que la app reconoce fechas aunque vengan en formatos distintos.
    formatos = ["%Y-%m-%d", "%d/%m/%Y", "%m-%d-%Y", "%d-%b-%Y", "%Y%m%d", "%d.%m.%Y", "%Y/%m/%d %H:%M"]
    pesos = [0.45, 0.2, 0.1, 0.08, 0.07, 0.05, 0.05]
    df["fecha_matricula"] = [d.strftime(rng.choice(formatos, p=pesos)) for d in df["fecha_matricula"]]
    # Fechas imposibles (31 de febrero, mes 13), futuras y texto libre.
    m = idx(0.005); df.loc[m, "fecha_matricula"] = rng.choice(["31/02/2022", "2023-13-01", "00/00/0000", "2099-01-01", "ayer"], m.sum())

    # Carrera y ciudad: el 35 % de las filas se cambia por una variante sucia del diccionario.
    df["carrera"] = [rng.choice(CARRERAS[c]) if rng.random() < 0.35 else c for c in df["carrera"]]
    df["ciudad"] = [rng.choice(CIUDADES[c]) if rng.random() < 0.35 else c for c in df["ciudad"]]

    # Nivel socioeconómico: variantes de escritura y códigos numéricos (1, 2, 3).
    mapa_niv = {"Bajo": ["bajo", "BAJO", "Bajo ", "1"], "Medio": ["medio", "Medio ", "MEDIO", "2", "Media"],
                "Alto": ["alto", "ALTO", " Alto", "3"]}
    m = idx(0.25); df.loc[m, "nivel_socioeconomico"] = [rng.choice(mapa_niv[v]) for v in df.loc[m, "nivel_socioeconomico"]]

    # Semestre: ordinales escritos ("3°", "3ro") y valores fuera del rango 1-10.
    m = idx(0.03); df.loc[m, "semestre"] = [f"{v}°" if rng.random() < 0.5 else f"{v}ro" for v in df.loc[m, "semestre"]]
    m = idx(0.005); df.loc[m, "semestre"] = rng.choice([0, 11, 15, -2], m.sum())

    # Horas: coma decimal, unidades ("12 h") y valores imposibles (una semana tiene 168 h).
    m = idx(0.05); df.loc[m, "horas_estudio_semana"] = [str(v).replace(".", ",") for v in df.loc[m, "horas_estudio_semana"]]
    m = idx(0.02); df.loc[m, "horas_estudio_semana"] = [f"{v} h" for v in df.loc[m, "horas_estudio_semana"]]
    m = idx(0.005); df.loc[m, "horas_estudio_semana"] = rng.choice([-5, 200, 168.5, 999], m.sum())

    # Promedio: coma decimal, notas en escala 0-100 (multiplicadas por 10) y valores fuera de rango.
    m = idx(0.05); df.loc[m, "promedio"] = [str(v).replace(".", ",") for v in df.loc[m, "promedio"]]
    m = idx(0.02); df.loc[m, "promedio"] = [round(float(str(v).replace(",", ".")) * 10, 1) for v in df.loc[m, "promedio"]]
    m = idx(0.005); df.loc[m, "promedio"] = rng.choice([-1, 105, 11.5, 99.9], m.sum())

    # Aprobado: el booleano se escribe de muchas formas (Sí, 1, True, Aprobado...).
    mapa_bool = {True: ["Sí", "si", "SI", "1", "True", "S", "yes", "Aprobado"],
                 False: ["No", "no", "NO", "0", "False", "N", "Reprobado"]}
    df["aprobado"] = [rng.choice(mapa_bool[bool(v)]) for v in df["aprobado"]]
    # ~2 % de filas recibe un valor al azar: casos incoherentes con el promedio
    # que la validación de calidad debería poder detectar.
    m = idx(0.02); df.loc[m, "aprobado"] = [rng.choice(mapa_bool[rng.random() < 0.5]) for _ in range(m.sum())]

    # Nulos con una tasa distinta por columna (todas salvo el id). La mitad son
    # nulos reales (NaN) y la otra mitad texto como "N/A" o "sin dato".
    tasas = {"nombre": 0.02, "genero": 0.04, "edad": 0.05, "fecha_matricula": 0.03, "carrera": 0.03,
             "ciudad": 0.06, "nivel_socioeconomico": 0.08, "semestre": 0.03, "horas_estudio_semana": 0.10,
             "promedio": 0.04, "aprobado": 0.03}
    for col, p in tasas.items():
        m = idx(p)
        df.loc[m, col] = [np.nan if rng.random() < 0.5 else rng.choice(NULOS_TEXTO) for _ in range(m.sum())]

    # IDs: ~1 % pasa de "EST-00042" a "est00042" (formato inconsistente).
    m = idx(0.01); df.loc[m, "id_estudiante"] = df.loc[m, "id_estudiante"].str.replace("EST-", "est").str.lower()

    # Duplicados: se eligen 250 filas "destino" distintas de las originales y se
    # sobrescriben (el total sigue siendo 10 000 filas):
    #   - 150 reciben una copia exacta de otra fila -> duplicados exactos.
    #   - 100 reciben solo el id de otra fila -> mismo id con datos distintos.
    dup_exactos = rng.choice(N, 150, replace=False)
    destinos = rng.choice(np.setdiff1d(np.arange(N), dup_exactos), 250, replace=False)
    df.iloc[destinos[:150]] = df.iloc[dup_exactos].to_numpy()
    otros = rng.choice(N, 100, replace=False)
    df.iloc[destinos[150:], 0] = df.iloc[otros, 0].to_numpy()

    # Baraja las filas (con la misma semilla) para que los duplicados y errores
    # no queden juntos; reset_index renumera de 0 a N-1.
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def main():
    # Carpeta de salida opcional como primer argumento; por defecto, la actual.
    salida = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    salida.mkdir(parents=True, exist_ok=True)
    generar(2026).to_csv(salida / "estudiantes_sucio.csv", index=False, encoding="utf-8")
    generar(2027).to_excel(salida / "estudiantes_sucio.xlsx", index=False, sheet_name="estudiantes")
    print("Archivos generados en", salida.resolve())


# Solo genera los archivos si se ejecuta directamente, no si otro módulo lo importa.
if __name__ == "__main__":
    main()
