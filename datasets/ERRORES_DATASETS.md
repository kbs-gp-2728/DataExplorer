# Datasets sucios de prueba

Archivos: `estudiantes_sucio.csv` (semilla 2026) y `estudiantes_sucio.xlsx` (semilla 2027).
Cada uno tiene 10 000 filas y 12 columnas. Se regeneran con `python generar_datasets_sucios.py datasets`.

## Columnas

| Columna | Tipo esperado | Rol esperado |
|---|---|---|
| id_estudiante | texto | identificador |
| nombre | texto | texto libre |
| genero | cualitativa | categórica nominal |
| edad | cuantitativa discreta | numérica |
| fecha_matricula | fecha | fecha |
| carrera | cualitativa | categórica nominal |
| ciudad | cualitativa | categórica nominal |
| nivel_socioeconomico | cualitativa ordinal | categórica (Bajo < Medio < Alto) |
| semestre | cuantitativa discreta | categórica codificada (1–10) |
| horas_estudio_semana | cuantitativa continua | numérica continua |
| promedio | cuantitativa continua | numérica continua (0–10) |
| aprobado | binaria | binaria |

## Relaciones incluidas
- `horas_estudio_semana` → `promedio`: correlación positiva.
- `nivel_socioeconomico` → `promedio`: Alto suma, Bajo resta.
- `promedio` → `aprobado`: aprobado si promedio ≥ 7 (con ~2 % de casos incoherentes).
- `edad` → `semestre`: a mayor edad, semestre más alto.

## Errores introducidos
- **Nulos** en todas las columnas menos el id, con varias formas: celda vacía, `N/A`, `null`, `NULL`, `-`, `?`, `NaN`, `sin dato`, solo espacios.
- **Espacios** al inicio, al final y dobles dentro del texto; tabulaciones.
- **Mayúsculas inconsistentes**: `Loja`, `loja`, `LOJA`.
- **Caracteres especiales y codificación rota**: `ComputaciÃ³n`, `PsicologÃ­a`, nombres con `#`, `*`, `@`, `!!`, `...`.
- **Errores de tipeo y sinónimos**: `Qito`, `Guayakil`, `GYE`, `Arqitectura`, `Adm. Empresas`.
- **Categorías con varias codificaciones**: género (`M`, `Hombre`, `masculino`, `MASC`…), aprobado (`Sí`, `si`, `1`, `True`, `S`, `yes`, `Aprobado`…), nivel (`Bajo`, `1`, `BAJO`…).
- **Fechas en 7 formatos**: `2023-07-25`, `25/07/2023`, `07-25-2023`, `25-Jul-2023`, `20230725`, `25.07.2023`, `2023/07/25 00:00`. También hay fechas imposibles (`31/02/2022`, `2023-13-01`, `00/00/0000`), futuras (`2099-01-01`) y texto (`ayer`).
- **Números como texto**: coma decimal (`7,5`), unidades (`21 años`, `12.3 h`), palabras (`veinte`), ordinales (`3ro`, `6°`).
- **Valores fuera de rango**: edad `-1`, `0`, `150`, `999`; semestre `0`, `11`, `-2`; horas `-5`, `200`; promedio `-1`, `105`, y algunos en escala 0–100.
- **Duplicados**: unas 150 filas exactamente repetidas y unos 100 ids repetidos con datos distintos.
- **Ids sin formato**: `est00123` en lugar de `EST-00123`.
