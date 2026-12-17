/*
 * Único JavaScript propio de la aplicación. Solo hace lo que HTML y CSS no pueden:
 *
 * 1. Enviar un formulario al cambiar un campo, sin pulsar un botón.
 * 2. Dibujar los gráficos, porque Plotly es una librería de JavaScript.
 */

// 1. Los campos con data-autoenviar: subir archivo, hoja, rol y variables.
document.addEventListener("change", (evento) => {
  if (evento.target.matches("[data-autoenviar]")) {
    evento.target.form.submit();
  }
});

// 2. El servidor deja la figura como JSON en un <script> junto a cada gráfico.
for (const grafico of document.querySelectorAll("[data-figura]")) {
  const figura = JSON.parse(document.getElementById(grafico.dataset.figura).textContent);
  Plotly.newPlot(grafico, figura.data, figura.layout, { responsive: true, displaylogo: false });
}
