const measures = document.getElementById('metric-options');
const choices = [...measures.querySelectorAll('button[data-measure]')];
const charts = [...document.querySelectorAll('[data-chart]')];

measures.addEventListener('click', event => {
  const choice = event.target.closest('button[data-measure]');
  if (!choice || !measures.contains(choice)) return;
  for (const button of choices) button.setAttribute('aria-pressed', String(button === choice));
  for (const chart of charts) chart.hidden = chart.dataset.chart !== choice.dataset.measure;
});

measures.hidden = false;
