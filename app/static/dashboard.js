let METRICS_CACHE = null;
let CHARTS = {};

document.addEventListener('DOMContentLoaded', async () => {
  const errorEl = document.getElementById('metrics-error');
  try {
    METRICS_CACHE = await loadMetrics();
    setupLazyCharts();
  } catch (e) {
    if (errorEl) {
      errorEl.style.display = 'block';
      errorEl.textContent = e.message;
    }
  }
});

async function loadMetrics() {
  const res = await fetch('/metrics', { cache: 'force-cache' });
  if (!res.ok) throw new Error('Metrics not available. Run metrics_plot.py');
  return res.json();
}

function setupLazyCharts() {
  const observer = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      if (entry.isIntersecting) {
        initChart(entry.target.dataset.chart);
        observer.unobserve(entry.target);
      }
    }
  }, { rootMargin: '100px 0px' });

  document.querySelectorAll('.lazy-chart').forEach(el => observer.observe(el));
}

function initChart(kind) {
  const m = METRICS_CACHE;
  if (!m) return;
  switch (kind) {
    case 'overall':
      if (!CHARTS.barOverall) CHARTS.barOverall = renderOverall(m);
      break;
    case 'radar':
      if (!CHARTS.radar) CHARTS.radar = renderRadar(m);
      break;
    case 'roc':
      if (!CHARTS.roc) CHARTS.roc = renderRoc(m);
      break;
    case 'pr':
      if (!CHARTS.pr) CHARTS.pr = renderPr(m);
      break;
    case 'confusions':
      if (!CHARTS.confusions) CHARTS.confusions = renderConfusions(m);
      break;
  }
}

function renderOverall(m) {
  const ctx = document.getElementById('barOverall');
  if (!ctx) return;
  const labels = ['Naive Bayes', 'Random Forest', 'LSTM', 'Meta Model'];
  const models = ['naive_bayes','random_forest','lstm','meta_model'];
  const toVals = k => models.map(name => (m[name]?.[k] ?? 0));
  return new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [
        {label: 'Accuracy', data: toVals('accuracy'), backgroundColor: 'rgba(108,142,245,0.75)'},
        {label: 'Precision', data: toVals('precision'), backgroundColor: 'rgba(135,211,124,0.75)'},
        {label: 'Recall', data: toVals('recall'), backgroundColor: 'rgba(244,194,66,0.75)'},
        {label: 'F1', data: toVals('f1'), backgroundColor: 'rgba(230,126,136,0.75)'},
        {label: 'ROC AUC', data: toVals('roc_auc'), backgroundColor: 'rgba(142,68,173,0.75)'}
      ]
    },
    options: {
      responsive: true,
      animation: { duration: 300 },
      plugins: { legend: { position: 'bottom' }, decimation: { enabled: true } },
      scales: { y: { min: 0, max: 1 } }
    }
  });
}

function renderRadar(m) {
  const ctx = document.getElementById('radarChart');
  if (!ctx) return;
  const metrics = ['accuracy','precision','recall','f1','roc_auc'];
  const labels = ['Accuracy','Precision','Recall','F1','ROC AUC'];
  const colors = ['#6c8ef5','#87d37c','#f4c242','#e67e88'];
  const models = ['naive_bayes','random_forest','lstm','meta_model'];
  const ds = models.map((name, i) => ({
    label: name.replace('_',' ').replace('meta model','Meta Model').replace('naive bayes','Naive Bayes').replace('random forest','Random Forest').replace('lstm','LSTM'),
    data: metrics.map(k => m[name]?.[k] ?? 0),
    borderColor: colors[i % colors.length],
    backgroundColor: hexToRgba(colors[i % colors.length], 0.2)
  }));
  return new Chart(ctx, {
    type: 'radar',
    data: { labels, datasets: ds },
    options: { responsive: true, elements: { line: { borderWidth: 2 } }, plugins: { legend: { position: 'bottom' } }, scales: { r: { min: 0, max: 1 } } }
  });
}

function renderRoc(m) {
  const ctx = document.getElementById('rocChart');
  if (!ctx) return;
  const datasets = [
    dsRoc(m.naive_bayes, 'Naive Bayes', '#6c8ef5'),
    dsRoc(m.random_forest, 'Random Forest', '#87d37c'),
    dsRoc(m.lstm, 'LSTM', '#f4c242'),
    dsRoc(m.meta_model, 'Meta Model', '#e67e88')
  ].filter(Boolean);
  return new Chart(ctx, {
    type: 'line',
    data: { datasets },
    options: { responsive: true, animation: { duration: 250 }, elements: { line: { tension: 0.25 } }, scales: { x: { title: { display: true, text: 'FPR' } }, y: { title: { display: true, text: 'TPR' }, min:0, max:1 } }, plugins: { legend: { position: 'bottom' } } }
  });
}

function dsRoc(m, label, color) {
  if (!m?.roc_curve) return null;
  const points = (m.roc_curve.fpr || []).map((fpr, i) => ({ x: fpr, y: m.roc_curve.tpr[i] }));
  return { label, data: points, borderColor: color, backgroundColor: color, fill: false };
}

function renderPr(m) {
  const ctx = document.getElementById('prChart');
  if (!ctx) return;
  const datasets = [
    dsPr(m.naive_bayes, 'Naive Bayes', '#6c8ef5'),
    dsPr(m.random_forest, 'Random Forest', '#87d37c'),
    dsPr(m.lstm, 'LSTM', '#f4c242'),
    dsPr(m.meta_model, 'Meta Model', '#e67e88')
  ].filter(Boolean);
  return new Chart(ctx, {
    type: 'line',
    data: { datasets },
    options: { responsive: true, animation: { duration: 250 }, elements: { line: { tension: 0.25 } }, scales: { x: { title: { display: true, text: 'Recall' }, min:0, max:1 }, y: { title: { display: true, text: 'Precision' }, min:0, max:1 } }, plugins: { legend: { position: 'bottom' } } }
  });
}

function dsPr(m, label, color) {
  if (!m?.pr_curve) return null;
  const points = (m.pr_curve.recall || []).map((rec, i) => ({ x: rec, y: m.pr_curve.precision[i] }));
  return { label, data: points, borderColor: color, backgroundColor: color, fill: false };
}

function renderConfusions(m) {
  const entries = [
    ['cmNb', m.naive_bayes, 'Naive Bayes', '#6c8ef5'],
    ['cmRf', m.random_forest, 'Random Forest', '#87d37c'],
    ['cmLstm', m.lstm, 'LSTM', '#f4c242'],
    ['cmMeta', m.meta_model, 'Meta Model', '#e67e88']
  ];
  entries.forEach(([id, mm, label, color]) => {
    const ctx = document.getElementById(id);
    if (!ctx || !mm?.confusion_matrix) return;
    const { tn, fp, fn, tp } = mm.confusion_matrix;
    return new Chart(ctx, {
      type: 'bar',
      data: {
        labels: ['TN','FP','FN','TP'],
        datasets: [{ label, data: [tn, fp, fn, tp], backgroundColor: color }]
      },
      options: { responsive: true, animation: { duration: 200 }, plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true } } }
    });
  });
}

function hexToRgba(hex, alpha) {
  const m = /^#?([a-f\d]{2})([a-f\d]{2})([a-f\d]{2})$/i.exec(hex);
  if (!m) return hex;
  const r = parseInt(m[1], 16), g = parseInt(m[2], 16), b = parseInt(m[3], 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}


