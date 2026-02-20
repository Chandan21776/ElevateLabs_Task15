/* ============================================================
   ML Pipeline Dashboard — app.js
   All chart rendering & interactivity
   ============================================================ */

'use strict';

// ─── DATA (embedded from Python pipeline output) ──────────────
const ML_DATA = {
  results: {
    "Random Forest": {
      accuracy: 0.9561, precision: 0.9589, recall: 0.9722,
      f1_score: 0.9655, auc_roc: 0.9939, cv_mean: 0.9561, cv_std: 0.0228,
      confusion_matrix: [[39, 3], [2, 70]],
      roc_fpr: [0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0238,0.0476,0.0476,0.0714,0.0714,0.119,0.119,0.2143,0.2619,0.3571,0.5714,1.0],
      roc_tpr: [0.0,0.3472,0.5,0.5694,0.6528,0.6667,0.6944,0.75,0.8056,0.8472,0.9167,0.9167,0.9306,0.9583,0.9583,0.9722,0.9722,1.0,1.0,1.0,1.0,1.0,1.0]
    },
    "Logistic Regression": {
      accuracy: 0.9825, precision: 0.9861, recall: 0.9861,
      f1_score: 0.9861, auc_roc: 0.9954, cv_mean: 0.9807, cv_std: 0.0065,
      confusion_matrix: [[41, 1], [1, 71]],
      roc_fpr: [0.0,0.0,0.0,0.0238,0.0238,1.0],
      roc_tpr: [0.0,0.0139,0.8056,0.8056,1.0,1.0]
    },
    "SVM": {
      accuracy: 0.9825, precision: 0.9861, recall: 0.9861,
      f1_score: 0.9861, auc_roc: 0.9950, cv_mean: 0.9736, cv_std: 0.0147,
      confusion_matrix: [[41, 1], [1, 71]],
      roc_fpr: [0.0,0.0,0.0,0.0238,0.0238,0.0714,0.0714,1.0],
      roc_tpr: [0.0,0.0139,0.8194,0.8194,0.9861,0.9861,1.0,1.0]
    }
  },
  best_model: "Logistic Regression",
  top_features: [
    ["worst area", 0.140016],
    ["worst concave points", 0.12953],
    ["worst radius", 0.097696],
    ["mean concave points", 0.090885],
    ["worst perimeter", 0.072226],
    ["mean perimeter", 0.069574],
    ["mean radius", 0.068676],
    ["mean concavity", 0.057638],
    ["mean area", 0.049172],
    ["worst concavity", 0.03434]
  ],
  stats: {
    total_samples: 569, total_features: 30,
    train_size: 455, test_size: 114,
    class_0_count: 212, class_1_count: 357,
    class_names: ["malignant", "benign"]
  }
};

// ─── COLOR PALETTE ────────────────────────────────────────────
const COLORS = {
  accent:  '#00e5a0',
  blue:    '#4f8fff',
  red:     '#ff6b6b',
  yellow:  '#ffd166',
  purple:  '#c084fc',
  surface: '#0e1419',
  border:  'rgba(255,255,255,0.07)'
};

const MODEL_COLORS = {
  "Random Forest":      COLORS.blue,
  "Logistic Regression": COLORS.accent,
  "SVM":                COLORS.yellow
};

// ─── CHART INSTANCES ──────────────────────────────────────────
let rocChart     = null;
let radarChart   = null;
let featureChart = null;
let classChart   = null;

// ─── INIT ─────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  updateHeroStats();
  initModelTabs();
  renderMetrics('Random Forest');
  renderConfusionMatrix('Random Forest');
  renderROCChart();
  renderRadarChart();
  renderFeatureChart();
  renderClassChart();
  buildComparisonTable();
  initCopyButton();
});

// ─── HERO STATS ───────────────────────────────────────────────
function updateHeroStats() {
  const best = ML_DATA.results[ML_DATA.best_model];
  document.getElementById('bestAcc').textContent =
    (best.accuracy * 100).toFixed(1) + '%';
  document.getElementById('bestModelName').textContent = ML_DATA.best_model;
}

// ─── MODEL TABS ───────────────────────────────────────────────
function initModelTabs() {
  const btns = document.querySelectorAll('.tab-btn');
  btns.forEach(btn => {
    btn.addEventListener('click', () => {
      btns.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const model = btn.dataset.model;
      renderMetrics(model);
      renderConfusionMatrix(model);
    });
  });
}

// ─── METRICS CARDS ────────────────────────────────────────────
function renderMetrics(model) {
  const r = ML_DATA.results[model];

  const map = [
    ['mAccuracy',  'mAccuracyBar',  r.accuracy],
    ['mPrecision', 'mPrecisionBar', r.precision],
    ['mRecall',    'mRecallBar',    r.recall],
    ['mF1',        'mF1Bar',        r.f1_score],
    ['mAUC',       'mAUCBar',       r.auc_roc],
    ['mCV',        'mCVBar',        r.cv_mean],
  ];

  map.forEach(([valId, barId, val]) => {
    const el = document.getElementById(valId);
    const bar = document.getElementById(barId);
    // Animate value
    animateValue(el, 0, val, 700, v => (v * 100).toFixed(2) + '%');
    // Animate bar
    setTimeout(() => { bar.style.width = (val * 100) + '%'; }, 100);
  });
}

function animateValue(el, from, to, duration, formatter) {
  const start = performance.now();
  function step(now) {
    const progress = Math.min((now - start) / duration, 1);
    const eased = 1 - Math.pow(1 - progress, 3); // ease-out cubic
    el.textContent = formatter(from + (to - from) * eased);
    if (progress < 1) requestAnimationFrame(step);
  }
  requestAnimationFrame(step);
}

// ─── CONFUSION MATRIX ─────────────────────────────────────────
function renderConfusionMatrix(model) {
  const cm = ML_DATA.results[model].confusion_matrix;
  // cm[0] = [TN, FP] (actual=malignant row)
  // cm[1] = [FN, TP] (actual=benign row)
  document.getElementById('cmTN').textContent = cm[0][0];
  document.getElementById('cmFP').textContent = cm[0][1];
  document.getElementById('cmFN').textContent = cm[1][0];
  document.getElementById('cmTP').textContent = cm[1][1];
}

// ─── ROC CURVE CHART ──────────────────────────────────────────
function renderROCChart() {
  const ctx = document.getElementById('rocChart').getContext('2d');

  const datasets = Object.entries(ML_DATA.results).map(([name, r]) => ({
    label: `${name} (AUC=${r.auc_roc})`,
    data: r.roc_fpr.map((x, i) => ({ x, y: r.roc_tpr[i] })),
    borderColor: MODEL_COLORS[name],
    backgroundColor: 'transparent',
    borderWidth: 2,
    pointRadius: 0,
    tension: 0.3
  }));

  // Diagonal reference line
  datasets.push({
    label: 'Random Classifier',
    data: [{x:0,y:0},{x:1,y:1}],
    borderColor: 'rgba(255,255,255,0.15)',
    borderDash: [5,5],
    borderWidth: 1,
    pointRadius: 0
  });

  if (rocChart) rocChart.destroy();
  rocChart = new Chart(ctx, {
    type: 'scatter',
    data: { datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          labels: {
            color: '#8a95a3',
            font: { family: 'DM Mono', size: 10 },
            boxWidth: 14, padding: 10
          }
        },
        tooltip: { mode: 'nearest' }
      },
      scales: {
        x: {
          type: 'linear',
          title: { display: true, text: 'False Positive Rate', color: '#4a5568', font: { family: 'DM Mono', size: 10 } },
          min: 0, max: 1,
          ticks: { color: '#4a5568', font: { family: 'DM Mono', size: 9 } },
          grid: { color: 'rgba(255,255,255,0.05)' }
        },
        y: {
          title: { display: true, text: 'True Positive Rate', color: '#4a5568', font: { family: 'DM Mono', size: 10 } },
          min: 0, max: 1,
          ticks: { color: '#4a5568', font: { family: 'DM Mono', size: 9 } },
          grid: { color: 'rgba(255,255,255,0.05)' }
        }
      }
    }
  });
}

// ─── RADAR CHART ──────────────────────────────────────────────
function renderRadarChart() {
  const ctx = document.getElementById('radarChart').getContext('2d');
  const labels = ['Accuracy','Precision','Recall','F1-Score','AUC-ROC'];
  const models = Object.keys(ML_DATA.results);

  const datasets = models.map(name => {
    const r = ML_DATA.results[name];
    const col = MODEL_COLORS[name];
    return {
      label: name,
      data: [r.accuracy, r.precision, r.recall, r.f1_score, r.auc_roc].map(v => v * 100),
      borderColor: col,
      backgroundColor: col + '22',
      pointBackgroundColor: col,
      borderWidth: 2,
      pointRadius: 3
    };
  });

  if (radarChart) radarChart.destroy();
  radarChart = new Chart(ctx, {
    type: 'radar',
    data: { labels, datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          labels: {
            color: '#8a95a3',
            font: { family: 'DM Mono', size: 10 },
            boxWidth: 12, padding: 8
          }
        }
      },
      scales: {
        r: {
          min: 93,
          max: 100,
          ticks: {
            color: '#4a5568',
            font: { family: 'DM Mono', size: 9 },
            backdropColor: 'transparent',
            callback: v => v + '%'
          },
          grid: { color: 'rgba(255,255,255,0.05)' },
          pointLabels: { color: '#8a95a3', font: { family: 'DM Mono', size: 9 } }
        }
      }
    }
  });
}

// ─── FEATURE IMPORTANCE CHART ─────────────────────────────────
function renderFeatureChart() {
  const ctx = document.getElementById('featureChart').getContext('2d');
  const feats = ML_DATA.top_features;
  const labels = feats.map(f => f[0]);
  const vals   = feats.map(f => (f[1] * 100).toFixed(2));

  const gradient = ctx.createLinearGradient(0, 0, 400, 0);
  gradient.addColorStop(0, COLORS.accent);
  gradient.addColorStop(1, COLORS.blue);

  if (featureChart) featureChart.destroy();
  featureChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        label: 'Importance (%)',
        data: vals,
        backgroundColor: gradient,
        borderRadius: 4,
        borderSkipped: false
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      indexAxis: 'y',
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: ctx => ` ${ctx.raw}%`
          }
        }
      },
      scales: {
        x: {
          ticks: { color: '#4a5568', font: { family: 'DM Mono', size: 9 }, callback: v => v + '%' },
          grid: { color: 'rgba(255,255,255,0.04)' }
        },
        y: {
          ticks: { color: '#8a95a3', font: { family: 'DM Mono', size: 9 } },
          grid: { display: false }
        }
      }
    }
  });
}

// ─── CLASS DISTRIBUTION DONUT ─────────────────────────────────
function renderClassChart() {
  const ctx = document.getElementById('classChart').getContext('2d');
  const { class_0_count, class_1_count } = ML_DATA.stats;

  if (classChart) classChart.destroy();
  classChart = new Chart(ctx, {
    type: 'doughnut',
    data: {
      labels: ['Malignant (0)', 'Benign (1)'],
      datasets: [{
        data: [class_0_count, class_1_count],
        backgroundColor: [COLORS.red + 'bb', COLORS.accent + 'bb'],
        borderColor: [COLORS.red, COLORS.accent],
        borderWidth: 2,
        hoverOffset: 4
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      cutout: '72%',
      plugins: {
        legend: {
          position: 'bottom',
          labels: {
            color: '#8a95a3',
            font: { family: 'DM Mono', size: 9 },
            boxWidth: 10, padding: 10
          }
        },
        tooltip: {
          callbacks: {
            label: ctx => ` ${ctx.label}: ${ctx.raw} samples`
          }
        }
      }
    }
  });
}

// ─── COMPARISON TABLE ─────────────────────────────────────────
function buildComparisonTable() {
  const tbody = document.getElementById('compTableBody');
  const models = Object.entries(ML_DATA.results);
  const best = ML_DATA.best_model;

  models.forEach(([name, r]) => {
    const isBest = name === best;
    const tr = document.createElement('tr');
    if (isBest) tr.classList.add('best-row');

    const statusLabel = isBest ? 'Best' : 'Good';
    const statusClass = isBest ? 'best' : 'good';

    tr.innerHTML = `
      <td>${name}</td>
      <td class="${r.accuracy >= 0.98 ? 'val-high' : 'val-med'}">${(r.accuracy*100).toFixed(2)}%</td>
      <td class="${r.precision >= 0.98 ? 'val-high' : 'val-med'}">${(r.precision*100).toFixed(2)}%</td>
      <td class="${r.recall >= 0.98 ? 'val-high' : 'val-med'}">${(r.recall*100).toFixed(2)}%</td>
      <td class="${r.f1_score >= 0.98 ? 'val-high' : 'val-med'}">${(r.f1_score*100).toFixed(2)}%</td>
      <td class="${r.auc_roc >= 0.995 ? 'val-high' : 'val-med'}">${(r.auc_roc*100).toFixed(2)}%</td>
      <td>${(r.cv_mean*100).toFixed(2)}%</td>
      <td style="color:var(--text3)">±${(r.cv_std*100).toFixed(2)}%</td>
      <td><span class="status-badge ${statusClass}">${statusLabel}</span></td>
    `;
    tbody.appendChild(tr);
  });
}

// ─── COPY BUTTON ──────────────────────────────────────────────
function initCopyButton() {
  const btn  = document.getElementById('copyBtn');
  const code = document.getElementById('codeSnippet');

  btn.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(code.textContent);
      btn.textContent = 'Copied!';
      btn.classList.add('copied');
      setTimeout(() => {
        btn.textContent = 'Copy';
        btn.classList.remove('copied');
      }, 2000);
    } catch {
      btn.textContent = 'Copy failed';
      setTimeout(() => { btn.textContent = 'Copy'; }, 1500);
    }
  });
}