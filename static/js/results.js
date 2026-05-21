/* ══════════════════════════════════════════════════════════════════════════════
 * results.js — Results & Charts Module
 * IS 108 - Business Intelligence Predictive Modeling
 *
 * This file handles the "Results" tab:
 *   - Loading evaluation results from the API
 *   - Rendering the Best Model banner
 *   - Rendering the Metrics Comparison table (Accuracy, Precision, Recall, F1)
 *   - Rendering the Comparison Bar Chart (Chart.js)
 *   - Rendering the Confusion Matrices (2x2 grid: TN, FP, FN, TP)
 * ══════════════════════════════════════════════════════════════════════════════ */


/* ═══ Chart Instance (for cleanup) ═══ */
let comparisonChartInstance = null;


/* ═══ Auto-Load Results When Clicking "Results" Tab ═══ */
const resultsNav = document.getElementById('nav-results');
if (resultsNav) {
    resultsNav.addEventListener('click', loadResults);
}


/* ═══ Load Evaluation Results from API ═══
 * Calls /api/evaluate to get metrics for all 3 models (KNN, SVM, ANN).
 * Then renders: best model banner, metrics table, comparison chart, confusion matrices.
 */
async function loadResults() {
    if (!AppState.trained) {
        showToast('No trained models available', 'error');
        return;
    }

    try {
        showLoading('Loading evaluation results...');
        const data = await api('/api/evaluate');
        renderResults(data);
    } catch (err) {
        showToast(err.message, 'error');
    } finally {
        hideLoading();
    }
}


/* ═══ Render All Results ═══
 * Main rendering function that delegates to sub-renderers.
 */
function renderResults(data) {
    const { results, comparison } = data;

    // ── 1. Best Model Banner (shows the model with highest F1-score) ──
    const bestCard = document.getElementById('bestModelCard');
    bestCard.style.display = 'block';
    document.getElementById('bestModelName').textContent = comparison.best_model;
    document.getElementById('bestModelF1').textContent =
        (comparison.best_f1 * 100).toFixed(2) + '%';

    // ── 2. Metrics Comparison Table ──
    // Displays Accuracy, Precision, Recall, F1-Score for KNN, SVM, ANN
    // Highlights the best value in each row with green color
    const tableCard = document.getElementById('metricsTableCard');
    tableCard.style.display = 'block';
    const tbody = document.getElementById('metricsTableBody');

    const metrics = ['accuracy', 'precision', 'recall', 'f1_score'];
    const labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score'];
    const models = ['KNN', 'SVM', 'ANN'];

    tbody.innerHTML = metrics.map((metric, idx) => {
        const vals = models.map(m => results[m][metric]);
        const maxVal = Math.max(...vals);  // Find the highest value for highlighting
        return `<tr>
            <td>${labels[idx]}</td>
            ${models.map(m => {
                const v = results[m][metric];
                const isBest = v === maxVal ? ' best-metric' : '';  // Green highlight
                return `<td class="${isBest}">${(v * 100).toFixed(2)}%</td>`;
            }).join('')}
        </tr>`;
    }).join('');

    // ── 3. Comparison Bar Chart (Chart.js) ──
    renderComparisonChart(results);

    // ── 4. Confusion Matrices (2x2 grid) ──
    if (results.KNN.confusion_matrix) {
        renderConfusionMatrices(results);
    }
}


/* ═══ Render Comparison Bar Chart (Chart.js) ═══
 * Creates a grouped bar chart comparing all 4 metrics across 3 models.
 * Colors: KNN = blue, SVM = amber, ANN = red
 */
function renderComparisonChart(results) {
    const card = document.getElementById('chartCard');
    card.style.display = 'block';

    // Destroy previous chart instance if it exists (prevents duplicates)
    if (comparisonChartInstance) comparisonChartInstance.destroy();

    const ctx = document.getElementById('comparisonChart').getContext('2d');
    const metrics = ['accuracy', 'precision', 'recall', 'f1_score'];
    const labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score'];

    comparisonChartInstance = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [
                {
                    label: 'KNN',
                    data: metrics.map(m => (results.KNN[m] * 100).toFixed(2)),
                    backgroundColor: 'rgba(59, 130, 246, 0.7)',   // Blue
                    borderColor: '#3b82f6',
                    borderWidth: 1,
                    borderRadius: 6
                },
                {
                    label: 'SVM',
                    data: metrics.map(m => (results.SVM[m] * 100).toFixed(2)),
                    backgroundColor: 'rgba(245, 158, 11, 0.7)',   // Amber
                    borderColor: '#f59e0b',
                    borderWidth: 1,
                    borderRadius: 6
                },
                {
                    label: 'ANN',
                    data: metrics.map(m => (results.ANN[m] * 100).toFixed(2)),
                    backgroundColor: 'rgba(239, 68, 68, 0.7)',    // Red
                    borderColor: '#ef4444',
                    borderWidth: 1,
                    borderRadius: 6
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    labels: { color: '#9494b8', font: { family: 'Inter' } }
                }
            },
            scales: {
                x: {
                    ticks: { color: '#9494b8', font: { family: 'Inter' } },
                    grid: { color: 'rgba(255,255,255,0.04)' }
                },
                y: {
                    min: 0, max: 100,
                    ticks: {
                        color: '#9494b8',
                        font: { family: 'Inter' },
                        callback: v => v + '%'
                    },
                    grid: { color: 'rgba(255,255,255,0.04)' }
                }
            }
        }
    });
}


/* ═══ Render Confusion Matrices (2x2 Grid) ═══
 * Displays confusion matrices for each model as a colored 2x2 grid.
 *
 * Layout:  TN | FP
 *          FN | TP
 *
 * Where:
 *   TN (True Negative)  = Correctly predicted negative — GREEN
 *   FP (False Positive)  = Incorrectly predicted positive — RED
 *   FN (False Negative) = Missed positive (predicted negative) — RED
 *   TP (True Positive)  = Correctly predicted positive — GREEN
 */
function renderConfusionMatrices(results) {
    const container = document.getElementById('confusionCards');
    container.style.display = 'grid';

    const models = [
        { key: 'KNN', gridId: 'cmKNN' },
        { key: 'SVM', gridId: 'cmSVM' },
        { key: 'ANN', gridId: 'cmANN' }
    ];

    models.forEach(m => {
        const cm = results[m.key].confusion_matrix;
        if (!cm) return;

        const grid = document.getElementById(m.gridId);

        // Extract values from the 2x2 confusion matrix array
        // cm = [[TN, FP], [FN, TP]]
        const tn = cm[0][0], fp = cm[0][1];  // Row 0: Actual Negative
        const fn = cm[1][0], tp = cm[1][1];  // Row 1: Actual Positive

        // Render the 2x2 grid with colored cells
        // cm-correct (green) = correct predictions (TN, TP)
        // cm-error (red) = incorrect predictions (FP, FN)
        grid.innerHTML = `
            <div class="cm-cell cm-correct">${tn}</div>
            <div class="cm-cell cm-error">${fp}</div>
            <div class="cm-cell cm-error">${fn}</div>
            <div class="cm-cell cm-correct">${tp}</div>
        `;
    });
}
