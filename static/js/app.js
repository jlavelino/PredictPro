/* ══════════════════════════════════════════════════════════════════════════════
 * app.js — Main Application Logic (Global State, Navigation, Utilities)
 * IS 108 - Business Intelligence Predictive Modeling
 *
 * This file handles:
 *   - Global application state (AppState)
 *   - Sidebar navigation (tab switching)
 *   - Model status checking on page load
 *   - API helper function (fetch wrapper)
 *   - Toast notifications (success/error/info popups)
 *   - Loading overlay (spinner during async operations)
 *   - Status bar updates
 * ══════════════════════════════════════════════════════════════════════════════ */


/* ═══ Global State ═══
 * Tracks the current state of the application:
 *   - datasetLoaded: whether a dataset has been imported
 *   - trained: whether models are loaded and ready
 *   - datasetInfo: metadata about the loaded dataset
 *   - modelStatus: current model loading status from the server
 */
const AppState = {
    datasetLoaded: false,
    trained: false,
    datasetInfo: null,
    modelStatus: null
};


/* ═══ Navigation (Sidebar Tab Switching) ═══
 * When a sidebar nav button is clicked:
 *   1. Remove 'active' class from all nav items and tab sections
 *   2. Add 'active' class to the clicked item and its matching tab
 */
document.addEventListener('DOMContentLoaded', () => {
    const navItems = document.querySelectorAll('.nav-item');
    const tabs = document.querySelectorAll('.tab-content');

    navItems.forEach(item => {
        item.addEventListener('click', () => {
            const target = item.dataset.tab;
            navItems.forEach(n => n.classList.remove('active'));
            tabs.forEach(t => t.classList.remove('active'));
            item.classList.add('active');
            document.getElementById(`tab-${target}`).classList.add('active');
        });
    });

    // Check model status when the page first loads
    checkModelStatus();
});


/* ═══ Check Model Status on Page Load ═══
 * Calls /api/model-status to check if pre-trained models are loaded.
 * Updates the sidebar status dot (green = ready, red = not loaded)
 * and the Model Status card on the Overview tab.
 */
async function checkModelStatus() {
    try {
        const data = await api('/api/model-status');
        AppState.modelStatus = data;

        const statusContent = document.getElementById('modelStatusContent');
        const statusDot = document.getElementById('statusDot');

        if (data.models_loaded) {
            // Models are loaded and ready
            AppState.trained = true;
            statusDot.style.background = '#22c55e';  // Green dot
            updateStatus('Models ready ✓');
            statusContent.innerHTML = `
                <div style="display:flex; flex-direction:column; gap:8px;">
                    <div style="color:#22c55e; font-weight:600;">✅ ${data.models.length} models loaded</div>
                    <div style="display:flex; gap:6px; flex-wrap:wrap;">
                        ${data.models.map(m => `<span class="tag tag-blue">${m}</span>`).join('')}
                    </div>
                    <div style="color:var(--text-muted); font-size:13px;">
                        Target: <strong>${data.target_column}</strong> · 
                        Features: <strong>${data.features.length}</strong>
                    </div>
                </div>
            `;
        } else {
            // No models found
            statusDot.style.background = '#ef4444';  // Red dot
            updateStatus('No models loaded');
            statusContent.innerHTML = `
                <p style="color:#ef4444;">⚠️ No pre-trained models found.</p>
                <p style="color:var(--text-muted); font-size:13px;">
                    Place .pkl files in the <code>models/</code> folder and restart.
                </p>
            `;
        }
    } catch (err) {
        updateStatus('Error');
    }
}


/* ═══ API Helper Function ═══
 * Wrapper around fetch() that:
 *   - Automatically sets Content-Type to JSON (unless sending FormData)
 *   - Parses the JSON response
 *   - Throws an error if the response is not OK or contains an error
 *
 * Usage:
 *   const data = await api('/api/evaluate');
 *   const data = await api('/api/predict', { method: 'POST', body: { input: {...} } });
 */
async function api(endpoint, options = {}) {
    const config = { headers: {}, ...options };
    if (options.body && !(options.body instanceof FormData)) {
        config.headers['Content-Type'] = 'application/json';
        config.body = JSON.stringify(options.body);
    }
    const res = await fetch(endpoint, config);
    const data = await res.json();
    if (!res.ok || data.error) {
        throw new Error(data.error || `Request failed (${res.status})`);
    }
    return data;
}


/* ═══ Toast Notifications ═══
 * Shows a brief popup message in the top-right corner.
 * Types: 'success' (green), 'error' (red), 'info' (blue)
 * Auto-removes after 4 seconds.
 */
function showToast(message, type = 'info') {
    const container = document.getElementById('toastContainer');
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.textContent = message;
    container.appendChild(toast);
    setTimeout(() => toast.remove(), 4000);
}


/* ═══ Loading Overlay ═══
 * Shows/hides a full-screen spinner overlay during async operations.
 * Used during dataset loading, model evaluation, and predictions.
 */
function showLoading(text = 'Processing...') {
    const overlay = document.getElementById('loadingOverlay');
    document.getElementById('loadingText').textContent = text;
    overlay.classList.add('active');
}

function hideLoading() {
    document.getElementById('loadingOverlay').classList.remove('active');
}


/* ═══ Status Bar (Sidebar Footer) ═══
 * Updates the text in the sidebar's status bar.
 */
function updateStatus(text) {
    document.getElementById('statusText').textContent = text;
}


/* ═══ Navigate to Tab (Programmatic) ═══
 * Programmatically switch to a tab by name.
 * Usage: goToTab('results');
 */
function goToTab(tabName) {
    document.querySelector(`.nav-item[data-tab="${tabName}"]`).click();
}
