/* ══════════════════════════════════════════════════════════════════════════════
 * dataset.js — Dataset Module
 * IS 108 - Business Intelligence Predictive Modeling
 *
 * This file handles the "Dataset" tab:
 *   - File upload (drag & drop or click to browse)
 *   - Loading the default student performance dataset
 *   - Rendering dataset info (rows, columns, missing values, etc.)
 *   - Rendering the paginated data table preview
 *   - Loading and displaying preprocessing pipeline info
 *   - Showing train/test split details
 *   - Showing categorical encoding details table
 * ══════════════════════════════════════════════════════════════════════════════ */

/* ═══ Initialize Upload Area & Event Listeners ═══
 * Sets up drag & drop, click-to-browse, and default dataset button.
 */
document.addEventListener("DOMContentLoaded", () => {
  const uploadArea = document.getElementById("uploadArea");
  const fileInput = document.getElementById("fileInput");
  const btnDefault = document.getElementById("btnLoadDefault");

  // ── Drag & Drop Upload ──
  uploadArea.addEventListener("click", () => fileInput.click());
  uploadArea.addEventListener("dragover", (e) => {
    e.preventDefault();
    uploadArea.classList.add("drag-over"); // Visual highlight on drag
  });
  uploadArea.addEventListener("dragleave", () => {
    uploadArea.classList.remove("drag-over");
  });
  uploadArea.addEventListener("drop", (e) => {
    e.preventDefault();
    uploadArea.classList.remove("drag-over");
    if (e.dataTransfer.files.length) handleFileUpload(e.dataTransfer.files[0]);
  });

  // ── Click to Browse Upload ──
  fileInput.addEventListener("change", () => {
    if (fileInput.files.length) handleFileUpload(fileInput.files[0]);
  });

  // ── Load Default Dataset Button ──
  btnDefault.addEventListener("click", loadDefaultDataset);
});

/* ═══ Handle File Upload ═══
 * Uploads a user-selected file (CSV/Excel) to the server via /api/upload.
 */
async function handleFileUpload(file) {
  try {
    showLoading("Uploading dataset...");
    const form = new FormData();
    form.append("file", file);
    const data = await api("/api/upload", { method: "POST", body: form });
    onDatasetLoaded(data);
  } catch (err) {
    showToast(err.message, "error");
  } finally {
    hideLoading();
  }
}

/* ═══ Load Default Dataset ═══
 * Loads the bundled StudentsPerformance.csv via /api/load-default.
 */
async function loadDefaultDataset() {
  try {
    showLoading("Loading default dataset...");
    const data = await api("/api/load-default", { method: "POST" });
    onDatasetLoaded(data);
  } catch (err) {
    showToast(err.message, "error");
  } finally {
    hideLoading();
  }
}

/* ═══ On Dataset Loaded (callback) ═══
 * Called after a dataset is successfully loaded (either uploaded or default).
 * Updates AppState, shows success message, and renders all dataset sections.
 */
function onDatasetLoaded(data) {
  AppState.datasetLoaded = true;
  AppState.datasetInfo = data.info;

  // Show success message in the upload area
  document.getElementById("uploadStatus").innerHTML =
    `✅ <strong>${data.filename}</strong> loaded successfully`;
  updateStatus(`Dataset: ${data.filename}`);
  showToast(
    `Dataset loaded: ${data.info.shape[0]} rows × ${data.info.shape[1]} columns`,
    "success",
  );

  // Render all dataset sections
  renderDataInfo(data.info); // Dataset info card (rows, columns, etc.)
  loadPreview(1); // Data table preview (page 1)
  loadPreprocessingInfo(); // Preprocessing pipeline details
}

/* ═══ Render Dataset Info Card ═══
 * Displays dataset metadata: row count, column count, categorical/numerical counts,
 * missing values, and estimated memory usage.
 */
function renderDataInfo(info) {
  const card = document.getElementById("dataInfoCard");
  card.style.display = "block";
  const grid = document.getElementById("dataInfoGrid");
  grid.innerHTML = `
        <div class="info-item">
            <div class="label">Rows</div>
            <div class="value">${info.shape[0].toLocaleString()}</div>
        </div>
        <div class="info-item">
            <div class="label">Columns</div>
            <div class="value">${info.shape[1]}</div>
        </div>
        <div class="info-item">
            <div class="label">Categorical</div>
            <div class="value">${info.categorical.length}</div>
        </div>
        <div class="info-item">
            <div class="label">Numerical</div>
            <div class="value">${info.numerical.length}</div>
        </div>
        <div class="info-item">
            <div class="label">Missing Values</div>
            <div class="value">${info.total_missing}</div>
        </div>
        <div class="info-item">
            <div class="label">Memory</div>
            <div class="value">~${Math.round((info.shape[0] * info.shape[1] * 8) / 1024)} KB</div>
        </div>
    `;
}

/* ═══ Load & Render Data Table Preview (Paginated) ═══
 * Fetches paginated rows from /api/dataset/preview and renders them in a table.
 */
async function loadPreview(page) {
  try {
    const data = await api(`/api/dataset/preview?page=${page}&per_page=15`);
    const card = document.getElementById("dataPreviewCard");
    card.style.display = "block";

    // ── Table Header (column names) ──
    const thead = document.getElementById("dataTableHead");
    thead.innerHTML =
      "<tr>" + data.columns.map((c) => `<th>${c}</th>`).join("") + "</tr>";

    // ── Table Body (data rows) ──
    const tbody = document.getElementById("dataTableBody");
    tbody.innerHTML = data.rows
      .map(
        (row) =>
          "<tr>" + row.map((v) => `<td>${v ?? ""}</td>`).join("") + "</tr>",
      )
      .join("");

    // ── Pagination Controls ──
    renderPagination(data.current_page, data.pages, data.total);
  } catch (err) {
    showToast(err.message, "error");
  }
}

/* ═══ Render Pagination Controls ═══
 * Shows page buttons with prev/next arrows and row count.
 */
function renderPagination(current, total, rowCount) {
  const container = document.getElementById("pagination");
  let html = `<span class="page-info">${rowCount} rows</span>`;

  // Previous button
  if (current > 1)
    html += `<button onclick="loadPreview(${current - 1})">‹</button>`;

  // Page number buttons (show 5 pages around current)
  const start = Math.max(1, current - 2);
  const end = Math.min(total, current + 2);
  for (let i = start; i <= end; i++) {
    html += `<button class="${i === current ? "active" : ""}" onclick="loadPreview(${i})">${i}</button>`;
  }

  // Next button
  if (current < total)
    html += `<button onclick="loadPreview(${current + 1})">›</button>`;
  container.innerHTML = html;
}

/* ═══ Load Preprocessing Info from API ═══
 * Fetches preprocessing details from /api/preprocessing-info.
 * Only available after models are loaded.
 */
async function loadPreprocessingInfo() {
  try {
    const data = await api("/api/preprocessing-info");
    renderPreprocessing(data);
  } catch (err) {
    console.log("Preprocessing info not available:", err.message);
  }
}

/* ═══ Render Preprocessing Pipeline ═══
 * Displays the 4-step preprocessing pipeline:
 *   Step 1: Handle Missing Values
 *   Step 2: Encode Categorical Data (Label Encoding)
 *   Step 3: Feature Scaling (StandardScaler)
 *   Step 4: Split Dataset (80/20 train/test)
 * Also renders the train/test split cards and encoding details table.
 */
function renderPreprocessing(data) {
  // ── Pipeline Steps Visualization ──
  const pipelineEl = document.getElementById("preprocessingPipeline");
  const card = document.getElementById("preprocessingCard");
  card.style.display = "block";

  const steps = [
    {
      num: "1",
      title: "Handle Missing Values",
      icon: "🔍",
      detail: `Strategy: ${data.missing_values.strategy}<br>
                     Status: <span class="tag tag-green">${data.missing_values.status}</span>`,
    },
    {
      num: "2",
      title: "Encode Categorical Data",
      icon: "🔤",
      detail: `Method: ${data.encoding.method}<br>
                     Columns encoded: <strong>${data.encoding.columns_encoded.length}</strong>
                     (${data.encoding.columns_encoded.join(", ")})`,
    },
    {
      num: "3",
      title: "Feature Scaling",
      icon: "📏",
      detail: `Method: ${data.scaling.method}<br>
                     Features scaled: <strong>${data.scaling.features_scaled}</strong>`,
    },
    {
      num: "4",
      title: "Split Dataset",
      icon: "✂️",
      detail: `Ratio: ${((1 - data.split.test_size) * 100).toFixed(0)}% train / ${(data.split.test_size * 100).toFixed(0)}% test<br>
                     Stratified: ✅ Yes &nbsp;|&nbsp; Random State: ${data.split.random_state}`,
    },
  ];

  // Render steps with arrows between them
  pipelineEl.innerHTML = steps
    .map(
      (s) => `
        <div class="prep-step">
            <div class="prep-step-header">
                <span class="step-num">${s.num}</span>
                <span class="prep-step-icon">${s.icon}</span>
                <strong>${s.title}</strong>
            </div>
            <div class="prep-step-detail">${s.detail}</div>
        </div>
    `,
    )
    .join('<div class="prep-arrow">→</div>');

  // ── Train/Test Split Cards ──
  const splitCards = document.getElementById("splitCards");
  splitCards.style.display = "grid";

  const trainPct = ((1 - data.split.test_size) * 100).toFixed(0);
  const testPct = (data.split.test_size * 100).toFixed(0);

  // Training set card
  document.getElementById("trainSplitInfo").innerHTML = `
        <div class="split-stat">
            <div class="split-big">${data.split.train_count.toLocaleString()}</div>
            <div class="split-label">samples (${trainPct}%)</div>
        </div>
        <div class="split-bar">
            <div class="split-fill train-fill" style="width:${trainPct}%"></div>
        </div>
        <div class="split-meta">
            Shape: ${data.split.train_shape[0]} × ${data.split.train_shape[1]}<br>
            Features: ${data.split.train_shape[1]} | Target: ${data.target_column}
        </div>
    `;

  // Testing set card
  document.getElementById("testSplitInfo").innerHTML = `
        <div class="split-stat">
            <div class="split-big">${data.split.test_count.toLocaleString()}</div>
            <div class="split-label">samples (${testPct}%)</div>
        </div>
        <div class="split-bar">
            <div class="split-fill test-fill" style="width:${testPct}%"></div>
        </div>
        <div class="split-meta">
            Shape: ${data.split.test_shape[0]} × ${data.split.test_shape[1]}<br>
            Stratified split with random_state=${data.split.random_state}
        </div>
    `;

  // ── Encoding Details Table ──
  // Shows how each categorical value was encoded (e.g., "Male" → 1)
  const encodingCard = document.getElementById("encodingCard");
  encodingCard.style.display = "block";
  const tbody = document.getElementById("encodingTableBody");
  let rows = "";
  for (const [col, mapping] of Object.entries(data.encoding.mappings)) {
    for (const [orig, encoded] of Object.entries(mapping)) {
      rows += `<tr><td>${col}</td><td>${orig}</td><td>${encoded}</td></tr>`;
    }
  }
  tbody.innerHTML = rows;
}
