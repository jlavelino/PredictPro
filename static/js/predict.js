/* ══════════════════════════════════════════════════════════════════════════
 * predict.js — Prediction Module
 * IS 108 - Business Intelligence Predictive Modeling
 *
 * Handles the "Predict" tab:
 *   - Building the prediction input form dynamically
 *   - Collecting user input and sending to /api/predict
 *   - Displaying results (Pass/Fail) with confidence bars
 * ══════════════════════════════════════════════════════════════════════════ */

/* ═══ Initialize Predict Button ═══ */
document.addEventListener("DOMContentLoaded", () => {
  document
    .getElementById("btnPredict")
    .addEventListener("click", makePrediction);
});

/* ═══ Load Prediction Form Fields ═══
 * Calls /api/predict/form-info to get feature list.
 * Creates dropdowns for categorical, number inputs for numerical.
 */
async function loadPredictionForm() {
  try {
    const data = await api("/api/predict/form-info");
    const form = document.getElementById("predictForm");
    form.innerHTML = data.fields
      .map((field) => {
        if (field.type === "categorical") {
          // Dropdown for categorical features (Gender, SchoolType, etc.)
          return `
                    <div class="form-field">
                        <label>${field.name}</label>
                        <select class="select-input" data-feature="${field.name}">
                            ${field.options.map((o) => `<option value="${o}">${o}</option>`).join("")}
                        </select>
                    </div>
                `;
        } else {
          // Number input for numerical features (Age, StudyHours, etc.)
          return `
                    <div class="form-field">
                        <label>${field.name}</label>
                        <input type="number" class="text-input" data-feature="${field.name}"
                               value="${field.mean}" min="${field.min}" max="${field.max}"
                               step="any" placeholder="${field.mean}">
                    </div>
                `;
        }
      })
      .join("");
  } catch (err) {
    document.getElementById("predictForm").innerHTML =
      '<p style="color:var(--text-muted)">No models loaded. Place .pkl files in models/ folder and restart.</p>';
  }
}

/* ═══ Make Prediction ═══
 * Gathers form inputs, sends to /api/predict, displays results per model.
 */
async function makePrediction() {
  if (!AppState.trained) {
    showToast("No trained models loaded", "error");
    return;
  }

  // Step 1: Gather all input values from the form
  const inputs = {};
  document.querySelectorAll("#predictForm [data-feature]").forEach((el) => {
    const name = el.dataset.feature;
    const val = el.value;
    inputs[name] = el.type === "number" ? parseFloat(val) : val;
  });

  try {
    showLoading("Making predictions...");

    // Step 2: Send prediction request to API
    const data = await api("/api/predict", {
      method: "POST",
      body: { input: inputs },
    });

    // Step 3: Display results for each model (KNN, SVM, ANN)
    const container = document.getElementById("predictionResults");
    container.style.display = "grid";

    const models = ["KNN", "SVM", "ANN"];
    models.forEach((m) => {
      const pred = data.predictions[m];
      const resultEl = document.getElementById(`predResult${m}`);
      const confEl = document.getElementById(`predConf${m}`);

      // Show predicted label
      resultEl.textContent = pred.prediction;

      // Color: Fail=red, Pass=green
      let colorClass = "average";
      if (pred.prediction === "Fail") colorClass = "low";
      else if (pred.prediction === "Pass") colorClass = "high";
      resultEl.className = "pred-result " + colorClass;

      // Confidence bar (if probabilities available)
      if (pred.probabilities) {
        const maxProb = Math.max(...pred.probabilities);
        let barColor = "var(--warning)";
        if (pred.prediction === "Fail") barColor = "var(--danger)";
        else if (pred.prediction === "Pass") barColor = "var(--success)";

        confEl.innerHTML = `
                    Confidence: ${(maxProb * 100).toFixed(1)}%
                    <div class="confidence-bar">
                        <div class="confidence-fill" style="width:${maxProb * 100}%;
                             background: ${barColor}"></div>
                    </div>
                `;
      }
    });

    showToast("Predictions complete!", "success");
  } catch (err) {
    showToast(err.message, "error");
  } finally {
    hideLoading();
  }
}

/* ═══ Auto-Load Form on Tab Click ═══ */
const predictNav = document.getElementById("nav-predict");
if (predictNav) {
  predictNav.addEventListener("click", () => {
    if (AppState.trained) loadPredictionForm();
  });
}
