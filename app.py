# ══════════════════════════════════════════════════════════════════════════════
# app.py — Main Flask Application (Entry Point)
# IS 108 - Business Intelligence Predictive Modeling
# This is the main server file. It handles all API routes for:
#   - Dataset upload & loading
#   - Data preview & info
#   - Preprocessing info
#   - Model evaluation results
#   - Single-input predictions
# ══════════════════════════════════════════════════════════════════════════════

# ─── Imports ────────────────────────────────────────────────────────────────
import os
import traceback
from flask import Flask, render_template, request, jsonify
from config import Config              # App configuration (paths, limits, etc.)
from ml.pipeline import MLPipeline     # ML pipeline (loads models, makes predictions)

# ─── App Initialization ────────────────────────────────────────────────────
app = Flask(__name__)
app.config.from_object(Config)

# Ensure required folders exist (uploads/ and data/)
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['DATA_FOLDER'], exist_ok=True)

# Global ML pipeline instance — loads pre-trained .pkl models on startup
pipeline = MLPipeline()


# ─── File Validation Helper ─────────────────────────────────────────────────
def allowed_file(filename):
    """Check if the uploaded file has an allowed extension (csv, xlsx, xls)."""
    return '.' in filename and \
        filename.rsplit('.', 1)[1].lower() in Config.ALLOWED_EXTENSIONS


# ══════════════════════════════════════════════════════════════════════════════
# ROUTE: Main Page (serves the single-page application)
# ══════════════════════════════════════════════════════════════════════════════
@app.route('/')
def index():
    """Render the main HTML page (index.html)."""
    return render_template('index.html')


# ══════════════════════════════════════════════════════════════════════════════
# API: Dataset Upload & Loading
# These endpoints handle importing data into the application.
# ══════════════════════════════════════════════════════════════════════════════

@app.route('/api/upload', methods=['POST'])
def upload_dataset():
    """Upload a CSV or Excel file from the user's computer.
    
    - Validates that a file was provided and has an allowed extension
    - Saves the file to the uploads/ folder
    - Loads it into the ML pipeline for analysis
    - Returns dataset info (shape, columns, dtypes, etc.)
    """
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        f = request.files['file']
        if f.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        if not allowed_file(f.filename):
            return jsonify({'error': 'Invalid file type. Use CSV or Excel.'}), 400

        # Save the uploaded file to the uploads/ directory
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], f.filename)
        f.save(filepath)

        # Load into pipeline and return dataset analysis
        info = pipeline.load_data(filepath)
        return jsonify({'success': True, 'filename': f.filename, 'info': info})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/load-default', methods=['POST'])
def load_default():
    """Load the bundled default dataset (data/StudentsPerformance.csv).

    If the file doesn't exist, returns a 404 error.
    """
    try:
        filepath = os.path.join(app.config['DATA_FOLDER'],
                                'StudentsPerformance.csv')
        if not os.path.exists(filepath):
            return jsonify({'error': 'Default dataset not found. '
                            'Place StudentsPerformance.csv in the data/ folder.'}), 404
        info = pipeline.load_data(filepath)
        return jsonify({'success': True,
                        'filename': 'StudentsPerformance.csv',
                'info': info})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/dataset/preview')
def dataset_preview():
    """Return paginated dataset rows for the data table preview.
    
    Query params:
      - page (int): Page number (default 1)
      - per_page (int): Rows per page (default 20)
    Returns: columns, rows, total count, page count, current page
    """
    try:
        page = request.args.get('page', 1, type=int)
        per_page = request.args.get('per_page', 20, type=int)
        data = pipeline.get_preview(page, per_page)
        return jsonify(data)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/dataset/info')
def dataset_info():
    """Return dataset metadata and statistics (shape, dtypes, missing values, etc.)."""
    try:
        if pipeline.original_df is None:
            return jsonify({'error': 'No dataset loaded'}), 400
        info = pipeline.preprocessor.analyze(pipeline.original_df)
        return jsonify(info)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ══════════════════════════════════════════════════════════════════════════════
# API: Preprocessing Info
# Returns details about how the data was preprocessed before training.
# ══════════════════════════════════════════════════════════════════════════════

@app.route('/api/preprocessing-info')
def preprocessing_info():
    """Return preprocessing details shown on the Dataset tab.
    
    Includes:
      - Missing values handling strategy and status
      - Categorical encoding method and column mappings
      - Feature scaling method (StandardScaler)
      - Train/test split configuration (80/20, stratified)
    """
    try:
        if not pipeline.training_done:
            return jsonify({'error': 'No trained models loaded'}), 400

        # Dataset size and split parameters used during training
        total_rows = 2000  # dataset size used during training
        test_size = 0.2
        train_count = int(total_rows * (1 - test_size))
        test_count = total_rows - train_count
        num_features = len(pipeline.selected_features)

        info = {
            # Step 1: Missing values
            'missing_values': {
                'strategy': 'Auto (median for numeric, mode for categorical)',
                'total_missing': 0,
                'status': 'No missing values detected'
            },
            # Step 2: Categorical encoding (Label Encoding)
            'encoding': {
                'method': 'Label Encoding',
                'columns_encoded': list(pipeline.encoding_info.keys()),
                'mappings': pipeline.encoding_info
            },
            # Step 3: Feature scaling (StandardScaler / z-score)
            'scaling': {
                'method': 'StandardScaler (z-score normalization)',
                'features_scaled': num_features
            },
            # Step 4: Train/test split
            'split': {
                'total_rows': total_rows,
                'test_size': test_size,
                'train_count': train_count,
                'test_count': test_count,
                'train_shape': [train_count, num_features],
                'test_shape': [test_count, num_features],
                'random_state': 42,
                'stratified': True
            },
            'target_column': pipeline.target_column,
            'features': pipeline.selected_features
        }
        return jsonify(info)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ══════════════════════════════════════════════════════════════════════════════
# API: Model Status
# Returns the current state of loaded models (used by the sidebar status bar).
# ══════════════════════════════════════════════════════════════════════════════

@app.route('/api/model-status')
def model_status():
    """Return the current state of loaded models.
    
    Used by the frontend to show the status bar and model status card.
    Returns: models_loaded (bool), model names, target column, features, encoding info
    """
    return jsonify({
        'models_loaded': pipeline.training_done,
        'models': list(pipeline.models.keys()),
        'target_column': pipeline.target_column,
        'features': pipeline.selected_features,
        'encoding_info': pipeline.encoding_info
    })


# ══════════════════════════════════════════════════════════════════════════════
# API: Model Evaluation
# Returns accuracy, precision, recall, F1-score, confusion matrix for each model.
# ══════════════════════════════════════════════════════════════════════════════

@app.route('/api/evaluate')
def evaluate():
    """Return evaluation results for all models (KNN, SVM, ANN).
    
    Returns metrics from the stored results (computed during training in Colab):
      - accuracy, precision, recall, f1_score
      - confusion_matrix (2x2 array: [[TN, FP], [FN, TP]])
      - class_labels
      - comparison summary with best model
    """
    try:
        if not pipeline.training_done:
            return jsonify({'error': 'No trained models loaded'}), 400
        data = pipeline.get_evaluation_results()
        return jsonify(data)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ══════════════════════════════════════════════════════════════════════════════
# API: Prediction
# Make predictions using all three trained models on a single input.
# ══════════════════════════════════════════════════════════════════════════════

@app.route('/api/predict', methods=['POST'])
def predict():
    """Make predictions with all trained models (KNN, SVM, ANN).
    
    Request body (JSON):
      { "input": { "Gender": "Male", "Age": 18, "StudyHoursPerWeek": 15, ... } }
    
    Returns: prediction label (Pass/Fail), encoded value, probabilities
    for each model.
    """
    try:
        if not pipeline.training_done:
            return jsonify({'error': 'No trained models loaded'}), 400
        body = request.get_json() or {}
        input_data = body.get('input', {})
        predictions = pipeline.predict_single(input_data)
        return jsonify({'success': True, 'predictions': predictions})
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/api/predict/form-info')
def predict_form():
    """Return feature info for building the prediction input form.
    
    For each feature, returns:
      - Categorical: name, type='categorical', options list
      - Numerical: name, type='numerical', min, max, mean
    Used by predict.js to dynamically build the form fields.
    """
    try:
        if not pipeline.training_done:
            return jsonify({'error': 'No trained models loaded'}), 400
        fields = pipeline.get_feature_form_info()
        return jsonify({'fields': fields})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ══════════════════════════════════════════════════════════════════════════════
# Run the Flask Development Server
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    app.run(debug=True, port=5000)
