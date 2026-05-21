# ══════════════════════════════════════════════════════════════════════════════
# ml/pipeline.py — ML Pipeline (Core Machine Learning Logic)
# IS 108 - Business Intelligence Predictive Modeling
#
# This is the main ML orchestrator. It handles:
#   - Loading pre-trained KNN, SVM, ANN models from .pkl files
#   - Loading and previewing datasets
#   - Returning stored evaluation results (accuracy, precision, recall, F1, confusion matrix)
#   - Making predictions on new single inputs
#   - Building the prediction form field info
# ══════════════════════════════════════════════════════════════════════════════

# ─── Imports ────────────────────────────────────────────────────────────────
import os
import warnings
import pandas as pd
import numpy as np
import joblib                           # For loading .pkl model files
from .preprocessing import DataPreprocessor  # Data analysis & preprocessing utilities
from .evaluation import compare_models       # Compares metrics across models

# Suppress sklearn version mismatch warnings (models trained on 1.6.1, running on 1.8.0)
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')


# ══════════════════════════════════════════════════════════════════════════════
# CLASS: MLPipeline
# ══════════════════════════════════════════════════════════════════════════════

class MLPipeline:
    """Orchestrates the ML workflow with pre-trained models from .pkl files."""

    # ─── Constructor / Initialization ───────────────────────────────────────
    def __init__(self):
        self.preprocessor = DataPreprocessor()  # Handles data analysis & encoding
        self.original_df = None                 # Stores the loaded raw DataFrame
        self.processed_df = None                # (unused) Stores processed DataFrame
        self.models = {}                        # Dict of loaded models: {'KNN': model, 'SVM': model, 'ANN': model}
        self.results = {}                       # Stored evaluation results from training
        self.target_column = None               # Name of target column ('pass')
        self.selected_features = []             # List of feature column names
        self.encoding_info = {}                 # Label encoding mappings for categorical features
        self.training_done = False              # Flag: True if models are loaded and ready

        # Auto-load saved models from models/ directory on startup
        self._load_saved_models()

    # ─── Load Pre-Trained Models from .pkl Files ────────────────────────────
    def _load_saved_models(self):
        """Load pre-trained models from the models/ directory.
        
        Expected files in models/:
          - model_metadata.pkl   (target column, features, encoding info, results)
          - scaler.pkl           (StandardScaler fitted during training)
          - KNN_model.pkl        (Trained K-Nearest Neighbors model)
          - SVM_model.pkl        (Trained Support Vector Machine model)
          - ANN_model.pkl        (Trained Artificial Neural Network / MLP model)
        """
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        models_dir = os.path.join(base_dir, 'models')

        # Check if metadata file exists
        metadata_path = os.path.join(models_dir, 'model_metadata.pkl')
        if not os.path.exists(metadata_path):
            print("[MLPipeline] No saved models found in models/ directory.")
            return

        try:
            # ── Step 1: Load metadata (contains training config & results) ──
            metadata = joblib.load(metadata_path)
            self.target_column = metadata['target_column']
            self.selected_features = metadata['selected_features']
            self.encoding_info = metadata.get('encoding_info', {})
            self.results = metadata.get('results', {})

            # ── Step 2: Restore label encoders and scaler into preprocessor ──
            self.preprocessor.label_encoders = metadata['label_encoders']
            self.preprocessor.feature_names = metadata['feature_names']

            scaler_path = os.path.join(models_dir, 'scaler.pkl')
            if os.path.exists(scaler_path):
                self.preprocessor.scaler = joblib.load(scaler_path)

            # ── Step 3: Load each model file (KNN, SVM, ANN) ──
            for name in ['KNN', 'SVM', 'ANN']:
                model_path = os.path.join(models_dir, f'{name}_model.pkl')
                if os.path.exists(model_path):
                    self.models[name] = joblib.load(model_path)

            # Mark pipeline as ready if at least one model loaded
            if self.models:
                self.training_done = True
                print(f"[MLPipeline] Loaded {len(self.models)} pre-trained models: "
                      f"{list(self.models.keys())}")
        except Exception as e:
            print(f"[MLPipeline] Error loading saved models: {e}")
            self.models = {}
            self.training_done = False

    # ─── Load Dataset from File ─────────────────────────────────────────────
    def load_data(self, filepath):
        """Load dataset from CSV or Excel file and return analysis info.
        
        Supported formats: .csv, .xlsx, .xls
        Returns: dict with shape, columns, dtypes, missing values, stats
        """
        if filepath.endswith('.csv'):
            self.original_df = pd.read_csv(filepath)
        elif filepath.endswith(('.xlsx', '.xls')):
            self.original_df = pd.read_excel(filepath)
        else:
            raise ValueError("Unsupported file format. Use CSV or Excel.")
        return self.preprocessor.analyze(self.original_df)

    # ─── Get Paginated Dataset Preview ──────────────────────────────────────
    def get_preview(self, page=1, per_page=20):
        """Return paginated dataset rows for the data table.
        
        Returns: columns, rows (as lists), total row count, page count, current page
        """
        df = self.original_df
        if df is None:
            return {'rows': [], 'total': 0, 'pages': 0}

        # Calculate pagination indices
        start = (page - 1) * per_page
        end = start + per_page
        subset = df.iloc[start:end]

        return {
            'columns': list(df.columns),
            'rows': subset.values.tolist(),
            'total': len(df),
            'pages': int(np.ceil(len(df) / per_page)),
            'current_page': page
        }

    # ─── Get Evaluation Results ─────────────────────────────────────────────
    def get_evaluation_results(self):
        """Return stored evaluation results and model comparison.
        
        Results include per-model metrics (accuracy, precision, recall, F1, confusion matrix)
        and a comparison summary identifying the best model by F1-score.
        """
        if not self.training_done or not self.results:
            raise RuntimeError("No trained models available.")
        comparison = compare_models(self.results)
        return {
            'results': self.results,
            'comparison': comparison
        }

    # ─── Make a Single Prediction ───────────────────────────────────────────
    def predict_single(self, input_data):
        """Predict using all trained models on a single input.
        
        Args:
            input_data (dict): Feature values, e.g. {"Gender": "Male", "Age": 18, ...}
        
        Returns:
            dict: Per-model predictions with label, encoded value, and probabilities.
            Example: {"KNN": {"prediction": "Pass", "prediction_encoded": 1, "probabilities": [0.2, 0.8]}}
        """
        if not self.training_done:
            raise RuntimeError("No trained models available.")

        # ── Step 1: Build feature vector in the correct column order ──
        feature_vector = []
        for feat in self.selected_features:
            val = input_data.get(feat, 0)

            # If this feature is categorical, encode it using the saved LabelEncoder
            if feat in self.preprocessor.label_encoders:
                le = self.preprocessor.label_encoders[feat]
                if val in le.classes_:
                    val = le.transform([val])[0]
                else:
                    val = 0  # Default to 0 if unknown category
            feature_vector.append(float(val))

        # ── Step 2: Scale the feature vector using the saved StandardScaler ──
        arr = np.array([feature_vector])
        arr_scaled = self.preprocessor.scaler.transform(arr)

        # ── Step 3: Get predictions from each model ──
        predictions = {}
        for name, model in self.models.items():
            pred = int(model.predict(arr_scaled)[0])

            # Get prediction probabilities (if supported by the model)
            proba = None
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba(arr_scaled)[0].tolist()

            # Decode the numeric prediction back to the original label (e.g., 0 → "Low")
            if self.target_column in self.preprocessor.label_encoders:
                le = self.preprocessor.label_encoders[self.target_column]
                pred_label = le.inverse_transform([pred])[0]
            else:
                pred_label = str(pred)

            predictions[name] = {
                'prediction': pred_label,          # Human-readable label ("Fail"/"Pass")
                'prediction_encoded': pred,        # Numeric encoded value (0/1)
                'probabilities': proba             # Confidence per class [p_fail, p_pass]
            }
        return predictions

    # ─── Get Prediction Form Info ───────────────────────────────────────────
    def get_feature_form_info(self):
        """Return info needed to dynamically build the prediction input form.
        
        For each feature:
          - Categorical → returns options list (dropdown)
          - Numerical → returns min, max, mean (number input with slider)
        """
        form_fields = []
        for feat in self.selected_features:
            if feat in self.preprocessor.label_encoders:
                # Categorical feature: provide dropdown options
                le = self.preprocessor.label_encoders[feat]
                form_fields.append({
                    'name': feat,
                    'type': 'categorical',
                    'options': le.classes_.tolist()
                })
            else:
                # Numerical feature: provide range and default value
                col = None
                if self.original_df is not None and feat in self.original_df.columns:
                    col = self.original_df[feat]
                form_fields.append({
                    'name': feat,
                    'type': 'numerical',
                    'min': float(col.min()) if col is not None else 0,
                    'max': float(col.max()) if col is not None else 100,
                    'mean': round(float(col.mean()), 2) if col is not None else 0
                })
        return form_fields
