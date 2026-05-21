# ══════════════════════════════════════════════════════════════════════════════
# ml/preprocessing.py — Data Preprocessing Module
# IS 108 - Business Intelligence Predictive Modeling
#
# Handles all data preprocessing steps:
#   - Dataset analysis (shape, dtypes, missing values, statistics)
#   - Missing value handling (auto/mean/median/mode/drop)
#   - Categorical encoding (Label Encoding)
#   - Feature scaling (StandardScaler / z-score normalization)
#   - Train/test split (with stratification)
# ══════════════════════════════════════════════════════════════════════════════

# ─── Imports ────────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split


# ══════════════════════════════════════════════════════════════════════════════
# CLASS: DataPreprocessor
# ══════════════════════════════════════════════════════════════════════════════

class DataPreprocessor:
    """Handles all data preprocessing: missing values, encoding, scaling, splitting."""

    # ─── Constructor ────────────────────────────────────────────────────────
    def __init__(self):
        self.label_encoders = {}       # Stores LabelEncoder objects per column
        self.scaler = None             # StandardScaler fitted during training
        self.feature_names = []        # List of feature column names (in order)
        self.categorical_columns = []  # List of categorical column names
        self.numerical_columns = []    # List of numerical column names
        self.log = []                  # Preprocessing log messages

    # ─── Dataset Analysis ───────────────────────────────────────────────────
    def analyze(self, df):
        """Return comprehensive dataset information.
        
        Analyzes the DataFrame and returns:
          - shape (rows, columns)
          - column names, data types
          - missing value counts per column
          - categorical columns with value counts
          - numerical columns with mean, std, min, max, median
        """
        info = {
            'shape': list(df.shape),
            'columns': list(df.columns),
            'dtypes': {c: str(d) for c, d in df.dtypes.items()},
            'missing': {c: int(v) for c, v in df.isnull().sum().items()},
            'total_missing': int(df.isnull().sum().sum()),
            'categorical': [],
            'numerical': [],
            'stats': {}
        }

        for col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                # ── Categorical column: get unique count, top value, frequencies ──
                info['categorical'].append(col)
                vc = df[col].value_counts()
                info['stats'][col] = {
                    'type': 'categorical',
                    'unique': int(df[col].nunique()),
                    'top': str(vc.index[0]) if len(vc) > 0 else 'N/A',
                    'freq': int(vc.iloc[0]) if len(vc) > 0 else 0,
                    'values': {str(k): int(v) for k, v in vc.head(10).items()}
                }
            else:
                # ── Numerical column: get mean, std, min, max, median ──
                info['numerical'].append(col)
                try:
                    col_data = pd.to_numeric(df[col], errors='coerce')
                    info['stats'][col] = {
                        'type': 'numerical',
                        'mean': round(float(col_data.mean()), 2) if not col_data.isnull().all() else 0,
                        'std': round(float(col_data.std()), 2) if not col_data.isnull().all() else 0,
                        'min': round(float(col_data.min()), 2) if not col_data.isnull().all() else 0,
                        'max': round(float(col_data.max()), 2) if not col_data.isnull().all() else 0,
                        'median': round(float(col_data.median()), 2) if not col_data.isnull().all() else 0
                    }
                except Exception:
                    info['stats'][col] = {
                        'type': 'numerical',
                        'mean': 0, 'std': 0, 'min': 0, 'max': 0, 'median': 0
                    }
        return info

    # ─── Handle Missing Values ──────────────────────────────────────────────
    def handle_missing(self, df, strategy='auto'):
        """Handle missing values in the dataset.
        
        Strategies:
          - 'auto': median for numeric columns, mode for categorical columns
          - 'mean': fill with column mean (numeric) or mode (categorical)
          - 'median': fill with column median (numeric) or mode (categorical)
          - 'mode': fill all columns with the most frequent value
          - 'drop': remove rows with any missing values
        """
        self.log.append(f"Handling missing values with strategy: {strategy}")
        df = df.copy()
        if strategy == 'drop':
            before = len(df)
            df = df.dropna()
            self.log.append(f"Dropped {before - len(df)} rows with missing values")
        else:
            for col in df.columns:
                if df[col].isnull().sum() > 0:
                    if strategy == 'auto':
                        if not pd.api.types.is_numeric_dtype(df[col]):
                            fill = df[col].mode()[0] if len(df[col].mode()) > 0 else 'Unknown'
                            df[col] = df[col].fillna(fill)
                            self.log.append(f"  {col}: filled with mode '{fill}'")
                        else:
                            fill = df[col].median()
                            df[col] = df[col].fillna(fill)
                            self.log.append(f"  {col}: filled with median {fill}")
                    elif strategy == 'mean':
                        if pd.api.types.is_numeric_dtype(df[col]):
                            df[col] = df[col].fillna(df[col].mean())
                        else:
                            df[col] = df[col].fillna(df[col].mode()[0])
                    elif strategy == 'median':
                        if pd.api.types.is_numeric_dtype(df[col]):
                            df[col] = df[col].fillna(df[col].median())
                        else:
                            df[col] = df[col].fillna(df[col].mode()[0])
                    elif strategy == 'mode':
                        df[col] = df[col].fillna(df[col].mode()[0])
        return df

    # ─── Encode Categorical Features ────────────────────────────────────────
    def encode_categorical(self, df, target_col=None):
        """Label-encode all categorical (object/category) columns.
        
        Uses sklearn's LabelEncoder to convert text values to numbers.
        Example: "Male" → 1, "Female" → 0
        
        Returns: (encoded_df, encoding_info_dict)
        """
        df = df.copy()
        self.label_encoders = {}
        cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        self.categorical_columns = cat_cols
        encoded_info = {}

        for col in cat_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self.label_encoders[col] = le

            # Store the mapping (e.g., {"Male": 1, "Female": 0})
            mapping = dict(zip(le.classes_, le.transform(le.classes_)))
            encoded_info[col] = {str(k): int(v) for k, v in mapping.items()}
            self.log.append(f"  Encoded '{col}': {len(le.classes_)} categories")

        return df, encoded_info

    # ─── Scale Features ─────────────────────────────────────────────────────
    def scale_features(self, X_train, X_test):
        """Apply StandardScaler (z-score normalization) to features.
        
        Formula: z = (x - mean) / std
        The scaler is fitted on training data and applied to both train and test.
        """
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        self.log.append(f"Applied StandardScaler to {X_train.shape[1]} features")
        return X_train_scaled, X_test_scaled

    # ─── Split Dataset into Train/Test ──────────────────────────────────────
    def split_data(self, df, target_col, test_size=0.2, random_state=42):
        """Split the dataset into training and testing sets.
        
        Uses stratified splitting to maintain class distribution.
        Default: 80% train, 20% test, random_state=42 for reproducibility.
        """
        X = df.drop(columns=[target_col])
        y = df[target_col]
        self.feature_names = list(X.columns)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        self.log.append(
            f"Split data: train={len(X_train)}, test={len(X_test)} "
            f"(test_size={test_size})"
        )
        return X_train, X_test, y_train, y_test

    # ─── Log Utilities ──────────────────────────────────────────────────────
    def get_log(self):
        """Return the list of preprocessing log messages."""
        return list(self.log)

    def clear_log(self):
        """Clear all preprocessing log messages."""
        self.log = []
