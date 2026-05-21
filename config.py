# ══════════════════════════════════════════════════════════════════════════════
# config.py — Application Configuration
# IS 108 - Business Intelligence Predictive Modeling
# Stores all app-wide settings: paths, file limits, allowed extensions.
# ══════════════════════════════════════════════════════════════════════════════

import os


class Config:
    # Secret key for Flask session security
    SECRET_KEY = os.environ.get('SECRET_KEY', 'is108-predictpro-2025')

    # Base directory of the project (where this file lives)
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    # Folder where user-uploaded CSV/Excel files are saved
    UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')

    # Folder where the default dataset (StudentsPerformance.csv) lives
    DATA_FOLDER = os.path.join(BASE_DIR, 'data')

    # Folder where pre-trained .pkl model files are stored
    MODELS_FOLDER = os.path.join(BASE_DIR, 'models')

    # Allowed file extensions for dataset upload
    ALLOWED_EXTENSIONS = {'csv', 'xlsx', 'xls'}

    # Maximum upload file size (16 MB)
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max
