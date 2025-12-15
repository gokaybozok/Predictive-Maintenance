"""
Configuration and Hyperparameters

Author: Gökay
"""

from pathlib import Path

# ============================================
# Paths
# ============================================
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
DATA_SPLITS_DIR = DATA_DIR / "splits"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
METRICS_DIR = RESULTS_DIR / "metrics"

# ============================================
# Random State (for reproducibility)
# ============================================
RANDOM_STATE = 42

# ============================================
# Data Split
# ============================================
TEST_SIZE = 0.2
VAL_SIZE = 0.1  # For LSTM validation during training

# ============================================
# Random Forest Hyperparameters
# ============================================
RF_PARAMS = {
    'n_estimators': 500,
    'max_depth': 20,
    'min_samples_split': 10,
    'min_samples_leaf': 4,
    'class_weight': 'balanced',
    'random_state': RANDOM_STATE,
    'n_jobs': -1
}

RF_REGRESSOR_PARAMS = {
    'n_estimators': 500,
    'max_depth': 20,
    'min_samples_split': 10,
    'min_samples_leaf': 4,
    'random_state': RANDOM_STATE,
    'n_jobs': -1
}

# ============================================
# XGBoost Hyperparameters
# ============================================
XGB_PARAMS = {
    'n_estimators': 500,
    'max_depth': 8,
    'learning_rate': 0.05,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': RANDOM_STATE,
    'n_jobs': -1,
    'verbosity': 0
}

XGB_REGRESSOR_PARAMS = {
    'n_estimators': 500,
    'max_depth': 8,
    'learning_rate': 0.05,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': RANDOM_STATE,
    'n_jobs': -1,
    'verbosity': 0
}

# ============================================
# LSTM Hyperparameters
# ============================================
LSTM_PARAMS = {
    'units_1': 128,
    'units_2': 64,
    'dropout': 0.3,
    'dense_units': 32,
    'final_dropout': 0.4,
    'learning_rate': 0.001,
    'batch_size': 64,
    'epochs': 50,
    'patience': 10  # Early stopping
}

# Time series parameters
SEQUENCE_LENGTH = 96  # 24 hours at 15-min intervals
FORECAST_HORIZON = 12  # 3 hours ahead

# ============================================
# DGA Thresholds
# ============================================
DGA_THRESHOLDS = {
    'critical_health': 40,
    'warning_health': 60,
    'good_health': 80,
    'tdcg_warning': 720,
    'tdcg_critical': 1920,
    'acetylene_warning': 5,
    'acetylene_critical': 35
}

# ============================================
# SAIDI/SAIFI Benchmarks
# ============================================
SAIDI_BENCHMARK = 45.0  # minutes/customer/year (urban)
SAIFI_BENCHMARK = 1.0   # interruptions/customer/year (urban)

# ============================================
# Model Performance Targets
# ============================================
PERFORMANCE_TARGETS = {
    'dga_health_r2': 0.85,
    'lstm_accuracy': 0.85,
    'ai4i_accuracy': 0.93,
    'fault_accuracy': 0.88
}

# ============================================
# Ensemble Weights
# ============================================
ENSEMBLE_WEIGHTS = {
    'rf_weight': 0.4,
    'xgb_weight': 0.6
}
