"""
DGA (Dissolved Gas Analysis) Model Training
Health Index Prediction + Fault Classification

Author: Gökay
"""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    r2_score, 
    mean_absolute_error, 
    mean_squared_error,
    classification_report,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix
)

try:
    from xgboost import XGBRegressor, XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


# Paths
SPLITS_DIR = Path("data/splits")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results/metrics")


def train_dga_models() -> dict:
    """
    Train models for DGA transformer health analysis.
    
    Two models:
    1. Health Index Regression (0-100 score)
    2. Fault Type Classification (Rogers/Duval based)
    
    Returns:
        Dictionary with trained models and metrics
    """
    print("\n" + "=" * 60)
    print("🤖 TRAINING: DGA Transformer Health Models")
    print("=" * 60)
    
    # Load preprocessed data
    splits_file = SPLITS_DIR / "dataset1_dga_splits.pkl"
    
    if not splits_file.exists():
        print("❌ Preprocessed splits not found!")
        print("   Run: python main.py --mode preprocess")
        return None
    
    data = joblib.load(splits_file)
    
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    
    print(f"📊 Data loaded:")
    print(f"   Train: {len(X_train)} samples")
    print(f"   Test: {len(X_test)} samples")
    print(f"   Features: {len(data['feature_names'])}")
    
    results = {}
    
    # ====================================
    # Model 1: Health Index Regression
    # ====================================
    print("\n" + "-" * 40)
    print("📈 Training Health Index Regressor...")
    print("-" * 40)
    
    # Random Forest Regressor
    rf_health = RandomForestRegressor(
        n_estimators=500,
        max_depth=20,
        min_samples_split=10,
        min_samples_leaf=4,
        random_state=42,
        n_jobs=-1
    )
    rf_health.fit(X_train, y_train)
    
    rf_pred = rf_health.predict(X_test)
    
    print(f"🌲 Random Forest:")
    print(f"   R² Score: {r2_score(y_test, rf_pred):.4f}")
    print(f"   MAE: {mean_absolute_error(y_test, rf_pred):.2f}")
    print(f"   RMSE: {np.sqrt(mean_squared_error(y_test, rf_pred)):.2f}")
    
    # XGBoost Regressor
    if HAS_XGBOOST:
        xgb_health = XGBRegressor(
            n_estimators=500,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbosity=0
        )
        xgb_health.fit(X_train, y_train)
        
        xgb_pred = xgb_health.predict(X_test)
        
        print(f"\n🚀 XGBoost:")
        print(f"   R² Score: {r2_score(y_test, xgb_pred):.4f}")
        print(f"   MAE: {mean_absolute_error(y_test, xgb_pred):.2f}")
        print(f"   RMSE: {np.sqrt(mean_squared_error(y_test, xgb_pred)):.2f}")
        
        # Ensemble
        ensemble_pred = 0.6 * rf_pred + 0.4 * xgb_pred
    else:
        xgb_health = None
        ensemble_pred = rf_pred
    
    # Final ensemble metrics
    r2 = r2_score(y_test, ensemble_pred)
    mae = mean_absolute_error(y_test, ensemble_pred)
    rmse = np.sqrt(mean_squared_error(y_test, ensemble_pred))
    
    print(f"\n🎯 Ensemble Performance:")
    print(f"   R² Score: {r2:.4f}")
    print(f"   MAE: {mae:.2f}")
    print(f"   RMSE: {rmse:.2f}")
    
    # Calculate accuracy within tolerance
    tolerance_10 = np.mean(np.abs(y_test - ensemble_pred) <= 10) * 100
    print(f"   Within ±10 points: {tolerance_10:.1f}%")
    
    results['health_metrics'] = {
        'r2': float(r2),
        'mae': float(mae),
        'rmse': float(rmse),
        'within_10_pct': float(tolerance_10)
    }
    
    # Feature importance
    print("\n🔍 Top 10 Features for Health Index:")
    importance_df = pd.DataFrame({
        'feature': data['feature_names'],
        'importance': rf_health.feature_importances_
    }).sort_values('importance', ascending=False)
    
    for i, row in importance_df.head(10).iterrows():
        print(f"   {row['feature']}: {row['importance']:.4f}")
    
    results['health_feature_importance'] = importance_df
    
    # ====================================
    # Model 2: Fault Type Classification
    # ====================================
    print("\n" + "-" * 40)
    print("🔧 Training Fault Type Classifier...")
    print("-" * 40)
    
    # Create fault labels from health index
    # Low health = higher chance of fault
    def health_to_category(health_values):
        """Convert health values to risk categories"""
        categories = []
        for h in health_values:
            if h <= 40:
                categories.append('Critical')
            elif h <= 60:
                categories.append('High_Risk')
            elif h <= 80:
                categories.append('Medium_Risk')
            else:
                categories.append('Low_Risk')
        return categories
    
    y_train_fault = health_to_category(y_train.values if hasattr(y_train, 'values') else y_train)
    y_test_fault = health_to_category(y_test.values if hasattr(y_test, 'values') else y_test)
    
    # Encode labels
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y_train_encoded = le.fit_transform(y_train_fault)
    y_test_encoded = le.transform(y_test_fault)
    
    # Random Forest Classifier
    rf_fault = RandomForestClassifier(
        n_estimators=500,
        max_depth=15,
        min_samples_split=10,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    rf_fault.fit(X_train, y_train_encoded)
    
    fault_pred = rf_fault.predict(X_test)
    fault_accuracy = accuracy_score(y_test_encoded, fault_pred)
    fault_balanced_acc = balanced_accuracy_score(y_test_encoded, fault_pred)
    
    print(f"\n📊 Fault Classification Results:")
    print(f"   Accuracy: {fault_accuracy:.4f}")
    print(f"   Balanced Accuracy: {fault_balanced_acc:.4f}")
    print("\n" + classification_report(
        y_test_encoded, 
        fault_pred, 
        target_names=le.classes_
    ))
    
    results['fault_metrics'] = {
        'accuracy': float(fault_accuracy),
        'balanced_accuracy': float(fault_balanced_acc),
        'class_names': list(le.classes_)
    }
    
    # ====================================
    # Save Models
    # ====================================
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    
    joblib.dump(rf_health, MODELS_DIR / 'dga_health_rf.pkl')
    print(f"\n💾 Saved: models/dga_health_rf.pkl")
    
    if HAS_XGBOOST and xgb_health is not None:
        joblib.dump(xgb_health, MODELS_DIR / 'dga_health_xgb.pkl')
        print(f"💾 Saved: models/dga_health_xgb.pkl")
    
    joblib.dump(rf_fault, MODELS_DIR / 'dga_fault_classifier.pkl')
    joblib.dump(le, MODELS_DIR / 'dga_fault_label_encoder.pkl')
    print(f"💾 Saved: models/dga_fault_classifier.pkl")
    
    # Save metrics
    import json
    metrics = {
        'health_regression': results['health_metrics'],
        'fault_classification': results['fault_metrics']
    }
    
    with open(RESULTS_DIR / 'dga_model_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"💾 Saved: results/metrics/dga_model_metrics.json")
    
    # Save feature importance
    importance_df.to_csv(RESULTS_DIR / 'dga_feature_importance.csv', index=False)
    
    print("\n✅ DGA model training complete!")
    
    results['rf_health'] = rf_health
    results['xgb_health'] = xgb_health
    results['rf_fault'] = rf_fault
    results['label_encoder'] = le
    
    return results


if __name__ == "__main__":
    train_dga_models()
