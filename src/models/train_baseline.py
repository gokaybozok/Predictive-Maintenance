"""
AI4I 2020 Baseline Model Training
Quick-win model to demonstrate ML viability

Author: Gökay
"""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, 
    roc_auc_score, 
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
    f1_score
)

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    print("⚠️ XGBoost not installed, using RandomForest only")

try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False
    print("⚠️ imbalanced-learn not installed, skipping SMOTE")


# Paths
SPLITS_DIR = Path("data/splits")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results/metrics")


def train_baseline_ai4i(use_smote: bool = True) -> dict:
    """
    Train baseline model on AI4I 2020 dataset.
    
    This is the "quick win" model - fastest to train and 
    proves ML viability for predictive maintenance.
    
    Expected accuracy: 95-98%
    
    Args:
        use_smote: Whether to apply SMOTE for class balancing
    
    Returns:
        Dictionary with trained models and metrics
    """
    print("\n" + "=" * 60)
    print("🤖 TRAINING: AI4I 2020 Baseline Model")
    print("=" * 60)
    
    # Load preprocessed data
    splits_file = SPLITS_DIR / "dataset3_ai4i_splits.pkl"
    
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
    print(f"   Class balance: {dict(y_train.value_counts())}")
    
    # Apply SMOTE for class imbalance
    if use_smote and HAS_SMOTE:
        print("\n🔄 Applying SMOTE for class balancing...")
        smote = SMOTE(random_state=42)
        X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
        print(f"   After SMOTE: {len(X_train_balanced)} samples")
    else:
        X_train_balanced = X_train
        y_train_balanced = y_train
    
    # ====================================
    # Train Random Forest
    # ====================================
    print("\n🌲 Training Random Forest...")
    
    rf = RandomForestClassifier(
        n_estimators=500,
        max_depth=20,
        min_samples_split=10,
        min_samples_leaf=4,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1,
        verbose=0
    )
    rf.fit(X_train_balanced, y_train_balanced)
    
    rf_proba = rf.predict_proba(X_test)[:, 1]
    rf_pred = rf.predict(X_test)
    
    print(f"   RF Accuracy: {accuracy_score(y_test, rf_pred):.4f}")
    print(f"   RF Balanced Accuracy: {balanced_accuracy_score(y_test, rf_pred):.4f}")
    print(f"   RF ROC-AUC: {roc_auc_score(y_test, rf_proba):.4f}")
    
    # ====================================
    # Train XGBoost (if available)
    # ====================================
    if HAS_XGBOOST:
        print("\n🚀 Training XGBoost...")
        
        # Calculate scale_pos_weight for imbalanced data
        neg_count = (y_train == 0).sum()
        pos_count = (y_train == 1).sum()
        scale_pos_weight = neg_count / pos_count if pos_count > 0 else 1
        
        xgb = XGBClassifier(
            n_estimators=500,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            n_jobs=-1,
            eval_metric='logloss',
            verbosity=0
        )
        xgb.fit(X_train_balanced, y_train_balanced)
        
        xgb_proba = xgb.predict_proba(X_test)[:, 1]
        xgb_pred = xgb.predict(X_test)
        
        print(f"   XGB Accuracy: {accuracy_score(y_test, xgb_pred):.4f}")
        print(f"   XGB Balanced Accuracy: {balanced_accuracy_score(y_test, xgb_pred):.4f}")
        print(f"   XGB ROC-AUC: {roc_auc_score(y_test, xgb_proba):.4f}")
        
        # ====================================
        # Ensemble Predictions
        # ====================================
        print("\n🎯 Creating Ensemble...")
        
        ensemble_proba = 0.6 * rf_proba + 0.4 * xgb_proba
        ensemble_pred = (ensemble_proba > 0.5).astype(int)
    else:
        xgb = None
        ensemble_proba = rf_proba
        ensemble_pred = rf_pred
    
    # ====================================
    # Evaluation
    # ====================================
    print("\n" + "=" * 60)
    print("📈 FINAL RESULTS")
    print("=" * 60)
    
    accuracy = accuracy_score(y_test, ensemble_pred)
    balanced_acc = balanced_accuracy_score(y_test, ensemble_pred)
    f1 = f1_score(y_test, ensemble_pred)
    roc_auc = roc_auc_score(y_test, ensemble_proba)
    
    print(f"\n🎯 Ensemble Performance:")
    print(f"   Accuracy:  {accuracy:.4f}")
    print(f"   Balanced Accuracy: {balanced_acc:.4f}")
    print(f"   F1-Score:  {f1:.4f}")
    print(f"   ROC-AUC:   {roc_auc:.4f}")
    
    print("\n📊 Classification Report:")
    print(classification_report(y_test, ensemble_pred, 
                                target_names=['No Failure', 'Failure']))
    
    print("\n📋 Confusion Matrix:")
    cm = confusion_matrix(y_test, ensemble_pred)
    print(f"   TN={cm[0,0]}, FP={cm[0,1]}")
    print(f"   FN={cm[1,0]}, TP={cm[1,1]}")
    
    # ====================================
    # Feature Importance
    # ====================================
    print("\n🔍 Top 10 Feature Importances:")
    feature_importance = pd.DataFrame({
        'feature': data['feature_names'],
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    for i, row in feature_importance.head(10).iterrows():
        print(f"   {row['feature']}: {row['importance']:.4f}")
    
    # ====================================
    # Save Models
    # ====================================
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    
    joblib.dump(rf, MODELS_DIR / 'ai4i_rf.pkl')
    print(f"\n💾 Saved: models/ai4i_rf.pkl")
    
    if HAS_XGBOOST and xgb is not None:
        joblib.dump(xgb, MODELS_DIR / 'ai4i_xgb.pkl')
        print(f"💾 Saved: models/ai4i_xgb.pkl")
    
    # Save metrics
    metrics = {
        'model': 'AI4I_Baseline_Ensemble',
        'accuracy': float(accuracy),
        'balanced_accuracy': float(balanced_acc),
        'f1_score': float(f1),
        'roc_auc': float(roc_auc),
        'train_samples': len(X_train),
        'test_samples': len(X_test),
        'features': len(data['feature_names']),
        'confusion_matrix': cm.tolist()
    }
    
    import json
    with open(RESULTS_DIR / 'ai4i_baseline_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"💾 Saved: results/metrics/ai4i_baseline_metrics.json")
    
    # Save feature importance
    feature_importance.to_csv(RESULTS_DIR / 'ai4i_feature_importance.csv', index=False)
    
    print("\n✅ AI4I Baseline training complete!")
    
    return {
        'rf_model': rf,
        'xgb_model': xgb,
        'metrics': metrics,
        'feature_importance': feature_importance
    }


if __name__ == "__main__":
    train_baseline_ai4i()
