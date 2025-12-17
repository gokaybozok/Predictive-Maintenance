"""
Power System Faults Multi-class Classifier Training

Author: Gökay
"""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score
)

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False


# Paths
SPLITS_DIR = Path("data/splits")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results/metrics")


def train_fault_classifier(use_smote: bool = True) -> dict:
    """
    Train multi-class fault classifier for power system faults.
    
    This model classifies different types of electrical faults
    to enable rapid diagnosis and response.
    
    Returns:
        Dictionary with trained models and metrics
    """
    print("\n" + "=" * 60)
    print("🤖 TRAINING: Power System Fault Classifier")
    print("=" * 60)
    
    # Load preprocessed data
    splits_file = SPLITS_DIR / "dataset4_faults_splits.pkl"
    
    if not splits_file.exists():
        print("❌ Preprocessed splits not found!")
        print("   Run: python main.py --mode preprocess")
        return None
    
    data = joblib.load(splits_file)
    
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    
    n_classes = y_train.nunique()
    class_names = data.get('class_names', [f'Class_{i}' for i in range(n_classes)])
    
    print(f"📊 Data loaded:")
    print(f"   Train: {len(X_train)} samples")
    print(f"   Test: {len(X_test)} samples")
    print(f"   Features: {len(data['feature_names'])}")
    print(f"   Classes: {n_classes}")
    
    # Apply SMOTE if available and needed
    if use_smote and HAS_SMOTE:
        print("\n🔄 Applying SMOTE for class balancing...")
        try:
            smote = SMOTE(random_state=42, k_neighbors=min(5, y_train.value_counts().min() - 1))
            X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
            print(f"   After SMOTE: {len(X_train_balanced)} samples")
        except:
            print("   SMOTE failed, using original data")
            X_train_balanced = X_train
            y_train_balanced = y_train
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
        n_jobs=-1
    )
    rf.fit(X_train_balanced, y_train_balanced)
    
    rf_pred = rf.predict(X_test)
    rf_accuracy = accuracy_score(y_test, rf_pred)
    rf_balanced_acc = balanced_accuracy_score(y_test, rf_pred)
    
    print(f"   RF Accuracy: {rf_accuracy:.4f}")
    print(f"   RF Balanced Accuracy: {rf_balanced_acc:.4f}")
    
    # ====================================
    # Train XGBoost
    # ====================================
    if HAS_XGBOOST:
        print("\n🚀 Training XGBoost...")
        
        xgb = XGBClassifier(
            n_estimators=500,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
            objective='multi:softmax',
            num_class=n_classes
        )
        xgb.fit(X_train_balanced, y_train_balanced)
        
        xgb_pred = xgb.predict(X_test)
        xgb_accuracy = accuracy_score(y_test, xgb_pred)
        xgb_balanced_acc = balanced_accuracy_score(y_test, xgb_pred)
        
        print(f"   XGB Accuracy: {xgb_accuracy:.4f}")
        print(f"   XGB Balanced Accuracy: {xgb_balanced_acc:.4f}")
        
        # ====================================
        # Create Voting Ensemble
        # ====================================
        print("\n🎯 Creating Voting Ensemble...")
        
        # Retrain for voting classifier
        ensemble = VotingClassifier(
            estimators=[
                ('rf', RandomForestClassifier(
                    n_estimators=300,
                    max_depth=15,
                    class_weight='balanced',
                    random_state=42,
                    n_jobs=-1
                )),
                ('xgb', XGBClassifier(
                    n_estimators=300,
                    max_depth=6,
                    learning_rate=0.05,
                    random_state=42,
                    n_jobs=-1,
                    verbosity=0
                ))
            ],
            voting='soft',
            weights=[0.4, 0.6]
        )
        ensemble.fit(X_train_balanced, y_train_balanced)
        
        ensemble_pred = ensemble.predict(X_test)
    else:
        xgb = None
        ensemble = rf
        ensemble_pred = rf_pred
    
    # ====================================
    # Evaluation
    # ====================================
    print("\n" + "=" * 60)
    print("📈 FINAL RESULTS")
    print("=" * 60)
    
    accuracy = accuracy_score(y_test, ensemble_pred)
    balanced_acc = balanced_accuracy_score(y_test, ensemble_pred)
    f1_weighted = f1_score(y_test, ensemble_pred, average='weighted')
    f1_macro = f1_score(y_test, ensemble_pred, average='macro')
    
    print(f"\n🎯 Ensemble Performance:")
    print(f"   Accuracy: {accuracy:.4f}")
    print(f"   Balanced Accuracy: {balanced_acc:.4f}")
    print(f"   F1 (weighted): {f1_weighted:.4f}")
    print(f"   F1 (macro): {f1_macro:.4f}")
    
    print("\n📊 Classification Report:")
    if class_names:
        try:
            print(classification_report(y_test, ensemble_pred, target_names=class_names))
        except:
            print(classification_report(y_test, ensemble_pred))
    else:
        print(classification_report(y_test, ensemble_pred))
    
    print("\n📋 Confusion Matrix:")
    cm = confusion_matrix(y_test, ensemble_pred)
    print(cm)
    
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
    
    joblib.dump(rf, MODELS_DIR / 'fault_rf.pkl')
    print(f"\n💾 Saved: models/fault_rf.pkl")
    
    if HAS_XGBOOST and xgb is not None:
        joblib.dump(xgb, MODELS_DIR / 'fault_xgb.pkl')
        print(f"💾 Saved: models/fault_xgb.pkl")
    
    joblib.dump(ensemble, MODELS_DIR / 'fault_classifier.pkl')
    print(f"💾 Saved: models/fault_classifier.pkl")
    
    if 'label_encoder' in data:
        joblib.dump(data['label_encoder'], MODELS_DIR / 'fault_label_encoder.pkl')
    
    # Save metrics
    import json
    metrics = {
        'model': 'PowerFault_Ensemble',
        'accuracy': float(accuracy),
        'balanced_accuracy': float(balanced_acc),
        'f1_weighted': float(f1_weighted),
        'f1_macro': float(f1_macro),
        'n_classes': int(n_classes),
        'train_samples': len(X_train),
        'test_samples': len(X_test),
        'confusion_matrix': cm.tolist()
    }
    
    with open(RESULTS_DIR / 'fault_classifier_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"💾 Saved: results/metrics/fault_classifier_metrics.json")
    
    # Save feature importance
    feature_importance.to_csv(RESULTS_DIR / 'fault_feature_importance.csv', index=False)
    
    print("\n✅ Fault classifier training complete!")
    
    return {
        'rf_model': rf,
        'xgb_model': xgb,
        'ensemble': ensemble,
        'metrics': metrics,
        'feature_importance': feature_importance
    }


if __name__ == "__main__":
    train_fault_classifier()
