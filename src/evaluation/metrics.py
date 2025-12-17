"""
Evaluation Metrics for Predictive Maintenance
Includes SAIDI/SAIFI regulatory metrics

Author: Gökay
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Optional

import joblib
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    r2_score,
    mean_absolute_error,
    mean_squared_error,
    confusion_matrix,
    classification_report
)


# Paths
RESULTS_DIR = Path("results/metrics")
MODELS_DIR = Path("models")
SPLITS_DIR = Path("data/splits")


# ============================================
# Regulatory Metrics (SAIDI/SAIFI)
# ============================================

def calculate_saidi(outages_df: pd.DataFrame, 
                    duration_col: str = 'duration_minutes',
                    customers_col: str = 'customers_affected',
                    total_customers: int = None) -> float:
    """
    Calculate SAIDI - System Average Interruption Duration Index.
    
    SAIDI = Σ(Customer Outage Duration) / Total Customers
    
    Unit: Minutes per customer per year
    Lower is better. Industry benchmark: 30-60 minutes/year (urban)
    
    Args:
        outages_df: DataFrame with outage records
        duration_col: Column name for duration in minutes
        customers_col: Column name for customers affected
        total_customers: Total customers served (if not in dataframe)
    
    Returns:
        SAIDI value in minutes per customer
    """
    if total_customers is None:
        if 'total_customers' in outages_df.columns:
            total_customers = outages_df['total_customers'].iloc[0]
        else:
            # Estimate from max customers affected
            total_customers = outages_df[customers_col].max() * 10
    
    total_customer_minutes = (
        outages_df[duration_col] * outages_df[customers_col]
    ).sum()
    
    saidi = total_customer_minutes / total_customers
    return saidi


def calculate_saifi(outages_df: pd.DataFrame,
                    customers_col: str = 'customers_affected',
                    total_customers: int = None) -> float:
    """
    Calculate SAIFI - System Average Interruption Frequency Index.
    
    SAIFI = Σ(Customers Interrupted) / Total Customers
    
    Unit: Interruptions per customer per year
    Lower is better. Industry benchmark: 0.8-1.5 interruptions/year (urban)
    
    Args:
        outages_df: DataFrame with outage records
        customers_col: Column name for customers affected
        total_customers: Total customers served
    
    Returns:
        SAIFI value in interruptions per customer
    """
    if total_customers is None:
        if 'total_customers' in outages_df.columns:
            total_customers = outages_df['total_customers'].iloc[0]
        else:
            total_customers = outages_df[customers_col].max() * 10
    
    total_interrupted = outages_df[customers_col].sum()
    
    saifi = total_interrupted / total_customers
    return saifi


def calculate_caidi(saidi: float, saifi: float) -> float:
    """
    Calculate CAIDI - Customer Average Interruption Duration Index.
    
    CAIDI = SAIDI / SAIFI
    
    Unit: Minutes per interruption
    Average outage duration when an outage occurs.
    
    Returns:
        CAIDI value in minutes per interruption
    """
    if saifi == 0:
        return 0
    return saidi / saifi


# ============================================
# Model-Specific Evaluation
# ============================================

def evaluate_binary_classifier(y_true, y_pred, y_proba=None) -> Dict:
    """
    Comprehensive evaluation for binary fault detection.
    
    Returns dictionary with all relevant metrics.
    """
    results = {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'balanced_accuracy': float(balanced_accuracy_score(y_true, y_pred)),
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, zero_division=0))
    }
    
    if y_proba is not None:
        try:
            results['roc_auc'] = float(roc_auc_score(y_true, y_proba))
        except:
            results['roc_auc'] = None
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        
        # Domain-specific metrics
        results['false_alarm_rate'] = float(fp / (fp + tn)) if (fp + tn) > 0 else 0
        results['missed_detection_rate'] = float(fn / (fn + tp)) if (fn + tp) > 0 else 0
        
        # Cost-weighted (missing fault costs 10x false alarm)
        fn_cost = 10
        fp_cost = 1
        results['total_cost'] = int(fn * fn_cost + fp * fp_cost)
    
    results['confusion_matrix'] = cm.tolist()
    
    return results


def evaluate_regressor(y_true, y_pred) -> Dict:
    """
    Evaluate regression models for health/RUL prediction.
    """
    results = {
        'r2': float(r2_score(y_true, y_pred)),
        'mae': float(mean_absolute_error(y_true, y_pred)),
        'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred)))
    }
    
    # MAPE (handle zeros)
    y_true_safe = np.where(y_true == 0, 1e-6, y_true)
    results['mape'] = float(np.mean(np.abs((y_true - y_pred) / y_true_safe)) * 100)
    
    # Domain-specific: Within ±10% tolerance
    tolerance = 0.1
    within_tolerance = np.abs(y_true - y_pred) <= tolerance * np.abs(y_true)
    results['within_10pct'] = float(within_tolerance.mean())
    
    return results


def evaluate_multiclass(y_true, y_pred, class_names=None) -> Dict:
    """
    Evaluate multi-class fault classifier.
    """
    results = {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'balanced_accuracy': float(balanced_accuracy_score(y_true, y_pred)),
        'f1_weighted': float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),
        'f1_macro': float(f1_score(y_true, y_pred, average='macro', zero_division=0))
    }
    
    # Per-class report
    if class_names:
        try:
            report = classification_report(y_true, y_pred, 
                                          target_names=class_names,
                                          output_dict=True)
            results['per_class'] = report
        except:
            pass
    
    # Confusion matrix
    results['confusion_matrix'] = confusion_matrix(y_true, y_pred).tolist()
    
    return results


# ============================================
# Evaluate All Models
# ============================================

def evaluate_all_models() -> Dict:
    """
    Evaluate all trained models and generate summary report.
    """
    print("\n" + "=" * 60)
    print("📈 EVALUATING ALL MODELS")
    print("=" * 60)
    
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    
    # ====================================
    # DGA Health Model
    # ====================================
    if (SPLITS_DIR / 'dataset1_dga_splits.pkl').exists():
        print("\n📊 Evaluating DGA Health Model...")
        
        data = joblib.load(SPLITS_DIR / 'dataset1_dga_splits.pkl')
        
        if (MODELS_DIR / 'dga_health_rf.pkl').exists():
            model = joblib.load(MODELS_DIR / 'dga_health_rf.pkl')
            y_pred = model.predict(data['X_test'])
            
            metrics = evaluate_regressor(data['y_test'], y_pred)
            results['dga_health'] = metrics
            
            print(f"   R² Score: {metrics['r2']:.4f}")
            print(f"   MAE: {metrics['mae']:.2f}")
            print(f"   RMSE: {metrics['rmse']:.2f}")
        else:
            print("   ⚠️ Model not found")
    
    # ====================================
    # AI4I Baseline Model
    # ====================================
    if (SPLITS_DIR / 'dataset3_ai4i_splits.pkl').exists():
        print("\n📊 Evaluating AI4I Baseline Model...")
        
        data = joblib.load(SPLITS_DIR / 'dataset3_ai4i_splits.pkl')
        
        if (MODELS_DIR / 'ai4i_rf.pkl').exists():
            model = joblib.load(MODELS_DIR / 'ai4i_rf.pkl')
            y_pred = model.predict(data['X_test'])
            y_proba = model.predict_proba(data['X_test'])[:, 1]
            
            metrics = evaluate_binary_classifier(data['y_test'], y_pred, y_proba)
            results['ai4i_baseline'] = metrics
            
            print(f"   Accuracy: {metrics['accuracy']:.4f}")
            print(f"   Balanced Accuracy: {metrics['balanced_accuracy']:.4f}")
            print(f"   F1 Score: {metrics['f1']:.4f}")
            print(f"   ROC-AUC: {metrics.get('roc_auc', 'N/A')}")
        else:
            print("   ⚠️ Model not found")
    
    # ====================================
    # Fault Classifier
    # ====================================
    if (SPLITS_DIR / 'dataset4_faults_splits.pkl').exists():
        print("\n📊 Evaluating Fault Classifier...")
        
        data = joblib.load(SPLITS_DIR / 'dataset4_faults_splits.pkl')
        
        if (MODELS_DIR / 'fault_classifier.pkl').exists():
            model = joblib.load(MODELS_DIR / 'fault_classifier.pkl')
            y_pred = model.predict(data['X_test'])
            
            class_names = data.get('class_names', None)
            metrics = evaluate_multiclass(data['y_test'], y_pred, class_names)
            results['fault_classifier'] = metrics
            
            print(f"   Accuracy: {metrics['accuracy']:.4f}")
            print(f"   Balanced Accuracy: {metrics['balanced_accuracy']:.4f}")
            print(f"   F1 (weighted): {metrics['f1_weighted']:.4f}")
        else:
            print("   ⚠️ Model not found")
    
    # ====================================
    # LSTM Model (if available)
    # ====================================
    if (SPLITS_DIR / 'dataset2_etdataset_splits.pkl').exists():
        print("\n📊 Evaluating LSTM Model...")
        
        if (MODELS_DIR / 'lstm_overload.h5').exists():
            try:
                from tensorflow import keras
                
                data = joblib.load(SPLITS_DIR / 'dataset2_etdataset_splits.pkl')
                model = keras.models.load_model(MODELS_DIR / 'lstm_overload.h5')
                
                eval_results = model.evaluate(data['X_test'], data['y_test'], verbose=0)
                
                metrics = {
                    'loss': float(eval_results[0]),
                    'accuracy': float(eval_results[1]),
                    'auc': float(eval_results[2]) if len(eval_results) > 2 else None
                }
                results['lstm_overload'] = metrics
                
                print(f"   Accuracy: {metrics['accuracy']:.4f}")
                print(f"   AUC: {metrics.get('auc', 'N/A')}")
            except Exception as e:
                print(f"   ⚠️ Error loading LSTM: {e}")
        else:
            print("   ⚠️ LSTM model not found (train on Colab)")
    
    # ====================================
    # Save Summary
    # ====================================
    summary = {
        'timestamp': pd.Timestamp.now().isoformat(),
        'models_evaluated': list(results.keys()),
        'results': results
    }
    
    with open(RESULTS_DIR / 'evaluation_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print("\n" + "=" * 60)
    print("📋 EVALUATION SUMMARY")
    print("=" * 60)
    
    for model_name, metrics in results.items():
        main_metric = metrics.get('accuracy', metrics.get('r2', 'N/A'))
        print(f"   {model_name}: {main_metric:.4f}" if isinstance(main_metric, float) 
              else f"   {model_name}: {main_metric}")
    
    print(f"\n💾 Saved: results/metrics/evaluation_summary.json")
    print("✅ Evaluation complete!")
    
    return results


if __name__ == "__main__":
    evaluate_all_models()
