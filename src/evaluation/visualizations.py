"""
Visualization functions for model results and analysis

Author: Gökay
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional

try:
    import plotly.express as px
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False


PLOTS_DIR = Path("results/plots")


def setup_style():
    """Setup matplotlib style for consistent plots"""
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['figure.figsize'] = (10, 6)
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['axes.labelsize'] = 12


def plot_confusion_matrix(cm: np.ndarray, 
                          class_names: List[str],
                          title: str = "Confusion Matrix",
                          save_path: str = None):
    """
    Plot confusion matrix heatmap.
    """
    setup_style()
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names)
    plt.title(title)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    
    if save_path:
        PLOTS_DIR.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"   💾 Saved: {save_path}")
    
    plt.close()


def plot_feature_importance(importance_df: pd.DataFrame,
                           top_n: int = 15,
                           title: str = "Feature Importance",
                           save_path: str = None):
    """
    Plot horizontal bar chart of feature importance.
    """
    setup_style()
    
    df = importance_df.nlargest(top_n, 'importance')
    
    plt.figure(figsize=(10, 8))
    plt.barh(df['feature'], df['importance'], color='steelblue')
    plt.xlabel('Importance')
    plt.ylabel('Feature')
    plt.title(title)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    
    if save_path:
        PLOTS_DIR.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"   💾 Saved: {save_path}")
    
    plt.close()


def plot_roc_curve(y_true, y_proba, 
                   title: str = "ROC Curve",
                   save_path: str = None):
    """
    Plot ROC curve for binary classifier.
    """
    from sklearn.metrics import roc_curve, auc
    
    setup_style()
    
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2,
             label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc='lower right')
    plt.tight_layout()
    
    if save_path:
        PLOTS_DIR.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"   💾 Saved: {save_path}")
    
    plt.close()


def plot_health_distribution(health_scores: pd.Series,
                            title: str = "Health Index Distribution",
                            save_path: str = None):
    """
    Plot histogram of health index distribution.
    """
    setup_style()
    
    plt.figure(figsize=(10, 6))
    
    # Histogram with color coding
    colors = []
    for score in health_scores:
        if score < 50:
            colors.append('red')
        elif score < 75:
            colors.append('orange')
        else:
            colors.append('green')
    
    plt.hist(health_scores, bins=20, color='steelblue', edgecolor='white', alpha=0.7)
    
    # Add vertical lines for thresholds
    plt.axvline(x=50, color='red', linestyle='--', label='Critical Threshold')
    plt.axvline(x=75, color='orange', linestyle='--', label='Warning Threshold')
    
    plt.xlabel('Health Index')
    plt.ylabel('Count')
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    
    if save_path:
        PLOTS_DIR.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"   💾 Saved: {save_path}")
    
    plt.close()


def plot_training_history(history: Dict,
                         title: str = "Training History",
                         save_path: str = None):
    """
    Plot training and validation metrics over epochs.
    """
    setup_style()
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss
    axes[0].plot(history.get('loss', []), label='Train Loss')
    axes[0].plot(history.get('val_loss', []), label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Loss over Epochs')
    axes[0].legend()
    
    # Accuracy
    acc_key = 'accuracy' if 'accuracy' in history else 'acc'
    val_acc_key = 'val_accuracy' if 'val_accuracy' in history else 'val_acc'
    
    axes[1].plot(history.get(acc_key, []), label='Train Accuracy')
    axes[1].plot(history.get(val_acc_key, []), label='Val Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Accuracy over Epochs')
    axes[1].legend()
    
    plt.suptitle(title)
    plt.tight_layout()
    
    if save_path:
        PLOTS_DIR.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"   💾 Saved: {save_path}")
    
    plt.close()


def plot_prediction_scatter(y_true, y_pred,
                           title: str = "Predicted vs Actual",
                           save_path: str = None):
    """
    Scatter plot of predicted vs actual values for regression.
    """
    setup_style()
    
    plt.figure(figsize=(8, 8))
    plt.scatter(y_true, y_pred, alpha=0.5, edgecolors='none')
    
    # Perfect prediction line
    min_val = min(min(y_true), min(y_pred))
    max_val = max(max(y_true), max(y_pred))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    
    plt.xlabel('Actual')
    plt.ylabel('Predicted')
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    
    if save_path:
        PLOTS_DIR.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"   💾 Saved: {save_path}")
    
    plt.close()


# ============================================
# Plotly Interactive Visualizations (for Dashboard)
# ============================================

def create_health_gauge(health_score: float, title: str = "Transformer Health") -> Optional[go.Figure]:
    """
    Create interactive gauge chart for health score.
    """
    if not HAS_PLOTLY:
        return None
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=health_score,
        delta={'reference': 75, 'increasing': {'color': "green"}},
        gauge={
            'axis': {'range': [None, 100]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 50], 'color': "red"},
                {'range': [50, 75], 'color': "yellow"},
                {'range': [75, 100], 'color': "lightgreen"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 60
            }
        },
        title={'text': title}
    ))
    
    fig.update_layout(height=300)
    return fig


def create_outage_map(df: pd.DataFrame, 
                     lat_col: str = 'latitude',
                     lon_col: str = 'longitude',
                     color_col: str = 'duration_minutes') -> Optional[go.Figure]:
    """
    Create geographic heatmap of outages.
    """
    if not HAS_PLOTLY:
        return None
    
    if lat_col not in df.columns or lon_col not in df.columns:
        return None
    
    fig = px.density_mapbox(
        df,
        lat=lat_col,
        lon=lon_col,
        z=color_col if color_col in df.columns else None,
        radius=15,
        center=dict(lat=41.0082, lon=28.9784),  # Istanbul
        zoom=10,
        mapbox_style="open-street-map",
        color_continuous_scale='Reds',
        title='İstanbul Kesinti Yoğunluk Haritası'
    )
    
    return fig


def create_benchmark_chart(operators: List[str], 
                          saidi_values: List[float],
                          highlight: str = 'BEDAŞ') -> Optional[go.Figure]:
    """
    Create bar chart comparing SAIDI across operators.
    """
    if not HAS_PLOTLY:
        return None
    
    colors = ['red' if op == highlight else 'steelblue' for op in operators]
    
    fig = go.Figure(data=[
        go.Bar(x=operators, y=saidi_values, marker_color=colors)
    ])
    
    fig.update_layout(
        title='SAIDI Karşılaştırması (Düşük = İyi)',
        xaxis_title='Operatör',
        yaxis_title='SAIDI (dakika/müşteri/yıl)',
        showlegend=False
    )
    
    # Add industry benchmark line
    fig.add_hline(y=45, line_dash="dash", line_color="green",
                  annotation_text="Sektör Hedefi")
    
    return fig


if __name__ == "__main__":
    print("Visualization module loaded.")
    print(f"Plotly available: {HAS_PLOTLY}")
