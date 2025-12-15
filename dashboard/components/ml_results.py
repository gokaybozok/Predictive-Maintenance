"""
ML Results Component for Dashboard
"""

import streamlit as st
import plotly.graph_objects as go
from typing import Dict, Optional


def create_health_gauge(health_score: float, title: str = "Sağlık İndeksi") -> go.Figure:
    """
    Create a gauge chart for health score visualization.
    
    Args:
        health_score: Value between 0-100
        title: Chart title
    
    Returns:
        Plotly Figure object
    """
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=health_score,
        delta={'reference': 75, 'increasing': {'color': "green"}, 'decreasing': {'color': "red"}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "#1E3A8A"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 40], 'color': '#EF4444'},
                {'range': [40, 60], 'color': '#F59E0B'},
                {'range': [60, 80], 'color': '#FCD34D'},
                {'range': [80, 100], 'color': '#10B981'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 60
            }
        },
        title={'text': title, 'font': {'size': 16}}
    ))
    
    fig.update_layout(
        height=250,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    
    return fig


def display_prediction_result(result: Dict):
    """
    Display prediction results in a formatted way.
    
    Args:
        result: Dictionary with prediction results
    """
    col1, col2, col3 = st.columns(3)
    
    with col1:
        health = result.get('health_index', 0)
        color = "🔴" if health < 50 else "🟡" if health < 75 else "🟢"
        st.metric(f"{color} Sağlık İndeksi", f"{health:.1f}/100")
    
    with col2:
        prob = result.get('fault_probability', 0) * 100
        st.metric("⚠️ Arıza Olasılığı", f"{prob:.1f}%")
    
    with col3:
        rul = result.get('estimated_rul_days', 0)
        st.metric("⏱️ Kalan Ömür", f"{rul} gün")
    
    # Priority badge
    priority = result.get('maintenance_priority', 'Unknown')
    priority_map = {
        'Critical': ('🔴 KRİTİK', 'error'),
        'High': ('🟠 YÜKSEK', 'warning'),
        'Medium': ('🟡 ORTA', 'info'),
        'Low': ('🟢 DÜŞÜK', 'success')
    }
    
    badge, alert_type = priority_map.get(priority, ('⚪ BİLİNMİYOR', 'info'))
    
    if alert_type == 'error':
        st.error(f"**Bakım Önceliği:** {badge}")
    elif alert_type == 'warning':
        st.warning(f"**Bakım Önceliği:** {badge}")
    elif alert_type == 'success':
        st.success(f"**Bakım Önceliği:** {badge}")
    else:
        st.info(f"**Bakım Önceliği:** {badge}")
    
    # Fault type
    fault_type = result.get('fault_type', 'Unknown')
    st.info(f"**Tespit Edilen Arıza Tipi:** {fault_type}")


def display_model_summary(models_loaded: list):
    """
    Display summary of loaded models.
    
    Args:
        models_loaded: List of model names that are loaded
    """
    st.subheader("📦 Yüklü Modeller")
    
    all_models = ['dga_health', 'dga_fault', 'ai4i', 'fault_classifier', 'lstm']
    
    cols = st.columns(len(all_models))
    
    for i, model in enumerate(all_models):
        with cols[i]:
            if model in models_loaded:
                st.success(f"✅ {model}")
            else:
                st.error(f"❌ {model}")
