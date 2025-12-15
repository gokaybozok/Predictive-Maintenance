"""
Maintenance Queue Component for Dashboard
Priority-based transformer maintenance list
"""

import streamlit as st
import pandas as pd
from typing import List, Dict, Optional


def create_priority_dataframe(predictions: List[Dict]) -> pd.DataFrame:
    """
    Create a priority-sorted dataframe from predictions.
    
    Args:
        predictions: List of prediction dictionaries
    
    Returns:
        Sorted DataFrame
    """
    if not predictions:
        return pd.DataFrame()
    
    df = pd.DataFrame(predictions)
    
    # Sort by health index (ascending - lowest first)
    if 'health_index' in df.columns:
        df = df.sort_values('health_index', ascending=True)
    
    return df


def display_maintenance_queue(df: pd.DataFrame, max_items: int = 10):
    """
    Display the maintenance priority queue.
    
    Args:
        df: DataFrame with transformer predictions
        max_items: Maximum items to display
    """
    if df.empty:
        st.info("Henüz bakım kuyruğunda transformatör yok.")
        return
    
    st.subheader("🔧 Bakım Öncelik Kuyruğu")
    
    # Show top N items
    display_df = df.head(max_items).copy()
    
    # Add priority icons
    def get_priority_icon(health):
        if health < 40:
            return "🔴"
        elif health < 60:
            return "🟠"
        elif health < 80:
            return "🟡"
        else:
            return "🟢"
    
    if 'health_index' in display_df.columns:
        display_df['Öncelik'] = display_df['health_index'].apply(get_priority_icon)
    
    # Format for display
    display_cols = ['Öncelik']
    if 'transformer_id' in display_df.columns:
        display_cols.append('transformer_id')
    if 'health_index' in display_df.columns:
        display_cols.append('health_index')
    if 'fault_type' in display_df.columns:
        display_cols.append('fault_type')
    if 'estimated_rul_days' in display_df.columns:
        display_cols.append('estimated_rul_days')
    
    # Filter to available columns
    display_cols = [c for c in display_cols if c in display_df.columns]
    
    st.dataframe(
        display_df[display_cols],
        use_container_width=True,
        hide_index=True
    )


def display_priority_summary(df: pd.DataFrame):
    """
    Display summary counts by priority level.
    
    Args:
        df: DataFrame with health_index column
    """
    if 'health_index' not in df.columns:
        return
    
    critical = len(df[df['health_index'] < 40])
    high = len(df[(df['health_index'] >= 40) & (df['health_index'] < 60)])
    medium = len(df[(df['health_index'] >= 60) & (df['health_index'] < 80)])
    low = len(df[df['health_index'] >= 80])
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("🔴 Kritik", critical)
    
    with col2:
        st.metric("🟠 Yüksek", high)
    
    with col3:
        st.metric("🟡 Orta", medium)
    
    with col4:
        st.metric("🟢 Düşük", low)


def create_action_items(df: pd.DataFrame) -> List[str]:
    """
    Generate action items from maintenance queue.
    
    Args:
        df: DataFrame with predictions
    
    Returns:
        List of action item strings
    """
    actions = []
    
    if df.empty:
        return actions
    
    # Critical items
    critical = df[df['health_index'] < 40] if 'health_index' in df.columns else pd.DataFrame()
    
    if not critical.empty:
        actions.append(f"⚠️ {len(critical)} transformatör acil bakım gerektiriyor!")
        
        for _, row in critical.head(3).iterrows():
            tr_id = row.get('transformer_id', 'Bilinmiyor')
            health = row.get('health_index', 0)
            actions.append(f"   - {tr_id}: Sağlık {health:.1f}, acil müdahale önerilir")
    
    # Items expiring soon
    if 'estimated_rul_days' in df.columns:
        urgent = df[df['estimated_rul_days'] < 7]
        if not urgent.empty:
            actions.append(f"⏰ {len(urgent)} transformatör 7 gün içinde arıza riski taşıyor")
    
    return actions


def display_action_items(df: pd.DataFrame):
    """
    Display action items as alerts.
    
    Args:
        df: DataFrame with predictions
    """
    actions = create_action_items(df)
    
    if not actions:
        st.success("✅ Acil bakım gerektiren transformatör bulunmuyor.")
        return
    
    st.subheader("⚡ Aksiyon Gerektiren Maddeler")
    
    for action in actions:
        if action.startswith("⚠️"):
            st.error(action)
        elif action.startswith("⏰"):
            st.warning(action)
        else:
            st.info(action)
