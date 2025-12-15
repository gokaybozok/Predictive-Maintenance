"""
Historical Analysis Component for Dashboard
İBB Outage Data Visualization
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import Optional


def analyze_outages_by_region(df: pd.DataFrame, region_col: str) -> go.Figure:
    """
    Create bar chart of outages by region.
    
    Args:
        df: Outage dataframe
        region_col: Column name for region
    
    Returns:
        Plotly Figure
    """
    if region_col not in df.columns:
        return None
    
    region_counts = df[region_col].value_counts().head(15)
    
    fig = px.bar(
        x=region_counts.values,
        y=region_counts.index,
        orientation='h',
        title="En Çok Kesinti Yaşanan Bölgeler",
        labels={'x': 'Kesinti Sayısı', 'y': 'Bölge'},
        color=region_counts.values,
        color_continuous_scale='Reds'
    )
    
    fig.update_layout(
        height=400,
        showlegend=False,
        yaxis={'categoryorder': 'total ascending'}
    )
    
    return fig


def analyze_outages_by_cause(df: pd.DataFrame, cause_col: str) -> go.Figure:
    """
    Create pie chart of outages by cause.
    
    Args:
        df: Outage dataframe
        cause_col: Column name for cause/reason
    
    Returns:
        Plotly Figure
    """
    if cause_col not in df.columns:
        return None
    
    cause_counts = df[cause_col].value_counts().head(10)
    
    fig = px.pie(
        values=cause_counts.values,
        names=cause_counts.index,
        title="Kesinti Nedenlerinin Dağılımı",
        hole=0.4
    )
    
    fig.update_layout(height=400)
    fig.update_traces(textposition='inside', textinfo='percent+label')
    
    return fig


def analyze_outages_over_time(df: pd.DataFrame, date_col: str) -> go.Figure:
    """
    Create time series chart of outages.
    
    Args:
        df: Outage dataframe
        date_col: Column name for date
    
    Returns:
        Plotly Figure
    """
    if date_col not in df.columns:
        return None
    
    try:
        df = df.copy()
        df[date_col] = pd.to_datetime(df[date_col])
        daily_counts = df.groupby(df[date_col].dt.date).size().reset_index()
        daily_counts.columns = ['date', 'count']
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=daily_counts['date'],
            y=daily_counts['count'],
            mode='lines+markers',
            name='Günlük Kesinti',
            line=dict(color='#EF4444', width=2),
            fill='tozeroy',
            fillcolor='rgba(239, 68, 68, 0.2)'
        ))
        
        # Add trend line
        from scipy.ndimage import uniform_filter1d
        if len(daily_counts) > 7:
            trend = uniform_filter1d(daily_counts['count'].values, size=7)
            fig.add_trace(go.Scatter(
                x=daily_counts['date'],
                y=trend,
                mode='lines',
                name='7 Günlük Ortalama',
                line=dict(color='#1E3A8A', width=2, dash='dash')
            ))
        
        fig.update_layout(
            title="Günlük Kesinti Sayısı",
            xaxis_title="Tarih",
            yaxis_title="Kesinti Sayısı",
            height=400,
            hovermode='x unified'
        )
        
        return fig
    
    except Exception as e:
        st.warning(f"Tarih analizi yapılamadı: {e}")
        return None


def analyze_duration_distribution(df: pd.DataFrame, duration_col: str) -> go.Figure:
    """
    Create histogram of outage durations.
    
    Args:
        df: Outage dataframe
        duration_col: Column name for duration
    
    Returns:
        Plotly Figure
    """
    if duration_col not in df.columns:
        return None
    
    fig = px.histogram(
        df,
        x=duration_col,
        nbins=30,
        title="Kesinti Sürelerinin Dağılımı",
        labels={duration_col: 'Süre (dakika)'},
        color_discrete_sequence=['#10B981']
    )
    
    fig.update_layout(
        height=350,
        showlegend=False,
        yaxis_title="Frekans"
    )
    
    return fig


def display_summary_stats(df: pd.DataFrame):
    """
    Display summary statistics for outage data.
    
    Args:
        df: Outage dataframe
    """
    st.subheader("📊 Özet İstatistikler")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Toplam Kesinti", f"{len(df):,}")
    
    # Try to find duration column
    duration_cols = [c for c in df.columns if 'sure' in c.lower() or 'duration' in c.lower()]
    if duration_cols:
        with col2:
            avg_duration = df[duration_cols[0]].mean()
            st.metric("Ort. Süre", f"{avg_duration:.0f} dk")
    
    # Try to find customer column
    customer_cols = [c for c in df.columns if 'musteri' in c.lower() or 'customer' in c.lower() or 'abone' in c.lower()]
    if customer_cols:
        with col3:
            total_affected = df[customer_cols[0]].sum()
            st.metric("Etkilenen Müşteri", f"{total_affected:,.0f}")
    
    # Unique regions
    region_cols = [c for c in df.columns if 'ilce' in c.lower() or 'bolge' in c.lower()]
    if region_cols:
        with col4:
            unique_regions = df[region_cols[0]].nunique()
            st.metric("Etkilenen Bölge", f"{unique_regions}")
