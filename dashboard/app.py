"""
BEDAS Predictive Maintenance Dashboard
Streamlit-based interactive dashboard
Focus: Model Performance & IBB Analysis

Author: Gokay
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import json
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Page configuration
st.set_page_config(
    page_title="BEDAS Prediktif Bakim Sistemi",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for clean professional UI (light theme)
st.markdown("""
<style>
    /* Main header */
    .main-header {
        font-size: 2.0rem;
        font-weight: 600;
        color: #1a1a2e;
        text-align: center;
        padding: 1.5rem 1rem;
        border-bottom: 3px solid #0d6efd;
        margin-bottom: 1.5rem;
    }
    
    /* Section headers */
    .section-header {
        font-size: 1.3rem;
        font-weight: 600;
        color: #1a1a2e;
        padding: 0.75rem 1rem;
        border-left: 4px solid #0d6efd;
        margin: 1.5rem 0 1rem 0;
        background-color: #f8f9fa;
        border-radius: 0 4px 4px 0;
    }
    
    /* Cards and metrics */
    .stMetric {
        padding: 1.25rem;
        border-radius: 8px;
        border: 1px solid #dee2e6;
        background-color: #ffffff;
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        border-radius: 4px;
        font-weight: 500;
        background-color: #f8f9fa;
    }
    
    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        padding: 0.5rem;
        border-radius: 8px;
        background-color: #f8f9fa;
    }
    
    .stTabs [data-baseweb="tab"] {
        border-radius: 4px;
        padding: 0.5rem 1rem;
        font-weight: 500;
    }
    
    /* Hide default Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ============================================
# Data Loading Functions
# ============================================
@st.cache_data
def load_ibb_data():
    """Load IBB outage data"""
    data_paths = []
    
    raw_dir = Path("data/raw")
    if raw_dir.exists():
        for f in raw_dir.glob("*elektrik*.xlsx"):
            data_paths.insert(0, f)
        for f in raw_dir.glob("*elektrik*.csv"):
            data_paths.insert(0, f)
        for f in raw_dir.glob("*kesinti*.xlsx"):
            data_paths.insert(0, f)
    
    data_paths.extend([
        Path("data/raw/ibb_outages.csv"),
        Path("data/raw/ibb_outages.xlsx"),
        Path("data/processed/ibb_outages_processed.csv"),
    ])
    
    for path in data_paths:
        if path.exists():
            try:
                if path.suffix == '.xlsx':
                    return pd.read_excel(path)
                else:
                    return pd.read_csv(path)
            except:
                continue
    
    return None


@st.cache_data
def load_model_metrics():
    """Load saved model metrics"""
    metrics_dir = Path("results/metrics")
    metrics = {}
    
    if metrics_dir.exists():
        for f in metrics_dir.glob("*.json"):
            try:
                with open(f, 'r') as file:
                    metrics[f.stem] = json.load(file)
            except:
                continue
    
    return metrics


# ============================================
# Header
# ============================================
st.markdown('<h1 class="main-header">Predictive Maintenance Dashboard</h1>', unsafe_allow_html=True)

# ============================================
# Sidebar
# ============================================
with st.sidebar:
    st.markdown("### Menu")
    
    page = st.radio(
        "Sayfa Secin:",
        ["Model Performansi", "Transformer Analizi", "IBB Analizi", "Proje Raporu", "Literature Search"],
        index=0
    )
    
    st.markdown("---")
    st.markdown("### Hakkinda")
    st.markdown("""
    **Versiyon:** 1.0  
    **Gelistirici:** Gokay  
    **Kurum:** Kadir Has Universitesi
    """)


# ============================================
# Model Performance Page
# ============================================
if page == "Model Performansi":
    st.markdown('<div class="section-header">Model Performans Metrikleri</div>', unsafe_allow_html=True)
    
    # Dataset - Model Mapping Table
    st.subheader("Veri Setleri ve Kullanilan Modeller")
    
    dataset_model_info = pd.DataFrame({
        'Veri Seti': [
            '1. Failure Analysis in Power Transformers (Kaggle)',
            '2. ETDataset - ETTh1 (GitHub)',
            '3. AI4I 2020 Predictive Maintenance (UCI)',
            '4. Power System Faults Dataset (Kaggle)',
            '5. IBB Plansiz Elektrik Kesintileri'
        ],
        'Model': [
            'Random Forest + XGBoost Ensemble (Regresyon)',
            'Bidirectional LSTM (Zaman Serisi)',
            'Random Forest + XGBoost Ensemble (Siniflandirma)',
            'Random Forest + XGBoost Ensemble (Coklu Sinif)',
            'Sadece Gorsellestirme (Model Yok)'
        ],
        'Amac': [
            'Transformator Saglik Indeksi Tahmini (0-100)',
            'Asiri Yuk Tahmini (3 saat once)',
            'Makine Arizasi Tespiti (Binary)',
            'Ariza Tipi Siniflandirmasi',
            'Kesinti Analizi ve Raporlama'
        ],
        'Hedef Metrik': [
            'R2 > 0.85',
            'Accuracy > 85%',
            'Accuracy > 93%',
            'Accuracy > 88%',
            '-'
        ]
    })
    
    st.dataframe(dataset_model_info, use_container_width=True, hide_index=True)
    
    st.markdown("---")
    
    metrics = load_model_metrics()
    
    if metrics:
        # Summary Cards
        st.subheader("Ozet")
        
        model_summaries = []
        
        if 'dga_model_metrics' in metrics:
            dga = metrics['dga_model_metrics']
            r2 = dga.get('health_regression', {}).get('r2', 0)
            model_summaries.append(('DGA Saglik', f"R2 = {r2:.4f}", r2 >= 0.85))
        
        if 'lstm_metrics' in metrics:
            lstm = metrics['lstm_metrics']
            acc = lstm.get('accuracy', 0)
            model_summaries.append(('LSTM Overload', f"Acc = {acc:.2%}", acc >= 0.85))
        
        if 'ai4i_baseline_metrics' in metrics:
            ai4i = metrics['ai4i_baseline_metrics']
            acc = ai4i.get('accuracy', 0)
            model_summaries.append(('AI4I Baseline', f"Acc = {acc:.2%}", acc >= 0.93))
        
        if 'fault_classifier_metrics' in metrics:
            fault = metrics['fault_classifier_metrics']
            acc = fault.get('accuracy', 0)
            model_summaries.append(('Ariza Siniflandirici', f"Acc = {acc:.2%}", acc >= 0.88))
        
        cols = st.columns(len(model_summaries) if model_summaries else 4)
        
        for i, (name, value, success) in enumerate(model_summaries):
            with cols[i]:
                if success:
                    st.success(f"**{name}**\n\n{value} [BASARILI]")
                else:
                    st.warning(f"**{name}**\n\n{value}")
        
        st.markdown("---")
        
        # Detailed Metrics
        st.subheader("Detayli Metrikler")
        
        if 'dga_model_metrics' in metrics:
            with st.expander("DGA Transformator Saglik Modeli", expanded=True):
                dga = metrics['dga_model_metrics']
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**Saglik Indeksi Regresyonu (Hedef: R2 > 0.85)**")
                    health = dga.get('health_regression', {})
                    
                    metric_df = pd.DataFrame({
                        'Metrik': ['R2 Skoru', 'MAE', 'RMSE', '+/-10 Icinde'],
                        'Deger': [
                            f"{health.get('r2', 0):.4f}",
                            f"{health.get('mae', 0):.2f}",
                            f"{health.get('rmse', 0):.2f}",
                            f"{health.get('within_10_pct', 0):.1f}%"
                        ]
                    })
                    st.dataframe(metric_df, hide_index=True, use_container_width=True)
                
                with col2:
                    st.markdown("**Ariza Siniflandirmasi**")
                    fault = dga.get('fault_classification', {})
                    st.metric("Dogruluk", f"{fault.get('accuracy', 0):.2%}")
                    st.write("Siniflar:", fault.get('class_names', []))
        
        if 'lstm_metrics' in metrics:
            with st.expander("LSTM Asiri Yuk Tahmin Modeli", expanded=True):
                lstm = metrics['lstm_metrics']
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**Performans Metrikleri (Hedef: Accuracy > 85%)**")
                    metric_df = pd.DataFrame({
                        'Metrik': ['Dogruluk', 'Loss'],
                        'Deger': [
                            f"{lstm.get('accuracy', 0):.4f}",
                            f"{lstm.get('loss', 0):.4f}"
                        ]
                    })
                    st.dataframe(metric_df, hide_index=True, use_container_width=True)
                
                with col2:
                    st.markdown("**Model Bilgisi**")
                    st.info("""
                    **Mimari:** Bidirectional LSTM  
                    **Giris:** 96 zaman adimi (24 saat)  
                    **Tahmin:** 3 saat onceden asiri yuk  
                    **Veri:** ETDataset (ETTh1)
                    """)
        
        if 'ai4i_baseline_metrics' in metrics:
            with st.expander("AI4I Baseline Modeli", expanded=True):
                ai4i = metrics['ai4i_baseline_metrics']
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**Performans Metrikleri (Hedef: Accuracy > 93%)**")
                    metric_df = pd.DataFrame({
                        'Metrik': ['Dogruluk', 'Dengeli Dogruluk', 'F1 Skoru', 'ROC-AUC'],
                        'Deger': [
                            f"{ai4i.get('accuracy', 0):.4f}",
                            f"{ai4i.get('balanced_accuracy', 0):.4f}",
                            f"{ai4i.get('f1_score', 0):.4f}",
                            f"{ai4i.get('roc_auc', 0):.4f}"
                        ]
                    })
                    st.dataframe(metric_df, hide_index=True, use_container_width=True)
                
                with col2:
                    st.markdown("**Karisiklik Matrisi**")
                    if 'confusion_matrix' in ai4i:
                        cm = np.array(ai4i['confusion_matrix'])
                        fig_cm = px.imshow(
                            cm,
                            labels=dict(x="Tahmin", y="Gercek", color="Sayi"),
                            x=['Ariza Yok', 'Ariza'],
                            y=['Ariza Yok', 'Ariza'],
                            text_auto=True,
                            color_continuous_scale='Blues'
                        )
                        fig_cm.update_layout(height=300)
                        st.plotly_chart(fig_cm, use_container_width=True)
        
        if 'fault_classifier_metrics' in metrics:
            with st.expander("Guc Sistemi Ariza Siniflandirici", expanded=True):
                fault = metrics['fault_classifier_metrics']
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**Performans Metrikleri (Hedef: Accuracy > 88%)**")
                    metric_df = pd.DataFrame({
                        'Metrik': ['Dogruluk', 'Dengeli Dogruluk', 'F1 (Macro)', 'Sinif Sayisi'],
                        'Deger': [
                            f"{fault.get('accuracy', 0):.4f}",
                            f"{fault.get('balanced_accuracy', 0):.4f}",
                            f"{fault.get('f1_macro', 0):.4f}",
                            str(fault.get('n_classes', 0))
                        ]
                    })
                    st.dataframe(metric_df, hide_index=True, use_container_width=True)
                
                with col2:
                    if 'confusion_matrix' in fault:
                        cm = np.array(fault['confusion_matrix'])
                        fig_cm = px.imshow(
                            cm,
                            text_auto=True,
                            color_continuous_scale='Blues',
                            title="Karisiklik Matrisi"
                        )
                        fig_cm.update_layout(height=300)
                        st.plotly_chart(fig_cm, use_container_width=True)
        
        # Performance Comparison Chart
        st.markdown("---")
        st.subheader("Hedef Karsilastirmasi")
        
        comparison_data = []
        
        if 'dga_model_metrics' in metrics:
            r2 = metrics['dga_model_metrics'].get('health_regression', {}).get('r2', 0)
            comparison_data.append({'Model': 'DGA Health', 'Performans': r2, 'Hedef': 0.85, 'Metrik': 'R2'})
        
        if 'lstm_metrics' in metrics:
            acc = metrics['lstm_metrics'].get('accuracy', 0)
            comparison_data.append({'Model': 'LSTM Overload', 'Performans': acc, 'Hedef': 0.85, 'Metrik': 'Accuracy'})
        
        if 'ai4i_baseline_metrics' in metrics:
            acc = metrics['ai4i_baseline_metrics'].get('accuracy', 0)
            comparison_data.append({'Model': 'AI4I Baseline', 'Performans': acc, 'Hedef': 0.93, 'Metrik': 'Accuracy'})
        
        if 'fault_classifier_metrics' in metrics:
            acc = metrics['fault_classifier_metrics'].get('accuracy', 0)
            comparison_data.append({'Model': 'Fault Classifier', 'Performans': acc, 'Hedef': 0.88, 'Metrik': 'Accuracy'})
        
        if comparison_data:
            comp_df = pd.DataFrame(comparison_data)
            
            fig = go.Figure()
            
            fig.add_trace(go.Bar(
                name='Performans',
                x=comp_df['Model'],
                y=comp_df['Performans'],
                marker_color='#0d6efd'
            ))
            
            fig.add_trace(go.Scatter(
                name='Hedef',
                x=comp_df['Model'],
                y=comp_df['Hedef'],
                mode='markers+lines',
                marker=dict(size=12, color='#dc3545'),
                line=dict(dash='dash', color='#dc3545')
            ))
            
            fig.update_layout(
                title='Model Performansi vs Hedefler',
                yaxis_title='Skor',
                barmode='group',
                height=400,
                plot_bgcolor='white'
            )
            
            st.plotly_chart(fig, use_container_width=True)
    
    else:
        st.info("Henuz kaydedilmis model metrikleri yok. Modelleri egittikten sonra metrikler burada gorunecektir.")


# ============================================
# IBB Analysis Page
# ============================================
elif page == "IBB Analizi":
    st.markdown('<div class="section-header">IBB Kesinti Analizi</div>', unsafe_allow_html=True)
    
    ibb_data = load_ibb_data()
    
    if ibb_data is not None:
        st.success(f"{len(ibb_data)} kesinti kaydi yuklendi")
        
        # Summary Stats
        st.subheader("Ozet Istatistikler")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Toplam Kesinti", f"{len(ibb_data):,}")
        
        with col2:
            region_cols = [c for c in ibb_data.columns if 'ilce' in c.lower() or 'ilce' in c.lower()]
            if region_cols:
                st.metric("Farkli Bolge", f"{ibb_data[region_cols[0]].nunique()}")
        
        with col3:
            cause_cols = [c for c in ibb_data.columns if 'neden' in c.lower() or 'sebep' in c.lower() or 'aciklama' in c.lower()]
            if cause_cols:
                st.metric("Farkli Neden", f"{ibb_data[cause_cols[0]].nunique()}")
        
        with col4:
            date_cols = [c for c in ibb_data.columns if 'tarih' in c.lower()]
            if date_cols:
                try:
                    dates = pd.to_datetime(ibb_data[date_cols[0]])
                    date_range = (dates.max() - dates.min()).days
                    st.metric("Veri Araligi", f"{date_range} gun")
                except:
                    pass
        
        st.markdown("---")
        
        # Show columns
        st.subheader("Veri Onizleme")
        st.dataframe(ibb_data.head(10), use_container_width=True)
        
        st.markdown("---")
        
        # Analysis options
        columns = ibb_data.columns.tolist()
        
        # Two column layout for charts
        col_left, col_right = st.columns(2)
        
        # Region analysis
        with col_left:
            st.subheader("Ilce Bazinda Kesinti Analizi")
            
            # Find İLÇE column specifically (prioritize over BÖLGE)
            ilce_cols = [c for c in columns if 'İLÇE' in c or 'ilçe' in c.lower() or 'ilce' in c.lower()]
            bolge_cols = [c for c in columns if 'BÖLGE' in c or 'bölge' in c.lower() or 'bolge' in c.lower()]
            
            # Prioritize İLÇE, then other region columns
            if ilce_cols:
                region_col = ilce_cols[0]  # Use İLÇE column directly
                st.info(f"Sutun: {region_col}")
                
                # Get all district counts
                region_counts = ibb_data[region_col].value_counts()
                
                # Create horizontal bar chart for districts
                fig_region = px.bar(
                    x=region_counts.values,
                    y=region_counts.index,
                    orientation='h',
                    title=f"Ilce Bazinda Kesinti Sayilari (Toplam: {len(region_counts)} ilce)",
                    labels={'x': 'Kesinti Sayisi', 'y': 'Ilce'},
                    color=region_counts.values,
                    color_continuous_scale='Reds',
                    text=region_counts.values
                )
                fig_region.update_layout(
                    height=max(400, len(region_counts) * 25),
                    showlegend=False,
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='white'),
                    title_font=dict(size=16, color='white'),
                    xaxis=dict(gridcolor='rgba(255,255,255,0.1)'),
                    yaxis=dict(categoryorder='total ascending', gridcolor='rgba(255,255,255,0.1)')
                )
                fig_region.update_traces(
                    textposition='outside',
                    textfont=dict(color='white', size=10)
                )
                st.plotly_chart(fig_region, use_container_width=True)
                
                # Show statistics
                col_stat1, col_stat2, col_stat3 = st.columns(3)
                with col_stat1:
                    st.metric("En Cok Kesinti", f"{region_counts.index[0]}", f"{region_counts.values[0]} kesinti")
                with col_stat2:
                    st.metric("En Az Kesinti", f"{region_counts.index[-1]}", f"{region_counts.values[-1]} kesinti")
                with col_stat3:
                    st.metric("Ortalama Kesinti", f"{region_counts.mean():.1f}", f"ilce basina")
            else:
                st.warning("Ilce sutunu (İLÇE) bulunamadi")
        
        # Cause analysis
        with col_right:
            st.subheader("Neden Analizi")
            
            # Handle Turkish characters in cause column names
            cause_cols = [c for c in columns if any(x in c.lower() for x in ['neden', 'sebep', 'cause', 'aciklama', 'açıklama', 'AÇIKLAMA'])]
            
            if cause_cols:
                cause_col = st.selectbox("Neden Sutunu:", cause_cols, key="cause_col")
                
                cause_counts = ibb_data[cause_col].value_counts().head(10)
                
                fig_cause = px.pie(
                    values=cause_counts.values,
                    names=cause_counts.index,
                    title="Kesinti Nedenlerinin Dagilimi",
                    hole=0.4
                )
                fig_cause.update_layout(
                    height=500,
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='white'),
                    title_font=dict(size=16, color='white')
                )
                fig_cause.update_traces(textposition='inside', textinfo='percent+label')
                st.plotly_chart(fig_cause, use_container_width=True)
            else:
                st.warning("Neden sutunu bulunamadi")
        
        # Additional: Full district table
        st.markdown("---")
        st.subheader("Ilce Detay Tablosu")
        
        # Find İLÇE column for the table
        ilce_cols_table = [c for c in columns if 'İLÇE' in c or 'ilçe' in c.lower() or 'ilce' in c.lower()]
        
        if ilce_cols_table:
            # Create a detailed table with all districts
            district_df = ibb_data[ilce_cols_table[0]].value_counts().reset_index()
            district_df.columns = ['Ilce', 'Kesinti Sayisi']
            district_df['Yuzde'] = (district_df['Kesinti Sayisi'] / district_df['Kesinti Sayisi'].sum() * 100).round(2)
            district_df['Yuzde'] = district_df['Yuzde'].astype(str) + '%'
            district_df['Sira'] = range(1, len(district_df) + 1)
            district_df = district_df[['Sira', 'Ilce', 'Kesinti Sayisi', 'Yuzde']]
            
            st.dataframe(district_df, use_container_width=True, hide_index=True)
        
        # Time analysis
        st.markdown("---")
        st.subheader("Zaman Analizi")
        
        # Handle Turkish characters in date column names
        date_cols = [c for c in columns if any(x in c.lower() for x in ['tarih', 'date', 'zaman', 'TARİH', 'başlangıç', 'BAŞLANGIÇ'])]
        
        if date_cols:
            date_col = st.selectbox("Tarih Sutunu:", date_cols, key="date_col")
            
            try:
                ibb_data_copy = ibb_data.copy()
                ibb_data_copy[date_col] = pd.to_datetime(ibb_data_copy[date_col])
                daily_counts = ibb_data_copy.groupby(ibb_data_copy[date_col].dt.date).size().reset_index()
                daily_counts.columns = ['Tarih', 'Kesinti Sayisi']
                
                fig_time = px.line(
                    daily_counts,
                    x='Tarih',
                    y='Kesinti Sayisi',
                    title="Gunluk Kesinti Sayisi",
                    markers=True
                )
                fig_time.update_layout(height=400, plot_bgcolor='white')
                st.plotly_chart(fig_time, use_container_width=True)
                
                # Weekly/Day of week analysis
                col1, col2 = st.columns(2)
                
                with col1:
                    # Day of week
                    ibb_data_copy['gun'] = ibb_data_copy[date_col].dt.day_name()
                    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
                    day_counts = ibb_data_copy['gun'].value_counts().reindex(day_order)
                    
                    fig_day = px.bar(
                        x=day_counts.index,
                        y=day_counts.values,
                        title="Haftanin Gunlerine Gore Kesinti",
                        labels={'x': 'Gun', 'y': 'Kesinti Sayisi'}
                    )
                    fig_day.update_layout(plot_bgcolor='white')
                    st.plotly_chart(fig_day, use_container_width=True)
                
                with col2:
                    # Hour of day if available
                    if ibb_data_copy[date_col].dt.hour.sum() > 0:
                        ibb_data_copy['saat'] = ibb_data_copy[date_col].dt.hour
                        hour_counts = ibb_data_copy['saat'].value_counts().sort_index()
                        
                        fig_hour = px.bar(
                            x=hour_counts.index,
                            y=hour_counts.values,
                            title="Saatlere Gore Kesinti",
                            labels={'x': 'Saat', 'y': 'Kesinti Sayisi'}
                        )
                        fig_hour.update_layout(plot_bgcolor='white')
                        st.plotly_chart(fig_hour, use_container_width=True)
                    
            except Exception as e:
                st.warning(f"Tarih analizi yapilamadi: {e}")
        else:
            st.warning("Tarih sutunu bulunamadi")
    
    else:
        st.warning("IBB kesinti verisi bulunamadi. Lutfen veriyi data/raw/ klasorune ekleyin.")


# ============================================
# Project Report Page
# ============================================
elif page == "Proje Raporu":
    st.markdown('<div class="section-header">Proje Raporu ve Bulgular</div>', unsafe_allow_html=True)
    
    # Introduction
    st.markdown("""
    Bu sayfa, BEDAS Prediktif Bakim Projesi kapsaminda kullanilan veri setlerini, uygulanan makine ogrenmesi 
    yaklasimlarini ve elde edilen bulgulari detayli bir sekilde sunmaktadir.
    """)
    
    st.markdown("---")
    
    # ============================================
    # SECTION 1: Dataset Categories and Specifications
    # ============================================
    st.subheader("Veri Setleri ve Ozellikleri")
    
    # Create tabs for different categories
    tab1, tab2, tab3, tab4 = st.tabs([
        "Transformator Verileri", 
        "Hat/Iletim Verileri", 
        "Genel Bakim Verileri",
        "Kesinti Verileri"
    ])
    
    # ----------------------
    # TAB 1: Transformer Datasets
    # ----------------------
    with tab1:
        st.markdown("### Transformator Ariza ve Saglik Verileri")
        
        # Dataset 1: DGA Transformer
        with st.expander("Dataset 1: Failure Analysis in Power Transformers", expanded=True):
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.markdown("**Veri Seti Bilgileri**")
                info_df = pd.DataFrame({
                    'Ozellik': ['Kaynak', 'Ornek Sayisi', 'Ozellik Sayisi', 'Hedef Degisken', 'Gorev'],
                    'Deger': ['Kaggle', '470', '16', 'Health Index (0-100)', 'Regresyon / Anomali Tespiti']
                })
                st.dataframe(info_df, hide_index=True, use_container_width=True)
            
            with col2:
                st.markdown("**Veri Dengesizligi**")
                st.warning("""
                **Asiri Dengesizlik:**  
                - Normal: 461 ornek  
                - Arizali: 9 ornek  
                
                Bu durum geleneksel siniflandirma yerine  
                **Anomali Tespiti** yaklasimini gerektirmistir.
                """)
            
            st.markdown("**Ozellikler (Features)**")
            features_df = pd.DataFrame({
                'Kategori': ['Cozunmus Gazlar', 'Cozunmus Gazlar', 'Cozunmus Gazlar', 'Cozunmus Gazlar', 
                            'Cozunmus Gazlar', 'Cozunmus Gazlar', 'Cozunmus Gazlar', 'Cozunmus Gazlar', 
                            'Cozunmus Gazlar', 'Kimyasal', 'Elektriksel', 'Elektriksel', 'Elektriksel', 
                            'Fiziksel', 'Hedef', 'Hedef'],
                'Ozellik': ['Hydrogen (H2)', 'Oxygen (O2)', 'Nitrogen (N2)', 'Methane (CH4)', 
                           'CO', 'CO2', 'Ethylene (C2H4)', 'Ethane (C2H6)', 'Acetylene (C2H2)',
                           'DBDS (Dibenzyl Disulfide)', 'Power Factor', 'Interfacial V', 'Dielectric Rigidity',
                           'Water Content', 'Health Index', 'Life Expectation'],
                'Aciklama': ['Hidrojen gazi konsantrasyonu', 'Oksijen gazi konsantrasyonu', 
                            'Azot gazi konsantrasyonu', 'Metan gazi konsantrasyonu',
                            'Karbon monoksit', 'Karbon dioksit', 'Etilen gazi', 'Etan gazi', 
                            'Asetilen gazi (kritik ariza gostergesi)', 'Yag bozunma gostergesi',
                            'Guc faktoru', 'Ara yuzey gerilimi', 'Dielektrik dayanim',
                            'Yagdaki su miktari', 'Saglik puani (0-100)', 'Tahmini kalan omur']
            })
            st.dataframe(features_df, hide_index=True, use_container_width=True)
            
            st.markdown("**Kaynak:** [Kaggle - Failure Analysis in Power Transformers](https://www.kaggle.com/datasets/shashwatwork/failure-analysis-in-power-transformers-dataset)")
        
        # Dataset 2: ETDataset
        with st.expander("Dataset 2: Electricity Transformer Dataset (ETDataset)", expanded=True):
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.markdown("**Veri Seti Bilgileri**")
                info_df = pd.DataFrame({
                    'Ozellik': ['Kaynak', 'Alt Kume', 'Ornek Sayisi', 'Zaman Cozunurlugu', 
                               'Zaman Araligi', 'Hedef Degisken', 'Gorev'],
                    'Deger': ['GitHub', 'ETTm2', '69,680', '15 dakika', 
                             'Temmuz 2016 - Haziran 2018', 'Overload Risk (Proxy)', 'Zaman Serisi Siniflandirma']
                })
                st.dataframe(info_df, hide_index=True, use_container_width=True)
            
            with col2:
                st.markdown("**Proxy Etiketleme Stratejisi**")
                st.info("""
                **Esik Degerleri (90. Persentil):**  
                - Yag Sicakligi (OT): 42.59C  
                - Toplam Yuk: 104.09  
                
                Her iki esik asildiginda **Yuksek Risk** olarak etiketlenir.
                """)
            
            st.markdown("**Ozellikler (Features)**")
            features_df = pd.DataFrame({
                'Ozellik': ['date', 'HUFL', 'HULL', 'MUFL', 'MULL', 'LUFL', 'LULL', 'OT'],
                'Tam Adi': ['Tarih', 'High Use Full Load', 'High Use Less Load', 
                           'Middle Use Full Load', 'Middle Use Less Load',
                           'Low Use Full Load', 'Low Use Less Load', 'Oil Temperature'],
                'Aciklama': ['Kayit zamani', 'Yuksek gerilim - aktif yuk', 'Yuksek gerilim - reaktif yuk',
                            'Orta gerilim - aktif yuk', 'Orta gerilim - reaktif yuk',
                            'Dusuk gerilim - aktif yuk', 'Dusuk gerilim - reaktif yuk',
                            'Transformator yag sicakligi (Hedef)']
            })
            st.dataframe(features_df, hide_index=True, use_container_width=True)
            
            st.markdown("**Kaynak:** [GitHub - ETDataset](https://github.com/zhouhaoyi/ETDataset)")
    
    # ----------------------
    # TAB 2: Line/Transmission Datasets
    # ----------------------
    with tab2:
        st.markdown("### Hat ve Iletim Hatti Ariza Verileri")
        
        with st.expander("Dataset 4: Power System Faults Dataset", expanded=True):
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.markdown("**Veri Seti Bilgileri**")
                info_df = pd.DataFrame({
                    'Ozellik': ['Kaynak', 'Ornek Sayisi', 'Normal', 'Arizali', 'Hedef', 'Gorev'],
                    'Deger': ['Kaggle', '12,001', '6,505', '5,496', 'Fault Type', 'Coklu Sinif Siniflandirma']
                })
                st.dataframe(info_df, hide_index=True, use_container_width=True)
            
            with col2:
                st.markdown("**Ariza Tipleri**")
                st.markdown("""
                - **Line Breakage** - Hat kopmasi
                - **Transformer Failure** - Transformator arizasi  
                - **Overheating** - Asiri isinma
                """)
            
            st.markdown("**Kaynak:** [Kaggle - Power System Faults](https://www.kaggle.com/datasets/ziya07/power-system-faults-dataset)")
    
    # ----------------------
    # TAB 3: General Predictive Maintenance
    # ----------------------
    with tab3:
        st.markdown("### Genel Prediktif Bakim Verileri")
        
        with st.expander("Dataset 3: AI4I 2020 Predictive Maintenance Dataset", expanded=True):
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.markdown("**Veri Seti Bilgileri**")
                info_df = pd.DataFrame({
                    'Ozellik': ['Kaynak', 'Tip', 'Ornek Sayisi', 'Hedef', 'Ariza Orani', 'Gorev'],
                    'Deger': ['UCI ML Repository', 'Sentetik (Gercekci)', '10,000', 
                             'Machine Failure (Binary)', '~3.4%', 'Binary Siniflandirma']
                })
                st.dataframe(info_df, hide_index=True, use_container_width=True)
            
            with col2:
                st.markdown("**Ariza Modlari**")
                failure_modes = pd.DataFrame({
                    'Kisaltma': ['TWF', 'HDF', 'PWF', 'OSF', 'RNF'],
                    'Aciklama': ['Tool Wear Failure', 'Heat Dissipation Failure', 
                                'Power Failure', 'Overstrain Failure', 'Random Failure']
                })
                st.dataframe(failure_modes, hide_index=True, use_container_width=True)
            
            st.markdown("**Kaynak:** [UCI ML Repository - AI4I 2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)")
    
    # ----------------------
    # TAB 4: Outage Data
    # ----------------------
    with tab4:
        st.markdown("### Kesinti ve Guvenilirlik Verileri")
        
        with st.expander("Dataset 5: IBB Plansiz Elektrik Kesintileri", expanded=True):
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.markdown("**Veri Seti Bilgileri**")
                info_df = pd.DataFrame({
                    'Ozellik': ['Kaynak', 'Kapsam', 'Bolge', 'Kullanim', 'Model'],
                    'Deger': ['IBB Acik Veri', 'Avrupa Yakasi (BEDAS)', 'Istanbul', 
                             'Gorsellestirme ve Analiz', 'Yok (Sadece EDA)']
                })
                st.dataframe(info_df, hide_index=True, use_container_width=True)
            
            with col2:
                st.markdown("**Analiz Alanlari**")
                st.markdown("""
                **Analizler:**  
                - Bolgesel kesinti dagilimi  
                - Kesinti nedenleri analizi  
                - Zamansal trendler  
                - Etkilenen abone sayisi  
                """)
    
    st.markdown("---")
    
    # ============================================
    # SECTION 2: ML Approaches and Findings
    # ============================================
    st.subheader("Makine Ogrenmesi Yaklasimlari ve Bulgular")
    
    with st.expander("Dataset 1: Transformer DGA - Bulgular", expanded=True):
        st.markdown("### Problem Tanimi")
        st.markdown("""
        Bu calisma, kosul izleme verileri kullanarak guc transformatorlerinde ariza tespitini arastirmaktadir.
        Veri seti **470 ornek** icermektedir: **461 ornek normal calisma kosullarini**, yalnizca **9 ornek 
        arizali durumlari** temsil etmektedir.
        """)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Yaklasim 1: Random Forest (Baseline)")
            st.markdown("**Karisiklik Matrisi:**")
            cm_rf = pd.DataFrame({
                'Tahmin: Normal': [92, 0],
                'Tahmin: Arizali': [0, 2]
            }, index=['Gercek: Normal', 'Gercek: Arizali'])
            st.dataframe(cm_rf, use_container_width=True)
            
            st.success("""
            **Metrikler:**  
            - Accuracy: 100%  
            - Precision: 1.00  
            - Recall: 1.00  
            - F1-score: 1.00
            """)
            
            st.warning("""
            **Uyari:** Bu sonuclar yanilticidir! Test setindeki yalnizca 2 arizali ornek ile 
            modelin genelleme yetenegi guvenilir sekilde degerlendirmek imkansizdir.
            """)
        
        with col2:
            st.markdown("### Yaklasim 2: Isolation Forest (Anomali Tespiti)")
            st.markdown("**Karisiklik Matrisi:**")
            cm_if = pd.DataFrame({
                'Tahmin: Normal': [447, 2],
                'Tahmin: Anomali': [14, 7]
            }, index=['Gercek: Normal', 'Gercek: Arizali'])
            st.dataframe(cm_if, use_container_width=True)
            
            st.info("""
            **Metrikler:**  
            - Dogru Tespit: 7/9 ariza (~78% Recall)  
            - Kacirilan Ariza: 2  
            - Yanlis Alarm: 14
            """)
            
            st.success("""
            **Avantaj:** Yanlis alarmlar artsa da cogu ariza yakalanmistir - 
            arizayi kacirmanin ciddi sonuclari olabilecek guc sistemlerinde kritik onem tasir.
            """)
        
        st.markdown("### Ana Bulgu")
        st.info("""
        **Guvenlik acisindan kritik sistemlerde ariza recall'u genel dogruluktan daha onemlidir.**
        Yuksek dengesizlige sahip transformator veri setlerinde, denetimli siniflandirma modelleri 
        yaniltici sonuclar uretebilir. **Isolation Forest tabanli anomali tespiti** daha pratik ve 
        guvenilir bir cozum sunar.
        """)
    
    with st.expander("Dataset 2: ETDataset LSTM - Bulgular", expanded=True):
        st.markdown("### Model Performansi")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### LSTM Mimarisi")
            st.code("""
Input: (batch, 96 timesteps, 7 features)
    -> Bidirectional LSTM (64 units, dropout=0.2)
    -> BatchNormalization
    -> Bidirectional LSTM (32 units, dropout=0.2)
    -> BatchNormalization
    -> Dense (16 units, ReLU)
    -> Dropout (0.3)
    -> Dense (1 unit, Sigmoid)
Output: Overload probability
            """)
        
        with col2:
            st.success("""
            **Sonuclar:**  
            - Accuracy: **97.34%** (Hedef: >85%)  
            - Recall: ~100%  
            - False Negatives: 1
            """)
            
            st.markdown("**Karisiklik Matrisi:**")
            cm_lstm = pd.DataFrame({
                'Metrik': ['True Positive (TP)', 'True Negative (TN)', 
                          'False Positive (FP)', 'False Negative (FN)'],
                'Sayi': [387, 13079, 469, 1]
            })
            st.dataframe(cm_lstm, hide_index=True, use_container_width=True)
    
    # Decision Tree Analysis for ETDataset
    with st.expander("Dataset 2: ETDataset Decision Tree - Bulgular", expanded=True):
        st.markdown("### Decision Tree Model Analizi")
        st.markdown("""
        LSTM'e ek olarak, kural tabanli bir ogrenme yaklasimini degerlendirmek ve model davranisini 
        karsilastirmak icin ayni etiketlenmis veri setine **Decision Tree Classifier** uygulanmistir.
        Decision Tree'ler bu gorev icin ozellikle uygundur cunku acik karar kurallari uretirler.
        """)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Model Bilgileri**")
            model_info = pd.DataFrame({
                'Ozellik': ['Algoritma', 'Toplam Kayit', 'Egitim Seti', 'Test Seti', 
                           'Max Derinlik', 'Min Split Ornegi', 'Min Leaf Ornegi'],
                'Deger': ['Decision Tree Classifier', '69,680', '55,744 (80%)', '13,936 (20%)',
                         '5', '50', '20']
            })
            st.dataframe(model_info, hide_index=True, use_container_width=True)
        
        with col2:
            st.markdown("**Model Performansi**")
            st.success("""
            **Test Sonuclari:**  
            - Accuracy: **99.99%**  
            - F1-Score: **0.9987**  
            - Cross-Validation F1: **1.0000**
            
            Egitim ve test performansi arasindaki fark 0.02'nin altinda - 
            **overfitting gozlemlenmemistir**.
            """)
        
        st.markdown("---")
        st.markdown("### Siniflandirma Sonuclari")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Yuksek Risk Sinifi Metrikleri:**")
            metrics_df = pd.DataFrame({
                'Metrik': ['Precision (High Risk)', 'Recall (High Risk)', 'False Positives', 'False Negatives'],
                'Deger': ['100%', '99.7%', '0', '1']
            })
            st.dataframe(metrics_df, hide_index=True, use_container_width=True)
            
            st.info("""
            Model **sifir yanlis alarm** uretirken yalnizca **bir yuksek risk vakasini** kacirmistir.
            """)
        
        with col2:
            st.markdown("**Ozellik Onemliligi (Feature Importance):**")
            importance_df = pd.DataFrame({
                'Ozellik': ['total_load', 'Oil Temperature (OT)', 'Diger Degiskenler'],
                'Onem': ['86.3%', '13.7%', '~0%']
            })
            st.dataframe(importance_df, hide_index=True, use_container_width=True)
            
            st.warning("""
            Model neredeyse tamamen **total_load** ve **OT** degiskenlerine dayanmaktadir.
            Bu, modelin gurultu yerine anlamli bir karar yapisi ogrendigini gosterir.
            """)
        
        st.markdown("---")
        st.markdown("### Ogrenilen Karar Kurallari")
        
        st.markdown("""
        Egitilmis Decision Tree **3 derinlige** ve **5 yaprak dugume** sahiptir. 
        Ogrenilen karar mantigi asagidaki gibi ozetlenebilir:
        """)
        
        st.code("""
IF total_load <= 104.11:
    -> Low Risk
ELSE:
    IF OT <= 42.59:
        -> Low Risk
    ELSE:
        -> High Risk
        """)
        
        st.success("""
        **Onemli Bulgu:** Bu kurallar, veri seti olusturulurken kullanilan proxy etiketleme stratejisiyle 
        **dogrudan eslesmektedir**. Bu guclu uyum, etiketleme yaklasiminin gecerliligini destekler ve 
        Decision Tree'nin temel risk tanimini basariyla yakalamis oldugunu gosterir.
        """)
        
        st.markdown("---")
        st.markdown("### Sonuc")
        st.info("""
        Bu calisma, **gercek ariza etiketleri olmadan** proxy tabanli etiketleme kullanilarak 
        ariza riski tahmininin elde edilebilecegini gostermektedir. Onerilen yaklasim sunlari saglar:
        
        - Gercek ariza kayitlari olmadan ariza riski tahmini
        - Yorumlanabilir makine ogrenmesi modeli
        - Etiketleme stratejisinin dogrulanmasi
        """)
    
    # Dataset 3: AI4I 2020 Findings
    with st.expander("Dataset 3: AI4I 2020 Baseline - Bulgular", expanded=True):
        st.markdown("### Problem Tanimi")
        st.markdown("""
        AI4I 2020 Predictive Maintenance Dataset, endustriyel makine arizalarini tahmin etmek icin 
        kullanilan sentetik ancak gercekci bir veri setidir. Veri seti **10,000 kayit** icerir ve 
        makine sensoru verilerine dayanarak ariza tahmini yapar.
        """)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Model Bilgileri**")
            model_info = pd.DataFrame({
                'Ozellik': ['Algoritma', 'Toplam Kayit', 'Ariza Orani', 'Sinif Dengeleme', 'Hedef'],
                'Deger': ['Random Forest + XGBoost Ensemble', '10,000', '~3.4%', 'SMOTE', 'Machine Failure (Binary)']
            })
            st.dataframe(model_info, hide_index=True, use_container_width=True)
            
            st.markdown("**Ozellikler:**")
            st.markdown("""
            - Air Temperature [K]
            - Process Temperature [K]
            - Rotational Speed [rpm]
            - Torque [Nm]
            - Tool Wear [min]
            """)
        
        with col2:
            st.markdown("**Model Performansi**")
            st.success("""
            **Test Sonuclari:**  
            - Accuracy: **94.6%** (Hedef: >93%)  
            - ROC-AUC: Yuksek  
            - F1-Score: Dengeli
            
            Hedef metrik basariyla asilmistir.
            """)
            
            st.markdown("**Ariza Modlari:**")
            failure_modes = pd.DataFrame({
                'Mod': ['TWF', 'HDF', 'PWF', 'OSF', 'RNF'],
                'Aciklama': ['Tool Wear Failure', 'Heat Dissipation Failure', 
                            'Power Failure', 'Overstrain Failure', 'Random Failure']
            })
            st.dataframe(failure_modes, hide_index=True, use_container_width=True)
        
        st.markdown("---")
        st.markdown("### Sinif Dengesizligi Cozumu")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Problem:**")
            st.warning("""
            Veri setindeki ariza orani yalnizca **~3.4%** olup ciddi sinif dengesizligi olusturmaktadir.
            Bu durum, modelin cogunluk sinifina (normal) yonelik tahmin yapmasina neden olabilir.
            """)
        
        with col2:
            st.markdown("**Cozum - SMOTE:**")
            st.info("""
            **Synthetic Minority Over-sampling Technique (SMOTE)** kullanilarak azinlik sinifi 
            sentetik orneklerle zenginlestirilmistir. Bu yaklasim:
            
            - Azinlik sinifi icin yeni ornekler olusturur
            - Modelin ariza durumlarini daha iyi ogrenmesini saglar
            - Genel performansi arttirir
            """)
        
        st.markdown("### Ana Bulgu")
        st.success("""
        **Random Forest + XGBoost Ensemble** modeli, SMOTE ile dengelenmis veri uzerinde 
        **%94.6 dogruluk** elde etmistir. Bu sonuc, hedef metrik olan **%93**'u asmaktadir.
        Model, farkli ariza modlarini basariyla ayirt edebilmektedir.
        """)
    
    # Dataset 4: Power System Faults Findings  
    with st.expander("Dataset 4: Power System Faults - Bulgular", expanded=True):
        st.markdown("### Problem Tanimi")
        st.markdown("""
        Bu calisma, uc fazli guc sistemlerinde ariza tespiti ve siniflandirmasini arastirmaktadir.
        Veri seti **12,001 ornek** icermektedir: **6,505 normal** ve **5,496 arizali** durum.
        """)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Veri Seti Bilgileri**")
            info_df = pd.DataFrame({
                'Ozellik': ['Toplam Kayit', 'Normal', 'Arizali', 'Giris Ozellikleri', 'Cikis'],
                'Deger': ['12,001', '6,505 (54%)', '5,496 (46%)', 'Ia, Ib, Ic, Va, Vb, Vc', 'Fault Indicators [G,C,B,A]']
            })
            st.dataframe(info_df, hide_index=True, use_container_width=True)
        
        with col2:
            st.markdown("**Ariza Tipleri**")
            st.markdown("""
            - **Line Breakage** - Hat kopmasi
            - **Transformer Failure** - Transformator arizasi  
            - **Overheating** - Asiri isinma
            - **Phase Faults** - Faz arizalari (A, B, C, Ground)
            """)
        
        st.markdown("---")
        st.markdown("### Karsilastirmali Model Analizi")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Random Forest Sonuclari:**")
            cm_rf = pd.DataFrame({
                'Tahmin: No Fault': [1296, 5],
                'Tahmin: Fault': [5, 1095]
            }, index=['Gercek: No Fault', 'Gercek: Fault'])
            st.dataframe(cm_rf, use_container_width=True)
            
            st.success("**Accuracy: ~100%**")
            st.warning("""
            **Uyari:** Bu kadar yuksek dogruluk potansiyel **overfitting** riski tasir.
            Model, egitim verisindeki kaliplari ezberlemis olabilir.
            """)
        
        with col2:
            st.markdown("**SVM (RBF Kernel) Sonuclari:**")
            cm_svm = pd.DataFrame({
                'Tahmin: No Fault': [1298, 51],
                'Tahmin: Fault': [3, 1049]
            }, index=['Gercek: No Fault', 'Gercek: Fault'])
            st.dataframe(cm_svm, use_container_width=True)
            
            st.info("""
            **Metrikler:**  
            - Accuracy: **98%**  
            - Fault Recall: **95%**  
            - F1-Score: **0.97**
            """)
        
        st.markdown("---")
        st.markdown("### Mevcut Fault Classifier Durumu")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.error("""
            **Mevcut Performans:**  
            - Accuracy: **32.4%**  
            - Hedef: **>88%**  
            - Durum: **Hedef Karsilanmadi**
            """)
        
        with col2:
            st.markdown("**Dusuk Performans Nedenleri:**")
            st.warning("""
            1. **Sinirli Veri Seti Boyutu** - Coklu sinif icin yetersiz ornek
            2. **Sinif Dengesizligi** - Bazi ariza tipleri az temsil edilmis
            3. **Ozellik Muhendisligi** - Daha gelismis ozellikler gerekebilir
            4. **Model Karmasikligi** - Daha derin modeller denenebilir
            """)
        
        st.markdown("### Oneriler")
        st.info("""
        **Gelecek Iyilestirmeler:**
        
        1. Daha fazla ve cesitli ariza verisi toplanmali
        2. Hiyerarsik siniflandirma yaklasimi denenebilir
        3. Deep Learning modelleri (CNN, Transformer) uygulanabilir
        4. Feature engineering gelistirilebilir
        5. Cross-validation ile model secimi optimize edilebilir
        """)
        
        st.markdown("### Ana Bulgu")
        st.info("""
        **SVM** modeli daha dengeli ve guclu performans saglamaktadir. Guc sistemi korumasinda 
        **arizayi kacirmak, birkac yanlis alarm uretmekten daha kritiktir**.
        
        Mevcut Fault Classifier'in dusuk performansi, daha fazla veri ve gelismis 
        modelleme teknikleri gerektirmektedir.
        """)
    
    st.markdown("---")
    
    # ============================================
    # SECTION 3: Summary Table
    # ============================================
    st.subheader("Ozet: Veri Setleri ve Model Performanslari")
    
    summary_df = pd.DataFrame({
        'Veri Seti': [
            'Transformer DGA',
            'ETDataset (ETTm2)', 
            'AI4I 2020',
            'Power System Faults',
            'IBB Kesintileri'
        ],
        'Kategori': [
            'Transformator',
            'Transformator',
            'Genel Bakim',
            'Hat/Iletim',
            'Kesinti'
        ],
        'Model': [
            'Isolation Forest + RF/XGBoost',
            'Bidirectional LSTM',
            'RF + XGBoost Ensemble',
            'Voting Classifier (RF+XGB)',
            'Sadece Gorsellestirme'
        ],
        'Hedef Metrik': [
            'R2 > 0.85',
            'Accuracy > 85%',
            'Accuracy > 93%',
            'Accuracy > 88%',
            '-'
        ],
        'Elde Edilen': [
            'R2 = 0.9913 [OK]',
            '97.34% [OK]',
            '94.6% [OK]',
            '32.4% [!]',
            'N/A'
        ]
    })
    
    st.dataframe(summary_df, hide_index=True, use_container_width=True)
    
    # Final notes
    st.markdown("---")
    st.markdown("### Projenin Temel Cikarimlari")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.success("""
        **Basarilar:**
        - 4 modelden 3'u hedef performansi asti
        - Anomali tespiti yaklasimi dengesiz veriler icin etkili
        - Yag sicakligi kritik erken uyari gostergesi olarak dogrulandi
        - LSTM modeli ~100% ariza recall degerine ulasti
        """)
    
    with col2:
        st.warning("""
        **Iyilestirme Alanlari:**
        - Fault Classifier icin daha fazla cesitli veri toplanmali
        - EPIAS verisi SAIDI/SAIFI karsilastirmasi icin eklenebilir
        - Gercek zamanli sensor entegrasyonu planlanabilir
        - Model aciklanabilirligi (SHAP) eklenebilir
        """)


# ============================================
# Literature Search Page
# ============================================
elif page == "Literature Search":
    st.markdown('<div class="section-header">Literature Review: Power System Datasets</div>', unsafe_allow_html=True)
    
    # Abstract
    st.markdown("""
    **Abstract:** This document provides a comprehensive review of available datasets regarding power system reliability, 
    transformer health monitoring, electrical fault detection, and predictive maintenance. The datasets reviewed cover 
    a spectrum of applications ranging from Dissolved Gas Analysis (DGA) in transformers to real-time fault classification 
    in transmission lines and unplanned outage statistics in urban grids.
    """)
    
    st.info("**Author:** Enver Erman | **Date:** December 12, 2025")
    
    st.markdown("---")
    
    # Introduction
    st.subheader("Introduction")
    st.markdown("""
    The reliability of electrical grids relies heavily on the continuous monitoring of critical components such as 
    power transformers and transmission lines. Recent advancements in machine learning have necessitated high-quality 
    datasets for training predictive models. This review categorizes available datasets into four primary domains:
    
    1. **Transformer Health Monitoring**
    2. **Fault Detection in Transmission Lines**
    3. **Grid Reliability & Outages**
    4. **General Predictive Maintenance**
    """)
    
    st.markdown("---")
    
    # Section 1: Transformer Health Monitoring
    st.subheader("1. Transformer Health Monitoring")
    st.markdown("""
    Transformers are critical nodes in the power grid. Failures in these components are often preceded by 
    chemical changes in the insulating oil or thermal anomalies.
    """)
    
    with st.expander("1.1 Dissolved Gas Analysis (DGA) and Health Indices", expanded=True):
        st.markdown("""
        Several datasets focus on the chemical composition of transformer oil, specifically the presence of gases 
        like Hydrogen, Methane, and Acetylene, which serve as indicators for thermal and dielectric faults.
        
        **Failure Analysis in Power Transformers Dataset:**
        - Provides a comprehensive set of **16 features** including gas concentrations (Hydrogen, Oxygen, Nitrogen, etc.) 
          and electrical properties like Dielectric Rigidity and Power Factor
        - Explicitly includes a **"Health Index"** and **"Life Expectation"**
        - Suitable for regression and classification tasks regarding asset longevity
        - [Dataset Link (Kaggle)](https://www.kaggle.com/datasets/shashwatwork/failure-analysis-in-power-transformers-dataset)
        
        **Sample Power Transformers Health Condition Dataset:**
        - Inspired by the failure analysis dataset
        - Aggregates chemical markers (e.g., DBDS - Dibenzy Disulfide) and interfacial voltage
        - Useful for experimenting with regression models for health state prediction
        - [Dataset Link (Kaggle)](https://www.kaggle.com/datasets/easonlai/sample-power-transformers-health-condition-dataset)
        """)
        
        # Feature table for DGA
        dga_features = pd.DataFrame({
            'Feature': ['Hydrogen', 'Oxygen', 'Methane', 'CO', 'CO2', 'Ethylene', 'Ethane', 'Acetylene', 
                       'DBDS', 'Power Factor', 'Interfacial V', 'Dielectric Rigidity', 'Water Content', 'Health Index'],
            'Category': ['Gas', 'Gas', 'Gas', 'Gas', 'Gas', 'Gas', 'Gas', 'Gas', 
                        'Chemical', 'Electrical', 'Chemical', 'Electrical', 'Physical', 'Target']
        })
        st.dataframe(dga_features, use_container_width=True, hide_index=True)
    
    with st.expander("1.2 Operational Monitoring (Temperature and Load)", expanded=True):
        st.markdown("""
        Beyond chemical analysis, real-time operational metrics are vital for short-term failure prevention.
        
        **Distributed Transformer Monitoring:**
        - Focuses on mechanical and dielectric failure modes
        - Includes critical real-time sensor data:
          - Oil Temperature Indicator (OTI)
          - Winding Temperature Indicator (WTI)
          - Magnetic oil gauge readings
          - 3-phase voltage and current measurements (V_L1, I_L1, etc.)
        - [Dataset Link (Kaggle)](https://www.kaggle.com/datasets/sreshta140/ai-transformer-monitoring/data)
        
        **Electricity Transformer Dataset (ETDataset):**
        - Geared towards predictive maintenance and overload detection
        - Records load levels (High, Middle, Low Use) and oil temperature targets over time
        - Enables time-series forecasting of transformer stress
        - [Dataset Link (GitHub)](https://github.com/zhouhaoyi/ETDataset)
        """)
        
        # Feature table for operational monitoring
        op_features = pd.DataFrame({
            'Feature': ['OTI', 'WTI', 'ATI', 'Oil Level', 'Alarm/Trip Status', 'V_L1,2,3', 'I_L1,2,3'],
            'Description': ['Oil Temperature Indicator', 'Winding Temperature Indicator', 'Ambient Temperature Indicator',
                           'Magnetic Oil Gauge', 'Alarm and Trip Status', '3-Phase Voltage', '3-Phase Current']
        })
        st.dataframe(op_features, use_container_width=True, hide_index=True)
    
    st.markdown("---")
    
    # Section 2: Fault Detection
    st.subheader("2. Fault Detection and Classification in Power Systems")
    st.markdown("""
    Automated fault detection allows for rapid isolation of grid sections to prevent cascading failures. 
    The literature includes datasets generated via MATLAB/Simulink simulations to model various fault types 
    (Line-to-Ground, Line-to-Line, etc.).
    """)
    
    with st.expander("2.1 Transmission Line Faults", expanded=True):
        st.markdown("""
        **Electrical Fault Detection and Classification:**
        - Simulates a power system with **4 generators** and transmission lines using MATLAB
        - Inputs: 3-phase currents and voltages (Ia, Ib, Ic, Va, Vb, Vc)
        - Outputs: Binary classifications for Ground (G), Phase C, Phase B, and Phase A faults
        - [Dataset Link (Kaggle)](https://www.kaggle.com/datasets/esathyaprakash/electrical-fault-detection-and-classification)
        
        **Power System Faults Dataset:**
        - Captures metadata about faults including:
          - Fault Type (Line Breakage, Transformer Failure)
          - Location coordinates
          - Environmental conditions (Wind Speed, Weather)
          - Downtime metrics
        - Essential for analyzing correlation between environmental factors and grid stability
        - [Dataset Link (Kaggle)](https://www.kaggle.com/datasets/ziya07/power-system-faults-dataset)
        """)
        
        # Fault detection features
        fault_features = pd.DataFrame({
            'Feature': ['Fault ID', 'Type', 'Location (Lat/Long)', 'Voltage', 'Current', 'MW Load', 'Weather', 'Maintenance Status'],
            'Input/Output': ['ID', 'Output', 'Metadata', 'Input', 'Input', 'Input', 'Metadata', 'Metadata']
        })
        st.dataframe(fault_features, use_container_width=True, hide_index=True)
        
        # Fault classification inputs/outputs
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Inputs:**")
            st.code("[Ia, Ib, Ic, Va, Vb, Vc]")
        with col2:
            st.markdown("**Outputs (Fault Indicators):**")
            st.code("[G, C, B, A]")
    
    st.markdown("---")
    
    # Section 3: Grid Reliability
    st.subheader("3. Grid Reliability, Outages, and Renewable Integration")
    st.markdown("""
    Understanding the macroscopic behavior of the grid, including the integration of renewables and 
    unplanned outages, is crucial for utility operators.
    """)
    
    with st.expander("3.1 Unplanned Outage Statistics (Turkey)", expanded=True):
        st.markdown("""
        Two datasets provide specific insights into grid reliability in Turkey, focusing on outage durations and causes.
        
        **AVRUPA Plansiz Elektrik Kesintileri 2025:**
        - Covers the **European side of Istanbul** (BEDAS region)
        - Details the district, duration, reason for outage, and number of affected subscribers
        
        **EPIAS Plansiz Elektrik Kesintisi:**
        - A dataset from the **Energy Exchange Istanbul (EPIAS)**
        - Provides city-wide outage data
        - Includes hourly load amounts (kWh) and specific neighborhoods affected
        """)
    
    with st.expander("3.2 Renewable Energy Integration", expanded=True):
        st.markdown("""
        **A Multi-scale Time-series Dataset for Machine Learning in Decarbonized Energy Grids:**
        - Open-source repository facilitating the study of renewable integration
        - Includes normalized power data for wind and solar
        - Meteorological data: Direct Normal Irradiance (DNI), Dew Point
        - Critical for fault detection in grids with **high renewable penetration**
        - [Dataset Link (GitHub)](https://github.com/tamu-engineering-research/Open-source-power-dataset)
        """)
        
        # Renewable features
        renewable_features = pd.DataFrame({
            'Feature': ['Load Power', 'Wind Power', 'Solar Power', 'DNI', 'GHI', 'Dew Point', 'Wind Speed', 'Humidity'],
            'Type': ['Power', 'Power', 'Power', 'Solar', 'Solar', 'Meteorological', 'Meteorological', 'Meteorological']
        })
        st.dataframe(renewable_features, use_container_width=True, hide_index=True)
    
    st.markdown("---")
    
    # Section 4: General Predictive Maintenance
    st.subheader("4. General Predictive Maintenance")
    
    with st.expander("AI4I 2020 Predictive Maintenance Dataset", expanded=True):
        st.markdown("""
        While specific to manufacturing, this dataset provides a baseline for predictive maintenance 
        methodologies that can be transferred to power systems.
        
        **AI4I 2020 Predictive Maintenance Dataset:**
        - A synthetic dataset reflecting real industrial conditions
        - **Features:** Process Temperature, Rotational Speed, Torque, Tool Wear
        - **Failure Modes:** 
          - TWF (Tool Wear Failure)
          - HDF (Heat Dissipation Failure)
          - PWF (Power Failure)
          - OSF (Overstrain Failure)
          - RNF (Random Failure)
        - Provides a robust ground for training multi-class classification models
        - [Dataset Link (UCI)](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
        """)
        
        # AI4I features
        ai4i_features = pd.DataFrame({
            'Feature': ['Air Temperature', 'Process Temperature', 'Rotational Speed', 'Torque', 'Tool Wear', 'Failure Type'],
            'Unit': ['K', 'K', 'rpm', 'Nm', 'min', 'Category'],
            'Type': ['Input', 'Input', 'Input', 'Input', 'Input', 'Target']
        })
        st.dataframe(ai4i_features, use_container_width=True, hide_index=True)
    
    st.markdown("---")
    
    # Summary Table
    st.subheader("Summary of Features")
    st.markdown("The following table summarizes the key features available across the primary datasets reviewed.")
    
    summary_df = pd.DataFrame({
        'Dataset Name': [
            'Failure Analysis in Power Transformers',
            'Distributed Transformer Monitoring',
            'Power System Faults',
            'Electrical Fault Detection',
            'Decarbonized Energy Grids',
            'AI4I 2020 Predictive Maintenance'
        ],
        'Key Features': [
            'H2, O2, CH4, CO, CO2, Ethylene, Ethane, Acetylene, DBDS, Power Factor, Dielectric Rigidity, Health Index',
            'OTI, WTI, ATI, Oil Level, Alarm/Trip status, 3-Phase V & I',
            'Fault ID, Type, Location, Voltage, Current, MW Load, Weather, Maintenance Status',
            'Inputs: [Ia, Ib, Ic, Va, Vb, Vc]; Outputs: Fault Indicators [G, C, B, A]',
            'Load power, Wind power, Solar power, DNI, GHI, Dew Point, Wind Speed, Humidity',
            'Air/Process Temp, Rotational Speed, Torque, Tool Wear, Failure Type (TWF, HDF, PWF, OSF, RNF)'
        ]
    })
    st.dataframe(summary_df, use_container_width=True, hide_index=True)
    
    st.markdown("---")
    
    # Dataset Links
    st.subheader("Dataset Sources & Links")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **Transformer Datasets:**
        - [Failure Analysis in Power Transformers](https://www.kaggle.com/datasets/shashwatwork/failure-analysis-in-power-transformers-dataset)
        - [Sample Power Transformers Health](https://www.kaggle.com/datasets/easonlai/sample-power-transformers-health-condition-dataset)
        - [Distributed Transformer Monitoring](https://www.kaggle.com/datasets/sreshta140/ai-transformer-monitoring/data)
        - [ETDataset](https://github.com/zhouhaoyi/ETDataset)
        """)
    
    with col2:
        st.markdown("""
        **Fault & Reliability Datasets:**
        - [Electrical Fault Detection](https://www.kaggle.com/datasets/esathyaprakash/electrical-fault-detection-and-classification)
        - [Power System Faults](https://www.kaggle.com/datasets/ziya07/power-system-faults-dataset)
        - [Decarbonized Energy Grids](https://github.com/tamu-engineering-research/Open-source-power-dataset)
        - [AI4I 2020 Predictive Maintenance](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
        """)
    
    st.markdown("---")
    st.success("""
    **Author:** Enver Erman  
    **Research Focus:** Power System Failure Analysis and Predictive Maintenance  
    **Institution:** Kadir Has University  
    **Document:** Literature Review - Datasets for Power System Failure Analysis
    """)


# ============================================
# Transformer Health Analysis Page
# ============================================
elif page == "Transformer Analizi":
    st.markdown('<div class="section-header">Transformer Health Index Analysis & Prediction Report</div>', unsafe_allow_html=True)
    
    # Executive Summary
    st.subheader("1. Yonetici Ozeti")
    st.markdown("""
    Bu proje, transformator saglik verilerini analiz ederek potansiyel arizalari tahmin etmeyi amaclamaktadir. 
    Surekli Saglik Indeksi (HI) degeri ikili siniflandirma problemine (Normal vs. Ariza) donusturulerek, 
    sistem risk altindaki unitelerini tanimlamak icin Makine Ogrenmesi modellerini kullanmaktadir.
    
    Analiz, iki modeli karsilastirmaktadir:
    - **Gradient Boosting (GBDT)** 
    - **Support Vector Machine (SVM)**
    
    Sistem guvenilirligi icin ariza tespiti (Recall) onceliklendirmistir.
    """)
    
    st.markdown("---")
    
    # Methodology
    st.subheader("2. Metodoloji ve Veri Stratejisi")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.info("""
        **Veri Dengesizligi**
        
        - Toplam: 470 transformator
        - Arizali: 50 (%10.6)
        - Normal: 420 (%89.4)
        
        **Cozum:** SMOTE kullanilarak sentetik ariza kayitlari olusturulmustur.
        """)
    
    with col2:
        st.info("""
        **Ozellik Muhendisligi**
        
        - DGA (Cozunmus Gaz Analizi) oranlari
        - Ozellik caprazlamalari
        - Karmasik kimyasal etkilesimler
        
        **Amac:** Ariza gostergelerini yakalamak
        """)
    
    with col3:
        st.info("""
        **Siniflandirma Esigi**
        
        - Saglik Indeksi Esigi: **50**
        - HI > 50: Ariza Durumu
        - HI <= 50: Normal Durum
        
        **Mantik:** Yuksek HI = Dusuk Saglik
        """)
    
    st.markdown("---")
    
    # Model Performance Results
    st.subheader("3. Model Performans Sonuclari")
    
    # Create two columns for models
    col_svm, col_gbdt = st.columns(2)
    
    with col_svm:
        st.markdown("### A. Support Vector Machine (SVM)")
        st.markdown("*Temel model - Normal ve arizali durumlar arasinda karar siniri*")
        
        # Metrics
        svm_metrics = pd.DataFrame({
            'Metrik': ['Dogruluk (Accuracy)', 'F1-Skor', 'Geri Cagirim (Recall)', 'Dengeli Dogruluk'],
            'Deger': ['93.62%', '66.67%', '60.00%', '78.33%']
        })
        st.dataframe(svm_metrics, hide_index=True, use_container_width=True)
        
        # Confusion Matrix
        st.markdown("**Karisiklik Matrisi**")
        svm_cm = np.array([[82, 2], [4, 6]])
        fig_svm = px.imshow(
            svm_cm,
            labels=dict(x="Tahmin", y="Gercek", color="Sayi"),
            x=['Normal', 'Ariza'],
            y=['Normal', 'Ariza'],
            text_auto=True,
            color_continuous_scale='Blues',
            title="SVM Karisiklik Matrisi"
        )
        fig_svm.update_layout(height=300)
        st.plotly_chart(fig_svm, use_container_width=True)
        
        st.warning("""
        **Analiz:**
        - Dogru Tahminler: 82 Normal, 6 Arizali
        - Kacirilan Arizalar: **4 ariza** tespit edilemedi
        - Bu, bakim operasyonlari icin onemli bir risk olusturur
        """)
    
    with col_gbdt:
        st.markdown("### B. Gradient Boosting (GBDT)")
        st.markdown("*Ozellik etkilesimlerine odaklanan gelismis model*")
        
        # Metrics
        gbdt_metrics = pd.DataFrame({
            'Metrik': ['Dogruluk (Accuracy)', 'F1-Skor', 'Geri Cagirim (Recall)', 'Dengeli Dogruluk'],
            'Deger': ['94.68%', '76.19%', '80.00%', '89.40%']
        })
        st.dataframe(gbdt_metrics, hide_index=True, use_container_width=True)
        
        # Confusion Matrix
        st.markdown("**Karisiklik Matrisi**")
        gbdt_cm = np.array([[81, 3], [2, 8]])
        fig_gbdt = px.imshow(
            gbdt_cm,
            labels=dict(x="Tahmin", y="Gercek", color="Sayi"),
            x=['Normal', 'Ariza'],
            y=['Normal', 'Ariza'],
            text_auto=True,
            color_continuous_scale='Greens',
            title="GBDT Karisiklik Matrisi"
        )
        fig_gbdt.update_layout(height=300)
        st.plotly_chart(fig_gbdt, use_container_width=True)
        
        st.success("""
        **Analiz:**
        - Dogru Tahminler: 81 Normal, 8 Arizali
        - Kacirilan Arizalar: Sadece **2 ariza** - SVM'in yarisi!
        - 10 arizadan 8'ini yakalama basarisi
        """)
    
    st.markdown("---")
    
    # Model Comparison Chart
    st.subheader("Model Karsilastirmasi")
    
    comparison_df = pd.DataFrame({
        'Metrik': ['Accuracy', 'F1-Score', 'Recall', 'Balanced Accuracy'],
        'SVM': [93.62, 66.67, 60.00, 78.33],
        'GBDT': [94.68, 76.19, 80.00, 89.40]
    })
    
    fig_compare = go.Figure()
    fig_compare.add_trace(go.Bar(
        name='SVM',
        x=comparison_df['Metrik'],
        y=comparison_df['SVM'],
        marker_color='#3498db',
        text=comparison_df['SVM'].apply(lambda x: f'{x:.1f}%'),
        textposition='outside'
    ))
    fig_compare.add_trace(go.Bar(
        name='GBDT',
        x=comparison_df['Metrik'],
        y=comparison_df['GBDT'],
        marker_color='#27ae60',
        text=comparison_df['GBDT'].apply(lambda x: f'{x:.1f}%'),
        textposition='outside'
    ))
    
    fig_compare.update_layout(
        title='SVM vs GBDT Model Karsilastirmasi',
        yaxis_title='Yuzde (%)',
        barmode='group',
        height=400,
        plot_bgcolor='white',
        yaxis=dict(range=[0, 110])
    )
    st.plotly_chart(fig_compare, use_container_width=True)
    
    st.markdown("---")
    
    # Feature Importance
    st.subheader("4. Temel Etkenler: Ozellik Onemliligi")
    
    st.markdown("""
    GBDT analizi, ariza tahminlerini yonlendiren kimyasal belirtecleri ortaya koymaktadir:
    """)
    
    # Feature importance data
    feature_importance = pd.DataFrame({
        'Ozellik': ['Hydrogen (H2)', 'C2H2/C2H4 Orani', 'Methane (CH4)', 'Ethylene (C2H4)', 
                   'CO/CO2 Orani', 'Acetylene (C2H2)', 'Power Factor', 'Water Content'],
        'Onem': [0.42, 0.18, 0.12, 0.08, 0.07, 0.05, 0.05, 0.03]
    })
    
    fig_importance = px.bar(
        feature_importance,
        x='Onem',
        y='Ozellik',
        orientation='h',
        title='GBDT Model - Ozellik Onemliligi',
        color='Onem',
        color_continuous_scale='Viridis'
    )
    fig_importance.update_layout(
        height=400,
        yaxis=dict(categoryorder='total ascending'),
        showlegend=False
    )
    st.plotly_chart(fig_importance, use_container_width=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.error("""
        **Baskin Ozellik**
        
        🔴 **Hydrogen (H2)**
        
        Transformator sagligini tahmin etmek icin en kritik gosterge.
        """)
    
    with col2:
        st.warning("""
        **Ikincil Ozellikler**
        
        🟡 **C2H2/C2H4 Orani**
        
        Ark ve isinma arasindaki farki belirler.
        """)
    
    with col3:
        st.info("""
        **Ucuncu Ozellik**
        
        🔵 **Methane (CH4)**
        
        Termal bozunma gostergesi.
        """)
    
    st.markdown("---")
    
    # Conclusion
    st.subheader("5. Sonuc ve Oneri")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.success("""
        ### 🏆 Kazanan: GBDT
        
        **Gradient Boosting** modeli bu uygulama icin ustun secimdir.
        """)
    
    with col2:
        st.markdown("""
        **Gerekce:**
        
        | Kriter | SVM | GBDT | Fark |
        |--------|-----|------|------|
        | Recall | 60% | **80%** | +20% |
        | F1-Score | 66.67% | **76.19%** | +9.52% |
        | Kacirilan Ariza | 4 | **2** | -50% |
        
        **Prediktif bakimda**, bir arizayi kacirmak (False Negative) yanlis alarmdan cok daha tehlikelidir.
        GBDT'nin 10 arizadan 8'ini yakalama yetenegi (SVM'in 6'sina kiyasla), 
        transformator arizalarini onlemek icin daha guvenilir bir arac haline getirmektedir.
        """)
    
    # Key Takeaways
    st.markdown("---")
    st.subheader("Anahtar Cikarimlar")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("GBDT Recall", "80%", "+20% vs SVM")
    
    with col2:
        st.metric("Kacirilan Ariza", "2", "-2 vs SVM")
    
    with col3:
        st.metric("En Onemli Ozellik", "H2", "42% onem")
    
    with col4:
        st.metric("Veri Dengesizligi", "10.6%", "Arizali oran")


# Footer
st.markdown("---")
st.markdown(
    '<p style="text-align: center; color: #6c757d;">2024 BEDAS Prediktif Bakim Sistemi | Kadir Has Universitesi | Gokay</p>',
    unsafe_allow_html=True
)