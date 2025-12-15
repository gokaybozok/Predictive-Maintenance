# BEDAŞ Predictive Maintenance System - Technical Documentation

## 1. Project Overview

### 1.1 Purpose
This system provides AI-powered predictive maintenance for BEDAŞ (Boğaziçi Elektrik Dağıtım A.Ş.) electrical distribution network, enabling:
- Early detection of transformer failures
- Fault type classification
- Overload prediction
- Remaining useful life estimation

### 1.2 System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    BEDAŞ Predictive Maintenance              │
├─────────────────────────────────────────────────────────────┤
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐    │
│  │   DGA    │  │   LSTM   │  │  AI4I    │  │  Fault   │    │
│  │  Health  │  │ Overload │  │ Baseline │  │Classifier│    │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘    │
│       │             │             │             │           │
│       └─────────────┴─────────────┴─────────────┘           │
│                           │                                  │
│                    ┌──────┴──────┐                          │
│                    │  Ensemble   │                          │
│                    │  Pipeline   │                          │
│                    └──────┬──────┘                          │
│                           │                                  │
│                    ┌──────┴──────┐                          │
│                    │  Streamlit  │                          │
│                    │  Dashboard  │                          │
│                    └─────────────┘                          │
└─────────────────────────────────────────────────────────────┘
```

## 2. Data Sources

### 2.1 Dataset #1: Transformer DGA
- **Source:** Kaggle - Failure Analysis in Power Transformers
- **Features:** Dissolved gas concentrations (H₂, CH₄, C₂H₄, C₂H₆, C₂H₂, CO, CO₂)
- **Target:** Health Index (0-100)
- **Size:** ~1000 samples

### 2.2 Dataset #2: ETDataset
- **Source:** GitHub - zhouhaoyi/ETDataset
- **Features:** Time-series electrical measurements
- **Target:** Overload prediction (binary)
- **Size:** ~17,000 samples

### 2.3 Dataset #3: AI4I 2020
- **Source:** UCI ML Repository
- **Features:** Machine sensor data (temperature, rotation, torque, etc.)
- **Target:** Machine failure (binary)
- **Size:** ~10,000 samples

### 2.4 Dataset #4: Power System Faults
- **Source:** Kaggle
- **Features:** Electrical measurements during faults
- **Target:** Fault type (multi-class)
- **Size:** ~5,000 samples

### 2.5 Dataset #5: İBB Outages
- **Source:** İstanbul Büyükşehir Belediyesi Açık Veri
- **Usage:** Visualization and historical analysis only
- **Features:** Outage location, duration, cause, affected customers

## 3. Feature Engineering

### 3.1 DGA Feature Engineering

#### Rogers Four Ratios
```python
CH4_H2_ratio = Methane / Hydrogen
C2H4_C2H6_ratio = Ethylene / Ethane  
C2H2_C2H4_ratio = Acetylene / Ethylene
C2H2_CH4_ratio = Acetylene / Methane
```

#### Duval Triangle
```python
total = CH4 + C2H4 + C2H2
pct_CH4 = 100 * CH4 / total
pct_C2H4 = 100 * C2H4 / total
pct_C2H2 = 100 * C2H2 / total
```

#### TDCG (Total Dissolved Combustible Gases)
```python
TDCG = H2 + CH4 + C2H6 + C2H4 + C2H2
```

### 3.2 Time Series Features
- Sliding window sequences (96 timesteps = 24 hours)
- Forecast horizon (12 timesteps = 3 hours ahead)
- StandardScaler normalization

## 4. Models

### 4.1 DGA Health Index Model
- **Type:** Regression
- **Algorithm:** Random Forest + XGBoost Ensemble
- **Target Metric:** R² > 0.85
- **Features:** 20+ engineered features

### 4.2 LSTM Overload Predictor
- **Type:** Binary Classification
- **Architecture:**
  - Bidirectional LSTM (128 units)
  - Bidirectional LSTM (64 units)
  - Dense (32 units, ReLU)
  - Dense (1 unit, Sigmoid)
- **Target Metric:** Accuracy > 85%

### 4.3 AI4I Baseline Model
- **Type:** Binary Classification
- **Algorithm:** Random Forest + XGBoost Ensemble
- **Target Metric:** Accuracy > 93%
- **Class Balancing:** SMOTE

### 4.4 Fault Classifier
- **Type:** Multi-class Classification
- **Algorithm:** Voting Classifier (RF + XGBoost)
- **Target Metric:** Accuracy > 88%

## 5. Evaluation Metrics

### 5.1 Regression Metrics
- R² Score (coefficient of determination)
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- MAPE (Mean Absolute Percentage Error)

### 5.2 Classification Metrics
- Accuracy
- Precision, Recall, F1-Score
- ROC-AUC
- Confusion Matrix

### 5.3 Regulatory Metrics

#### SAIDI (System Average Interruption Duration Index)
```
SAIDI = Σ(Customer Outage Duration) / Total Customers
Unit: minutes per customer per year
Benchmark: 30-60 minutes (urban)
```

#### SAIFI (System Average Interruption Frequency Index)
```
SAIFI = Σ(Customers Interrupted) / Total Customers
Unit: interruptions per customer per year
Benchmark: 0.8-1.5 (urban)
```

## 6. Dashboard

### 6.1 Features
- Real-time health score visualization
- Maintenance priority queue
- İBB historical outage analysis
- Model performance monitoring

### 6.2 Pages
1. **Ana Sayfa:** Overview metrics and gauges
2. **ML Tahminleri:** Interactive prediction interface
3. **İBB Analizi:** Regional and temporal analysis
4. **Model Performansı:** Metrics and confusion matrices

## 7. API Reference

### 7.1 Prediction Pipeline

```python
from src.models.ensemble import BEDASPredictionPipeline

pipeline = BEDASPredictionPipeline()

# Predict transformer health
result = pipeline.predict_transformer_health({
    'Hydrogen': 150,
    'Methane': 45,
    'Ethylene': 78,
    'Ethane': 12,
    'Acetylene': 5,
    'CO': 450,
    'CO2': 2500
})

# Returns:
# {
#     'health_index': 68.5,
#     'fault_type': 'Normal',
#     'fault_probability': 0.23,
#     'estimated_rul_days': 56,
#     'maintenance_priority': 'Medium'
# }
```

## 8. Deployment

### 8.1 Local Deployment
```bash
# Install dependencies
pip install -r requirements.txt

# Run preprocessing
python main.py --mode preprocess

# Run dashboard
streamlit run dashboard/app.py
```

### 8.2 Google Colab Training
1. Upload notebooks to Colab
2. Mount Google Drive
3. Run training cells
4. Download trained models

## 9. Performance Targets

| Model | Metric | Target | Status |
|-------|--------|--------|--------|
| DGA Health | R² | > 0.85 | ⏳ |
| LSTM Overload | Accuracy | > 85% | ⏳ |
| AI4I Baseline | Accuracy | > 93% | ⏳ |
| Fault Classifier | Accuracy | > 88% | ⏳ |

## 10. References

1. Rogers, R.R. (1978). "IEEE and IEC Codes to Interpret Incipient Faults in Transformers"
2. Duval, M. (2002). "A Review of Faults Detectable by Gas-in-Oil Analysis"
3. IEC 60599: "Mineral oil-filled electrical equipment in service"
4. IEEE Std C57.104: "Guide for the Interpretation of Gases Generated in Mineral Oil-Immersed Transformers"
