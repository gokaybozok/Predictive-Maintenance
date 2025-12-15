# BEDAŞ Predictive Maintenance System
## Project Report

---

**Project Title:** AI-Powered Predictive Maintenance for Electrical Distribution Network  
**Developer:** Ali Gökay Bozok  
**Institution:** Kadir Has University  
**Program:** Management Information Systems & Economics  
**Date:** December 2024

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Introduction](#2-introduction)
3. [Datasets and Data Sources](#3-datasets-and-data-sources)
4. [Methodology](#4-methodology)
5. [Model Development and Findings](#5-model-development-and-findings)
6. [Dashboard Implementation](#6-dashboard-implementation)
7. [Key Findings and Results](#7-key-findings-and-results)
8. [Limitations and Challenges](#8-limitations-and-challenges)
9. [Conclusions and Recommendations](#9-conclusions-and-recommendations)
10. [References](#10-references)

---

## 1. Executive Summary

This project presents a comprehensive AI-powered predictive maintenance system designed for BEDAŞ (Boğaziçi Elektrik Dağıtım A.Ş.) electrical distribution network. The system integrates four machine learning models to predict transformer failures, classify fault types, and estimate equipment health, enabling proactive maintenance strategies that can significantly reduce unplanned outages and maintenance costs.

### Key Achievements

| Model | Target | Achieved | Status |
|-------|--------|----------|--------|
| **DGA Health Index** | R² > 0.85 | R² = 0.9913 | ✅ Exceeded |
| **LSTM Overload Prediction** | Accuracy > 85% | 97.34% | ✅ Exceeded |
| **AI4I Baseline** | Accuracy > 93% | 94.6% | ✅ Achieved |
| **Fault Classifier** | Accuracy > 88% | 32.4% | ⚠️ Below Target |

---

## 2. Introduction

### 2.1 Background

Electrical power transformers are critical components in power transmission and distribution systems. Their failures can lead to:
- Extended power outages affecting thousands of customers
- Significant economic losses
- Safety hazards
- Regulatory non-compliance (SAIDI/SAIFI violations)

### 2.2 Problem Statement

Traditional maintenance strategies in power distribution follow either:
1. **Reactive Maintenance:** Repair after failure occurs
2. **Scheduled Maintenance:** Periodic maintenance regardless of equipment condition

Both approaches have significant drawbacks—reactive maintenance leads to unexpected outages, while scheduled maintenance can be wasteful and may still miss developing issues.

### 2.3 Project Objective

This project aims to develop a **predictive maintenance system** that:
- Predicts transformer health based on Dissolved Gas Analysis (DGA)
- Forecasts potential overload conditions using time-series analysis
- Classifies fault types for targeted maintenance
- Provides actionable insights through an interactive dashboard

---

## 3. Datasets and Data Sources

### 3.1 Dataset Overview

| # | Dataset | Source | Purpose | Size |
|---|---------|--------|---------|------|
| 1 | Failure Analysis in Power Transformers | Kaggle | DGA-based health prediction | 470 samples |
| 2 | ETDataset (ETTm2) | GitHub | Time-series overload prediction | 69,680 samples |
| 3 | AI4I 2020 Predictive Maintenance | UCI ML Repository | Baseline failure detection | 10,000 samples |
| 4 | Power System Faults Dataset | Kaggle | Multi-class fault classification | 12,001 samples |
| 5 | İBB Plansız Elektrik Kesintileri | İBB Open Data | Visualization & analysis | Variable |

### 3.2 Dataset Descriptions

#### Dataset 1: Transformer DGA Data
- **Features:** Dissolved gas concentrations (H₂, CH₄, C₂H₄, C₂H₆, C₂H₂, CO, CO₂)
- **Challenge:** Extreme class imbalance (461 normal vs. 9 faulty samples)
- **Application:** Transformer health index prediction

#### Dataset 2: ETDataset (ETTm2)
- **Time Range:** July 2016 – June 2018
- **Sampling Rate:** 15-minute intervals
- **Features:** Transformer load and temperature measurements across voltage levels
- **Variables:** HUFL, HULL, MUFL, MULL, LUFL, LULL, OT (Oil Temperature)

#### Dataset 3: AI4I 2020
- **Features:** Machine sensor data including temperature, rotation, torque
- **Target:** Binary machine failure classification
- **Challenge:** Imbalanced failure classes

#### Dataset 4: Power System Faults
- **Features:** Current and voltage measurements from three-phase power system
- **Classes:** 6,505 normal, 5,496 faulty samples
- **Application:** Fault type multi-class classification

#### Dataset 5: İBB Outage Data
- **Source:** Istanbul Metropolitan Municipality Open Data Portal
- **Features:** Outage location, duration, cause, affected regions
- **Usage:** Historical analysis and visualization only

---

## 4. Methodology

### 4.1 Feature Engineering

#### 4.1.1 DGA Feature Engineering

**Rogers Four Ratios:**
- CH₄/H₂ Ratio
- C₂H₄/C₂H₆ Ratio
- C₂H₂/C₂H₄ Ratio
- C₂H₂/CH₄ Ratio

**Duval Triangle Features:**
- Percentage of CH₄
- Percentage of C₂H₄
- Percentage of C₂H₂

**TDCG (Total Dissolved Combustible Gases):**
```
TDCG = H₂ + CH₄ + C₂H₆ + C₂H₄ + C₂H₂
```

#### 4.1.2 Time Series Feature Engineering
- Sliding window sequences (96 timesteps = 24 hours)
- Forecast horizon (12 timesteps = 3 hours ahead)
- StandardScaler normalization

#### 4.1.3 Proxy-Based Labeling (ETDataset)

Since the ETDataset lacks real fault records, a proxy-based labeling approach was implemented:

```
Total Load = HUFL + MUFL + LUFL
```

**Threshold Selection (90th Percentile):**
| Variable | Threshold |
|----------|-----------|
| Oil Temperature (OT) | 42.59°C |
| Total Load | 104.09 |

**Risk Classification:** High-risk if both OT and total load exceed thresholds.

### 4.2 Class Imbalance Handling

Multiple strategies were employed to address class imbalance:

1. **SMOTE (Synthetic Minority Over-sampling Technique):** Used for AI4I baseline model
2. **class_weight='balanced':** Applied to Random Forest classifiers
3. **scale_pos_weight:** Used for XGBoost classifiers
4. **Anomaly Detection:** Isolation Forest approach for DGA fault detection

### 4.3 Model Selection Rationale

| Model | Algorithm | Justification |
|-------|-----------|---------------|
| DGA Health | RF + XGBoost Ensemble | High accuracy for tabular data, feature importance |
| LSTM Overload | Bidirectional LSTM | Captures temporal dependencies in time-series |
| AI4I Baseline | RF + XGBoost Ensemble | Robust for mixed feature types |
| Fault Classifier | RF + XGBoost Voting | Multi-class classification capability |

---

## 5. Model Development and Findings

### 5.1 Model 1: DGA Transformer Health Index

#### Architecture
- **Algorithm:** Random Forest + XGBoost Ensemble (Regression)
- **Target:** Health Index (0-100 scale)
- **Features:** 20+ engineered features from DGA measurements

#### Performance Results
| Metric | Value |
|--------|-------|
| R² Score | 0.9913 |
| Target | > 0.85 |
| Status | ✅ **Exceeded** |

#### Key Finding: Anomaly Detection Approach

Given the extreme class imbalance (461 normal vs. 9 faulty), traditional supervised classification was complemented with **Isolation Forest** anomaly detection:

**Isolation Forest Confusion Matrix:**

| Actual / Predicted | Normal | Anomaly |
|--------------------|--------|---------|
| Normal | 447 | 14 |
| Fault | 2 | 7 |

- **Fault Recall:** ~78% (7/9 faults detected)
- **Trade-off:** Increased false alarms (14) but captured most faults

> **Insight:** In safety-critical systems, fault recall matters more than overall accuracy. Missing a fault can have severe consequences, making anomaly detection the preferred approach.

---

### 5.2 Model 2: LSTM Overload Predictor

#### Architecture
```
Input: (batch, 96 timesteps, 7 features)
    → Bidirectional LSTM (64 units, dropout=0.2)
    → BatchNormalization
    → Bidirectional LSTM (32 units, dropout=0.2)
    → BatchNormalization
    → Dense (16 units, ReLU)
    → Dropout (0.3)
    → Dense (1 unit, Sigmoid)
Output: Overload probability
```

#### Performance Results
| Metric | Value |
|--------|-------|
| Accuracy | 97.34% |
| Target | > 85% |
| Status | ✅ **Exceeded** |

#### Confusion Matrix Analysis
| Metric | Count | Description |
|--------|-------|-------------|
| True Positive (TP) | 387 | Correctly predicted high risk |
| True Negative (TN) | 13,079 | Correctly predicted low risk |
| False Positive (FP) | 469 | False alarms |
| False Negative (FN) | 1 | Missed high-risk case |

#### Key Findings
- **Recall:** ~100% - Almost all high-risk conditions detected
- **Precision:** ~45% - Acceptable trade-off for safety-critical application
- **Oil Temperature:** Identified as strongest indicator of fault risk

> **Insight:** The high coefficient for oil temperature confirms it as a key early warning indicator, consistent with transformer engineering literature.

---

### 5.3 Model 3: AI4I Baseline (Machine Failure Detection)

#### Architecture
- **Algorithm:** Random Forest + XGBoost Ensemble (Binary Classification)
- **Class Balancing:** SMOTE

#### Performance Results
| Metric | Value |
|--------|-------|
| Accuracy | 94.6% |
| Target | > 93% |
| Status | ✅ **Achieved** |

#### Saved Models
- `models/ai4i_rf.pkl`
- `models/ai4i_xgb.pkl`

---

### 5.4 Model 4: Fault Classifier

#### Architecture
- **Algorithm:** Voting Classifier (Random Forest + XGBoost)
- **Task:** Multi-class fault type classification

#### Comparative Analysis

**Random Forest Results:**
| Actual / Predicted | No Fault (0) | Fault (1) |
|--------------------|--------------|-----------|
| No Fault (0) | 1,296 | 5 |
| Fault (1) | 5 | 1,095 |

- Accuracy: ~100%
- **Concern:** Potential overfitting

**SVM Results:**
| Actual / Predicted | No Fault (0) | Fault (1) |
|--------------------|--------------|-----------|
| No Fault (0) | 1,298 | 3 |
| Fault (1) | 51 | 1,049 |

- Accuracy: 98%
- Fault Recall: 95%
- F1-score (Fault): 0.97

#### Performance Results
| Metric | Value |
|--------|-------|
| Accuracy | 32.4% |
| Target | > 88% |
| Status | ⚠️ **Below Target** |

#### Identified Issues
1. **Limited Dataset Size:** Insufficient samples for reliable multi-class learning
2. **Class Imbalance:** Uneven distribution across fault types
3. **Feature Complexity:** May require more advanced feature engineering

---

## 6. Dashboard Implementation

### 6.1 Technology Stack
- **Framework:** Streamlit
- **Visualization:** Plotly, Matplotlib
- **Backend:** Python (Pandas, NumPy, Scikit-learn)

### 6.2 Dashboard Pages

#### Page 1: Model Performansı (Model Performance)
- Dataset-Model mapping table
- Summary cards for all model performances
- Detailed metrics with expandable sections
- Performance comparison charts (actual vs. target)

#### Page 2: İBB Analizi (İBB Analysis)
- Summary statistics (total outages, regions, causes)
- Regional analysis (bar chart of outages by region)
- Cause analysis (pie chart of outage causes)
- Temporal analysis (daily trends, day-of-week distribution)

### 6.3 Key Dashboard Features
- Real-time health score visualization
- Maintenance priority queue
- Historical outage trend analysis
- Model performance monitoring
- SAIDI/SAIFI compliance tracking

---

## 7. Key Findings and Results

### 7.1 Performance Summary

| Model | Algorithm | Target Metric | Achieved | Target Met? |
|-------|-----------|--------------|----------|-------------|
| DGA Health | RF + XGBoost | R² > 0.85 | R² = 0.9913 | ✅ Yes |
| LSTM Overload | Bidirectional LSTM | Accuracy > 85% | 97.34% | ✅ Yes |
| AI4I Baseline | RF + XGBoost | Accuracy > 93% | 94.6% | ✅ Yes |
| Fault Classifier | Voting Ensemble | Accuracy > 88% | 32.4% | ❌ No |

### 7.2 Critical Insights

#### 7.2.1 Importance of Anomaly Detection
For highly imbalanced datasets (like transformer fault data), traditional supervised classification can produce misleadingly perfect results. Anomaly detection provides more realistic performance evaluation.

#### 7.2.2 Oil Temperature as Key Indicator
Across multiple analyses, oil temperature emerged as a critical early warning indicator for transformer health, confirming industry literature.

#### 7.2.3 Trade-off Between Precision and Recall
In safety-critical power systems:
- **Missing a fault (False Negative)** is more costly than **false alarms (False Positive)**
- Higher recall should be prioritized over precision

#### 7.2.4 Class Imbalance Strategies
Effective handling required multiple approaches:
- SMOTE for synthetic sample generation
- Balanced class weights
- Anomaly detection frameworks

### 7.3 Regulatory Compliance

The system enables tracking of key regulatory metrics:

#### SAIDI (System Average Interruption Duration Index)
```
SAIDI = Σ(Customer Outage Duration) / Total Customers
Target: 30-60 minutes (urban areas)
```

#### SAIFI (System Average Interruption Frequency Index)
```
SAIFI = Σ(Customers Interrupted) / Total Customers
Target: 0.8-1.5 interruptions (urban areas)
```

---

## 8. Limitations and Challenges

### 8.1 Data Limitations

| Challenge | Impact | Mitigation |
|-----------|--------|------------|
| Extreme class imbalance in DGA data | Difficult model evaluation | Anomaly detection approach |
| No real fault labels in ETDataset | Cannot validate against actual faults | Proxy-based labeling |
| Limited fault classifier data | Low multi-class accuracy | Need more diverse data |

### 8.2 Technical Challenges

1. **GPU Availability:** LSTM training performed on CPU (slower training)
   - **Recommendation:** Use Google Colab with GPU for faster training

2. **Feature Multicollinearity:** Some load variables showed unexpected negative coefficients
   - **Explanation:** Correlation effects, not true inverse relationships

3. **Model Interpretability vs. Accuracy Trade-off**
   - Chose Logistic Regression for interpretability in some analyses
   - Deep learning models offer higher accuracy but less explainability

### 8.3 Fault Classifier Underperformance

The fault classifier achieved only 32.4% accuracy (target: 88%) due to:
- Small and imbalanced training dataset
- Complex multi-class decision boundaries
- Potential feature engineering gaps

**Future Improvements:**
- Collect more diverse fault samples
- Explore advanced feature engineering
- Consider deep learning approaches
- Implement hierarchical classification

---

## 9. Conclusions and Recommendations

### 9.1 Conclusions

1. **Successful Development:** Three out of four models exceeded their target performance metrics
2. **Practical Application:** The system provides actionable insights for transformer maintenance
3. **Anomaly Detection Validates:** For rare event detection, anomaly-based approaches outperform traditional classification
4. **Oil Temperature Critical:** Confirmed as a primary indicator for transformer health monitoring

### 9.2 Recommendations for BEDAŞ Implementation

#### Short-term (0-6 months)
1. Deploy DGA Health Index model for transformer monitoring
2. Implement LSTM overload prediction for load forecasting
3. Integrate dashboard with existing SCADA systems

#### Medium-term (6-12 months)
1. Collect more fault data to improve fault classifier
2. Expand İBB analysis to include BEDAŞ-specific outage data
3. Validate models with real maintenance outcomes

#### Long-term (12+ months)
1. Deploy as API service using FastAPI/Flask
2. Integrate with mobile maintenance applications
3. Implement real-time streaming predictions
4. Develop remaining useful life (RUL) estimation module

### 9.3 Future Development Directions

1. **Enhanced Fault Classification:**
   - Acquire more comprehensive fault data
   - Implement deep learning architectures

2. **Real-time Integration:**
   - Connect to live sensor feeds
   - Implement streaming analytics

3. **Extended Analysis:**
   - Include EPİAŞ data for SAIDI/SAIFI benchmarking
   - Cross-reference with maintenance records

4. **Model Explainability:**
   - Implement SHAP values for model interpretation
   - Develop decision support interfaces

---

## 10. References

1. Rogers, R.R. (1978). "IEEE and IEC Codes to Interpret Incipient Faults in Transformers"
2. Duval, M. (2002). "A Review of Faults Detectable by Gas-in-Oil Analysis in Transformers"
3. IEC 60599: "Mineral oil-filled electrical equipment in service – Guidance on the interpretation of dissolved and free gases analysis"
4. IEEE Std C57.104: "Guide for the Interpretation of Gases Generated in Mineral Oil-Immersed Transformers"
5. Zhou et al. (2021). "ETDataset: A Benchmark and Baseline for Electricity Transformer Temperature Forecasting"
6. UCI Machine Learning Repository. "AI4I 2020 Predictive Maintenance Dataset"

---

## Appendix A: Project File Structure

```
bedas_predictive_maintenance/
├── data/
│   ├── raw/                    # Original datasets
│   ├── processed/              # Cleaned data
│   └── splits/                 # Train/test splits
├── models/                     # Trained ML models
│   ├── dga_health_rf.pkl
│   ├── dga_health_xgb.pkl
│   ├── lstm_overload.keras
│   ├── ai4i_rf.pkl
│   ├── ai4i_xgb.pkl
│   └── fault_classifier.pkl
├── src/                        # Source code
│   ├── data/                   # Data processing
│   ├── models/                 # Model training
│   ├── evaluation/             # Metrics & visualization
│   └── utils/                  # Helper functions
├── dashboard/                  # Streamlit app
├── notebooks/                  # Colab notebooks
├── results/                    # Output files
├── tests/                      # Unit tests
└── docs/                       # Documentation
```

---

## Appendix B: Model Files

| Model | File | Size |
|-------|------|------|
| DGA Health (Random Forest) | `dga_health_rf.pkl` | ~5 MB |
| DGA Health (XGBoost) | `dga_health_xgb.pkl` | ~3 MB |
| DGA Fault Classifier | `dga_fault_classifier.pkl` | ~2 MB |
| LSTM Overload | `lstm_overload.keras` | ~10 MB |
| AI4I Random Forest | `ai4i_rf.pkl` | ~4 MB |
| AI4I XGBoost | `ai4i_xgb.pkl` | ~2 MB |
| Fault Classifier | `fault_classifier.pkl` | ~3 MB |

---

**Report Generated:** December 15, 2024  
**System Version:** 1.0.0  
**Author:** Ali Gökay Bozok
