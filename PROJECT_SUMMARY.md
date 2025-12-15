# BEDAŞ Predictive Maintenance - Project Summary

## 🎯 Project Overview

A complete AI-powered predictive maintenance system for BEDAŞ (Boğaziçi Elektrik Dağıtım A.Ş.) electrical distribution network.

**Developer:** Gökay  
**Institution:** Kadir Has University  
**Date:** December 2024

---

## 📊 Datasets Used

| # | Dataset | Source | Purpose |
|---|---------|--------|---------|
| 1 | Failure Analysis in Power Transformers | Kaggle | DGA-based transformer health prediction |
| 2 | ETDataset (ETTh1) | GitHub | Time-series overload prediction |
| 3 | AI4I 2020 Predictive Maintenance | UCI ML Repo | Baseline machine failure detection |
| 4 | Power System Faults Dataset | Kaggle | Multi-class fault classification |
| 5 | İBB Plansız Elektrik Kesintileri | İBB Open Data | Visualization only (no model) |

---

## 🤖 Models Trained

### Model 1: DGA Transformer Health (Dataset #1)
- **Algorithm:** Random Forest + XGBoost Ensemble (Regression)
- **Target:** Health Index (0-100)
- **Performance:** R² = 0.9913 ✅ (Target: > 0.85)
- **File:** `models/dga_health_rf.pkl`, `models/dga_health_xgb.pkl`

### Model 2: LSTM Overload Predictor (Dataset #2)
- **Algorithm:** Bidirectional LSTM
- **Target:** Overload prediction (3 hours ahead)
- **Performance:** Accuracy = 97.34% ✅ (Target: > 85%)
- **File:** `models/lstm_overload.keras`

### Model 3: AI4I Baseline (Dataset #3)
- **Algorithm:** Random Forest + XGBoost Ensemble (Binary Classification)
- **Target:** Machine failure detection
- **Performance:** Accuracy = 94.6% ✅ (Target: > 93%)
- **File:** `models/ai4i_rf.pkl`, `models/ai4i_xgb.pkl`

### Model 4: Fault Classifier (Dataset #4)
- **Algorithm:** Random Forest + XGBoost Ensemble (Multi-class)
- **Target:** Fault type classification
- **Performance:** Accuracy = 32.4% ⚠️ (Target: > 88%)
- **File:** `models/fault_classifier.pkl`
- **Note:** Low performance due to small dataset and class imbalance

---

## 📁 Project Structure

```
bedas_predictive_maintenance/
├── data/
│   ├── raw/                    # Original datasets (user provided)
│   │   ├── Failure_Analysis_in_Power_Transofrmers.csv
│   │   ├── ETDataset/          # Cloned from GitHub
│   │   ├── ai4i2020.csv
│   │   ├── Power System Faults Dataset.csv
│   │   └── avrupa-plansz-elektrik-kesintileri-eylul-2025.xlsx
│   ├── processed/              # Cleaned data
│   └── splits/                 # Train/test splits (.pkl)
│
├── models/                     # Trained models
│   ├── dga_health_rf.pkl
│   ├── dga_health_xgb.pkl
│   ├── dga_fault_classifier.pkl
│   ├── lstm_overload.keras
│   ├── ai4i_rf.pkl
│   ├── ai4i_xgb.pkl
│   ├── fault_classifier.pkl
│   └── fault_rf.pkl
│
├── src/
│   ├── data/
│   │   ├── preprocess.py       # Data preprocessing pipeline
│   │   └── feature_engineering.py  # DGA feature creation
│   ├── models/
│   │   ├── train_dga.py        # DGA model training
│   │   ├── train_baseline.py   # AI4I baseline training
│   │   ├── train_faults.py     # Fault classifier training
│   │   ├── train_lstm.py       # LSTM training (reference)
│   │   └── ensemble.py         # Production inference pipeline
│   ├── evaluation/
│   │   ├── metrics.py          # SAIDI/SAIFI + ML metrics
│   │   └── visualizations.py   # Plotting functions
│   └── utils/
│       ├── config.py           # Hyperparameters
│       └── helpers.py          # Utility functions
│
├── dashboard/
│   ├── app.py                  # Streamlit dashboard (main)
│   └── components/             # Dashboard modules
│
├── notebooks/                  # Colab-ready notebooks
│   ├── 01_data_exploration.ipynb
│   ├── 02_dataset1_dga_training.ipynb
│   └── 03_dataset2_lstm_training.ipynb
│
├── results/
│   └── metrics/                # Model performance metrics (.json)
│
├── tests/                      # Unit tests
├── docs/                       # Documentation
├── requirements.txt            # Python dependencies
├── requirements_colab.txt      # Colab dependencies
├── setup.py                    # Package setup
├── main.py                     # CLI orchestrator
└── README.md                   # Project readme
```

---

## 🚀 How to Run

### 1. Install Dependencies
```bash
cd bedas_predictive_maintenance
pip install -r requirements.txt
```

### 2. Preprocess Data
```bash
python main.py --mode preprocess
```

### 3. Train Models
```bash
python main.py --mode train
```

Or train individually:
```python
from src.models.train_dga import train_dga_models
from src.models.train_baseline import train_baseline_ai4i
from src.models.train_faults import train_fault_classifier

train_dga_models()
train_baseline_ai4i()
train_fault_classifier()
```

### 4. Run Dashboard
```bash
streamlit run dashboard/app.py
```

Open browser: http://localhost:8501

---

## 📈 Dashboard Features

The Streamlit dashboard has 2 pages:

### Page 1: Model Performansı (Model Performance)
- **Dataset-Model Mapping Table:** Shows which dataset uses which model
- **Summary Cards:** Quick view of all model performances
- **Detailed Metrics:** Expandable sections for each model
- **Performance Comparison Chart:** Bar chart comparing actual vs target metrics

### Page 2: İBB Analizi (İBB Analysis)
- **Summary Statistics:** Total outages, regions, causes
- **Regional Analysis:** Bar chart of outages by region
- **Cause Analysis:** Pie chart of outage causes
- **Time Analysis:** Daily trends, day of week distribution

---

## 🔧 Key Technical Details

### Feature Engineering (DGA)
- **Rogers Four Ratios:** CH4/H2, C2H4/C2H6, C2H2/C2H4, C2H2/CH4
- **Duval Triangle:** Percentage of CH4, C2H4, C2H2
- **TDCG:** Total Dissolved Combustible Gases
- **Fault Indicators:** Thermal, arcing, partial discharge

### LSTM Architecture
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

### Class Imbalance Handling
- **SMOTE:** Used for AI4I baseline model
- **class_weight='balanced':** Used for Random Forest classifiers
- **scale_pos_weight:** Used for XGBoost classifiers

---

## 📝 Notes for Future Development

1. **Fault Classifier Improvement:** 
   - Current accuracy is 32.4% (below target)
   - Need more diverse fault data or better feature engineering

2. **LSTM on GPU:**
   - Trained on CPU in this session (no GPU detected)
   - For faster training, use Google Colab notebooks with GPU

3. **EPİAŞ Data:**
   - Was excluded per user request
   - Can be added later for SAIDI/SAIFI benchmarking

4. **Production Deployment:**
   - `src/models/ensemble.py` provides the inference pipeline
   - Can be deployed as API using FastAPI or Flask

---

## 📞 Contact

**Developer:** Gökay  
**Project:** BEDAŞ Bitirme Projesi  
**Institution:** Kadir Has University
