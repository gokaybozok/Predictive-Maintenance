# BEDAŞ Predictive Maintenance System

## 🔌 Yapay Zeka Destekli Transformatör Sağlık İzleme

A production-ready predictive maintenance system for BEDAŞ (Boğaziçi Elektrik Dağıtım A.Ş.) that predicts transformer failures, identifies fault types, and estimates remaining useful life.

---

## 📋 Project Overview

| Component | Description |
|-----------|-------------|
| **Domain** | Power Distribution, Predictive Maintenance |
| **Models** | 4 ML Models (DGA Health, LSTM Overload, Baseline, Fault Classifier) |
| **Dashboard** | Streamlit-based interactive dashboard |
| **Training** | Google Colab notebooks |

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Place Datasets

Put your datasets in `data/raw/`:
- `transformer_dga.csv` - Transformer DGA data
- `ETDataset/` - ETDataset folder
- `ai4i_2020.csv` - AI4I 2020 data
- `power_faults.csv` - Power system faults
- `ibb_outages.csv` or `.xlsx` - İBB outage data

### 3. Run Dashboard

```bash
streamlit run dashboard/app.py
```

---

## 📁 Project Structure

```
bedas_predictive_maintenance/
├── data/                    # Datasets
│   ├── raw/                 # Original data
│   ├── processed/           # Cleaned data
│   └── splits/              # Train/test splits
├── models/                  # Saved ML models
├── notebooks/               # Colab training notebooks
├── src/                     # Source code
│   ├── data/                # Data processing
│   ├── models/              # Model training
│   ├── evaluation/          # Metrics & visualization
│   └── utils/               # Helper functions
├── dashboard/               # Streamlit app
├── results/                 # Output files
├── tests/                   # Unit tests
└── docs/                    # Documentation
```

---

## 🤖 Models

| Model | Dataset | Target | Expected Accuracy |
|-------|---------|--------|-------------------|
| **DGA Health** | Transformer DGA | Health Index (0-100) | R² > 0.85 |
| **LSTM Overload** | ETDataset | Overload Prediction | Accuracy > 85% |
| **AI4I Baseline** | AI4I 2020 | Machine Failure | Accuracy > 93% |
| **Fault Classifier** | Power Faults | Fault Type | Accuracy > 88% |

---

## 📊 Training on Google Colab

1. Upload notebooks from `notebooks/` to Google Colab
2. Mount your Google Drive
3. Upload datasets to Drive
4. Run training cells
5. Download trained models to `models/`

---

## 📈 Dashboard Features

- **ML Predictions Panel**: Real-time health scores, fault probabilities
- **İBB Visualization**: Historical outage analysis for Istanbul
- **Maintenance Queue**: Prioritized list of transformers needing attention
- **Risk Metrics**: SAIDI/SAIFI compliance tracking

---

## 👤 Author

**Gökay** - MIS & Economics Student, Kadir Has University

---

## 📄 License

This project is for educational purposes as part of BEDAŞ graduation project.
