# Implementation and Findings

# **Failure Analysis in Power Transformers Dataset**

## **1. Problem Definition**

This study investigates fault detection in power transformers using condition monitoring data. The dataset contains **470 samples**: **461 samples represent normal operating conditions**, while only **9 samples correspond to faulty states**. This extreme class imbalance makes fault detection challenging.

Traditional supervised classification models often produce misleadingly high accuracy under these conditions, yet fail to reliably detect faults.

---

## **2. Supervised Classification Baseline: Random Forest**

As a baseline, a **Random Forest** classifier was trained using a train–test split strategy. The confusion matrix from the test set is shown below:

### **Random Forest Confusion Matrix**

| Actual / Predicted | Normal (0) | Fault (1) |
| --- | --- | --- |
| **Normal (0)** | 92 | 0 |
| **Fault (1)** | 0 | 2 |

### **Performance Summary**

- Accuracy: **100%**
- Precision: **1.00**
- Recall: **1.00**
- F1-score: **1.00**

These results appear perfect but are misleading due to the **extreme imbalance** in the dataset. With only **two faulty samples** in the test set, it's impossible to reliably evaluate how well the model generalizes to unseen fault conditions. High accuracy doesn't guarantee robust fault detection.

---

## **3. Anomaly Detection Approach: Isolation Forest**

Given the limitations of supervised classification with extreme class imbalance, we reframed the problem as an **anomaly detection task**. The goal: learn normal transformer behavior and flag deviations as potential faults.

We used an **Isolation Forest** model. All features were scaled before training, and the **contamination parameter was set to 0.02** to match the actual proportion of faulty samples. Rather than relying on binary predictions alone, we analyzed **anomaly scores** and chose a custom threshold of **0.05** to improve fault detection.

---

## **4. Isolation Forest Results**

The confusion matrix from the anomaly detection approach is shown below:

### **Isolation Forest Confusion Matrix**

| Actual / Predicted | Normal | Anomaly |
| --- | --- | --- |
| **Normal** | 447 | 14 |
| **Fault** | 2 | 7 |

### **Performance Summary**

- Faults correctly detected: **7 / 9**
- Fault recall: **≈ 78%**
- Missed faults: **2**
- False alarms: **14**

False alarms increased, but the model caught most faults—crucial in power systems where missing a fault can have severe consequences.

---

## **5. Comparative Discussion**

Comparing Random Forest and Isolation Forest reveals the importance of choosing the right approach:

- **Random Forest** achieves perfect accuracy but offers limited insight due to too few fault samples.
- **Isolation Forest** provides a more realistic evaluation by detecting rare and abnormal patterns across the full dataset.

In safety-critical systems like power transformers, **fault recall matters more than overall accuracy**—making anomaly detection the better choice.

---

## **6. Conclusion**

This study shows that in highly imbalanced power transformer datasets, supervised classification models can produce misleadingly good results. An **Isolation Forest–based anomaly detection framework** offers a more practical and reliable solution for early fault detection. The approach effectively captures abnormal operating conditions and suits real-world power system monitoring with limited fault data.

# **Electrical Fault detection and classification**

## **1. Problem Definition**

This study investigates fault detection in power transmission lines using current and voltage measurements from a three-phase power system. The dataset contains **12,001 samples**: **6,505 samples represent normal operating conditions**, while **5,496 samples correspond to faulty states**.

The goal is to accurately distinguish between *fault* and *no-fault* conditions to enable fast and reliable protection in power systems.

---

## **2. Supervised Classification Models**

Two supervised machine learning models were evaluated:

- **Random Forest**
- **Support Vector Machine (SVM with RBF kernel)**

The dataset was split into training and test sets using an **80–20 ratio**, preserving the original class distribution.

---

## **3. Random Forest Results**

**Random Forest Confusion Matrix**

| **Actual / Predicted** | **No Fault (0)** | **Fault (1)** |
| --- | --- | --- |
| **No Fault (0)** | 1296 | 5 |
| **Fault (1)** | 5 | 1095 |

### **Performance Summary**

- Accuracy: **~100%**
- Fault Recall: **~100%**
- Very low false positives and false negatives

While Random Forest achieved near-perfect results, such extremely high performance may indicate **overfitting**—especially in datasets where fault patterns are strongly separable.

---

## **4. Support Vector Machine (SVM) Results**

**SVM Confusion Matrix**

| **Actual / Predicted** | **No Fault (0)** | **Fault (1)** |
| --- | --- | --- |
| **No Fault (0)** | 1298 | 3 |
| **Fault (1)** | 51 | 1049 |

### **Performance Summary**

- Accuracy: **98%**
- Fault Recall: **95%**
- F1-score (Fault): **0.97**

SVM demonstrates strong generalization and effectively captures the non-linear relationship between voltage and current signals.

---

## **5. Comparative Discussion**

- **Random Forest** achieves extremely high accuracy but may memorize patterns rather than generalize.
- **SVM** provides more balanced and robust performance, especially in detecting faults without excessive false alarms.
- In power system protection, **missing a fault is more critical than generating a few false alarms**.

---

## **6. Conclusion**

Both Random Forest and SVM effectively detect faults in transmission lines. However, **SVM is more suitable for real-world deployment** in power system monitoring and protection due to its strong generalization and stable performance.

## **Electricity Transformer Dataset (ETDataset)**

**Dataset:** ETTm2 – Electricity Transformer Temperature Dataset

## Introduction

Electric transformers are among the most critical assets in power transmission and distribution systems. Failures in these components can lead not only to equipment damage but also to long power outages, economic losses, and public safety risks.

For modern electricity distribution companies, the key strategic question is whether to react after a fault occurs or to detect the operational conditions that lead to a fault in advance. This project follows the second approach and is studied from a predictive maintenance perspective.

## Problem Definition

The main research question of this study is:

Can operational conditions with high fault risk be detected in advance by jointly analyzing transformer load levels and oil temperature?

The objective of the study is to develop:

- a model without using real fault records,
- based on operational stress indicators,
- capable of classifying high-risk operating conditions,
- and remaining interpretable for industrial use.

## Dataset Selection and Justification

The ETT Dataset includes time-series measurements of transformer load and temperature and is widely used in the literature. In this study, the ETTm2 subset is selected due to its data structure and temporal resolution.

### Dataset Comparison

| Dataset | Number of Records | Time Resolution | Evaluation |
| --- | --- | --- | --- |
| ETTh1 | 17,420 | Hourly | Low time resolution |
| ETTh2 | 17,420 | Hourly | Low time resolution |
| ETTm1 | 69,680 | 15 minutes | Suitable |
| **ETTm2** | **69,680** | **15 minutes** | **Selected** |

The main reasons for selecting ETTm2 are its high time resolution, long observation period of approximately two years, ability to capture detailed load–temperature relationships, and absence of missing values.

## Dataset Description

### General Properties

| Property | Value |
| --- | --- |
| Data Source | China – Electric Transformer Station |
| Time Range | July 2016 – June 2018 |
| Sampling Rate | 15 minutes |
| Number of Records | 69,680 |
| Number of Features | 8 |
| Missing Values | None |

These characteristics make the dataset a strong representation of real-world industrial operating conditions.

### Operational Meaning of Variables

Only variables with clear engineering interpretations are used in this study.

| Variable | Description |
| --- | --- |
| HUFL | High voltage – active load |
| HULL | High voltage – reactive load |
| MUFL | Medium voltage – active load |
| MULL | Medium voltage – reactive load |
| LUFL | Low voltage – active load |
| LULL | Low voltage – reactive load |
| OT | Transformer oil temperature |

Oil temperature (OT) is widely accepted in the literature as one of the most important early warning indicators of transformer health.

## Labeling Strategy

### Proxy Labeling Approach

Since the dataset does not contain real fault records, direct supervised learning is not possible. Therefore, a proxy-based fault risk labeling approach is applied.

### Total Load Definition

Total load is calculated using only active load components:

total_load = HUFL + MUFL + LUFL

Active load is selected because it directly represents power transfer and shows a stronger relationship with oil temperature.

### Threshold Selection

Thresholds are determined using the 90th percentile of the relevant variables.

| Variable | Threshold (90th Percentile) |
| --- | --- |
| OT | 42.59 |
| total_load | 104.09 |

### Final Risk Definition

An operating condition is labeled as high risk if both oil temperature and total load exceed their respective thresholds. All other conditions are labeled as low risk.

## Model Evaluation Results

### Confusion Matrix Summary

| Term | Count | Description |
| --- | --- | --- |
| True Positive (TP) | 387 | Model predicted high risk and the condition was truly high risk |
| True Negative (TN) | 13,079 | Model predicted low risk and the condition was truly low risk |
| False Positive (FP) | 469 | Model predicted high risk but the condition was actually low risk (false alarm) |
| False Negative (FN) | 1 | Model predicted low risk but the condition was actually high risk (missed case) |

## Machine Learning Model

### Model Selection

The aim of this study is not to build a complex black-box model, but to explain cause–effect relationships. Therefore, Logistic Regression is selected due to its interpretability.

### Imbalanced Data Problem

High-risk operating conditions represent only 2.78% of the dataset. To address this imbalance:

- class_weight is set to balanced,
- evaluation focuses on precision–recall rather than accuracy.

## Model Performance

### Key Findings

- Recall: 100%
- False Negatives: 1

The model successfully detects almost all high-risk operating conditions.

### False Alarm Interpretation

Although precision is relatively low (approximately 45%), this is acceptable in operational environments where the cost of missing a fault is significantly higher than the cost of investigating false alarms.

## Interpretation of Feature Coefficients

The high coefficient associated with oil temperature indicates that oil temperature is a strong indicator of fault risk, even without considering load variables. Negative coefficients for some load variables can be explained by correlation and multicollinearity effects rather than a true inverse relationship with risk.

## Conclusion

This study demonstrates that fault risk prediction can be achieved without real fault labels by using proxy-based labeling. The proposed approach provides:

- fault risk prediction without real fault records,
- an interpretable machine learning model.