# Defect Prediction with Explainable AI
### Semiconductor Manufacturing · XGBoost · SMOTE · SHAP

---

## Problem

In semiconductor manufacturing, a wafer goes through hundreds of process steps before quality inspection. By the time a defect is detected at the end of the line, significant production cost has already been incurred. This project builds a machine learning model that **predicts wafer failure from in-process sensor readings** — catching defects earlier and identifying which process parameters drive them.

**Dataset:** [SECOM Semiconductor Manufacturing Dataset](https://archive.ics.uci.edu/dataset/179/secom) (UCI ML Repository)  
- 1,567 wafers · 590 sensor readings per wafer  
- Binary target: Pass (93.4%) / Fail (6.6%)  
- Real production data from an Irish semiconductor facility

---

## The Challenges

**1. Severe class imbalance**  
Only 6.6% of wafers fail. A naive model that always predicts "pass" achieves 93.4% accuracy while catching zero defects — useless in production. Solved with **SMOTE** (Synthetic Minority Over-sampling Technique), which generates realistic synthetic failure examples during training.

**2. High-dimensional noisy data**  
590 sensors, most of which are either irrelevant or highly correlated. 28 sensors dropped for >50% missing values. Remaining missing values imputed with per-sensor medians.

**3. Cost-asymmetric errors**  
In manufacturing, a missed defect (False Negative) reaching the customer is far more costly than a false alarm requiring re-inspection. Model evaluated on **Recall** and **ROC-AUC**, with threshold tuning to balance the two error types based on their real-world costs.

---

## Approach

```
Raw Sensor Data (590 features)
        ↓
Feature Filtering (drop >50% missing, constant sensors)
        ↓
Train / Test Split (80/20, stratified)
        ↓
Pipeline: Median Imputer → StandardScaler → SMOTE → XGBoost
        ↓
5-Fold Stratified Cross-Validation
        ↓
Threshold Tuning (recall vs precision tradeoff)
        ↓
SHAP Explainability (global + per-prediction)
```

---

## Results

| Metric | Score |
|--------|-------|
| Cross-Validation AUC (mean ± std) | 0.6685 ± 0.0715 |
| Test ROC-AUC | 0.6881 |
| Baseline (random guesser) | 0.5000 |

> SECOM is a notoriously difficult real-world dataset — published academic benchmarks report AUC in the 0.65–0.80 range. Our result is consistent with the literature.

**Threshold Analysis** (test set, 21 actual failures):

| Threshold | Precision | Recall | Defects Caught | False Alarms |
|-----------|-----------|--------|----------------|--------------|
| 0.25 | 0.167 | 0.238 | 5 / 21 | 25 |
| 0.35 | 0.176 | 0.143 | 3 / 21 | 14 |
| 0.50 (default) | 0.200 | 0.095 | 2 / 21 | 8 |

*In high-stakes manufacturing, threshold 0.25–0.30 is preferred: catching more defects at the cost of more re-inspections is the right tradeoff when defect escapes are expensive.*

---

## SHAP Explainability

The most important feature of this project is **not the accuracy** — it's the ability to explain every prediction to an engineer.

**SHAP Summary Plot** — which sensors matter most across all wafers, and in which direction:

![SHAP Summary](03_shap_summary.png)

**SHAP Feature Importance** — ranked by mean absolute impact on predictions:

![SHAP Importance](04_shap_importance_bar.png)

**SHAP Waterfall Plot** — why one specific wafer was flagged as defective:

![SHAP Waterfall](05_shap_waterfall.png)

> Instead of a black-box alarm, the SHAP waterfall tells an engineer: *"Sensor_312 was reading 2.8 standard deviations above its normal range — that's the primary driver of this failure prediction."* This is the difference between a model that gets ignored and one that engineers trust.

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.11 | Core language |
| pandas / NumPy | Data loading and manipulation |
| scikit-learn | Preprocessing, evaluation, cross-validation |
| XGBoost | Gradient boosted tree classifier |
| imbalanced-learn | SMOTE for class imbalance |
| SHAP | Model explainability |
| matplotlib / seaborn | Visualizations |

---

## How to Run

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/secom-defect-prediction.git
cd secom-defect-prediction

# 2. Install dependencies
pip install pandas numpy scikit-learn xgboost shap imbalanced-learn matplotlib seaborn joblib

# 3. Download dataset
# Go to: https://archive.ics.uci.edu/dataset/179/secom
# Download and place secom.data and secom_labels.data in this folder

# 4. Run
python project1_secom_defect_prediction.py
```

---

## Key Learnings

- **Class imbalance is the central challenge** in real manufacturing defect data — accuracy is a misleading metric; AUC and recall are what matter
- **SMOTE during training only** — never apply oversampling to test data or you leak information about the test distribution
- **Threshold tuning is a business decision**, not a technical one — the right threshold depends on the cost ratio between missed defects and false alarms
- **SHAP transforms model trust** — explainability is what gets ML deployed in production environments where engineers need to understand and verify model behavior

---

## Background

This project was built as part of a manufacturing AI portfolio. The author has 4+ years of experience building data and analytics systems in manufacturing (Palfinger/Tesla/GM), providing direct domain context for interpreting sensor-based quality prediction problems.

---

*Dataset: [UCI Machine Learning Repository — SECOM](https://archive.ics.uci.edu/dataset/179/secom)*
