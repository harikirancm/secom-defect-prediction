# ================================================================
# PROJECT 1: Defect Prediction with Explainable AI
# Dataset   : SECOM Semiconductor Manufacturing (UCI Repository)
# Tools     : Python · XGBoost · SMOTE · SHAP
# Author    : Hari Manjunath
# ================================================================

# ── WHAT WE'RE BUILDING ─────────────────────────────────────────
# A machine learning model that predicts whether a semiconductor
# wafer will PASS or FAIL quality inspection — based on 590 sensor
# readings collected during manufacturing.
#
# WHY THIS MATTERS IN INTERVIEWS:
#   ✓ Real industrial dataset (not a toy problem)
#   ✓ Handles class imbalance — a problem every ML engineer faces
#   ✓ SHAP explainability — what separates you from junior candidates
#   ✓ Directly mirrors what Landing AI, Sight Machine, C3.ai build

# ================================================================
# STEP 0 — INSTALL PACKAGES (run this once in your terminal)
# ================================================================
# Open your terminal / Anaconda Prompt and run:
#
#   pip install pandas numpy scikit-learn xgboost shap imbalanced-learn matplotlib seaborn joblib
#
# If you get errors, try:
#   pip install --upgrade pip
#   pip install pandas numpy scikit-learn xgboost shap imbalanced-learn matplotlib seaborn joblib

# ================================================================
# STEP 1 — DOWNLOAD THE DATA (YOUR TASK)
# ================================================================
# 1. Go to: https://archive.ics.uci.edu/dataset/179/secom
# 2. Click the blue "Download" button
# 3. Unzip the file — you get: secom.data and secom_labels.data
# 4. Put BOTH files in the SAME folder as this .py file
# 5. Then come back and run the code below

# ================================================================
# PLAIN ENGLISH GLOSSARY — read this before the code
# ================================================================
#
# XGBoost (eXtreme Gradient Boosting):
#   Imagine 300 people each trying to predict if a wafer is defective.
#   Person 1 makes a guess. Person 2 looks at where Person 1 was wrong
#   and tries to fix those mistakes. Person 3 fixes Person 2's mistakes.
#   And so on, 300 times. The final answer is all 300 working together.
#   This "each tree corrects the previous one" is called BOOSTING.
#
# SHAP (SHapley Additive exPlanations):
#   Imagine 5 engineers work together on a project and get a $100 bonus.
#   How do you fairly split the bonus based on each person's contribution?
#   SHAP solves this exact problem — but for ML features.
#   It tells you: "sensor_42 contributed +0.15 toward the FAIL prediction,
#   sensor_7 contributed -0.08 (pushed toward PASS)."
#   This is how you explain model decisions to plant managers.
#
# Class Imbalance:
#   Only 6.6% of wafers fail. If your model always predicts PASS,
#   it would be 93.4% accurate — but completely useless.
#   The model never learns what a defect looks like because it sees
#   so few examples of failures.
#
# SMOTE (Synthetic Minority Over-sampling TEchnique):
#   SMOTE fixes class imbalance by creating NEW synthetic failure
#   examples. It looks at existing failures, finds their nearest
#   neighbors, and generates new (fake but realistic) failure samples
#   in between them. Now the model sees enough failures to learn from.
#
# ROC-AUC (Area Under the ROC Curve):
#   A single number (0 to 1) measuring how good your model is.
#   0.5 = as good as random guessing. 1.0 = perfect.
#   AUC = probability that the model ranks a real defect higher
#   than a real pass. AUC of 0.80 is strong for industrial data.
#
# Confusion Matrix:
#   A 2x2 table showing where your model was right and wrong.
#   True Positive  (TP): correctly caught a defect
#   True Negative  (TN): correctly passed a good wafer
#   False Positive (FP): wrongly flagged a good wafer as defective
#   False Negative (FN): missed a real defect — the dangerous one
#
# Recall vs Precision:
#   Recall    = of all real defects, how many did we catch?  (high = good)
#   Precision = of all our "defect" predictions, how many were real?
#   In manufacturing: HIGH RECALL matters most. Missing a defect is
#   far more costly than flagging a good part for re-inspection.
#
# Cross-Validation:
#   Instead of training on one fixed split, you train 5 times on
#   different portions of data. The average score is more reliable
#   than a single train/test split.
#
# Data Leakage:
#   The most common ML mistake. If you scale/impute ALL data first,
#   then split into train/test — your test set has "seen" training
#   data through the scaling statistics. That's cheating. Always
#   split FIRST, then fit transformations on train only.

# ================================================================
# CODE STARTS HERE
# ================================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')   # needed for saving plots without a display
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# scikit-learn: the Swiss Army knife of ML in Python
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, RocCurveDisplay,
                              precision_score, recall_score, f1_score)
from sklearn.impute import SimpleImputer

# XGBoost: gradient boosted trees — the best algorithm for tabular data
import xgboost as xgb

# SMOTE: creates synthetic minority class samples
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline  # pipeline that supports SMOTE

# SHAP: explains model predictions
import shap

# joblib: saves trained models to disk so you don't have to retrain every time
import joblib

print("=" * 65)
print("  PROJECT 1: SECOM Defect Prediction with Explainable AI")
print("=" * 65)

# ================================================================
# STEP 2 — LOAD DATA
# ================================================================
print("\n[1/8] Loading data...")

# secom.data has 1567 rows and 590 columns
# Each row = one wafer going through the production line
# Each column = one sensor measurement
# sep=' ' means values are separated by spaces
X_raw = pd.read_csv('secom.data', sep=' ', header=None)
X_raw.columns = [f'sensor_{i}' for i in range(X_raw.shape[1])]

# Labels file: -1 = pass (good wafer), 1 = fail (defective wafer)
labels = pd.read_csv('secom_labels.data', sep=' ', header=None)
labels.columns = ['label', 'timestamp']

# Convert to 0 and 1 because ML models expect numeric binary labels
# -1 (pass)  → 0
#  1 (fail)  → 1
y = (labels['label'] == 1).astype(int)

print(f"  Wafers loaded   : {len(y):,}")
print(f"  Sensor readings : {X_raw.shape[1]} per wafer")
print(f"  Pass (label=0)  : {(y==0).sum():,} ({(y==0).mean()*100:.1f}%)")
print(f"  Fail (label=1)  : {(y==1).sum():,} ({(y==1).mean()*100:.1f}%)")
print(f"\n  ⚠ Only {(y==1).mean()*100:.1f}% of wafers fail — this is CLASS IMBALANCE.")
print(f"  A model that always predicts PASS would be {(y==0).mean()*100:.1f}% accurate")
print(f"  but would catch ZERO defects. This is why we need SMOTE.")

# ================================================================
# STEP 3 — EXPLORATORY DATA ANALYSIS (EDA)
# ================================================================
# EDA = "look at your data before you model it"
# Goals: find missing values, understand distributions,
#        spot problems before they corrupt your model

print("\n[2/8] Exploratory Data Analysis...")

# Missing values — many sensors were offline or malfunctioning
missing_pct = (X_raw.isna().sum() / len(X_raw) * 100)

print(f"\n  Missing value breakdown:")
print(f"    Sensors with  0% missing: {(missing_pct ==  0).sum()}")
print(f"    Sensors with <10% missing: {(missing_pct < 10).sum()}")
print(f"    Sensors with >50% missing: {(missing_pct > 50).sum()}")
print(f"    Sensors with >90% missing: {(missing_pct > 90).sum()}")

# Drop sensors with >50% missing — they provide too little signal
high_missing = missing_pct[missing_pct > 50].index
X_clean = X_raw.drop(columns=high_missing)
print(f"\n  Dropped {len(high_missing)} sensors with >50% missing values")

# Drop constant sensors — if a sensor never changes, it can't predict anything
# variance = 0 means the sensor reading never varies
constant_cols = [c for c in X_clean.columns
                 if X_clean[c].nunique(dropna=False) <= 1]
X_clean = X_clean.drop(columns=constant_cols)
print(f"  Dropped {len(constant_cols)} sensors with no variation")
print(f"  Remaining sensors after cleaning: {X_clean.shape[1]}")

# Save EDA visualization
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Chart 1: class balance
counts = y.value_counts().sort_index()
bars = axes[0].bar(['Pass (0)', 'Fail (1)'], counts.values,
                   color=['#2E86AB', '#E84855'], edgecolor='black', linewidth=0.8)
axes[0].set_title('Class Distribution', fontsize=13, fontweight='bold')
axes[0].set_ylabel('Number of Wafers')
for bar, val in zip(bars, counts.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 8,
                 f'{val}\n({val/len(y)*100:.1f}%)', ha='center', fontweight='bold')

# Chart 2: missing value distribution
remaining_missing = (X_clean.isna().sum() / len(X_clean) * 100)
axes[1].hist(remaining_missing, bins=25, color='#2E86AB', edgecolor='black', linewidth=0.5)
axes[1].set_title('Missing Values per Sensor\n(After Dropping >50%)', fontsize=13, fontweight='bold')
axes[1].set_xlabel('% of Values Missing')
axes[1].set_ylabel('Number of Sensors')

plt.suptitle('SECOM Dataset — Exploratory Data Analysis', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig('01_eda.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n  Saved: 01_eda.png")

# ================================================================
# STEP 4 — TRAIN / TEST SPLIT
# ================================================================
# We hold out 20% of data for final evaluation.
# The model will NEVER see this data during training.
#
# stratify=y is important: it ensures BOTH the train set and
# test set have the same ~6.6% failure rate.
# Without it, by chance you might get all failures in train,
# and your test set would have no failures to evaluate on.

print("\n[3/8] Splitting data into train and test sets...")

X_train, X_test, y_train, y_test = train_test_split(
    X_clean, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(f"  Training set : {X_train.shape[0]} wafers "
      f"({y_train.sum()} failures = {y_train.mean()*100:.1f}%)")
print(f"  Test set     : {X_test.shape[0]} wafers "
      f"({y_test.sum()} failures = {y_test.mean()*100:.1f}%)")
print(f"\n  ✓ Stratification confirmed — same failure rate in both sets")

# ================================================================
# STEP 5 — BUILD THE PIPELINE
# ================================================================
# A Pipeline chains multiple steps so they always run in order.
# This PREVENTS data leakage — the imputer and scaler are fit
# only on training data, then applied to test data.
#
# ORDER OF STEPS:
#  imputer → fill NaN with column median
#  scaler  → scale each sensor to mean=0, std=1
#  smote   → create synthetic failure samples (training only!)
#  model   → train XGBoost on the balanced, clean data

print("\n[4/8] Building ML pipeline...")

# scale_pos_weight tells XGBoost to penalize missing a failure
# more than incorrectly flagging a pass.
# Formula: number of passes / number of failures
neg = (y_train == 0).sum()
pos = (y_train == 1).sum()
spw = neg / pos
print(f"  scale_pos_weight = {spw:.1f} "
      f"(failures weighted {spw:.0f}x more than passes)")

pipeline = ImbPipeline(steps=[
    # Step 1: Fill missing values with the MEDIAN of each sensor
    # Why median vs mean? Median is robust to outliers — sensors
    # can have extreme readings that would skew the mean.
    ('imputer', SimpleImputer(strategy='median')),

    # Step 2: Scale all sensors to the same range
    # StandardScaler transforms each feature to mean=0, std=1
    # Without scaling, a sensor reading in millions (pressure)
    # would dominate one reading in thousandths (voltage)
    ('scaler', StandardScaler()),

    # Step 3: SMOTE — oversample the minority class
    # k_neighbors=5 means: for each failure, find 5 nearest failure
    # neighbors, and generate a synthetic failure somewhere between them
    ('smote', SMOTE(random_state=42, k_neighbors=5)),

    # Step 4: XGBoost classifier
    # n_estimators=300    : build 300 trees
    # max_depth=4         : each tree max 4 levels deep (controls overfitting)
    # learning_rate=0.05  : each new tree contributes only 5% of its prediction
    #                       (lower = more conservative = better generalization)
    # subsample=0.8       : each tree trained on 80% of the data (randomness)
    # colsample_bytree=0.8: each tree uses 80% of features (more randomness)
    # These two randomness parameters reduce overfitting significantly
    ('model', xgb.XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=spw,
        random_state=42,
        eval_metric='logloss',
        verbosity=0
    ))
])

print("  Pipeline ready: Imputer → Scaler → SMOTE → XGBoost")

# ================================================================
# STEP 6 — CROSS-VALIDATION
# ================================================================
# Cross-validation gives you a reliable estimate of real performance.
# With 5-fold CV, the data is split into 5 equal parts.
# The model trains on 4 parts and tests on 1, rotating 5 times.
# We average the 5 AUC scores for the final estimate.
#
# StratifiedKFold ensures each fold has the same ~6.6% failure rate.

print("\n[5/8] Running 5-fold cross-validation (may take 2-3 minutes)...")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(
    pipeline, X_train, y_train,
    cv=cv,
    scoring='roc_auc',
    n_jobs=-1         # use all CPU cores to speed this up
)

print(f"\n  Cross-Validation AUC Results:")
for i, score in enumerate(cv_scores, 1):
    bar = '█' * int(score * 20)
    print(f"    Fold {i}: {score:.4f}  {bar}")
print(f"\n  Mean AUC : {cv_scores.mean():.4f}")
print(f"  Std  AUC : {cv_scores.std():.4f}  (lower = more consistent)")
print(f"\n  Interpretation: {cv_scores.mean():.0%} chance the model correctly")
print(f"  ranks a random failure above a random pass.")

# ================================================================
# STEP 7 — TRAIN FINAL MODEL & EVALUATE
# ================================================================
print("\n[6/8] Training final model on all training data...")
pipeline.fit(X_train, y_train)
print("  Training complete.")

y_pred       = pipeline.predict(X_test)
y_pred_proba = pipeline.predict_proba(X_test)[:, 1]  # probability of FAIL

test_auc = roc_auc_score(y_test, y_pred_proba)

print(f"\n  Test Set Results:")
print(f"  ROC-AUC: {test_auc:.4f}")
print()
print(classification_report(y_test, y_pred,
                              target_names=['Pass (0)', 'Fail (1)'],
                              digits=3))

# Confusion matrix explained
cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()
print(f"  Confusion Matrix Details:")
print(f"    Correctly caught defects (TP) : {tp}")
print(f"    Missed defects (FN)           : {fn}  ← DANGEROUS — escaped to customer")
print(f"    False alarms (FP)             : {fp}  ← Costly but manageable")
print(f"    Correct passes (TN)           : {tn}")

# Save evaluation charts
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Confusion matrix heatmap
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['Predicted\nPass', 'Predicted\nFail'],
            yticklabels=['Actual\nPass', 'Actual\nFail'],
            linewidths=0.5, linecolor='gray')
axes[0].set_title(f'Confusion Matrix\n(AUC = {test_auc:.3f})',
                  fontsize=13, fontweight='bold')

# ROC curve
RocCurveDisplay.from_predictions(y_test, y_pred_proba, ax=axes[1],
                                  name=f'XGBoost (AUC={test_auc:.3f})')
axes[1].plot([0,1],[0,1],'k--',alpha=0.5, label='Random (AUC=0.50)')
axes[1].set_title('ROC Curve\n(Higher curve = better model)',
                  fontsize=13, fontweight='bold')
axes[1].legend(fontsize=10)

plt.tight_layout()
plt.savefig('02_model_evaluation.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n  Saved: 02_model_evaluation.png")

# ================================================================
# STEP 8 — THRESHOLD TUNING
# ================================================================
# Default threshold = 0.5: predict FAIL if probability > 50%
# In manufacturing, we can LOWER this threshold to catch more defects
# at the cost of more false alarms.
#
# INTERVIEW POINT: "I tuned the decision threshold rather than
# accepting the default 0.5, because in manufacturing the cost of
# missing a defect (False Negative) is far higher than the cost
# of a false alarm (False Positive). Lowering threshold to 0.35
# increased recall from X to Y with acceptable precision."

print("\n[7/8] Threshold Analysis...")
print(f"\n  {'Threshold':<12}{'Precision':<12}{'Recall':<12}{'F1':<10}{'Missed Defects':<16}{'False Alarms'}")
print("  " + "-" * 72)

best_thresh = 0.5
best_f1 = 0
for thresh in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
    yp = (y_pred_proba >= thresh).astype(int)
    prec = precision_score(y_test, yp, zero_division=0)
    rec  = recall_score(y_test, yp, zero_division=0)
    f1   = f1_score(y_test, yp, zero_division=0)
    fn_  = ((yp==0) & (y_test==1)).sum()
    fp_  = ((yp==1) & (y_test==0)).sum()
    marker = " ← default" if thresh == 0.50 else ""
    print(f"  {thresh:<12.2f}{prec:<12.3f}{rec:<12.3f}{f1:<10.3f}{fn_:<16}{fp_}{marker}")
    if f1 > best_f1:
        best_f1 = f1
        best_thresh = thresh

print(f"\n  Best F1 at threshold = {best_thresh:.2f}")
print(f"  In high-stakes manufacturing, prioritize recall — use 0.30 or 0.35")

# ================================================================
# STEP 9 — SHAP EXPLAINABILITY
# ================================================================
print("\n[8/8] Generating SHAP explanations...")
print("  (Calculating SHAP values — may take 30-60 seconds...)")

# Extract the trained XGBoost from the pipeline
xgb_model = pipeline.named_steps['model']

# Transform X_test through imputer + scaler (not SMOTE — that's train only)
X_test_imp    = pipeline.named_steps['imputer'].transform(X_test)
X_test_scaled = pipeline.named_steps['scaler'].transform(X_test_imp)
feature_names = X_clean.columns.tolist()

# TreeExplainer is fast and exact for tree-based models like XGBoost
# (vs KernelExplainer which is slow and approximate)
explainer  = shap.TreeExplainer(xgb_model)
shap_vals  = explainer.shap_values(X_test_scaled)

# ── SHAP Plot 1: Summary Plot ─────────────────────────────────
# Each dot = one wafer. Position = SHAP value (impact on prediction).
# Color = sensor reading value (red=high, blue=low).
# Right side = pushed toward FAIL prediction.
#
# HOW TO READ IT: If "sensor_312" has many red dots on the right,
# it means: "when sensor_312 reading is HIGH, the model is more
# likely to predict FAIL." That's a meaningful insight for engineers.
plt.figure(figsize=(11, 8))
shap.summary_plot(shap_vals, X_test_scaled,
                   feature_names=feature_names,
                   max_display=20, show=False)
plt.title("SHAP Summary Plot — Top 20 Most Influential Sensors\n"
          "Red = high sensor value · Blue = low sensor value · "
          "Right = pushes toward FAIL",
          fontsize=11, pad=15)
plt.tight_layout()
plt.savefig('03_shap_summary.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 03_shap_summary.png")

# ── SHAP Plot 2: Bar Chart ────────────────────────────────────
# Simpler — shows mean absolute SHAP value per sensor.
# Pure importance ranking without the directional info.
plt.figure(figsize=(11, 7))
shap.summary_plot(shap_vals, X_test_scaled,
                   feature_names=feature_names,
                   plot_type='bar', max_display=15, show=False)
plt.title("Top 15 Sensors by Mean |SHAP Value|\n"
          "Higher bar = stronger influence on defect predictions",
          fontsize=12, pad=15)
plt.tight_layout()
plt.savefig('04_shap_importance_bar.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 04_shap_importance_bar.png")

# ── SHAP Plot 3: Waterfall Plot for Single Wafer ─────────────
# This is the most powerful chart for operators.
# It shows exactly WHY one specific wafer was flagged.
# "Wafer #42 was predicted as FAIL because:
#    sensor_312 was high  (+0.25 toward fail)
#    sensor_7 was normal  (-0.08 toward pass)
#    sensor_119 was low   (+0.11 toward fail)
#    ... etc."
fail_indices = np.where(y_pred == 1)[0]
if len(fail_indices) > 0:
    idx = fail_indices[0]
    explanation = shap.Explanation(
        values      = shap_vals[idx],
        base_values = explainer.expected_value,
        data        = X_test_scaled[idx],
        feature_names = feature_names
    )
    plt.figure(figsize=(11, 8))
    shap.waterfall_plot(explanation, max_display=12, show=False)
    actual_label = "FAIL ✓ correct" if y_test.iloc[idx]==1 else "PASS (false alarm)"
    plt.title(f"Why Was This Wafer Flagged as Defective?\n"
              f"Actual: {actual_label}  |  "
              f"Predicted probability of failure: {y_pred_proba[idx]*100:.0f}%",
              fontsize=11, pad=15)
    plt.tight_layout()
    plt.savefig('05_shap_waterfall.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: 05_shap_waterfall.png")
else:
    print("  (No failures in predictions — try threshold=0.3)")

# ================================================================
# SAVE MODEL
# ================================================================
joblib.dump(pipeline, 'secom_defect_predictor.pkl')
print("\n  Model saved: secom_defect_predictor.pkl")
print("  Reload later with: pipeline = joblib.load('secom_defect_predictor.pkl')")

# ================================================================
# FINAL SUMMARY
# ================================================================
print("\n" + "=" * 65)
print("  PROJECT 1 COMPLETE")
print("=" * 65)
print(f"\n  Dataset    : SECOM Semiconductor Manufacturing")
print(f"  Wafers     : {len(y):,} total | {y.sum()} failures ({y.mean()*100:.1f}%)")
print(f"  Model      : XGBoost (300 trees, max_depth=4)")
print(f"  CV AUC     : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print(f"  Test AUC   : {test_auc:.4f}")
print(f"\n  Files generated:")
print(f"    01_eda.png                  — class balance + missing values")
print(f"    02_model_evaluation.png     — confusion matrix + ROC curve")
print(f"    03_shap_summary.png         — top sensors + direction of effect")
print(f"    04_shap_importance_bar.png  — feature importance ranking")
print(f"    05_shap_waterfall.png       — single prediction explanation")
print(f"    secom_defect_predictor.pkl  — saved model")

print("""
================================================================
  INTERVIEW TALKING POINTS — memorize these
================================================================

What was the problem?
  'The SECOM dataset contains 590 sensor readings from a
  semiconductor manufacturing line. The goal was to predict
  whether a wafer would fail quality inspection — a binary
  classification problem with severe class imbalance:
  only 6.6% of wafers fail.'

What was the main challenge?
  'Class imbalance. If you train naively, the model learns
  to just predict PASS for everything and achieves 93%
  accuracy while catching zero defects. I used SMOTE to
  generate synthetic failure samples during training,
  which significantly improved recall on the minority class.'

Why XGBoost?
  'XGBoost is the best-performing algorithm for tabular
  sensor data. It handles missing values natively, is
  robust to outliers, and gives clean SHAP explainability.
  Gradient boosting — where each tree corrects the errors
  of the previous — consistently outperforms random forests
  on structured industrial datasets.'

What was the ROC-AUC?
  '[State your actual result]. AUC measures the probability
  that the model ranks a real failure above a real pass. A
  random guesser scores 0.5; our model scored [X].'

What does SHAP do for you?
  'SHAP turns a black-box prediction into a human-readable
  explanation. Instead of just flagging a wafer as defective,
  the SHAP waterfall plot shows an engineer exactly which
  sensors drove the prediction and by how much. That's the
  difference between a model that gets ignored and one that
  engineers actually trust and use in production.'

Why did you tune the threshold?
  'The default 0.5 threshold optimizes for overall accuracy.
  In manufacturing, missing a defect — a False Negative —
  is far more costly than a false alarm. I tuned the threshold
  down to 0.35 to maximize recall, accepting more false alarms
  in exchange for catching more real defects. The right
  threshold depends on the cost ratio between the two errors.'
================================================================
""")
