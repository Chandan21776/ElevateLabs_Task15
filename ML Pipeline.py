"""
============================================================
  Task 15: End-to-End Machine Learning Pipeline
  Dataset: Breast Cancer (sklearn)
  Author: ML Internship Task
============================================================
"""

# ──────────────────────────────────────────────
# IMPORTS
# ──────────────────────────────────────────────
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import json
import joblib

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve
)


# ──────────────────────────────────────────────
# STEP 1: LOAD DATASET
# ──────────────────────────────────────────────
print("=" * 60)
print("  STEP 1: Loading Breast Cancer Dataset")
print("=" * 60)

data = load_breast_cancer()

# Build DataFrame with plain string column names
feature_names = [str(f) for f in data.feature_names]
df = pd.DataFrame(data.data, columns=feature_names)
df['target'] = data.target

print(f"Dataset shape     : {df.shape}")
print(f"Features          : {len(feature_names)}")
print(f"Target classes    : {list(data.target_names)}")
print(f"Class distribution:\n{df['target'].value_counts().to_string()}")
print(f"\nFirst 5 rows:\n{df.head()}\n")


# ──────────────────────────────────────────────
# STEP 2: IDENTIFY FEATURES
# ──────────────────────────────────────────────
print("=" * 60)
print("  STEP 2: Identifying Feature Types")
print("=" * 60)

numerical_features = feature_names          # All 30 features are numerical
categorical_features = []                   # No categorical features in this dataset

print(f"Numerical features  : {len(numerical_features)}")
print(f"Categorical features: {len(categorical_features)}")

X = df.drop('target', axis=1)
y = df['target']


# ──────────────────────────────────────────────
# STEP 3: TRAIN / TEST SPLIT
# ──────────────────────────────────────────────
print("\n" + "=" * 60)
print("  STEP 3: Train / Test Split  (80% / 20%)")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y          # Preserve class balance
)

print(f"Training samples : {X_train.shape[0]}")
print(f"Test samples     : {X_test.shape[0]}")


# ──────────────────────────────────────────────
# STEP 4: PREPROCESSING USING COLUMNTRANSFORMER
# ──────────────────────────────────────────────
print("\n" + "=" * 60)
print("  STEP 4: Building ColumnTransformer Preprocessor")
print("=" * 60)

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features)
        # If categorical features existed, we'd add:
        # ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ]
)
print("Preprocessor: StandardScaler applied to all 30 numerical features")


# ──────────────────────────────────────────────
# STEP 5: CREATE & TRAIN PIPELINES
# ──────────────────────────────────────────────
print("\n" + "=" * 60)
print("  STEP 5: Building & Training Pipelines")
print("=" * 60)

models = {
    'Random Forest': RandomForestClassifier(
        n_estimators=100, random_state=42
    ),
    'Logistic Regression': LogisticRegression(
        max_iter=1000, random_state=42
    ),
    'SVM': SVC(
        kernel='rbf', probability=True, random_state=42
    )
}

results   = {}
pipelines = {}

for model_name, model in models.items():
    print(f"\n  Training: {model_name} ...")

    # Build pipeline
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier',   model)
    ])

    # Train
    pipeline.fit(X_train, y_train)

    # Predict
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    # Cross-validation (5-fold)
    cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring='accuracy')

    # Compute metrics
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)
    auc  = roc_auc_score(y_test, y_prob)
    cm   = confusion_matrix(y_test, y_pred)

    results[model_name] = {
        'accuracy':         round(float(acc),  4),
        'precision':        round(float(prec), 4),
        'recall':           round(float(rec),  4),
        'f1_score':         round(float(f1),   4),
        'auc_roc':          round(float(auc),  4),
        'cv_mean':          round(float(cv_scores.mean()), 4),
        'cv_std':           round(float(cv_scores.std()),  4),
        'confusion_matrix': cm.tolist(),
    }
    pipelines[model_name] = pipeline

    print(f"    Accuracy  : {acc:.4f}")
    print(f"    Precision : {prec:.4f}")
    print(f"    Recall    : {rec:.4f}")
    print(f"    F1-Score  : {f1:.4f}")
    print(f"    AUC-ROC   : {auc:.4f}")
    print(f"    5-Fold CV : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")


# ──────────────────────────────────────────────
# STEP 6: DETAILED CLASSIFICATION REPORT
# ──────────────────────────────────────────────
print("\n" + "=" * 60)
print("  STEP 6: Detailed Classification Reports")
print("=" * 60)

for model_name, pipeline in pipelines.items():
    y_pred = pipeline.predict(X_test)
    print(f"\n  {model_name}")
    print("-" * 45)
    print(classification_report(
        y_test, y_pred,
        target_names=data.target_names
    ))


# ──────────────────────────────────────────────
# STEP 7: SELECT BEST MODEL & SAVE PIPELINE
# ──────────────────────────────────────────────
print("=" * 60)
print("  STEP 7: Saving Best Pipeline")
print("=" * 60)

best_model_name = max(results, key=lambda x: results[x]['f1_score'])
best_pipeline   = pipelines[best_model_name]

MODEL_PATH = 'breast_cancer_pipeline.pkl'
joblib.dump(best_pipeline, MODEL_PATH)

print(f"Best model : {best_model_name}")
print(f"F1-Score   : {results[best_model_name]['f1_score']:.4f}")
print(f"Saved to   : {MODEL_PATH}")


# ──────────────────────────────────────────────
# STEP 8: VERIFY SAVED PIPELINE
# ──────────────────────────────────────────────
print("\n" + "=" * 60)
print("  STEP 8: Loading & Verifying Saved Pipeline")
print("=" * 60)

loaded_pipeline = joblib.load(MODEL_PATH)
loaded_preds    = loaded_pipeline.predict(X_test)
loaded_acc      = accuracy_score(y_test, loaded_preds)

print(f"Loaded pipeline accuracy : {loaded_acc:.4f}")
print(f"Verification             : {'PASSED ✓' if round(loaded_acc, 4) == results[best_model_name]['accuracy'] else 'FAILED ✗'}")

print("\n" + "=" * 60)
print("  PIPELINE COMPLETE — End-to-End ML Workflow Done")
print("=" * 60)