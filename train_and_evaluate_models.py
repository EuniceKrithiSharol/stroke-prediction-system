# review2_update.py
"""
Mathematical Model (for slides):
Inputs X = [age, avg_glucose_level, bmi, hypertension, heart_disease, gender, ever_married, work_type, Residence_type, smoking_status, ...]
Output Y = stroke (0/1)

Logistic Regression model:
    y_pred = sigmoid(β0 + β1*x1 + ... + βn*xn)
Loss: Binary Cross-Entropy (log loss)
Optimization: scikit-learn's solvers (lbfgs) ~ gradient-based optimization

This script:
 - Loads dataset.csv
 - Preprocesses (label encode + scaling)
 - Optional: applies SMOTE to train set
 - Trains multiple models and evaluates metrics + plots
 - Saves model, scaler and metrics into ./results/
"""

import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report, roc_curve, roc_auc_score)
import joblib

# --- Config ---
DATA_PATH = "dataset.csv"   # change if your CSV name differs
RESULTS_DIR = "results"
TARGET = "stroke"

os.makedirs(RESULTS_DIR, exist_ok=True)

# --- Load data ---
def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    print(f"Loaded data: {df.shape[0]} rows, {df.shape[1]} cols")
    return df

# --- Preprocess ---
def preprocess(df):
    # Fill numeric NA
    if "bmi" in df.columns:
        df["bmi"].fillna(df["bmi"].mean(), inplace=True)
    # Fill categorical NA with 'Unknown'
    categorical_candidates = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
    cat_cols = [c for c in categorical_candidates if c in df.columns]
    for c in cat_cols:
        df[c] = df[c].fillna("Unknown").astype(str)
    # If any non-numeric columns remain, label encode them
    enc = LabelEncoder()
    for col in cat_cols:
        df[col] = enc.fit_transform(df[col])
    # Safety: drop rows where target is NA
    df = df[df[TARGET].notna()]
    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)
    return X, y

# --- Optional SMOTE ---
def try_smote(X_train, y_train):
    try:
        from imblearn.over_sampling import SMOTE
        sm = SMOTE(random_state=42)
        X_res, y_res = sm.fit_resample(X_train, y_train)
        print(f"SMOTE applied: {len(y_train)} -> {len(y_res)} samples")
        return X_res, y_res
    except Exception as e:
        print("imblearn not installed or SMOTE failed. Skipping SMOTE.")
        return X_train, y_train

# --- Train & evaluate models ---
def train_and_evaluate(X_train, X_test, y_train, y_test):
    results = []
    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "DecisionTree": DecisionTreeClassifier(random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
        "SVM": SVC(probability=True, random_state=42)
    }
    for name, model in models.items():
        print(f"\nTraining {name} ...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        # ROC AUC (if possible)
        try:
            y_probs = model.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, y_probs)
        except Exception:
            try:
                # for models with decision_function
                y_scores = model.decision_function(X_test)
                auc = roc_auc_score(y_test, y_scores)
            except Exception:
                auc = np.nan
        results.append({
            "model": name, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "roc_auc": auc
        })
        # Save confusion matrix plot
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(4,3))
        sns.heatmap(cm, annot=True, fmt="d")
        plt.title(f"Confusion Matrix: {name}")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        plt.savefig(f"{RESULTS_DIR}/cm_{name}.png")
        plt.close()
        # Save ROC curve if available
        if not np.isnan(auc):
            fpr, tpr, _ = roc_curve(y_test, y_probs)
            plt.figure()
            plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
            plt.plot([0,1],[0,1], linestyle='--')
            plt.xlabel("FPR")
            plt.ylabel("TPR")
            plt.title(f"ROC Curve: {name}")
            plt.legend(loc="lower right")
            plt.tight_layout()
            plt.savefig(f"{RESULTS_DIR}/roc_{name}.png")
            plt.close()
    return pd.DataFrame(results)

# --- Feature importance (RandomForest) ---
def save_feature_importance(rf_model, feature_names):
    try:
        importances = rf_model.feature_importances_
        idx = np.argsort(importances)[::-1]
        plt.figure(figsize=(8,4))
        plt.bar(np.array(feature_names)[idx], importances[idx])
        plt.xticks(rotation=90)
        plt.title("Feature Importance (Random Forest)")
        plt.tight_layout()
        plt.savefig(f"{RESULTS_DIR}/feature_importance_rf.png")
        plt.close()
    except Exception as e:
        print("Could not compute feature importance:", e)

# --- Main ---
def main():
    df = load_data()
    if TARGET not in df.columns:
        print(f"ERROR: Target column '{TARGET}' not found in dataset. Columns: {df.columns.tolist()}")
        return
    X, y = preprocess(df)
    # Train/test split (stratify to keep class distribution)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    # Scale numeric features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    # Try SMOTE on train set
    X_train, y_train = try_smote(X_train, y_train)
    # Train & evaluate
    results_df = train_and_evaluate(X_train, X_test, y_train, y_test)
    results_df.to_csv(f"{RESULTS_DIR}/model_metrics.csv", index=False)
    print("\nModel metrics:\n", results_df)
    # Save best model by f1
    best_model_name = results_df.sort_values("f1", ascending=False).iloc[0]["model"]
    print("Best model by F1:", best_model_name)
    # Retrain best model on full train set and save
    model_map = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "DecisionTree": DecisionTreeClassifier(random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
        "SVM": SVC(probability=True, random_state=42)
    }
    best_model = model_map[best_model_name]
    best_model.fit(X_train, y_train)
    joblib.dump(best_model, f"{RESULTS_DIR}/best_model_{best_model_name}.pkl")
    joblib.dump(scaler, f"{RESULTS_DIR}/scaler.pkl")
    print(f"Saved best model and scaler in {RESULTS_DIR}/")
    # If RandomForest used, save feature importance using original feature names
    if "RandomForest" in model_map and model_map["RandomForest"] is not None:
        try:
            # if original X columns available
            original_feature_names = X.columns if hasattr(X, "columns") else [f"f{i}" for i in range(X.shape[1])]
            # load trained RF from file if exists
            rf = None
            if best_model_name == "RandomForest":
                rf = best_model
            else:
                # try to fit a RF quickly to get importances
                rf = RandomForestClassifier(n_estimators=50, random_state=42)
                rf.fit(X_train, y_train)
            save_feature_importance(rf, original_feature_names)
        except Exception as e:
            print("Feature importance step failed:", str(e))

    # Implementation status print (for slide)
    status = {
        "data_preprocessing": True,
        "models_trained": True,
        "evaluation_metrics": True,
        "visualizations_saved": True,
        "smote_applied": "imblearn" in str(pd.__version__)  # just a placeholder
    }
    print("\nImplementation coverage (approx):", status)
    print(f"Outputs saved to ./{RESULTS_DIR}/  -> collect these for Slide 4 & 5")

if __name__ == "__main__":
    main()
