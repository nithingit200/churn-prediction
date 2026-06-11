"""
churn_prediction.py — Project 3: Customer Churn Prediction (Data Science)
------------------------------------------------------------------------
End-to-end tabular ML: predict which telecom customers will leave ("churn").
Covers a full data-science workflow: load -> clean -> explore -> encode ->
train several models -> compare -> interpret. The dataset is a Kaggle classic.

DATASET: "Telco Customer Churn" (IBM sample), 7,043 customers, 21 columns.
  Download from Kaggle: blastchar/telco-customer-churn
  -> file WA_Fn-UseC_-Telco-Customer-Churn.csv  -> save as data/telco_churn.csv

RUN:
  pip install -r requirements.txt
  python churn_prediction.py

Typical performance on this dataset: ROC-AUC ~ 0.83-0.85, accuracy ~ 0.79-0.81.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, roc_auc_score, classification_report,
                             confusion_matrix)

DATA_PATH = os.path.join("data", "telco_churn.csv")


def load_data():
    if not os.path.exists(DATA_PATH):
        raise SystemExit(
            f"Missing {DATA_PATH}. Download 'Telco Customer Churn' from Kaggle "
            "(blastchar/telco-customer-churn) and save the CSV there.")
    return pd.read_csv(DATA_PATH)


def preprocess(df):
    df = df.copy()
    df = df.drop(columns=[c for c in ["customerID"] if c in df.columns])
    # TotalCharges has blank strings for brand-new customers -> make numeric
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
    # target: Churn Yes/No -> 1/0
    y = (df["Churn"].astype(str).str.strip().str.lower() == "yes").astype(int)
    X = df.drop(columns=["Churn"])
    # one-hot encode all categorical columns
    X = pd.get_dummies(X, drop_first=True)
    return X, y


def explore(df, y):
    print("--- EDA ---")
    print("Customers:", len(df), "| churn rate: %.1f%%" % (100 * y.mean()))
    plt.figure(figsize=(5, 4))
    y.value_counts().plot(kind="bar")
    plt.xticks([0, 1], ["Stayed", "Churned"], rotation=0)
    plt.title("Class balance"); plt.tight_layout(); plt.savefig("class_balance.png", dpi=120)
    print("Saved class_balance.png")


def evaluate(name, model, Xtr, Xte, ytr, yte, results):
    model.fit(Xtr, ytr)
    proba = model.predict_proba(Xte)[:, 1]
    pred = (proba >= 0.5).astype(int)
    acc = accuracy_score(yte, pred)
    auc = roc_auc_score(yte, proba)
    print(f"{name:22s}  accuracy={acc:.3f}  ROC-AUC={auc:.3f}")
    results[name] = (auc, model)
    return model


def main():
    df = load_data()
    X, y = preprocess(df)
    explore(df, y)

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print("\n--- MODELS ---")
    results = {}
    evaluate("LogisticRegression", LogisticRegression(max_iter=2000), Xtr, Xte, ytr, yte, results)
    evaluate("RandomForest", RandomForestClassifier(n_estimators=300, n_jobs=-1,
             random_state=42), Xtr, Xte, ytr, yte, results)
    evaluate("HistGradientBoosting", HistGradientBoostingClassifier(max_iter=400,
             random_state=42), Xtr, Xte, ytr, yte, results)

    best_name = max(results, key=lambda k: results[k][0])
    best_auc, best_model = results[best_name]
    print(f"\nBEST: {best_name}  (ROC-AUC={best_auc:.3f})")
    pred = best_model.predict(Xte)
    print("\nClassification report:\n", classification_report(yte, pred,
          target_names=["stay", "churn"]))
    print("Confusion matrix [[TN FP][FN TP]]:\n", confusion_matrix(yte, pred))

    # feature importance via Random Forest
    rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42).fit(Xtr, ytr)
    imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    print("\nTop 10 churn drivers:\n", imp.head(10).to_string())
    plt.figure(figsize=(7, 5)); imp.head(12).iloc[::-1].plot(kind="barh")
    plt.title("Top churn drivers (Random Forest)")
    plt.tight_layout(); plt.savefig("feature_importance.png", dpi=120)
    print("Saved feature_importance.png")

    import joblib
    joblib.dump(best_model, "churn_model.joblib")
    print("\nSaved churn_model.joblib")


if __name__ == "__main__":
    main()
