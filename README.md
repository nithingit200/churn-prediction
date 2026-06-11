# Customer Churn Prediction

Predicts which telecom customers are likely to cancel their service ("churn"), using the
Telco Customer Churn dataset. The project walks through the full workflow: cleaning,
exploration, encoding, model comparison, and interpretation.

## Overview
Retaining a customer is far cheaper than acquiring a new one, so flagging likely churners
early is a common, high-value use of machine learning. This project trains and compares
several models and identifies the factors that most influence churn.

## Approach
1. Cleaned the data (handled the blank `TotalCharges` values, dropped the ID column).
2. Explored the class balance — churn is the minority class.
3. One-hot encoded categorical fields (contract type, payment method, services, etc.).
4. Trained and compared Logistic Regression, Random Forest, and Hist Gradient Boosting.
5. Evaluated with ROC-AUC (appropriate for imbalanced classes), accuracy, and a confusion matrix.
6. Ranked the strongest churn drivers via feature importance.

## Results
On a held-out 20% test set (1,409 customers):

- Compared three models; the best was **Logistic Regression** with **ROC-AUC 0.842** (accuracy 0.805).
- Random Forest (ROC-AUC 0.827) and Hist Gradient Boosting (0.819) followed close behind.
- Strongest churn drivers: **total charges, tenure, monthly charges**, fiber-optic internet, and electronic-check payment (see `feature_importance.png`).

## Running it
```bash
pip install -r requirements.txt
# download "Telco Customer Churn" from Kaggle (blastchar/telco-customer-churn)
# save the CSV as data/telco_churn.csv
python churn_prediction.py
```

## Tech stack
Python · scikit-learn · pandas · NumPy · Matplotlib

## Possible improvements
- Handle class imbalance with class weights or SMOTE.
- Tune the decision threshold around the business cost of a missed churner.
- Add SHAP values for per-customer explanations.
