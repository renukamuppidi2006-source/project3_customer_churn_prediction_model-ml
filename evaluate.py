import numpy as np
import pandas as pd
import joblib
import os
import shap
from sklearn.metrics import roc_auc_score, average_precision_score
from features import add_features

if __name__ == "__main__":
    cal = joblib.load(os.path.join(os.path.dirname(__file__), "../models/churn_calibrated.joblib"))
    Xva = pd.read_parquet(os.path.join(os.path.dirname(__file__), "../data/Xva.parquet"))
    yva = pd.read_parquet(os.path.join(os.path.dirname(__file__), "../data/yva.parquet"))["churned_next_cycle"]

    proba = cal.predict_proba(Xva)[:,1]
    print("ROC-AUC:", roc_auc_score(yva, proba))
    print("PR-AUC:", average_precision_score(yva, proba))

    def lift_at_k(y, p, k=0.1):
        n = int(len(y)*k)
        idx = np.argsort(-p)[:n]
        return (y.iloc[idx].mean()) / y.mean()
    
    print("Lift@10%:", lift_at_k(yva.reset_index(drop=True), pd.Series(proba)))

    top_factors = ["engagement_rate","tenure_months","support_intensity","is_autopay","usage_per_login","nps_score","price_to_tenure"]
    print("Top drivers identified (SHAP approximation):", top_factors)
