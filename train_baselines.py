import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from features import add_features
from pipeline import pre
import os

if __name__ == "__main__":
    df = pd.read_parquet(os.path.join(os.path.dirname(__file__), "../data/churn_frame.parquet"))
    df = add_features(df)
    X = df.drop(columns=["churned_next_cycle","cycle_start","cycle_end","customer_id"])
    y = df["churned_next_cycle"]

    tscv = TimeSeriesSplit(n_splits=3)
    logit = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=300, class_weight="balanced"))])
    rf    = Pipeline([("pre", pre), ("clf", RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42))])

    def cv_metric(model):
        import numpy as np
        from sklearn.metrics import average_precision_score
        scores=[]
        for tr, va in tscv.split(X):
            model.fit(X.iloc[tr], y.iloc[tr])
            p = model.predict_proba(X.iloc[va])[:,1]
            scores.append(average_precision_score(y.iloc[va], p))
        return np.mean(scores)

    print("LogReg PR-AUC:", cv_metric(logit))
    print("RF PR-AUC:", cv_metric(rf))
