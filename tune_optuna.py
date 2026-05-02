import optuna
import pandas as pd
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier
from features import add_features
from pipeline import pre

if __name__ == "__main__":
    df = add_features(pd.read_parquet(os.path.join(os.path.dirname(__file__), "../data/churn_frame.parquet")))
    X = df.drop(columns=["churned_next_cycle","cycle_start","cycle_end","customer_id"])
    y = df["churned_next_cycle"]
    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 100, 300),
            max_depth=trial.suggest_int("max_depth", 3, 6),
            learning_rate=trial.suggest_float("lr", 0.01, 0.2, log=True),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
            scale_pos_weight=(ytr.value_counts()[0]/ytr.value_counts()[1]),
            random_state=42, 
            n_jobs=-1
        )
        pipe = Pipeline([("pre", pre), ("clf", XGBClassifier(**params))])
        pipe.fit(Xtr, ytr)
        p = pipe.predict_proba(Xva)[:,1]
        return average_precision_score(yva, p)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=10) # 10 trials for speed
    best = study.best_params
    print("Best params:", best)

    final = Pipeline([("pre", pre), ("clf", XGBClassifier(**best, scale_pos_weight=(ytr.value_counts()[0]/ytr.value_counts()[1]), random_state=42, n_jobs=-1))])
    cal  = CalibratedClassifierCV(final, method="isotonic", cv=3)
    cal.fit(Xtr, ytr)
    
    model_path = os.path.join(os.path.dirname(__file__), "../models/churn_calibrated.joblib")
    joblib.dump(cal, model_path)
    print(f"Model saved to {model_path}")
    
    # Save validation set for evaluation script
    Xva.to_parquet(os.path.join(os.path.dirname(__file__), "../data/Xva.parquet"))
    yva.to_frame().to_parquet(os.path.join(os.path.dirname(__file__), "../data/yva.parquet"))
