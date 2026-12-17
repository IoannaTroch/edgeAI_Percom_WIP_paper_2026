from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, brier_score_loss
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBRegressor, XGBClassifier

TARGETS = {"workflow_accuracy", "qos_success", "scenario_id", "group_id",
           "placement_id", "repeat", "executor", "synthetic"}

def feature_columns(df):
    return [c for c in df.columns if c not in TARGETS and not c.endswith("_score")]

def grouped_split(df, group_col="group_id", test_size=0.2, random_state=42):
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size,
                                 random_state=random_state)
    train_idx, test_idx = next(splitter.split(df, groups=df[group_col]))
    return df.iloc[train_idx].copy(), df.iloc[test_idx].copy()

def train_models(data_path: str, model_dir: str = "models"):
    df = pd.read_csv(data_path)
    if df["synthetic"].astype(bool).any():
        print("WARNING: data includes synthetic mock outcomes; do not use for research claims.")
    train, test = grouped_split(df)
    cols = feature_columns(df)
    X_train, X_test = train[cols], test[cols]

    reg = XGBRegressor(n_estimators=250, max_depth=4, learning_rate=0.04,
                       subsample=0.85, colsample_bytree=0.85,
                       objective="reg:squarederror", random_state=42)
    reg.fit(X_train, train["workflow_accuracy"])
    pred = reg.predict(X_test)
    print(f"Accuracy regressor MAE: {mean_absolute_error(test['workflow_accuracy'], pred):.4f}")

    clf = XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.04,
                        subsample=0.85, colsample_bytree=0.85,
                        eval_metric="logloss", random_state=42)
    clf.fit(X_train, train["qos_success"])
    if test["qos_success"].nunique() == 2:
        prob = clf.predict_proba(X_test)[:, 1]
        print(f"Uncalibrated test Brier score: {brier_score_loss(test['qos_success'], prob):.4f}")
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": reg, "features": cols}, Path(model_dir) / "accuracy.joblib")
    joblib.dump({"model": clf, "features": cols}, Path(model_dir) / "qos_classifier.joblib")
    print("Saved models. Add a separate calibration split before using probabilities for screening.")
