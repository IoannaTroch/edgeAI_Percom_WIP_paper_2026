from pathlib import Path
import joblib
import pandas as pd
from .workflow import enumerate_placements, placement_id
from .features import extract_features

def rank_candidates(scenario: dict, model_dir="models",
                    probability_threshold=0.95) -> pd.DataFrame:
    reg_bundle = joblib.load(Path(model_dir) / "accuracy.joblib")
    clf_bundle = joblib.load(Path(model_dir) / "qos_classifier.joblib")
    rows = []
    for placement in enumerate_placements():
        features = extract_features(scenario, placement)
        X = pd.DataFrame([{c: features[c] for c in reg_bundle["features"]}])
        predicted_accuracy = float(reg_bundle["model"].predict(X)[0])
        Xq = pd.DataFrame([{c: features[c] for c in clf_bundle["features"]}])
        predicted_probability = float(clf_bundle["model"].predict_proba(Xq)[0, 1])
        rows.append({
            "placement_id": placement_id(placement),
            "placement": placement,
            "predicted_accuracy": predicted_accuracy,
            "predicted_qos_probability": predicted_probability,
            "screened_in": predicted_probability >= probability_threshold,
        })
    return pd.DataFrame(rows).sort_values(
        ["screened_in", "predicted_accuracy"], ascending=[False, False]
    )
