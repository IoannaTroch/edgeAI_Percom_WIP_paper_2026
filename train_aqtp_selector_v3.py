from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score

DATA = Path("results/aqtp_training_data_v3.csv")
MODEL = Path("models/aqtp_selector_v3.joblib")

FEATURES = [
    "rf_confidence",
    "predicted_occupancy",
    "co2",
    "co2_slope",
    "pir_1",
    "pir_2",
    "sound_1",
    "sound_2",
    "sound_3",
    "sound_4",
    "reasoning_cloud",
    "action_cloud",
]

df = pd.read_csv(DATA)

df["reasoning_cloud"] = df["placement"].isin(["C", "D"]).astype(int)
df["action_cloud"] = df["placement"].isin(["B", "D"]).astype(int)

# Split by observation, never by individual placement row.
# This prevents the same sensor observation from appearing
# in both training and test data.
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.33,
    random_state=42,
)

train_idx, test_idx = next(
    splitter.split(df, groups=df["observation_id"])
)

train = df.iloc[train_idx].copy()
test = df.iloc[test_idx].copy()

X_train = train[FEATURES]
y_train = train["action_correct"]

X_test = test[FEATURES]
y_test = test["action_correct"]

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=5,
    min_samples_leaf=2,
    random_state=42,
    class_weight="balanced",
)

model.fit(X_train, y_train)

probabilities = model.predict_proba(X_test)

# Handle the case where the training split has only one class.
if 1 in model.classes_:
    positive_class_index = list(model.classes_).index(1)
    test = test.copy()
    test["predicted_success_probability"] = probabilities[
        :, positive_class_index
    ]
else:
    test = test.copy()
    test["predicted_success_probability"] = float(model.classes_[0])

test["predicted_correct"] = (
    test["predicted_success_probability"] >= 0.5
).astype(int)

print("AQTP SELECTOR TRAINING")
print("=" * 50)
print("Training observations:", train["observation_id"].nunique())
print("Testing observations:", test["observation_id"].nunique())
print(
    "Correctness prediction accuracy:",
    round(accuracy_score(
        test["action_correct"],
        test["predicted_correct"]
    ), 4)
)

# Choose one placement per held-out observation.
# Stable tie-breaking order: A, B, C, D.
placement_order = {"A": 0, "B": 1, "C": 2, "D": 3}
test["placement_order"] = test["placement"].map(placement_order)

selected = (
    test.sort_values(
        ["observation_id", "predicted_success_probability", "placement_order"],
        ascending=[True, False, True],
    )
    .drop_duplicates("observation_id")
)

selector_accuracy = selected["action_correct"].mean()

fixed = (
    test.groupby("placement")["action_correct"]
    .mean()
    .sort_values(ascending=False)
)

oracle = (
    test.groupby("observation_id")["action_correct"]
    .max()
    .mean()
)

print("\nHELD-OUT FINAL ACTION ACCURACY")
print("=" * 50)

print("Learned AQTP selector:", round(selector_accuracy, 4))

for placement in ["A", "B", "C", "D"]:
    print(
        f"Fixed placement {placement}:",
        round(test.loc[
            test["placement"] == placement,
            "action_correct"
        ].mean(), 4)
    )

print("Oracle upper bound:", round(oracle, 4))

print("\nSelected placements:")
print(
    selected[
        [
            "observation_id",
            "placement",
            "predicted_success_probability",
            "action_correct",
        ]
    ].to_string(index=False)
)

MODEL.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(
    {
        "model": model,
        "features": FEATURES,
        "placement_order": placement_order,
    },
    MODEL,
)

print("\nSaved model:", MODEL)
