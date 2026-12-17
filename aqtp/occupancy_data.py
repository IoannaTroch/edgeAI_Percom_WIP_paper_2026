
from pathlib import Path
import pandas as pd

DATA_PATH = Path("datasets/raw/Occupancy_Estimation.csv")


def load_occupancy_data(path=DATA_PATH):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    required = {
        "Date",
        "Time",
        "Room_Occupancy_Count",
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing columns: {missing}\n"
            f"Available columns: {df.columns.tolist()}"
        )

    df["timestamp"] = pd.to_datetime(
        df["Date"].astype(str) + " " + df["Time"].astype(str),
        errors="coerce"
    )

    df = df.dropna(subset=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    return df


def observation_to_prompt(row):
    sensor_columns = [
        c for c in row.index
        if c.startswith("S") and c != "Room_Occupancy_Count"
    ]

    measurements = "\n".join(
        f"- {column}: {row[column]}"
        for column in sensor_columns
    )

    return f"""You are a smart-building context agent.

Analyze these sensor measurements:

{measurements}

Predict the number of occupants in the room.

Return only one integer: 0, 1, 2, or 3.
"""


if __name__ == "__main__":
    df = load_occupancy_data()

    print("Dataset loaded successfully!")
    print("Number of observations:", len(df))
    print("Columns:", df.columns.tolist())
    print("\nOccupancy distribution:")
    print(df["Room_Occupancy_Count"].value_counts().sort_index())

    print("\nExample LLM prompt:")
    print(observation_to_prompt(df.iloc[0]))

