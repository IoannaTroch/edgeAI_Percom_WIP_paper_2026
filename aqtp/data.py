from pathlib import Path
import pandas as pd

def load_casas_events(path: str | Path, separator: str | None = None,
                      timestamp_col: str = "timestamp",
                      sensor_col: str = "sensor",
                      value_col: str = "value") -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    sep = separator if separator is not None else ("," if path.suffix.lower() == ".csv" else r"\s+")
    df = pd.read_csv(path, sep=sep, engine="python", comment="#")
    missing = [c for c in (timestamp_col, sensor_col, value_col) if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing columns {missing}. Found {list(df.columns)}. "
            "Edit config/data_mapping.yaml or rename/map columns."
        )
    out = df[[timestamp_col, sensor_col, value_col]].copy()
    out.columns = ["timestamp", "sensor", "value"]
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
    out = out.dropna(subset=["timestamp", "sensor"]).sort_values("timestamp")
    return out.reset_index(drop=True)

def load_scenarios(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"scenario_id", "group_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Scenario file missing required columns: {sorted(missing)}")
    return df

def summarize_events(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"events": 0, "sensors": 0, "start": None, "end": None}
    return {
        "events": int(len(df)),
        "sensors": int(df["sensor"].nunique()),
        "start": str(df["timestamp"].min()),
        "end": str(df["timestamp"].max()),
    }
