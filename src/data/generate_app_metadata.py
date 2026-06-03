from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

df = pd.read_csv(ROOT / "dataset" / "truecar_clean.csv", usecols=["Make", "State"], low_memory=False)

makes = sorted(df["Make"].dropna().unique().tolist())
states = sorted(df["State"].dropna().unique().tolist())

output = ROOT / "models" / "app_metadata.json"
with open(output, "w") as f:
    json.dump({"makes": makes, "states": states}, f)

print(f"Saved metadata: {len(makes)} makes, {len(states)} states -> {output}")
