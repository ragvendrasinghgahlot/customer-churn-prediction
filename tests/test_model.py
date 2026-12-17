import sys
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

model = joblib.load(ROOT / "models" / "churn_model.joblib")

data = pd.read_csv(ROOT / "data" / "customer_churn_cleaned.csv")

X = data.drop(columns=["Churn"])
sample = X.head(10)
predictions = model.predict(sample)
probabilities = model.predict_proba(sample)

assert len(predictions) == 10
assert set(predictions).issubset({0, 1})
assert probabilities.shape == (10, 2)
assert np.isfinite(probabilities).all()
assert (
    (probabilities >= 0) &
    (probabilities <= 1)
).all()
assert np.allclose(
    probabilities.sum(axis=1),
    1
)
print("All model tests passed")