#!/usr/bin/env python3
"""Fail fast if the released tables differ from the manuscript's fixed results."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix


ROOT = Path(__file__).resolve().parents[1]
PRED = pd.read_csv(ROOT / "results" / "original_run" / "predictions.csv")
EXPECTED_CM = {
    "Bandpower | source-only": [[245, 835], [333, 747]],
    "Bandpower | CORAL": [[575, 505], [561, 519]],
    "Riemannian | source-only": [[15, 1065], [41, 1039]],
    "Riemannian | CORAL": [[439, 641], [556, 524]],
}
EXPECTED_BA = {
    "Bandpower | source-only": 0.4592592593,
    "Bandpower | CORAL": 0.5064814815,
    "Riemannian | source-only": 0.4879629630,
    "Riemannian | CORAL": 0.4458333333,
}

assert PRED["subject"].nunique() == 36
assert len(PRED) == 8640
for model, expected in EXPECTED_CM.items():
    frame = PRED[PRED["model"] == model]
    observed = confusion_matrix(frame["y_true"], frame["y_pred"], labels=[0, 1])
    assert observed.tolist() == expected, (model, observed.tolist())
    subject_ba = frame.groupby("subject").apply(
        lambda x: balanced_accuracy_score(x["y_true"], x["y_pred"]),
        include_groups=False,
    ).mean()
    assert np.isclose(subject_ba, EXPECTED_BA[model], atol=1e-10), (model, subject_ba)

print("Released prediction table and manuscript headline results are consistent.")
