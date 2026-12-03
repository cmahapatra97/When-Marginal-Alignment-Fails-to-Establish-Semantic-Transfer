"""Leakage-safe model runners shared by the DS007262 analysis scripts."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from eeg_pipeline_utils import (
    BANDS,
    DatasetBundle,
    bandpass_array,
    channel_standardise_train_test,
    log_relative_bandpower,
    prediction_frame,
    set_reproducible_seed,
    train_validation_indices,
)


def _inner_group_cv(groups: np.ndarray, maximum_splits: int = 5) -> GroupKFold:
    n_splits = min(maximum_splits, len(np.unique(groups)))
    if n_splits < 2:
        raise ValueError("At least two training subjects are required for inner CV.")
    return GroupKFold(n_splits=n_splits)


def run_bandpower_svm_loso(
    bundle: DatasetBundle,
    *,
    model_name: str = "Bandpower-SVM",
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Nested group-CV SVM using log-relative channel-by-band power."""

    power, band_names = log_relative_bandpower(bundle.X, bundle.sfreq, BANDS)
    features = power.reshape(len(power), -1)
    predictions = np.empty(len(bundle.y), dtype=int)
    scores = np.empty(len(bundle.y), dtype=float)
    tuning_rows = []

    outer = LeaveOneGroupOut()
    for fold, (train, test) in enumerate(outer.split(features, bundle.y, bundle.groups)):
        pipeline = Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "svm",
                    SVC(
                        kernel="rbf",
                        class_weight="balanced",
                        probability=True,
                        random_state=seed,
                    ),
                ),
            ]
        )
        search = GridSearchCV(
            pipeline,
            param_grid={
                "svm__C": [0.1, 1.0, 10.0],
                "svm__gamma": ["scale", 0.01, 0.1],
            },
            scoring="balanced_accuracy",
            cv=_inner_group_cv(bundle.groups[train]),
            n_jobs=-1,
            refit=True,
        )
        search.fit(features[train], bundle.y[train], groups=bundle.groups[train])
        predictions[test] = search.predict(features[test])
        scores[test] = search.predict_proba(features[test])[:, 1]
        tuning_rows.append(
            {
                "fold": fold,
                "test_subject": np.unique(bundle.groups[test])[0],
                "best_inner_balanced_accuracy": search.best_score_,
                **search.best_params_,
                "n_bands": len(band_names),
            }
        )

    return (
        prediction_frame(
            model=model_name,
            bundle=bundle,
            y_pred=predictions,
            y_score=scores,
        ),
        pd.DataFrame(tuning_rows),
    )


def riemannian_pipeline(C: float = 1.0, covariance_estimator: str = "oas") -> Pipeline:
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace

    return Pipeline(
        [
            ("covariance", Covariances(estimator=covariance_estimator)),
            ("tangent", TangentSpace(metric="riemann")),
            ("scale", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=C,
                    class_weight="balanced",
                    max_iter=3000,
                    solver="lbfgs",
                    random_state=42,
                ),
            ),
        ]
    )


def run_riemannian_loso(
    bundle: DatasetBundle,
    *,
    model_name: str = "Riemannian-TSLR",
    seed: int = 42,
    tune_C: bool = True,
    covariance_estimator: str = "oas",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """LOSO Riemannian tangent-space logistic regression with nested C tuning."""

    predictions = np.empty(len(bundle.y), dtype=int)
    scores = np.empty(len(bundle.y), dtype=float)
    tuning_rows = []
    outer = LeaveOneGroupOut()

    for fold, (train, test) in enumerate(outer.split(bundle.X, bundle.y, bundle.groups)):
        base = riemannian_pipeline(covariance_estimator=covariance_estimator)
        if tune_C:
            estimator = GridSearchCV(
                base,
                param_grid={"classifier__C": [0.01, 0.1, 1.0, 10.0, 100.0]},
                scoring="balanced_accuracy",
                cv=_inner_group_cv(bundle.groups[train]),
                n_jobs=-1,
                refit=True,
            )
            estimator.fit(bundle.X[train], bundle.y[train], groups=bundle.groups[train])
            best_C = estimator.best_params_["classifier__C"]
            inner_score = estimator.best_score_
        else:
            estimator = base.fit(bundle.X[train], bundle.y[train])
            best_C = 1.0
            inner_score = np.nan

        predictions[test] = estimator.predict(bundle.X[test])
        scores[test] = estimator.predict_proba(bundle.X[test])[:, 1]
        tuning_rows.append(
            {
                "fold": fold,
                "test_subject": np.unique(bundle.groups[test])[0],
                "best_C": best_C,
                "best_inner_balanced_accuracy": inner_score,
                "covariance_estimator": covariance_estimator,
            }
        )

    return (
        prediction_frame(
            model=model_name,
            bundle=bundle,
            y_pred=predictions,
            y_score=scores,
        ),
        pd.DataFrame(tuning_rows),
    )


FBCSP_BANDS: Mapping[str, tuple[float, float]] = {
    "Theta": (4.0, 8.0),
    "Alpha": (8.0, 13.0),
    "Low beta": (13.0, 20.0),
    "High beta": (20.0, 30.0),
    "Low gamma": (30.0, 40.0),
}


def _csp_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    sfreq: float,
    *,
    bands: Mapping[str, tuple[float, float]],
    n_components: int = 4,
    regularisation: str | None = "oas",
) -> tuple[np.ndarray, np.ndarray]:
    from mne.decoding import CSP

    train_features = []
    test_features = []
    for low, high in bands.values():
        filtered_train = bandpass_array(X_train, sfreq, low, high)
        filtered_test = bandpass_array(X_test, sfreq, low, high)
        csp = CSP(
            n_components=min(n_components, X_train.shape[1]),
            reg=regularisation,
            log=True,
            norm_trace=False,
            cov_est="concat",
            transform_into="average_power",
        )
        train_features.append(csp.fit_transform(filtered_train, y_train))
        test_features.append(csp.transform(filtered_test))
    return np.concatenate(train_features, axis=1), np.concatenate(test_features, axis=1)


def run_fbcsp_loso(
    bundle: DatasetBundle,
    *,
    model_name: str = "FBCSP-shrinkage-LDA",
    bands: Mapping[str, tuple[float, float]] = FBCSP_BANDS,
    n_components: int = 4,
    regularisation: str | None = "oas",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """True filter-bank CSP: every CSP is fit within its outer training fold."""

    predictions = np.empty(len(bundle.y), dtype=int)
    scores = np.empty(len(bundle.y), dtype=float)
    rows = []
    outer = LeaveOneGroupOut()

    for fold, (train, test) in enumerate(outer.split(bundle.X, bundle.y, bundle.groups)):
        X_train_features, X_test_features = _csp_features(
            bundle.X[train],
            bundle.y[train],
            bundle.X[test],
            bundle.sfreq,
            bands=bands,
            n_components=n_components,
            regularisation=regularisation,
        )
        classifier = Pipeline(
            [
                ("scale", StandardScaler()),
                ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
            ]
        )
        classifier.fit(X_train_features, bundle.y[train])
        predictions[test] = classifier.predict(X_test_features)
        scores[test] = classifier.predict_proba(X_test_features)[:, 1]
        rows.append(
            {
                "fold": fold,
                "test_subject": np.unique(bundle.groups[test])[0],
                "n_bands": len(bands),
                "n_csp_components_per_band": n_components,
                "csp_regularisation": regularisation or "none",
            }
        )

    return (
        prediction_frame(
            model=model_name,
            bundle=bundle,
            y_pred=predictions,
            y_score=scores,
        ),
        pd.DataFrame(rows),
    )


def run_torch_classifier_loso(
    bundle: DatasetBundle,
    *,
    model_name: str,
    model_factory: Callable[[int, int], "object"],
    seed: int = 42,
    max_epochs: int = 60,
    patience: int = 8,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Nested subject validation for PyTorch classifiers.

    Inner validation selects the epoch count. The model is then reinitialised
    and trained on all outer-training subjects for exactly that many epochs.
    The held-out subject is used once, for final prediction only.
    """

    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictions = np.empty(len(bundle.y), dtype=int)
    scores = np.empty(len(bundle.y), dtype=float)
    history = []
    outer = LeaveOneGroupOut()

    def make_loader(X, y, shuffle, loader_seed):
        generator = torch.Generator().manual_seed(loader_seed)
        dataset = TensorDataset(
            torch.as_tensor(X, dtype=torch.float32),
            torch.as_tensor(y, dtype=torch.long),
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            generator=generator,
            num_workers=0,
        )

    def class_weights(y_values):
        counts = np.bincount(y_values, minlength=2).astype(float)
        weights = len(y_values) / (2.0 * np.maximum(counts, 1.0))
        return torch.as_tensor(weights, dtype=torch.float32, device=device)

    def train_epochs(model, X_values, y_values, epochs, local_seed):
        loader = make_loader(X_values, y_values, True, local_seed)
        criterion = nn.CrossEntropyLoss(weight=class_weights(y_values))
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        model.train()
        for _ in range(epochs):
            for batch_X, batch_y in loader:
                optimizer.zero_grad(set_to_none=True)
                logits = model(batch_X.to(device))
                loss = criterion(logits, batch_y.to(device))
                loss.backward()
                optimizer.step()

    def evaluate(model, X_values):
        model.eval()
        output_probabilities = []
        loader = make_loader(X_values, np.zeros(len(X_values), dtype=int), False, seed)
        with torch.no_grad():
            for batch_X, _ in loader:
                probability = torch.softmax(model(batch_X.to(device)), dim=1)[:, 1]
                output_probabilities.extend(probability.cpu().numpy())
        probability = np.asarray(output_probabilities)
        return (probability >= 0.5).astype(int), probability

    for fold, (outer_train, test) in enumerate(outer.split(bundle.X, bundle.y, bundle.groups)):
        local_seed = seed + fold
        set_reproducible_seed(local_seed)
        inner_train_local, validation_local = train_validation_indices(
            bundle.groups[outer_train], local_seed
        )
        inner_train = outer_train[inner_train_local]
        validation = outer_train[validation_local]

        X_inner, X_validation = channel_standardise_train_test(
            bundle.X[inner_train], bundle.X[validation]
        )
        model = model_factory(bundle.X.shape[1], bundle.X.shape[2]).to(device)
        loader = make_loader(X_inner, bundle.y[inner_train], True, local_seed)
        criterion = nn.CrossEntropyLoss(weight=class_weights(bundle.y[inner_train]))
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        best_score = -np.inf
        best_epoch = 1
        stale = 0

        for epoch in range(1, max_epochs + 1):
            model.train()
            for batch_X, batch_y in loader:
                optimizer.zero_grad(set_to_none=True)
                logits = model(batch_X.to(device))
                loss = criterion(logits, batch_y.to(device))
                loss.backward()
                optimizer.step()
            val_pred, _ = evaluate(model, X_validation)
            val_score = balanced_accuracy_score(bundle.y[validation], val_pred)
            if val_score > best_score + 1e-6:
                best_score = val_score
                best_epoch = epoch
                stale = 0
            else:
                stale += 1
            if stale >= patience:
                break

        # Refit from scratch on every outer-training subject.
        set_reproducible_seed(local_seed + 10_000)
        X_train, X_test = channel_standardise_train_test(
            bundle.X[outer_train], bundle.X[test]
        )
        final_model = model_factory(bundle.X.shape[1], bundle.X.shape[2]).to(device)
        train_epochs(
            final_model,
            X_train,
            bundle.y[outer_train],
            best_epoch,
            local_seed + 10_000,
        )
        fold_pred, fold_score = evaluate(final_model, X_test)
        predictions[test] = fold_pred
        scores[test] = fold_score
        history.append(
            {
                "fold": fold,
                "test_subject": np.unique(bundle.groups[test])[0],
                "selected_epochs": best_epoch,
                "inner_validation_balanced_accuracy": best_score,
                "device": str(device),
            }
        )

    return (
        prediction_frame(
            model=model_name,
            bundle=bundle,
            y_pred=predictions,
            y_score=scores,
        ),
        pd.DataFrame(history),
    )


def tangent_features_train_test(
    X_train: np.ndarray,
    X_test: np.ndarray,
    *,
    covariance_estimator: str = "oas",
) -> tuple[np.ndarray, np.ndarray]:
    """Fit covariance/tangent/scaling stages on training data only."""

    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace

    covariance = Covariances(estimator=covariance_estimator)
    tangent = TangentSpace(metric="riemann")
    scaler = StandardScaler()
    train_covariance = covariance.fit_transform(X_train)
    test_covariance = covariance.transform(X_test)
    train_tangent = tangent.fit_transform(train_covariance)
    test_tangent = tangent.transform(test_covariance)
    return scaler.fit_transform(train_tangent), scaler.transform(test_tangent)


def coral_align_source_to_target(
    source: np.ndarray,
    target: np.ndarray,
    regularisation: float = 1e-5,
) -> np.ndarray:
    """CORAL in feature space using stable symmetric eigendecompositions."""

    source_mean = source.mean(axis=0, keepdims=True)
    target_mean = target.mean(axis=0, keepdims=True)
    source_centered = source - source_mean
    target_centered = target - target_mean
    cov_source = np.cov(source_centered, rowvar=False)
    cov_target = np.cov(target_centered, rowvar=False)
    scale_source = np.trace(cov_source) / cov_source.shape[0]
    scale_target = np.trace(cov_target) / cov_target.shape[0]
    cov_source += regularisation * max(scale_source, 1e-12) * np.eye(cov_source.shape[0])
    cov_target += regularisation * max(scale_target, 1e-12) * np.eye(cov_target.shape[0])

    def symmetric_power(matrix, power):
        values, vectors = eigh(matrix)
        values = np.maximum(values, regularisation * max(values.max(), 1e-12))
        return (vectors * values**power) @ vectors.T

    transform = symmetric_power(cov_source, -0.5) @ symmetric_power(cov_target, 0.5)
    return source_centered @ transform + target_mean
