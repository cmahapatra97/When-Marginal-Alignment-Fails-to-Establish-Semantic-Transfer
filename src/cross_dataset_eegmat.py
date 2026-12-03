"""Leakage-safe transfer from ds007262 to the public PhysioNet EEGMAT dataset.

The source endpoint is easy versus difficult graded arithmetic. The target
endpoint is eyes-closed rest versus serial-subtraction arithmetic. These are
related workload contrasts, not interchangeable labels. The script therefore
reports participant-level transfer, class-specific recall, and representation
diagnostics without claiming that target rest is identical to source easy
arithmetic.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from scipy.spatial.distance import cdist, pdist
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, recall_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cross_dataset_generalization import (
    _metrics,
    _predict_features,
    _statistical_tests,
    _tune_bandpower,
    _tune_riemannian,
)
from eeg_modeling import coral_align_source_to_target
from eeg_pipeline_utils import (
    CROSS_DATASET_CHANNELS,
    DatasetBundle,
    clustered_bootstrap_ci,
    load_ds007262,
    log_relative_bandpower,
    make_info,
    save_figure,
    set_publication_style,
    unit_rms_epochs,
)


TARGET_SFREQ = 128.0
L_FREQ = 1.0
H_FREQ = 30.0
EPOCH_SECONDS = 2.0
TARGET_SEGMENT_SECONDS = 60.0
REJECT_UV = 750.0
BANDS_30 = {
    "Delta": (1.0, 4.0),
    "Theta": (4.0, 8.0),
    "Alpha": (8.0, 13.0),
    "Beta": (13.0, 30.0),
}
MODEL_ORDER = (
    "Bandpower | source-only",
    "Bandpower | CORAL",
    "Riemannian | source-only",
    "Riemannian | CORAL",
)


def _canonicalise_eegmat(raw: mne.io.BaseRaw) -> None:
    mapping = {}
    for name in raw.ch_names:
        cleaned = re.sub(r"^EEG\s+", "", name, flags=re.IGNORECASE).strip()
        if cleaned in CROSS_DATASET_CHANNELS and cleaned not in raw.ch_names:
            mapping[name] = cleaned
    if mapping:
        raw.rename_channels(mapping)


def load_eegmat(root: Path) -> DatasetBundle:
    """Load paired EEGMAT rest/arithmetic recordings using equal 60-s segments."""

    root = Path(root)
    files = sorted(root.glob("Subject??_[12].edf"))
    pairs: dict[str, dict[int, Path]] = {}
    for file in files:
        match = re.fullmatch(r"Subject(\d{2})_([12])\.edf", file.name)
        if match:
            pairs.setdefault(match.group(1), {})[int(match.group(2))] = file
    complete = {subject: pair for subject, pair in pairs.items() if set(pair) == {1, 2}}
    if len(complete) != 36:
        raise RuntimeError(f"Expected 36 complete EEGMAT subject pairs, found {len(complete)}.")

    window = int(round(EPOCH_SECONDS * TARGET_SFREQ))
    segment = int(round(TARGET_SEGMENT_SECONDS * TARGET_SFREQ))
    montage = mne.channels.make_standard_montage("standard_1020")
    all_x: list[np.ndarray] = []
    all_y: list[int] = []
    all_groups: list[str] = []
    all_rows: list[str] = []
    all_trials: list[str] = []

    for subject, pair in sorted(complete.items()):
        subject_counts = []
        for condition, label in ((1, 0), (2, 1)):
            raw = mne.io.read_raw_edf(pair[condition], preload=True, verbose="ERROR")
            try:
                _canonicalise_eegmat(raw)
                missing = [ch for ch in CROSS_DATASET_CHANNELS if ch not in raw.ch_names]
                if missing:
                    raise ValueError(f"Subject{subject} is missing exact channels {missing}.")
                raw.pick(list(CROSS_DATASET_CHANNELS))
                raw.reorder_channels(list(CROSS_DATASET_CHANNELS))
                raw.set_montage(montage, match_case=False, on_missing="raise", verbose="ERROR")
                raw.filter(
                    L_FREQ,
                    H_FREQ,
                    method="fir",
                    fir_design="firwin",
                    phase="zero",
                    verbose="ERROR",
                )
                raw.resample(TARGET_SFREQ, npad="auto", verbose="ERROR")
                raw.set_eeg_reference("average", projection=False, verbose="ERROR")
                if raw.n_times < segment:
                    raise RuntimeError(
                        f"Subject{subject}_{condition} has only {raw.n_times / TARGET_SFREQ:.2f} s."
                    )
                start = (raw.n_times - segment) // 2
                data = raw.get_data(start=start, stop=start + segment)
            finally:
                raw.close()

            accepted = 0
            for window_index, window_start in enumerate(range(0, segment, window)):
                epoch = data[:, window_start : window_start + window]
                if epoch.shape != (len(CROSS_DATASET_CHANNELS), window):
                    continue
                if not np.isfinite(epoch).all():
                    continue
                if np.ptp(epoch, axis=1).max() * 1e6 > REJECT_UV:
                    continue
                epoch = epoch - epoch.mean(axis=1, keepdims=True)
                all_x.append(epoch.astype(np.float64, copy=False))
                all_y.append(label)
                all_groups.append(f"Subject{subject}")
                all_rows.append(f"Subject{subject}_{condition}_window-{window_index:02d}")
                all_trials.append("EEGMAT-rest" if label == 0 else "EEGMAT-arithmetic")
                accepted += 1
            subject_counts.append(accepted)
        if min(subject_counts) < 20:
            raise RuntimeError(
                f"Subject{subject} retained too few windows: rest={subject_counts[0]}, "
                f"arithmetic={subject_counts[1]}."
            )

    bundle = DatasetBundle(
        X=np.stack(all_x),
        y=np.asarray(all_y, dtype=int),
        groups=np.asarray(all_groups, dtype=str),
        row_ids=np.asarray(all_rows, dtype=str),
        trial_types=np.asarray(all_trials, dtype=str),
        info=make_info(CROSS_DATASET_CHANNELS, TARGET_SFREQ),
        sfreq=TARGET_SFREQ,
    )
    bundle.validate()
    return bundle


def _covariance_gap(source: np.ndarray, target: np.ndarray) -> float:
    cov_source = np.cov(source, rowvar=False)
    cov_target = np.cov(target, rowvar=False)
    denominator = np.linalg.norm(cov_source, "fro") + np.linalg.norm(cov_target, "fro")
    return float(np.linalg.norm(cov_source - cov_target, "fro") / max(denominator, 1e-15))


def _rbf_mmd(source: np.ndarray, target: np.ndarray, seed: int, maximum: int = 1200) -> float:
    rng = np.random.default_rng(seed)
    n = min(maximum, len(source), len(target))
    source = source[rng.choice(len(source), n, replace=False)]
    target = target[rng.choice(len(target), n, replace=False)]
    pooled = np.vstack([source, target])
    distances = pdist(pooled, metric="sqeuclidean")
    positive = distances[distances > 0]
    bandwidth_sq = float(np.median(positive)) if len(positive) else 1.0
    gamma = 1.0 / max(2.0 * bandwidth_sq, 1e-15)
    k_xx = np.exp(-gamma * cdist(source, source, metric="sqeuclidean"))
    k_yy = np.exp(-gamma * cdist(target, target, metric="sqeuclidean"))
    k_xy = np.exp(-gamma * cdist(source, target, metric="sqeuclidean"))
    np.fill_diagonal(k_xx, 0.0)
    np.fill_diagonal(k_yy, 0.0)
    return float(
        k_xx.sum() / (n * (n - 1))
        + k_yy.sum() / (n * (n - 1))
        - 2.0 * k_xy.mean()
    )


def _linear_label_cka(features: np.ndarray, labels: np.ndarray) -> float:
    x = features - features.mean(axis=0, keepdims=True)
    y = np.eye(2)[labels.astype(int)]
    y -= y.mean(axis=0, keepdims=True)
    numerator = np.linalg.norm(x.T @ y, "fro") ** 2
    denominator = np.sqrt(
        np.linalg.norm(x.T @ x, "fro") ** 2 * np.linalg.norm(y.T @ y, "fro") ** 2
    )
    return float(numerator / max(denominator, 1e-15))


def _centroid_separation(features: np.ndarray, labels: np.ndarray) -> float:
    low = features[labels == 0]
    high = features[labels == 1]
    distance = np.linalg.norm(low.mean(axis=0) - high.mean(axis=0))
    dispersion = np.sqrt(
        (np.mean(np.sum((low - low.mean(axis=0)) ** 2, axis=1))
         + np.mean(np.sum((high - high.mean(axis=0)) ** 2, axis=1))) / 2.0
    )
    return float(distance / max(dispersion, 1e-15))


def _domain_probe(
    source: np.ndarray,
    target: np.ndarray,
    source_groups: np.ndarray,
    target_groups: np.ndarray,
    seed: int,
) -> tuple[float, float, float, float]:
    features = np.vstack([source, target])
    labels = np.concatenate([np.zeros(len(source), dtype=int), np.ones(len(target), dtype=int)])
    groups = np.concatenate(
        [np.char.add("source-", source_groups.astype(str)), np.char.add("target-", target_groups.astype(str))]
    )
    estimator = Pipeline(
        [
            ("scale", StandardScaler()),
            ("classifier", LogisticRegression(class_weight="balanced", max_iter=5000, random_state=seed)),
        ]
    )
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    scores = cross_val_score(
        estimator,
        features,
        labels,
        groups=groups,
        cv=cv,
        scoring="balanced_accuracy",
        n_jobs=-1,
    )
    symmetrized = np.maximum(scores, 1.0 - scores)
    return (
        float(scores.mean()),
        float(scores.std(ddof=1)),
        float(symmetrized.mean()),
        float(symmetrized.std(ddof=1)),
    )


def _alignment_rows(
    family: str,
    source: np.ndarray,
    source_coral: np.ndarray,
    target: np.ndarray,
    source_bundle: DatasetBundle,
    target_bundle: DatasetBundle,
    seed: int,
) -> list[dict[str, object]]:
    rows = []
    for setting, source_values in (("before CORAL", source), ("after CORAL", source_coral)):
        domain_mean, domain_sd, domain_sym_mean, domain_sym_sd = _domain_probe(
            source_values,
            target,
            source_bundle.groups,
            target_bundle.groups,
            seed,
        )
        rows.extend(
            [
                {"feature_family": family, "setting": setting, "metric": "normalized_covariance_gap", "value": _covariance_gap(source_values, target), "sd": np.nan},
                {"feature_family": family, "setting": setting, "metric": "rbf_mmd", "value": _rbf_mmd(source_values, target, seed), "sd": np.nan},
                {"feature_family": family, "setting": setting, "metric": "domain_probe_balanced_accuracy", "value": domain_mean, "sd": domain_sd},
                {"feature_family": family, "setting": setting, "metric": "domain_probe_symmetrized_balanced_accuracy", "value": domain_sym_mean, "sd": domain_sym_sd},
                {"feature_family": family, "setting": setting, "metric": "source_label_cka", "value": _linear_label_cka(source_values, source_bundle.y), "sd": np.nan},
                {"feature_family": family, "setting": setting, "metric": "target_label_cka", "value": _linear_label_cka(target, target_bundle.y), "sd": np.nan},
                {"feature_family": family, "setting": setting, "metric": "source_centroid_separation", "value": _centroid_separation(source_values, source_bundle.y), "sd": np.nan},
                {"feature_family": family, "setting": setting, "metric": "target_centroid_separation", "value": _centroid_separation(target, target_bundle.y), "sd": np.nan},
            ]
        )
    return rows


def _class_metrics(predictions: pd.DataFrame, seed: int) -> pd.DataFrame:
    rows = []
    for model, frame in predictions.groupby("model", sort=False):
        matrix = confusion_matrix(frame["y_true"], frame["y_pred"], labels=[0, 1])
        for label, class_name in ((0, "rest"), (1, "arithmetic")):
            values = []
            for _, subject in frame.groupby("subject", sort=True):
                values.append(
                    recall_score(
                        subject["y_true"],
                        subject["y_pred"],
                        labels=[label],
                        average="macro",
                        zero_division=0,
                    )
                )
            low, high = clustered_bootstrap_ci(values, seed=seed)
            rows.append(
                {
                    "model": model,
                    "class": class_name,
                    "pooled_correct": int(matrix[label, label]),
                    "pooled_total": int(matrix[label].sum()),
                    "pooled_recall": float(matrix[label, label] / max(matrix[label].sum(), 1)),
                    "participant_mean_recall": float(np.mean(values)),
                    "ci95_low": low,
                    "ci95_high": high,
                }
            )
    return pd.DataFrame(rows)


def _confusion_figure(predictions: pd.DataFrame, output: Path) -> None:
    set_publication_style()
    fig, axes = plt.subplots(2, 2, figsize=(6.2, 5.4), constrained_layout=True)
    for ax, model in zip(axes.ravel(), MODEL_ORDER):
        frame = predictions[predictions["model"] == model]
        matrix = confusion_matrix(frame["y_true"], frame["y_pred"], labels=[0, 1])
        proportion = matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(proportion, cmap="Blues", vmin=0.0, vmax=1.0)
        for row in range(2):
            for col in range(2):
                ax.text(
                    col,
                    row,
                    f"{matrix[row, col]:,}\n{proportion[row, col]:.1%}",
                    ha="center",
                    va="center",
                    color="white" if proportion[row, col] > 0.55 else "black",
                )
        ax.set_xticks([0, 1], ["Rest", "Arithmetic"])
        ax.set_yticks([0, 1], ["Rest", "Arithmetic"])
        ax.set_title(model.replace(" | ", "\n"), fontsize=8)
    for ax in axes[-1, :]:
        ax.set_xlabel("Predicted target condition")
    for ax in axes[:, 0]:
        ax.set_ylabel("True EEGMAT condition")
    fig.suptitle("Exact-channel transfer from ds007262 to EEGMAT")
    save_figure(fig, output / "Figure_EEGMAT_confusion_matrices", pdf=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--target-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output = args.output_root / "eegmat_external_validation"
    figures = output / "figures"
    output.mkdir(parents=True, exist_ok=True)

    source = load_ds007262(
        args.source_root,
        output_root=args.output_root,
        refresh_cache=False,
        channels=CROSS_DATASET_CHANNELS,
        sfreq=TARGET_SFREQ,
        epoch_seconds=EPOCH_SECONDS,
        l_freq=L_FREQ,
        h_freq=H_FREQ,
        reject_peak_to_peak_uv=REJECT_UV,
        brainvision_unit="auto",
        expected_events=60,
        min_epochs_per_class=15,
    )
    target = load_eegmat(args.target_root)
    source_x = unit_rms_epochs(source.X)
    target_x = unit_rms_epochs(target.X)

    source_power, band_names = log_relative_bandpower(source_x, source.sfreq, BANDS_30)
    target_power, _ = log_relative_bandpower(target_x, target.sfreq, BANDS_30)
    source_power = source_power.reshape(len(source_power), -1)
    target_power = target_power.reshape(len(target_power), -1)
    band_c, band_inner = _tune_bandpower(source_power, source.y, source.groups, args.seed)

    riemann_c, riemann_inner = _tune_riemannian(source_x, source.y, source.groups)
    covariance = Covariances(estimator="oas")
    source_cov = covariance.fit_transform(source_x)
    target_cov = covariance.transform(target_x)
    tangent = TangentSpace(metric="riemann")
    source_tangent = tangent.fit_transform(source_cov)
    target_tangent = tangent.transform(target_cov)

    source_power_coral = coral_align_source_to_target(source_power, target_power)
    source_tangent_coral = coral_align_source_to_target(source_tangent, target_tangent)

    prediction_tables = [
        _predict_features("Bandpower | source-only", source_power, source.y, target_power, target, band_c, args.seed),
        _predict_features("Bandpower | CORAL", source_power_coral, source.y, target_power, target, band_c, args.seed),
        _predict_features("Riemannian | source-only", source_tangent, source.y, target_tangent, target, riemann_c, args.seed),
        _predict_features("Riemannian | CORAL", source_tangent_coral, source.y, target_tangent, target, riemann_c, args.seed),
    ]
    predictions = pd.concat(prediction_tables, ignore_index=True)
    per_subject, summary = _metrics(predictions, args.seed)
    tests = _statistical_tests(per_subject, MODEL_ORDER)
    class_metrics = _class_metrics(predictions, args.seed)
    alignment = pd.DataFrame(
        _alignment_rows("Bandpower", source_power, source_power_coral, target_power, source, target, args.seed)
        + _alignment_rows("Riemannian", source_tangent, source_tangent_coral, target_tangent, source, target, args.seed)
    )

    predictions.to_csv(output / "predictions.csv", index=False)
    per_subject.to_csv(output / "subject_metrics.csv", index=False)
    summary.to_csv(output / "summary_metrics.csv", index=False)
    tests.to_csv(output / "statistical_tests.csv", index=False)
    class_metrics.to_csv(output / "class_metrics.csv", index=False)
    alignment.to_csv(output / "alignment_metrics.csv", index=False)
    pd.DataFrame(
        [
            {
                "source_dataset": "OpenNeuro ds007262 v1.0.6 / NEMAR on007262",
                "target_dataset": "PhysioNet EEGMAT v1.0.0",
                "channels": ",".join(CROSS_DATASET_CHANNELS),
                "n_channels": len(CROSS_DATASET_CHANNELS),
                "sampling_hz": TARGET_SFREQ,
                "epoch_seconds": EPOCH_SECONDS,
                "target_segment_seconds_per_condition": TARGET_SEGMENT_SECONDS,
                "filter_hz": f"{L_FREQ:g}-{H_FREQ:g}",
                "normalisation": "label-free per-epoch RMS",
                "source_subjects": len(np.unique(source.groups)),
                "source_epochs": len(source.y),
                "target_subjects": len(np.unique(target.groups)),
                "target_epochs": len(target.y),
                "bandpower_selected_C": band_c,
                "bandpower_inner_balanced_accuracy": band_inner,
                "riemannian_selected_C": riemann_c,
                "riemannian_inner_balanced_accuracy": riemann_inner,
                "coral_target_information": "unlabeled EEGMAT features only",
                "target_labels": "0=rest,1=serial-subtraction arithmetic",
                "construct_note": "EEGMAT rest/arithmetic is not task-identical to ds007262 easy/difficult arithmetic",
                "bands": ",".join(band_names),
                "seed": args.seed,
            }
        ]
    ).to_csv(output / "analysis_manifest.csv", index=False)
    _confusion_figure(predictions, figures)

    selected = summary[summary["metric"].isin(["balanced_accuracy", "roc_auc", "macro_f1"])]
    print("\nEEGMAT external-validation summary (participant-macro):")
    print(selected.to_string(index=False))
    print("\nClass-specific recall:")
    print(class_metrics.to_string(index=False))
    print("\nAlignment diagnostics:")
    print(alignment.to_string(index=False))
    print(f"\nOutputs: {output}")


if __name__ == "__main__":
    main()
