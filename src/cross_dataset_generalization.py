"""Leakage-safe external validation from DS007262 to STEW.

This analysis is separate from the locked DS007262 nested-LOSO benchmark. It
harmonises the datasets using six exact shared electrodes (F7, F3, O1, O2,
F4, F8), 1--40 Hz filtering, 128-Hz sampling, two-second windows,
common-average reference, and label-free per-epoch RMS normalisation.

Reported settings:
  * source-only transfer: train DS007262, test STEW once;
  * transductive CORAL: uses STEW features, but never STEW labels; and
  * a separately labelled in-domain STEW nested-LOSO reference.

STEW labels are not used to fit or tune either transfer model. Transfer
hyperparameters are selected by grouped CV on DS007262 and then frozen.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from eeg_modeling import coral_align_source_to_target, riemannian_pipeline
from eeg_pipeline_utils import (
    BANDS,
    CROSS_DATASET_CHANNELS,
    DatasetBundle,
    common_parser,
    default_stew_root,
    holm_adjust,
    load_ds007262,
    load_stew,
    log_relative_bandpower,
    macro_subject_roc,
    matched_rank_biserial,
    prediction_frame,
    safe_wilcoxon,
    save_figure,
    set_publication_style,
    subject_metrics,
    summarise_predictions,
    unit_rms_epochs,
)


C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
MODEL_ORDER = (
    "Bandpower | source-only",
    "Bandpower | CORAL",
    "Bandpower | STEW LOSO",
    "Riemannian | source-only",
    "Riemannian | CORAL",
    "Riemannian | STEW LOSO",
)


def _group_cv(groups: np.ndarray) -> GroupKFold:
    n_splits = min(5, len(np.unique(groups)))
    if n_splits < 2:
        raise ValueError("At least two participants are required for grouped CV.")
    return GroupKFold(n_splits=n_splits)


def _linear_classifier(C: float, seed: int) -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=C,
                    class_weight="balanced",
                    max_iter=5000,
                    solver="lbfgs",
                    random_state=seed,
                ),
            ),
        ]
    )


def _tune_bandpower(
    features: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    seed: int,
) -> tuple[float, float]:
    search = GridSearchCV(
        _linear_classifier(1.0, seed),
        param_grid={"classifier__C": list(C_GRID)},
        scoring="balanced_accuracy",
        cv=_group_cv(groups),
        n_jobs=-1,
        refit=True,
    )
    search.fit(features, y, groups=groups)
    return float(search.best_params_["classifier__C"]), float(search.best_score_)


def _tune_riemannian(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
) -> tuple[float, float]:
    search = GridSearchCV(
        riemannian_pipeline(),
        param_grid={"classifier__C": list(C_GRID)},
        scoring="balanced_accuracy",
        cv=_group_cv(groups),
        n_jobs=-1,
        refit=True,
    )
    search.fit(X, y, groups=groups)
    return float(search.best_params_["classifier__C"]), float(search.best_score_)


def _predict_features(
    model_name: str,
    train_features: np.ndarray,
    train_y: np.ndarray,
    test_features: np.ndarray,
    target: DatasetBundle,
    C: float,
    seed: int,
) -> pd.DataFrame:
    classifier = _linear_classifier(C, seed)
    classifier.fit(train_features, train_y)
    return prediction_frame(
        model=model_name,
        bundle=target,
        y_pred=classifier.predict(test_features),
        y_score=classifier.predict_proba(test_features)[:, 1],
    )


def _stew_loso_bandpower(
    features: np.ndarray,
    target: DatasetBundle,
    seed: int,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    predictions = np.empty(len(target.y), dtype=int)
    scores = np.empty(len(target.y), dtype=float)
    tuning: list[dict[str, object]] = []
    outer = LeaveOneGroupOut()
    for fold, (train, test) in enumerate(
        outer.split(features, target.y, target.groups)
    ):
        search = GridSearchCV(
            _linear_classifier(1.0, seed + fold),
            param_grid={"classifier__C": list(C_GRID)},
            scoring="balanced_accuracy",
            cv=_group_cv(target.groups[train]),
            n_jobs=-1,
            refit=True,
        )
        search.fit(features[train], target.y[train], groups=target.groups[train])
        predictions[test] = search.predict(features[test])
        scores[test] = search.predict_proba(features[test])[:, 1]
        tuning.append(
            {
                "analysis": "STEW nested LOSO",
                "feature_family": "Bandpower",
                "fold": fold,
                "test_subject": str(np.unique(target.groups[test])[0]),
                "selected_C": float(search.best_params_["classifier__C"]),
                "inner_balanced_accuracy": float(search.best_score_),
            }
        )
    return (
        prediction_frame(
            model="Bandpower | STEW LOSO",
            bundle=target,
            y_pred=predictions,
            y_score=scores,
        ),
        tuning,
    )


def _stew_loso_riemannian(
    X: np.ndarray,
    target: DatasetBundle,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    predictions = np.empty(len(target.y), dtype=int)
    scores = np.empty(len(target.y), dtype=float)
    tuning: list[dict[str, object]] = []
    outer = LeaveOneGroupOut()
    for fold, (train, test) in enumerate(outer.split(X, target.y, target.groups)):
        search = GridSearchCV(
            riemannian_pipeline(),
            param_grid={"classifier__C": list(C_GRID)},
            scoring="balanced_accuracy",
            cv=_group_cv(target.groups[train]),
            n_jobs=-1,
            refit=True,
        )
        search.fit(X[train], target.y[train], groups=target.groups[train])
        predictions[test] = search.predict(X[test])
        scores[test] = search.predict_proba(X[test])[:, 1]
        tuning.append(
            {
                "analysis": "STEW nested LOSO",
                "feature_family": "Riemannian",
                "fold": fold,
                "test_subject": str(np.unique(target.groups[test])[0]),
                "selected_C": float(search.best_params_["classifier__C"]),
                "inner_balanced_accuracy": float(search.best_score_),
            }
        )
    return (
        prediction_frame(
            model="Riemannian | STEW LOSO",
            bundle=target,
            y_pred=predictions,
            y_score=scores,
        ),
        tuning,
    )


def _metrics(predictions: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_subject = []
    summaries = []
    for model, frame in predictions.groupby("model", sort=False):
        subject = subject_metrics(frame)
        subject.insert(0, "model", model)
        per_subject.append(subject)
        summary = summarise_predictions(frame, seed=seed)
        summary.insert(0, "model", model)
        summaries.append(summary)
    return pd.concat(per_subject, ignore_index=True), pd.concat(summaries, ignore_index=True)


def _statistical_tests(
    per_subject: pd.DataFrame,
    model_order: tuple[str, ...],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for model in model_order:
        values = per_subject.loc[
            per_subject["model"] == model, "balanced_accuracy"
        ].to_numpy(float)
        statistic, p_value = safe_wilcoxon(values, np.full(len(values), 0.5))
        rows.append(
            {
                "contrast": f"{model} vs chance",
                "metric": "balanced_accuracy",
                "n_subjects": len(values),
                "estimate_a": float(np.mean(values)),
                "estimate_b": 0.5,
                "wilcoxon_statistic": statistic,
                "p_raw": p_value,
                "rank_biserial": matched_rank_biserial(values, np.full(len(values), 0.5)),
            }
        )
    for family in ("Bandpower", "Riemannian"):
        source = per_subject.loc[
            per_subject["model"] == f"{family} | source-only",
            ["subject", "balanced_accuracy"],
        ].rename(columns={"balanced_accuracy": "source"})
        coral = per_subject.loc[
            per_subject["model"] == f"{family} | CORAL",
            ["subject", "balanced_accuracy"],
        ].rename(columns={"balanced_accuracy": "coral"})
        paired = source.merge(coral, on="subject", validate="one_to_one")
        statistic, p_value = safe_wilcoxon(paired["coral"], paired["source"])
        rows.append(
            {
                "contrast": f"{family}: CORAL vs source-only",
                "metric": "balanced_accuracy",
                "n_subjects": len(paired),
                "estimate_a": float(paired["coral"].mean()),
                "estimate_b": float(paired["source"].mean()),
                "wilcoxon_statistic": statistic,
                "p_raw": p_value,
                "rank_biserial": matched_rank_biserial(paired["coral"], paired["source"]),
            }
        )
    result = pd.DataFrame(rows)
    result["p_holm"] = holm_adjust(result["p_raw"])
    return result


def _performance_figure(
    per_subject: pd.DataFrame,
    output: Path,
    seed: int,
    model_order: tuple[str, ...],
) -> None:
    set_publication_style()
    colors = {
        "source-only": "#4C78A8",
        "CORAL": "#F58518",
        "STEW LOSO": "#54A24B",
    }
    fig, ax = plt.subplots(figsize=(8.2, 4.2), constrained_layout=True)
    rng = np.random.default_rng(seed)
    positions = np.arange(len(model_order))
    for position, model in zip(positions, model_order):
        values = per_subject.loc[
            per_subject["model"] == model, "balanced_accuracy"
        ].to_numpy(float)
        setting = model.split(" | ", 1)[1]
        box = ax.boxplot(
            values,
            positions=[position],
            widths=0.55,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "black", "linewidth": 1.2},
        )
        box["boxes"][0].set(
            facecolor=colors[setting], alpha=0.55, edgecolor=colors[setting]
        )
        for item in box["whiskers"] + box["caps"]:
            item.set(color=colors[setting])
        jitter = rng.normal(0.0, 0.055, size=len(values))
        ax.scatter(
            position + jitter,
            values,
            s=15,
            color=colors[setting],
            alpha=0.7,
            zorder=3,
        )
    ax.axhline(0.5, color="0.35", ls=":", lw=1.2, label="Chance")
    split = len(model_order) // 2
    ax.axvline(split - 0.5, color="0.82", lw=1.0)
    ax.set_xticks(
        positions,
        [model.split(" | ", 1)[1].replace("STEW ", "STEW\n") for model in model_order],
    )
    ax.text((split - 1) / 2, 1.035, "Bandpower", ha="center", transform=ax.get_xaxis_transform())
    ax.text(split + (split - 1) / 2, 1.035, "Riemannian", ha="center", transform=ax.get_xaxis_transform())
    ax.set(
        ylabel="Participant balanced accuracy",
        xlabel="Validation setting",
        ylim=(0.0, 1.02),
        title="External workload validation on STEW",
    )
    ax.legend(frameon=False, loc="lower right")
    save_figure(fig, output / "Figure_STEW_external_validation", pdf=True)


def _heatmap_figure(
    per_subject: pd.DataFrame,
    output: Path,
    model_order: tuple[str, ...],
) -> None:
    set_publication_style()
    matrix = per_subject.pivot(
        index="subject", columns="model", values="balanced_accuracy"
    ).reindex(columns=model_order)
    fig_height = max(4.0, 0.22 * len(matrix) + 1.8)
    fig, ax = plt.subplots(figsize=(8.8, fig_height), constrained_layout=True)
    image = ax.imshow(
        matrix.to_numpy(), aspect="auto", cmap="RdYlBu", vmin=0.0, vmax=1.0
    )
    ax.set_xticks(
        np.arange(len(model_order)),
        [model.replace(" | ", "\n") for model in model_order],
        rotation=25,
        ha="right",
    )
    ax.set_yticks(np.arange(len(matrix)), matrix.index)
    ax.set(
        xlabel="Model and validation setting",
        ylabel="STEW participant",
        title="Participant-level STEW balanced accuracy",
    )
    fig.colorbar(image, ax=ax, label="Balanced accuracy", fraction=0.025)
    save_figure(fig, output / "Figure_STEW_subject_heatmap", pdf=True)


def _roc_figure(
    predictions: pd.DataFrame,
    output: Path,
    include_loso: bool,
) -> None:
    set_publication_style()
    fig, axes = plt.subplots(
        1, 2, figsize=(7.7, 3.5), constrained_layout=True, sharex=True, sharey=True
    )
    settings = [("source-only", "#4C78A8"), ("CORAL", "#F58518")]
    if include_loso:
        settings.append(("STEW LOSO", "#54A24B"))
    for ax, family in zip(axes, ("Bandpower", "Riemannian")):
        for setting, color in settings:
            model = f"{family} | {setting}"
            frame = predictions[predictions["model"] == model]
            fpr, tpr, auc_value = macro_subject_roc(frame)
            ax.plot(
                fpr,
                tpr,
                color=color,
                lw=1.8,
                label=f"{setting}: AUC {auc_value:.3f}",
            )
        ax.plot([0, 1], [0, 1], color="0.5", ls=":")
        ax.set(
            title=family,
            xlabel="False-positive rate",
            xlim=(0, 1),
            ylim=(0, 1.02),
        )
        ax.legend(frameon=False, fontsize=7, loc="lower right")
    axes[0].set_ylabel("True-positive rate")
    fig.suptitle("Macro-participant ROC on STEW")
    save_figure(fig, output / "Figure_STEW_ROC", pdf=True)


def _confusion_figure(
    predictions: pd.DataFrame,
    output: Path,
    model_order: tuple[str, ...],
) -> None:
    set_publication_style()
    rows = 2
    columns = len(model_order) // rows
    fig, axes = plt.subplots(
        rows, columns, figsize=(2.7 * columns, 5.2), constrained_layout=True
    )
    axes_array = np.asarray(axes).reshape(rows, columns)
    image = None
    for ax, model in zip(axes_array.ravel(), model_order):
        frame = predictions[predictions["model"] == model]
        matrix = confusion_matrix(
            frame["y_true"], frame["y_pred"], labels=[0, 1]
        )
        proportion = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        image = ax.imshow(proportion, cmap="Blues", vmin=0.0, vmax=1.0)
        for row in range(2):
            for col in range(2):
                ax.text(
                    col,
                    row,
                    f"{proportion[row, col]:.2f}",
                    ha="center",
                    va="center",
                    color="white" if proportion[row, col] > 0.55 else "black",
                )
        ax.set_xticks([0, 1], ["Low", "High"])
        ax.set_yticks([0, 1], ["Low", "High"])
        ax.set_title(model.replace(" | ", "\n"), fontsize=8)
    axes_array[-1, columns // 2].set_xlabel("Predicted workload")
    for ax in axes_array[:, 0]:
        ax.set_ylabel("True workload")
    if image is not None:
        fig.colorbar(image, ax=axes_array, label="Row proportion", fraction=0.02)
    fig.suptitle("STEW confusion matrices")
    save_figure(fig, output / "Figure_STEW_confusion_matrices", pdf=True)


def _domain_shift_figure(
    source_features: np.ndarray,
    source_coral: np.ndarray,
    target_features: np.ndarray,
    output: Path,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    sample_n = min(1000, len(source_features), len(target_features))
    source_idx = rng.choice(len(source_features), sample_n, replace=False)
    target_idx = rng.choice(len(target_features), sample_n, replace=False)
    stacked = np.vstack(
        [source_features[source_idx], source_coral[source_idx], target_features[target_idx]]
    )
    embedding = PCA(n_components=2, random_state=seed).fit_transform(
        StandardScaler().fit_transform(stacked)
    )
    source_2d = embedding[:sample_n]
    coral_2d = embedding[sample_n : 2 * sample_n]
    target_2d = embedding[2 * sample_n :]
    set_publication_style()
    fig, axes = plt.subplots(
        1, 2, figsize=(7.6, 3.5), constrained_layout=True, sharex=True, sharey=True
    )
    axes[0].scatter(
        source_2d[:, 0], source_2d[:, 1], s=7, alpha=0.3, label="DS007262"
    )
    axes[0].scatter(
        target_2d[:, 0], target_2d[:, 1], s=7, alpha=0.3, label="STEW"
    )
    axes[0].set_title("Before CORAL")
    axes[1].scatter(
        coral_2d[:, 0],
        coral_2d[:, 1],
        s=7,
        alpha=0.3,
        label="DS007262 adapted",
    )
    axes[1].scatter(
        target_2d[:, 0], target_2d[:, 1], s=7, alpha=0.3, label="STEW"
    )
    axes[1].set_title("After CORAL")
    for ax in axes:
        ax.set(xlabel="Common PCA 1", ylabel="Common PCA 2")
        ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Riemannian tangent-space domain shift (labels unused)")
    save_figure(fig, output / "Figure_STEW_domain_shift", pdf=True)


def main() -> None:
    parser = common_parser(__doc__)
    parser.add_argument("--stew-root", type=Path, default=default_stew_root())
    parser.add_argument(
        "--skip-stew-loso",
        action="store_true",
        help="Skip the slower in-domain STEW nested-LOSO reference.",
    )
    args = parser.parse_args()
    output = args.output_root / "stew_external_validation"
    figures = output / "figures"
    output.mkdir(parents=True, exist_ok=True)

    # Separate harmonised branch; the locked 11-channel/250-Hz primary
    # DS007262 benchmark remains unchanged.
    source = load_ds007262(
        args.data_root,
        output_root=args.output_root,
        refresh_cache=args.refresh_cache,
        channels=CROSS_DATASET_CHANNELS,
        sfreq=128.0,
        epoch_seconds=args.epoch_seconds,
        l_freq=args.l_freq,
        h_freq=args.h_freq,
        reject_peak_to_peak_uv=args.reject_uv,
        brainvision_unit=args.brainvision_unit,
        expected_events=args.expected_events,
        min_epochs_per_class=args.min_epochs_per_class,
    )
    target = load_stew(
        args.stew_root,
        channels=CROSS_DATASET_CHANNELS,
        epoch_seconds=args.epoch_seconds,
        step_seconds=args.epoch_seconds,
    )
    source_X = unit_rms_epochs(source.X)
    target_X = unit_rms_epochs(target.X)

    source_power, band_names = log_relative_bandpower(source_X, source.sfreq, BANDS)
    target_power, _ = log_relative_bandpower(target_X, target.sfreq, BANDS)
    source_power = source_power.reshape(len(source_power), -1)
    target_power = target_power.reshape(len(target_power), -1)
    band_C, band_inner = _tune_bandpower(
        source_power, source.y, source.groups, args.seed
    )

    riemann_C, riemann_inner = _tune_riemannian(
        source_X, source.y, source.groups
    )
    covariance = Covariances(estimator="oas")
    source_cov = covariance.fit_transform(source_X)
    target_cov = covariance.transform(target_X)
    tangent = TangentSpace(metric="riemann")
    source_tangent = tangent.fit_transform(source_cov)
    target_tangent = tangent.transform(target_cov)

    # CORAL uses target features without labels. Only labeled source features
    # are moved; target features remain fixed for the final evaluation.
    source_power_coral = coral_align_source_to_target(source_power, target_power)
    source_tangent_coral = coral_align_source_to_target(
        source_tangent, target_tangent
    )

    prediction_tables = [
        _predict_features(
            "Bandpower | source-only",
            source_power,
            source.y,
            target_power,
            target,
            band_C,
            args.seed,
        ),
        _predict_features(
            "Bandpower | CORAL",
            source_power_coral,
            source.y,
            target_power,
            target,
            band_C,
            args.seed,
        ),
        _predict_features(
            "Riemannian | source-only",
            source_tangent,
            source.y,
            target_tangent,
            target,
            riemann_C,
            args.seed,
        ),
        _predict_features(
            "Riemannian | CORAL",
            source_tangent_coral,
            source.y,
            target_tangent,
            target,
            riemann_C,
            args.seed,
        ),
    ]
    tuning_rows: list[dict[str, object]] = [
        {
            "analysis": "DS007262 grouped CV (STEW labels unused)",
            "feature_family": "Bandpower",
            "fold": "all-source",
            "test_subject": "not_applicable",
            "selected_C": band_C,
            "inner_balanced_accuracy": band_inner,
        },
        {
            "analysis": "DS007262 grouped CV (STEW labels unused)",
            "feature_family": "Riemannian",
            "fold": "all-source",
            "test_subject": "not_applicable",
            "selected_C": riemann_C,
            "inner_balanced_accuracy": riemann_inner,
        },
    ]

    if not args.skip_stew_loso:
        band_loso, band_tuning = _stew_loso_bandpower(
            target_power, target, args.seed
        )
        riemann_loso, riemann_tuning = _stew_loso_riemannian(target_X, target)
        prediction_tables.extend([band_loso, riemann_loso])
        tuning_rows.extend(band_tuning + riemann_tuning)

    predictions = pd.concat(prediction_tables, ignore_index=True)
    model_order = tuple(
        model for model in MODEL_ORDER if model in set(predictions["model"])
    )
    per_subject, summary = _metrics(predictions, args.seed)
    tests = _statistical_tests(per_subject, model_order)
    tuning = pd.DataFrame(tuning_rows)

    predictions.to_csv(output / "predictions.csv", index=False)
    per_subject.to_csv(output / "subject_metrics.csv", index=False)
    summary.to_csv(output / "summary_metrics.csv", index=False)
    tests.to_csv(output / "statistical_tests.csv", index=False)
    tuning.to_csv(output / "hyperparameter_selection.csv", index=False)
    pd.DataFrame(
        [
            {
                "source_dataset": "DS007262",
                "target_dataset": "STEW",
                "channels": ",".join(CROSS_DATASET_CHANNELS),
                "n_channels": len(CROSS_DATASET_CHANNELS),
                "sampling_hz": 128.0,
                "epoch_seconds": args.epoch_seconds,
                "filter_hz": f"{args.l_freq:g}-{args.h_freq:g}",
                "normalisation": "label-free per-epoch RMS",
                "source_subjects": len(np.unique(source.groups)),
                "source_epochs": len(source.y),
                "target_subjects": len(np.unique(target.groups)),
                "target_epochs": len(target.y),
                "transfer_tuning": "DS007262 grouped CV only",
                "coral_target_information": "unlabeled STEW features only",
                "construct_note": (
                    "STEW low/rest is not task-identical to DS007262 easy arithmetic"
                ),
                "bands": ",".join(band_names),
            }
        ]
    ).to_csv(output / "analysis_manifest.csv", index=False)

    _performance_figure(per_subject, figures, args.seed, model_order)
    _heatmap_figure(per_subject, figures, model_order)
    _roc_figure(predictions, figures, include_loso=not args.skip_stew_loso)
    _confusion_figure(predictions, figures, model_order)
    _domain_shift_figure(
        source_tangent,
        source_tangent_coral,
        target_tangent,
        figures,
        args.seed,
    )

    print("\nSTEW external-validation summary (participant-macro):")
    selected = summary[summary["metric"].isin(["balanced_accuracy", "roc_auc"])]
    print(selected.to_string(index=False))
    print(f"\nPredictions: {output / 'predictions.csv'}")
    print(f"Figures:     {figures}")
    print("\nInterpretation: source-only is the true zero-shot external test; CORAL is")
    print("transductive because it uses unlabeled STEW features; STEW LOSO is an")
    print("in-domain reference and must not be presented as external transfer.")


if __name__ == "__main__":
    main()
