#!/usr/bin/env python3
"""Strong-source counterexample for marginal domain alignment.

This synthetic diagnostic isolates the label-identifiability issue discussed in
the manuscript. Source and target are sampled from the same balanced Gaussian
mixture, but the target condition labels are reversed. A source classifier can
therefore be highly accurate while target transfer fails, even when CORAL makes
the empirical covariance gap numerically negligible.

The experiment is a mathematical stress test, not biological or robot data.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _matrix_power_psd(matrix: np.ndarray, exponent: float, floor: float = 1e-8) -> np.ndarray:
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2.0)
    values = np.maximum(values, floor)
    return (vectors * (values ** exponent)) @ vectors.T


def coral_align_source_to_target(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Closed-form CORAL transform used only by this self-contained simulation."""
    source_mean = source.mean(axis=0, keepdims=True)
    target_mean = target.mean(axis=0, keepdims=True)
    source_centered = source - source_mean
    target_centered = target - target_mean
    eye = np.eye(source.shape[1])
    source_cov = np.cov(source_centered, rowvar=False) + 1e-6 * eye
    target_cov = np.cov(target_centered, rowvar=False) + 1e-6 * eye
    transform = _matrix_power_psd(source_cov, -0.5) @ _matrix_power_psd(target_cov, 0.5)
    return source_centered @ transform + target_mean


def covariance_gap(source: np.ndarray, target: np.ndarray) -> float:
    source_cov = np.cov(source, rowvar=False)
    target_cov = np.cov(target, rowvar=False)
    denominator = np.linalg.norm(source_cov, "fro") + np.linalg.norm(target_cov, "fro")
    return float(np.linalg.norm(source_cov - target_cov, "fro") / max(denominator, 1e-15))


def balanced_gaussian_mixture(
    rng: np.random.Generator,
    n_samples: int,
    n_features: int,
    separation: float,
    reverse_labels: bool,
) -> tuple[np.ndarray, np.ndarray]:
    if n_samples % 2:
        raise ValueError("n_samples must be even to keep the mixture exactly balanced.")
    labels = np.tile([0, 1], n_samples // 2)
    rng.shuffle(labels)
    signed_label = 2 * labels - 1
    mean_vector = np.zeros(n_features)
    mean_vector[0] = separation
    direction = -signed_label if reverse_labels else signed_label
    features = direction[:, None] * mean_vector + rng.normal(size=(n_samples, n_features))
    return features, labels


def run_simulation(
    seed: int,
    repetitions: int,
    train_samples: int,
    test_samples: int,
    n_features: int,
    separation: float,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | int]] = []
    for repetition in range(repetitions):
        source_train, source_train_y = balanced_gaussian_mixture(
            rng, train_samples, n_features, separation, reverse_labels=False
        )
        source_test, source_test_y = balanced_gaussian_mixture(
            rng, test_samples, n_features, separation, reverse_labels=False
        )
        target_test, target_test_y = balanced_gaussian_mixture(
            rng, test_samples, n_features, separation, reverse_labels=True
        )

        source_model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=2000, random_state=seed + repetition),
        )
        source_model.fit(source_train, source_train_y)
        source_ba = balanced_accuracy_score(source_test_y, source_model.predict(source_test))
        target_ba = balanced_accuracy_score(target_test_y, source_model.predict(target_test))

        aligned_source = coral_align_source_to_target(source_train, target_test)
        aligned_model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=2000, random_state=seed + repetition),
        )
        aligned_model.fit(aligned_source, source_train_y)
        aligned_target_ba = balanced_accuracy_score(
            target_test_y, aligned_model.predict(target_test)
        )

        rows.append(
            {
                "repetition": repetition,
                "source_test_balanced_accuracy": source_ba,
                "target_balanced_accuracy_source_only": target_ba,
                "target_balanced_accuracy_after_coral": aligned_target_ba,
                "covariance_gap_before_coral": covariance_gap(source_train, target_test),
                "covariance_gap_after_coral": covariance_gap(aligned_source, target_test),
            }
        )
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in results.columns:
        if column == "repetition":
            continue
        values = results[column].to_numpy()
        rows.append(
            {
                "metric": column,
                "mean": values.mean(),
                "sd": values.std(ddof=1),
                "q025": np.quantile(values, 0.025),
                "q975": np.quantile(values, 0.975),
                "n_repetitions": len(values),
            }
        )
    return pd.DataFrame(rows)


def make_figure(results: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8))
    accuracy_columns = [
        "source_test_balanced_accuracy",
        "target_balanced_accuracy_source_only",
        "target_balanced_accuracy_after_coral",
    ]
    labels = ["Source\ntest", "Target\nsource-only", "Target\nafter CORAL"]
    axes[0].boxplot([results[c] for c in accuracy_columns], tick_labels=labels, showfliers=False)
    axes[0].axhline(0.5, color="#555555", linestyle="--", linewidth=1)
    axes[0].set_ylabel("Balanced accuracy")
    axes[0].set_title("Strong source rule, reversed target meaning", fontweight="bold")
    axes[0].set_ylim(0, 1)

    gap_columns = ["covariance_gap_before_coral", "covariance_gap_after_coral"]
    axes[1].boxplot(
        [results[c] for c in gap_columns],
        tick_labels=["Before\nCORAL", "After\nCORAL"],
        showfliers=False,
    )
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Normalized covariance gap (log scale)")
    axes[1].set_title("Marginal covariance becomes indistinguishable", fontweight="bold")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#D9D9D9", linewidth=0.6, alpha=0.7)
    fig.suptitle("Synthetic label-swap identifiability counterexample", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "derived")
    parser.add_argument("--figure-root", type=Path, default=Path(__file__).resolve().parents[1] / "figures")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repetitions", type=int, default=100)
    parser.add_argument("--train-samples", type=int, default=1600)
    parser.add_argument("--test-samples", type=int, default=1600)
    parser.add_argument("--features", type=int, default=6)
    parser.add_argument("--separation", type=float, default=1.5)
    args = parser.parse_args()

    args.output_root.mkdir(parents=True, exist_ok=True)
    args.figure_root.mkdir(parents=True, exist_ok=True)
    results = run_simulation(
        seed=args.seed,
        repetitions=args.repetitions,
        train_samples=args.train_samples,
        test_samples=args.test_samples,
        n_features=args.features,
        separation=args.separation,
    )
    summary = summarize(results)
    results.to_csv(args.output_root / "identifiability_counterexample_repetitions.csv", index=False)
    summary.to_csv(args.output_root / "identifiability_counterexample_summary.csv", index=False)
    make_figure(results, args.figure_root / "Figure_S1_Identifiability_Counterexample")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
