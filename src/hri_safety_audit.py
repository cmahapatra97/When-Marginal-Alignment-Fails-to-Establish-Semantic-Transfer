#!/usr/bin/env python3
"""Derive the HRI safety audit and publication figures from saved predictions.

This script does not retrain a model. It takes the immutable prediction table
from the corrected ds007262 -> EEGMAT run and computes robot-facing error
rates, cost-sensitive intervention risk, and confidence-based abstention.
All bootstrap resampling is at the participant level.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix


MODEL_ORDER = [
    "Bandpower | source-only",
    "Bandpower | CORAL",
    "Riemannian | source-only",
    "Riemannian | CORAL",
]
MODEL_LABELS = {
    "Bandpower | source-only": "Bandpower\nsource-only",
    "Bandpower | CORAL": "Bandpower\nCORAL",
    "Riemannian | source-only": "Riemannian\nsource-only",
    "Riemannian | CORAL": "Riemannian\nCORAL",
}
COLORS = {
    "Bandpower | source-only": "#0072B2",
    "Bandpower | CORAL": "#56B4E9",
    "Riemannian | source-only": "#D55E00",
    "Riemannian | CORAL": "#E69F00",
}
MARKERS = {
    "Bandpower | source-only": "o",
    "Bandpower | CORAL": "s",
    "Riemannian | source-only": "^",
    "Riemannian | CORAL": "D",
}


def participant_bootstrap(values: np.ndarray, rng: np.random.Generator, n_boot: int) -> tuple[float, float]:
    """Return a percentile 95% CI for a participant-level vector."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return np.nan, np.nan
    draws = rng.choice(values, size=(n_boot, values.size), replace=True).mean(axis=1)
    return tuple(np.quantile(draws, [0.025, 0.975]))


def validate_predictions(pred: pd.DataFrame) -> None:
    expected = {"model", "subject", "row_id", "trial_type", "y_true", "y_pred", "y_score"}
    missing = expected.difference(pred.columns)
    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")
    if set(pred["model"].unique()) != set(MODEL_ORDER):
        raise ValueError("Prediction table does not contain the four prespecified models.")
    for model, frame in pred.groupby("model"):
        if frame["subject"].nunique() != 36 or len(frame) != 2160:
            raise ValueError(f"Unexpected sample structure for {model}: {frame.shape}")
        if frame["y_true"].value_counts().to_dict() != {0: 1080, 1: 1080}:
            raise ValueError(f"Unexpected class counts for {model}")
        if not frame["y_score"].between(0, 1).all():
            raise ValueError(f"Scores outside [0, 1] for {model}")


def compute_action_metrics(pred: pd.DataFrame, seed: int, n_boot: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute false-intervention, missed-intervention, and cost-sensitive risk."""
    rng = np.random.default_rng(seed)
    participant_rows: list[dict] = []
    for model in MODEL_ORDER:
        frame = pred[pred["model"] == model]
        for subject, sf in frame.groupby("subject", sort=True):
            low = sf[sf["y_true"] == 0]
            high = sf[sf["y_true"] == 1]
            participant_rows.append(
                {
                    "model": model,
                    "subject": subject,
                    "false_intervention_rate": float((low["y_pred"] == 1).mean()),
                    "missed_intervention_rate": float((high["y_pred"] == 0).mean()),
                    "brier_score": float(np.mean((sf["y_score"] - sf["y_true"]) ** 2)),
                }
            )
    participants = pd.DataFrame(participant_rows)

    summary_rows: list[dict] = []
    lambdas = [0.25, 0.5, 1.0, 2.0, 5.0, 10.0]
    for model in MODEL_ORDER:
        mf = participants[participants["model"] == model].copy()
        metric_specs = [
            ("false_intervention_rate", mf["false_intervention_rate"].to_numpy()),
            ("missed_intervention_rate", mf["missed_intervention_rate"].to_numpy()),
            ("brier_score", mf["brier_score"].to_numpy()),
        ]
        for metric, values in metric_specs:
            lo, hi = participant_bootstrap(values, rng, n_boot)
            summary_rows.append(
                {
                    "model": model,
                    "metric": metric,
                    "lambda_missed_to_unnecessary": np.nan,
                    "mean": values.mean(),
                    "ci95_low": lo,
                    "ci95_high": hi,
                    "n_subjects": values.size,
                }
            )
        for lam in lambdas:
            values = (
                mf["false_intervention_rate"].to_numpy()
                + lam * mf["missed_intervention_rate"].to_numpy()
            ) / (1.0 + lam)
            lo, hi = participant_bootstrap(values, rng, n_boot)
            summary_rows.append(
                {
                    "model": model,
                    "metric": "cost_sensitive_action_risk",
                    "lambda_missed_to_unnecessary": lam,
                    "mean": values.mean(),
                    "ci95_low": lo,
                    "ci95_high": hi,
                    "n_subjects": values.size,
                }
            )
    return participants, pd.DataFrame(summary_rows)


def compute_selective_metrics(pred: pd.DataFrame, seed: int, n_boot: int) -> pd.DataFrame:
    """Evaluate abstention based on distance of the score from 0.5."""
    rng = np.random.default_rng(seed + 1)
    thresholds = np.round(np.arange(0.0, 0.251, 0.025), 3)
    rows: list[dict] = []
    for model in MODEL_ORDER:
        mf = pred[pred["model"] == model]
        for threshold in thresholds:
            kept = mf[np.abs(mf["y_score"] - 0.5) >= threshold]
            coverage = len(kept) / len(mf)
            pooled_ba = (
                balanced_accuracy_score(kept["y_true"], kept["y_pred"])
                if kept["y_true"].nunique() == 2
                else np.nan
            )
            subject_bas: list[float] = []
            subject_coverages: list[float] = []
            for subject, sf in mf.groupby("subject", sort=True):
                sk = sf[np.abs(sf["y_score"] - 0.5) >= threshold]
                subject_coverages.append(len(sk) / len(sf))
                if sk["y_true"].nunique() == 2:
                    subject_bas.append(balanced_accuracy_score(sk["y_true"], sk["y_pred"]))
            lo, hi = participant_bootstrap(np.asarray(subject_bas), rng, n_boot)
            rows.append(
                {
                    "model": model,
                    "confidence_threshold": threshold,
                    "pooled_coverage": coverage,
                    "participant_mean_coverage": np.mean(subject_coverages),
                    "pooled_selective_balanced_accuracy": pooled_ba,
                    "participant_macro_selective_balanced_accuracy": (
                        np.mean(subject_bas) if subject_bas else np.nan
                    ),
                    "ci95_low": lo,
                    "ci95_high": hi,
                    "n_evaluable_subjects": len(subject_bas),
                    "retained_windows": len(kept),
                }
            )
    return pd.DataFrame(rows)


def style_axes(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)


def save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figure_workflow(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(13.8, 6.4))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, body: str, color: str) -> None:
        patch = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
            linewidth=1.4, edgecolor="#333333", facecolor=color
        )
        ax.add_patch(patch)
        ax.text(x + 0.18, y + h - 0.25, title, fontsize=10.7, fontweight="bold", va="top")
        ax.text(x + 0.18, y + h - 0.72, body, fontsize=8.7, va="top", linespacing=1.12)

    def arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#555555"))

    box(0.25, 4.45, 2.05, 1.55, "Source", "ds007262, n = 18\nEasy versus difficult\narithmetic", "#DCEAF7")
    box(0.25, 2.35, 2.05, 1.55, "Target", "EEGMAT, n = 36\nRest versus serial\nsubtraction", "#FDE7CE")
    box(2.85, 3.45, 2.05, 1.55, "Common observation", "Six exact channels\n1–30 Hz, 128 Hz\n2-s windows", "#EAEAEA")
    box(5.45, 3.45, 2.05, 1.55, "Representations", "Bandpower or\nRiemannian tangent\nspace; ± CORAL", "#E3F1DF")

    box(8.05, 4.90, 2.25, 1.30, "Layer 1: marginal", "Covariance, MMD,\ndomain probe", "#FFF1C7")
    box(8.05, 3.20, 2.25, 1.30, "Layer 2: semantic", "Label CKA and\nclass geometry", "#FFE2B7")
    box(8.05, 1.50, 2.25, 1.30, "Layer 3: functional", "Participant utility and\ncondition recall", "#FFD4A3")
    box(11.05, 3.05, 2.60, 1.75, "HRI deployment gate", "Action-specific errors\nHazard thresholds\nValidated fallback", "#F7D9D9")
    box(10.90, 0.40, 2.90, 1.35, "Failure at any layer", "Remain in shadow mode;\ncollect target evidence", "#E8E8E8")

    arrow(2.33, 5.20, 2.82, 4.45)
    arrow(2.33, 3.15, 2.82, 4.00)
    arrow(4.93, 4.23, 5.42, 4.23)
    arrow(7.53, 4.30, 8.02, 5.55)
    arrow(9.18, 4.87, 9.18, 4.53)
    arrow(9.18, 3.17, 9.18, 2.83)
    arrow(10.33, 2.15, 11.02, 3.50)
    arrow(9.20, 1.47, 11.30, 1.06)

    ax.text(0.25, 6.58, "Three-layer semantic-transfer audit before EEG can alter robot behavior", fontsize=15, fontweight="bold")
    ax.text(0.25, 0.10, "Target labels are reserved for evaluation; the offline action mapping is a safety stress test, not a robot trial.", fontsize=9.5, color="#444444")
    save_figure(fig, out_dir, "Figure_1_Study_Workflow")


def figure_alignment(alignment: pd.DataFrame, out_dir: Path) -> None:
    specs = [
        ("normalized_covariance_gap", "Normalized covariance gap"),
        ("rbf_mmd", "RBF maximum mean discrepancy"),
        ("domain_probe_symmetrized_balanced_accuracy", "Symmetrized domain-probe BA"),
        ("source_label_cka", "Source label CKA"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.2))
    x = np.array([0, 1])
    for ax, (metric, title) in zip(axes.flat, specs):
        for family, color, marker, xoff in [("Bandpower", "#0072B2", "o", -17), ("Riemannian", "#D55E00", "s", 17)]:
            vals = []
            for setting in ["before CORAL", "after CORAL"]:
                row = alignment[(alignment["feature_family"] == family) & (alignment["setting"] == setting) & (alignment["metric"] == metric)]
                vals.append(float(row["value"].iloc[0]))
            ax.plot(x, vals, marker=marker, markersize=7, linewidth=2.2, color=color, label=family)
            for xi, val in zip(x, vals):
                label = f"{val:.1e}" if abs(val) < 0.001 else f"{val:.3f}"
                ax.annotate(label, (xi, val), xytext=(xoff, 7), textcoords="offset points", ha="center", fontsize=8)
        ax.set_xticks(x, ["Before", "After"])
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.axhline(0, color="#777777", linewidth=0.7, linestyle="--")
        style_axes(ax)
    axes[0, 0].legend(frameon=False, loc="upper right")
    fig.suptitle("CORAL removes marginal discrepancy without preserving source label geometry", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_figure(fig, out_dir, "Figure_2_Alignment_Audit")


def figure_confusions(pred: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 8.0))
    vmax = 1080
    for ax, model in zip(axes.flat, MODEL_ORDER):
        mf = pred[pred["model"] == model]
        cm = confusion_matrix(mf["y_true"], mf["y_pred"], labels=[0, 1])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=vmax)
        row_pct = cm / cm.sum(axis=1, keepdims=True)
        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > vmax * 0.58 else "black"
                ax.text(j, i, f"{cm[i, j]:,}\n{row_pct[i, j] * 100:.1f}%", ha="center", va="center", fontsize=11, color=color)
        ax.set_xticks([0, 1], ["Rest", "Arithmetic"])
        ax.set_yticks([0, 1], ["Rest", "Arithmetic"])
        ax.set_title(MODEL_LABELS[model].replace("\n", " "), fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Predicted target condition")
        ax.set_ylabel("True EEGMAT condition")
    fig.suptitle("Corrected exact-channel transfer does not discriminate target conditions", fontsize=14, fontweight="bold")
    fig.subplots_adjust(top=0.9, wspace=0.28, hspace=0.34, right=0.98)
    save_figure(fig, out_dir, "Figure_3_Confusion_Matrices")


def figure_hri(action: pd.DataFrame, selective: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.8))

    ax = axes[0]
    short_labels = {
        "Bandpower | source-only": "BP-S",
        "Bandpower | CORAL": "BP-C",
        "Riemannian | source-only": "R-S",
        "Riemannian | CORAL": "R-C",
    }
    annotation_offsets = {
        "Bandpower | source-only": (6, 7),
        "Bandpower | CORAL": (-35, 8),
        "Riemannian | source-only": (-25, 8),
        "Riemannian | CORAL": (6, -15),
    }
    for model in MODEL_ORDER:
        fpr = action[(action["model"] == model) & (action["metric"] == "false_intervention_rate")]["mean"].iloc[0]
        fnr = action[(action["model"] == model) & (action["metric"] == "missed_intervention_rate")]["mean"].iloc[0]
        ax.scatter(fpr, fnr, s=75, color=COLORS[model], marker=MARKERS[model], edgecolor="black", linewidth=0.5, label=MODEL_LABELS[model].replace("\n", " "))
        ax.annotate(short_labels[model], (fpr, fnr), xytext=annotation_offsets[model], textcoords="offset points", fontsize=8.5, fontweight="bold")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("Unnecessary assistance rate\n(target rest)")
    ax.set_ylabel("Missed assistance rate\n(target arithmetic)")
    ax.set_title("A  Robot-action error trade-off", loc="left", fontweight="bold", fontsize=11)
    ax.plot([0, 1], [1, 0], linestyle=":", color="#999999", linewidth=1)
    style_axes(ax)

    ax = axes[1]
    risk = action[action["metric"] == "cost_sensitive_action_risk"]
    for model in MODEL_ORDER:
        mf = risk[risk["model"] == model].sort_values("lambda_missed_to_unnecessary")
        ax.plot(mf["lambda_missed_to_unnecessary"], mf["mean"], marker=MARKERS[model], color=COLORS[model], linewidth=2, label=MODEL_LABELS[model].replace("\n", " "))
    ax.set_xscale("log")
    ax.set_xticks([0.25, 0.5, 1, 2, 5, 10], ["0.25", "0.5", "1", "2", "5", "10"])
    ax.set_xlabel("Relative cost of missed assistance (λ)")
    ax.set_ylabel("Cost-sensitive action risk")
    ax.set_title("B  Conclusions depend on action cost", loc="left", fontweight="bold", fontsize=11)
    style_axes(ax)

    ax = axes[2]
    for model in MODEL_ORDER:
        mf = selective[selective["model"] == model].sort_values("confidence_threshold")
        valid = mf["participant_macro_selective_balanced_accuracy"].notna()
        ax.plot(
            mf.loc[valid, "participant_mean_coverage"],
            mf.loc[valid, "participant_macro_selective_balanced_accuracy"],
            marker=MARKERS[model], markersize=4.5, color=COLORS[model], linewidth=1.8,
            label=MODEL_LABELS[model].replace("\n", " "),
        )
    ax.axhline(0.5, color="#555555", linestyle="--", linewidth=1, label="Chance")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0.25, 0.62)
    ax.set_xlabel("Participant-mean coverage")
    ax.set_ylabel("Selective balanced accuracy")
    ax.set_title("C  Abstention does not rescue transfer", loc="left", fontweight="bold", fontsize=11)
    style_axes(ax)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="lower center", frameon=False, bbox_to_anchor=(0.5, -0.05), fontsize=9)
    fig.suptitle("Offline HRI safety stress test", fontsize=14, fontweight="bold", y=1.03)
    fig.tight_layout()
    save_figure(fig, out_dir, "Figure_4_HRI_Safety_Audit")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "original_run")
    parser.add_argument("--output-root", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "derived")
    parser.add_argument("--figure-root", type=Path, default=Path(__file__).resolve().parents[1] / "figures")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=10000)
    args = parser.parse_args()

    args.output_root.mkdir(parents=True, exist_ok=True)
    args.figure_root.mkdir(parents=True, exist_ok=True)

    pred = pd.read_csv(args.results_root / "predictions.csv")
    alignment = pd.read_csv(args.results_root / "alignment_metrics.csv")
    validate_predictions(pred)

    participant_action, action_summary = compute_action_metrics(pred, args.seed, args.bootstrap)
    selective = compute_selective_metrics(pred, args.seed, args.bootstrap)
    participant_action.to_csv(args.output_root / "participant_action_metrics.csv", index=False)
    action_summary.to_csv(args.output_root / "hri_action_risk.csv", index=False)
    selective.to_csv(args.output_root / "selective_abstention.csv", index=False)

    figure_workflow(args.figure_root)
    figure_alignment(alignment, args.figure_root)
    figure_confusions(pred, args.figure_root)
    figure_hri(action_summary, selective, args.figure_root)

    manifest = {
        "analysis": "offline HRI safety audit from frozen cross-dataset predictions",
        "seed": args.seed,
        "participant_bootstrap_draws": args.bootstrap,
        "models": MODEL_ORDER,
        "n_subjects": int(pred["subject"].nunique()),
        "windows_per_model": int(len(pred) / pred["model"].nunique()),
        "note": "No robot trial was performed; target conditions are action-policy proxies.",
    }
    (args.output_root / "hri_audit_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote derived tables to {args.output_root}")
    print(f"Wrote figures to {args.figure_root}")


if __name__ == "__main__":
    main()
