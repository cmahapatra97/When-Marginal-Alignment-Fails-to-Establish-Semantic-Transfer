"""Shared, leakage-safe utilities for the DS007262 EEG workload project.

The project uses one binary endpoint throughout:

* low workload: 0.6-1.5, 1.5-2.4, 2.4-3.3
* high workload: 4.2-5.1, 5.1-6.0, 6.0-6.9
* 3.3-4.2 is excluded as the middle difficulty range.

All public scripts import this module so that preprocessing, event labels,
channel order, metrics, and figure styling cannot silently diverge.
"""

from __future__ import annotations

import argparse
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.signal import butter, sosfiltfilt, welch
from scipy.stats import wilcoxon
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit


SEED = 42
TASK = "arithmetic"
DEFAULT_SFREQ = 250.0
EPOCH_SECONDS = 2.0
DEFAULT_L_FREQ = 1.0
DEFAULT_H_FREQ = 40.0
DEFAULT_REJECT_UV = 750.0
EXPECTED_EVENTS = 60
MIN_EPOCHS_PER_CLASS = 15

EEG_CHANNELS = (
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz",
    "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2",
)

# Locked primary channel set used by journal_eeg_investigation.py.
PRIMARY_EEG_CHANNELS = (
    "F3", "Fz", "F4", "C3", "Cz", "C4", "P3", "Pz", "P4", "O1", "O2",
)

STEW_CHANNELS = (
    "AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8",
    "FC6", "F4", "F8", "AF4",
)

# Conservative exact-name intersection used for external validation.  DS007262
# also contains legacy temporal names (T3/T4/T5/T6), but we deliberately do
# not relabel them as T7/T8/P7/P8 here: this keeps the cross-dataset analysis
# auditable and avoids any hidden anatomical substitutions.
CROSS_DATASET_CHANNELS = (
    "F7", "F3", "O1", "O2", "F4", "F8",
)

BANDS: Mapping[str, tuple[float, float]] = {
    "Delta": (1.0, 4.0),
    "Theta": (4.0, 8.0),
    "Alpha": (8.0, 13.0),
    "Beta": (13.0, 30.0),
    "Low gamma": (30.0, 40.0),
}

LOW_TRIALS = frozenset(("0.6-1.5", "1.5-2.4", "2.4-3.3"))
HIGH_TRIALS = frozenset(("4.2-5.1", "5.1-6.0", "6.0-6.9"))
MIDDLE_TRIAL = "3.3-4.2"


@dataclass(frozen=True)
class DatasetBundle:
    """A common in-memory representation used by all model scripts."""

    X: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    row_ids: np.ndarray
    trial_types: np.ndarray
    info: mne.Info
    sfreq: float

    def validate(self) -> None:
        n = len(self.X)
        if not (n == len(self.y) == len(self.groups) == len(self.row_ids)):
            raise ValueError("Epoch, label, group, and row-id lengths do not match.")
        if self.X.ndim != 3:
            raise ValueError(f"Expected X=(epochs, channels, time), got {self.X.shape}.")
        if self.X.shape[1] != len(self.info["ch_names"]):
            raise ValueError("Channel count does not match MNE Info.")
        if set(np.unique(self.y)) != {0, 1}:
            raise ValueError("Both low (0) and high (1) workload labels are required.")
        if not np.isfinite(self.X).all():
            raise ValueError("EEG array contains NaN or infinite values.")


def default_ds007262_root() -> Path:
    return Path(
        os.environ.get(
            "DS007262_ROOT",
            r"C:\Users\cmaha\Downloads\ds007262",
        )
    )


def default_stew_root() -> Path:
    return Path(
        os.environ.get(
            "STEW_ROOT",
            r"C:\Users\cmaha\Downloads\STEW Dataset\STEW Dataset",
        )
    )


def common_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data-root", type=Path, default=default_ds007262_root())
    parser.add_argument("--output-root", type=Path, default=Path("results"))
    parser.add_argument("--refresh-cache", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--brainvision-unit",
        choices=("auto", "volts", "microvolts"),
        default="microvolts",
        help="Interpretation of numeric BrainVision EEG samples.",
    )
    parser.add_argument("--reject-uv", type=float, default=DEFAULT_REJECT_UV)
    parser.add_argument("--target-sfreq", type=float, default=DEFAULT_SFREQ)
    parser.add_argument("--epoch-seconds", type=float, default=EPOCH_SECONDS)
    parser.add_argument("--l-freq", type=float, default=DEFAULT_L_FREQ)
    parser.add_argument("--h-freq", type=float, default=DEFAULT_H_FREQ)
    parser.add_argument("--expected-events", type=int, default=EXPECTED_EVENTS)
    parser.add_argument("--min-epochs-per-class", type=int, default=MIN_EPOCHS_PER_CLASS)
    return parser


def set_reproducible_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


def set_publication_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 120,
            "savefig.dpi": 600,
            "svg.fonttype": "none",
        }
    )


def save_figure(fig: plt.Figure, stem: Path, pdf: bool = False) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    if pdf:
        fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def normalise_trial_type(value: object) -> str:
    text = str(value).strip().replace("_", ".")
    # Converts 0.6.1.5 back to 0.6-1.5 while retaining decimal points.
    match = re.fullmatch(r"(\d+\.\d+)\.(\d+\.\d+)", text)
    return f"{match.group(1)}-{match.group(2)}" if match else text


def binary_workload_label(trial_type: object) -> int | None:
    trial = normalise_trial_type(trial_type)
    if trial in LOW_TRIALS:
        return 0
    if trial in HIGH_TRIALS:
        return 1
    return None


def _canonicalise_channel_names(raw: mne.io.BaseRaw) -> None:
    desired = {name.casefold(): name for name in EEG_CHANNELS + STEW_CHANNELS}
    mapping: dict[str, str] = {}
    occupied = set(raw.ch_names)
    for old in raw.ch_names:
        cleaned = old.replace("EEG", "").replace("-Ref", "").strip()
        canonical = desired.get(cleaned.casefold())
        if canonical and canonical != old and canonical not in occupied:
            mapping[old] = canonical
            occupied.add(canonical)
    if mapping:
        raw.rename_channels(mapping)


def _read_bids_raw(root: Path, subject: str) -> mne.io.BaseRaw:
    """Read BrainVision directly, matching the locked primary analysis."""

    eeg_dir = root / subject / "eeg"
    vhdr = eeg_dir / f"{subject}_task-{TASK}_eeg.vhdr"
    if not vhdr.exists():
        matches = sorted(eeg_dir.glob("*_eeg.vhdr"))
        if len(matches) != 1:
            raise FileNotFoundError(f"Expected one BrainVision header in {eeg_dir}.")
        vhdr = matches[0]

    return mne.io.read_raw_brainvision(vhdr, preload=True, verbose="ERROR")


def _events_file(root: Path, subject: str) -> Path:
    eeg_dir = root / subject / "eeg"
    expected = eeg_dir / f"{subject}_task-{TASK}_events.tsv"
    if expected.exists():
        return expected
    matches = sorted(eeg_dir.glob("*_events.tsv"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one events TSV in {eeg_dir}.")
    return matches[0]


def make_info(ch_names: Sequence[str], sfreq: float) -> mne.Info:
    info = mne.create_info(list(ch_names), sfreq, ch_types="eeg")
    info.set_montage(
        mne.channels.make_standard_montage("standard_1020"),
        match_case=False,
        on_missing="raise",
    )
    return info


def load_ds007262(
    root: Path,
    *,
    output_root: Path = Path("results"),
    refresh_cache: bool = False,
    channels: Sequence[str] = PRIMARY_EEG_CHANNELS,
    sfreq: float = DEFAULT_SFREQ,
    epoch_seconds: float = EPOCH_SECONDS,
    l_freq: float = DEFAULT_L_FREQ,
    h_freq: float = DEFAULT_H_FREQ,
    reject_peak_to_peak_uv: float | None = DEFAULT_REJECT_UV,
    brainvision_unit: str = "microvolts",
    expected_events: int = EXPECTED_EVENTS,
    min_epochs_per_class: int = MIN_EPOCHS_PER_CLASS,
) -> DatasetBundle:
    """Load DS007262 with the locked primary journal preprocessing.

    The implementation mirrors ``journal_eeg_investigation.py``: direct
    BrainVision reading, explicit unit handling, the primary 11-channel set,
    1--40 Hz zero-phase FIR filtering, 250-Hz resampling, average reference,
    2-s epochs, 750-uV peak-to-peak rejection, and within-epoch demeaning.
    Participants must have 60 mapped extreme-workload events before rejection
    and at least 15 accepted epochs in each class.  Every benchmark model calls
    this function, so its out-of-fold rows are directly comparable.
    """

    root = Path(root)
    output_root = Path(output_root)
    if brainvision_unit not in {"auto", "volts", "microvolts"}:
        raise ValueError(f"Unsupported brainvision_unit: {brainvision_unit}")
    if reject_peak_to_peak_uv is not None and reject_peak_to_peak_uv < 0:
        raise ValueError("reject_peak_to_peak_uv must be non-negative or None.")
    if not (0 < l_freq < h_freq < sfreq / 2):
        raise ValueError("Require 0 < l_freq < h_freq < Nyquist.")
    if expected_events < 1 or min_epochs_per_class < 1:
        raise ValueError("Event and minimum-class counts must be positive.")

    channel_tag = "-".join(channels)
    reject_tag = "none" if reject_peak_to_peak_uv is None else f"{reject_peak_to_peak_uv:g}uv"
    cache = output_root / "cache" / (
        f"ds007262_locked_v2_{epoch_seconds:g}s_{sfreq:g}hz_"
        f"{l_freq:g}-{h_freq:g}hz_{channel_tag}_{reject_tag}_"
        f"{brainvision_unit}_{expected_events}events_{min_epochs_per_class}min.npz"
    )

    if cache.exists() and not refresh_cache:
        saved = np.load(cache, allow_pickle=False)
        info = make_info(saved["channels"].astype(str).tolist(), float(saved["sfreq"]))
        bundle = DatasetBundle(
            X=saved["X"],
            y=saved["y"],
            groups=saved["groups"].astype(str),
            row_ids=saved["row_ids"].astype(str),
            trial_types=saved["trial_types"].astype(str),
            info=info,
            sfreq=float(saved["sfreq"]),
        )
        bundle.validate()
        return bundle

    if not root.exists():
        raise FileNotFoundError(
            f"DS007262 root does not exist: {root}\n"
            "Pass --data-root or set the DS007262_ROOT environment variable."
        )

    subjects = sorted(path.name for path in root.glob("sub-*") if path.is_dir())
    if not subjects:
        raise FileNotFoundError(f"No sub-* directories found in {root}.")

    all_x: list[np.ndarray] = []
    all_y: list[int] = []
    all_groups: list[str] = []
    all_rows: list[str] = []
    all_trials: list[str] = []

    expected_channels = list(channels)
    montage = mne.channels.make_standard_montage("standard_1020")

    for subject in subjects:
        print(f"Loading {subject} ...")
        raw: mne.io.BaseRaw | None = None
        try:
            raw = _read_bids_raw(root, subject)
            _canonicalise_channel_names(raw)
            missing = [ch for ch in expected_channels if ch not in raw.ch_names]
            if missing:
                raise ValueError(f"{subject} is missing required channels: {missing}")

            raw.pick(expected_channels)
            raw.reorder_channels(expected_channels)

            probe_samples = min(raw.n_times, max(1, int(round(raw.info["sfreq"] * 30.0))))
            median_ptp_before = float(np.median(np.ptp(raw.get_data(stop=probe_samples), axis=1)))
            if not np.isfinite(median_ptp_before) or median_ptp_before <= 0:
                raise RuntimeError(f"Cannot determine amplitude scale for {subject}.")
            if brainvision_unit == "microvolts":
                scale_to_volts = 1e-6
                unit_decision = "forced_numeric_microvolts_to_volts"
            elif brainvision_unit == "volts":
                scale_to_volts = 1.0
                unit_decision = "forced_numeric_volts"
            elif median_ptp_before > 1.0:
                scale_to_volts = 1e-6
                unit_decision = "auto_detected_numeric_microvolts_to_volts"
            else:
                scale_to_volts = 1.0
                unit_decision = "auto_kept_mne_volts"
            if scale_to_volts != 1.0:
                raw.apply_function(
                    lambda data: data * scale_to_volts,
                    picks="eeg",
                    channel_wise=False,
                )
            median_ptp_after = median_ptp_before * scale_to_volts
            if median_ptp_after > 1.0:
                raise RuntimeError(
                    f"Implausible amplitude after unit handling for {subject}: "
                    f"median channel peak-to-peak={median_ptp_after:.6g} V"
                )
            print(f"  unit_handling={unit_decision} (scale={scale_to_volts:g})")

            raw.set_montage(montage, match_case=False, on_missing="ignore", verbose="ERROR")
            raw.filter(
                l_freq=l_freq,
                h_freq=h_freq,
                picks="eeg",
                method="fir",
                fir_design="firwin",
                phase="zero",
                verbose="ERROR",
            )
            if not np.isclose(raw.info["sfreq"], sfreq):
                raw.resample(sfreq, npad="auto", verbose="ERROR")
            raw.set_eeg_reference("average", projection=False, verbose="ERROR")

            event_table = pd.read_csv(_events_file(root, subject), sep="\t")
            required = {"onset", "trial_type"}
            if not required.issubset(event_table.columns):
                raise ValueError(
                    f"{subject} events.tsv lacks {required - set(event_table.columns)}"
                )
            # Current ds007262 BIDS releases retain both zero-duration
            # question-onset markers (underscore-form trial_type) and the
            # scored six-second trial rows (hyphen-form trial_type). Use the
            # scored rows when difficulty_range is available so each trial is
            # represented once rather than double-counted.
            if (
                "difficulty_range" in event_table.columns
                and event_table["difficulty_range"].notna().any()
            ):
                event_table = event_table[event_table["difficulty_range"].notna()]
            mapped: list[dict[str, object]] = []
            for source_index, row in event_table.iterrows():
                trial = normalise_trial_type(row["trial_type"])
                label = binary_workload_label(trial)
                if label is None:
                    continue
                mapped.append(
                    {
                        "source_index": int(source_index),
                        "onset": float(row["onset"]),
                        "trial_type": trial,
                        "label": int(label),
                    }
                )
            mapped.sort(key=lambda row: float(row["onset"]))
            if len(mapped) != expected_events:
                print(
                    f"  skipped: mapped_events={len(mapped)} "
                    f"(expected {expected_events})"
                )
                continue

            n_samples = int(round(sfreq * epoch_seconds))
            subject_x: list[np.ndarray] = []
            subject_y: list[int] = []
            subject_rows: list[str] = []
            subject_trials: list[str] = []
            rejected_amplitude = 0
            rejected_boundary = 0
            for event in mapped:
                onset = float(event["onset"])
                start = int(round(onset * sfreq))
                stop = start + n_samples
                if start < 0 or stop > raw.n_times:
                    rejected_boundary += 1
                    continue
                epoch = raw.get_data(start=start, stop=stop)
                if epoch.shape != (len(expected_channels), n_samples):
                    rejected_boundary += 1
                    continue
                if not np.isfinite(epoch).all():
                    continue
                peak_to_peak_uv = float(np.ptp(epoch, axis=1).max() * 1e6)
                if (
                    reject_peak_to_peak_uv is not None
                    and reject_peak_to_peak_uv > 0
                    and peak_to_peak_uv > reject_peak_to_peak_uv
                ):
                    rejected_amplitude += 1
                    continue
                epoch = epoch - epoch.mean(axis=1, keepdims=True)
                subject_x.append(epoch.astype(np.float64, copy=False))
                subject_y.append(int(event["label"]))
                subject_rows.append(
                    f"{subject}|event-{int(event['source_index']):03d}|onset-{onset:.6f}"
                )
                subject_trials.append(str(event["trial_type"]))

            low_count = int(np.sum(np.asarray(subject_y) == 0))
            high_count = int(np.sum(np.asarray(subject_y) == 1))
            if min(low_count, high_count) < min_epochs_per_class:
                print(
                    f"  skipped: accepted={len(subject_y)} (low={low_count}, "
                    f"high={high_count}); minimum per class={min_epochs_per_class}"
                )
                continue
            print(
                f"  accepted={len(subject_y)} (low={low_count}, high={high_count}), "
                f"amplitude_rejected={rejected_amplitude}, "
                f"boundary_rejected={rejected_boundary}"
            )
            all_x.extend(subject_x)
            all_y.extend(subject_y)
            all_groups.extend([subject] * len(subject_y))
            all_rows.extend(subject_rows)
            all_trials.extend(subject_trials)
        finally:
            if raw is not None:
                raw.close()

    if not all_x:
        raise RuntimeError("No valid low/high workload epochs were extracted.")

    X = np.stack(all_x)
    info = make_info(expected_channels, sfreq)
    bundle = DatasetBundle(
        X=X,
        y=np.asarray(all_y, dtype=int),
        groups=np.asarray(all_groups, dtype=str),
        row_ids=np.asarray(all_rows, dtype=str),
        trial_types=np.asarray(all_trials, dtype=str),
        info=info,
        sfreq=float(sfreq),
    )
    bundle.validate()

    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache,
        X=bundle.X,
        y=bundle.y,
        groups=bundle.groups,
        row_ids=bundle.row_ids,
        trial_types=bundle.trial_types,
        channels=np.asarray(expected_channels),
        sfreq=np.asarray(bundle.sfreq),
    )
    return bundle


def load_primary_ds007262(args: argparse.Namespace) -> DatasetBundle:
    """Load the locked primary dataset settings from a model-script CLI."""

    return load_ds007262(
        args.data_root,
        output_root=args.output_root,
        refresh_cache=args.refresh_cache,
        channels=PRIMARY_EEG_CHANNELS,
        sfreq=args.target_sfreq,
        epoch_seconds=args.epoch_seconds,
        l_freq=args.l_freq,
        h_freq=args.h_freq,
        reject_peak_to_peak_uv=args.reject_uv,
        brainvision_unit=args.brainvision_unit,
        expected_events=args.expected_events,
        min_epochs_per_class=args.min_epochs_per_class,
    )


def subset_bundle(bundle: DatasetBundle, channels: Sequence[str]) -> DatasetBundle:
    indices = [bundle.info["ch_names"].index(ch) for ch in channels]
    info = make_info(channels, bundle.sfreq)
    result = DatasetBundle(
        X=bundle.X[:, indices, :],
        y=bundle.y.copy(),
        groups=bundle.groups.copy(),
        row_ids=bundle.row_ids.copy(),
        trial_types=bundle.trial_types.copy(),
        info=info,
        sfreq=bundle.sfreq,
    )
    result.validate()
    return result


def channel_standardise_train_test(
    X_train: np.ndarray,
    X_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-channel mean/SD on training data only and transform both sets."""

    mean = X_train.mean(axis=(0, 2), keepdims=True)
    std = X_train.std(axis=(0, 2), keepdims=True)
    std = np.maximum(std, 1e-12)
    return (X_train - mean) / std, (X_test - mean) / std


def unit_rms_epochs(X: np.ndarray) -> np.ndarray:
    """Remove DC and hardware-unit scale from each epoch for device transfer."""

    centered = X - X.mean(axis=-1, keepdims=True)
    rms = np.sqrt(np.mean(centered**2, axis=(1, 2), keepdims=True))
    return (centered / np.maximum(rms, 1e-12)).astype(np.float32)


def train_validation_indices(
    groups: np.ndarray,
    seed: int,
    validation_fraction: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=validation_fraction,
        random_state=seed,
    )
    dummy = np.zeros(len(groups))
    train, validation = next(splitter.split(dummy, groups=groups))
    return train, validation


def _whitening_matrix(X: np.ndarray, regularisation: float = 1e-6) -> np.ndarray:
    covariances = []
    for epoch in X:
        covariance = np.cov(epoch)
        trace_scale = np.trace(covariance) / covariance.shape[0]
        covariance += regularisation * max(trace_scale, 1e-12) * np.eye(covariance.shape[0])
        covariances.append(covariance)
    reference = np.mean(covariances, axis=0)
    values, vectors = eigh(reference)
    floor = regularisation * max(values.max(), 1e-12)
    values = np.maximum(values, floor)
    return (vectors * values**-0.5) @ vectors.T


def euclidean_align_by_group(X: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Label-free, per-subject Euclidean alignment.

    When applied to a held-out subject this is transductive calibration because
    all unlabeled epochs from that subject estimate its reference covariance.
    """

    aligned = np.empty_like(X, dtype=np.float64)
    for group in np.unique(groups):
        idx = np.flatnonzero(groups == group)
        whitening = _whitening_matrix(X[idx])
        aligned[idx] = np.einsum("ij,ejt->eit", whitening, X[idx])
    return aligned.astype(np.float32)


def log_relative_bandpower(
    X: np.ndarray,
    sfreq: float,
    bands: Mapping[str, tuple[float, float]] = BANDS,
) -> tuple[np.ndarray, list[str]]:
    """Welch log-relative power; output=(epochs, channels, bands)."""

    nperseg = min(int(round(2.0 * sfreq)), X.shape[-1])
    noverlap = nperseg // 2
    frequencies, psd = welch(
        X,
        fs=sfreq,
        axis=-1,
        nperseg=nperseg,
        noverlap=noverlap,
        detrend="constant",
        scaling="density",
    )
    total_mask = (frequencies >= 1.0) & (frequencies <= 40.0)
    total = np.trapezoid(psd[..., total_mask], frequencies[total_mask], axis=-1)
    total = np.maximum(total, np.finfo(float).tiny)

    values = []
    names = list(bands)
    for name in names:
        low, high = bands[name]
        mask = (frequencies >= low) & (frequencies < high)
        band = np.trapezoid(psd[..., mask], frequencies[mask], axis=-1)
        values.append(10.0 * np.log10(np.maximum(band / total, np.finfo(float).tiny)))
    return np.stack(values, axis=-1), names


def prediction_frame(
    *,
    model: str,
    bundle: DatasetBundle,
    y_pred: Sequence[int],
    y_score: Sequence[float],
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "model": model,
            "subject": bundle.groups,
            "row_id": bundle.row_ids,
            "trial_type": bundle.trial_types,
            "y_true": bundle.y.astype(int),
            "y_pred": np.asarray(y_pred, dtype=int),
            "y_score": np.asarray(y_score, dtype=float),
        }
    )
    if frame["y_score"].isna().any():
        raise ValueError("Prediction scores contain missing values.")
    return frame


def subject_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for subject, data in predictions.groupby("subject", sort=True):
        y_true = data["y_true"].to_numpy()
        y_pred = data["y_pred"].to_numpy()
        y_score = data["y_score"].to_numpy()
        auc_value = roc_auc_score(y_true, y_score) if len(np.unique(y_true)) == 2 else np.nan
        rows.append(
            {
                "subject": subject,
                "accuracy": accuracy_score(y_true, y_pred),
                "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
                "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
                "roc_auc": auc_value,
                "n_epochs": len(data),
            }
        )
    return pd.DataFrame(rows)


def clustered_bootstrap_ci(
    values: Sequence[float],
    *,
    seed: int = SEED,
    n_bootstrap: int = 10_000,
    confidence: float = 0.95,
) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(n_bootstrap, len(values)), replace=True).mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    return tuple(np.quantile(draws, [alpha, 1.0 - alpha]).tolist())


def summarise_predictions(predictions: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    per_subject = subject_metrics(predictions)
    rows = []
    for metric in ("accuracy", "balanced_accuracy", "macro_f1", "roc_auc"):
        values = per_subject[metric].to_numpy(float)
        low, high = clustered_bootstrap_ci(values, seed=seed)
        rows.append(
            {
                "metric": metric,
                "mean": np.nanmean(values),
                "sd": np.nanstd(values, ddof=1),
                "ci95_low": low,
                "ci95_high": high,
                "n_subjects": len(per_subject),
            }
        )
    return pd.DataFrame(rows)


def write_prediction_outputs(
    predictions: pd.DataFrame,
    output_dir: Path,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    output_dir.mkdir(parents=True, exist_ok=True)
    per_subject = subject_metrics(predictions)
    summary = summarise_predictions(predictions, seed=seed)
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    per_subject.to_csv(output_dir / "subject_metrics.csv", index=False)
    summary.to_csv(output_dir / "summary_metrics.csv", index=False)
    return per_subject, summary


def plot_confusion_matrix(predictions: pd.DataFrame, stem: Path, title: str) -> None:
    set_publication_style()
    cm = confusion_matrix(predictions["y_true"], predictions["y_pred"], labels=[0, 1])
    proportions = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(3.5, 3.2), constrained_layout=True)
    image = ax.imshow(proportions, cmap="Blues", vmin=0.0, vmax=1.0)
    for row in range(2):
        for col in range(2):
            color = "white" if proportions[row, col] > 0.55 else "black"
            ax.text(col, row, f"{cm[row, col]}\n({proportions[row, col]:.1%})", ha="center", va="center", color=color)
    ax.set_xticks([0, 1], ["Low", "High"])
    ax.set_yticks([0, 1], ["Low", "High"])
    ax.set_xlabel("Predicted workload")
    ax.set_ylabel("True workload")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, label="Row proportion", fraction=0.046)
    save_figure(fig, stem)


def plot_subject_scores(per_subject: pd.DataFrame, stem: Path, title: str) -> None:
    set_publication_style()
    values = per_subject.sort_values("subject")
    mean = values["balanced_accuracy"].mean()
    low, high = clustered_bootstrap_ci(values["balanced_accuracy"])
    fig, ax = plt.subplots(figsize=(7.2, 3.4), constrained_layout=True)
    x = np.arange(len(values))
    ax.plot(x, values["balanced_accuracy"], marker="o", color="#1F77B4", lw=1.2)
    ax.axhline(0.5, color="0.45", ls=":", lw=1.2, label="Chance")
    ax.axhline(mean, color="#D62728", ls="--", lw=1.3, label=f"Mean {mean:.3f} (95% CI {low:.3f}-{high:.3f})")
    ax.set_xticks(x, values["subject"], rotation=45, ha="right")
    ax.set_ylim(0.0, 1.02)
    ax.set_ylabel("Balanced accuracy")
    ax.set_xlabel("Held-out subject")
    ax.set_title(title)
    ax.legend(frameon=False, loc="lower right")
    save_figure(fig, stem)


def plot_roc_curve(predictions: pd.DataFrame, stem: Path, title: str) -> None:
    set_publication_style()
    fpr, tpr, auc_value = macro_subject_roc(predictions)
    fig, ax = plt.subplots(figsize=(3.6, 3.4), constrained_layout=True)
    ax.plot(fpr, tpr, color="#1F77B4", lw=2, label=f"Mean subject AUC = {auc_value:.3f}")
    ax.plot([0, 1], [0, 1], color="0.5", ls=":")
    ax.set(xlabel="False-positive rate", ylabel="True-positive rate", xlim=(0, 1), ylim=(0, 1.02), title=title)
    ax.legend(frameon=False, loc="lower right")
    save_figure(fig, stem)


def macro_subject_roc(
    predictions: pd.DataFrame,
    grid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Average ROC curves and AUCs with equal weight for each participant."""

    if grid is None:
        grid = np.linspace(0.0, 1.0, 201)
    interpolated = []
    auc_values = []
    for _, data in predictions.groupby("subject", sort=True):
        if len(np.unique(data["y_true"])) != 2:
            continue
        fpr, tpr, _ = roc_curve(data["y_true"], data["y_score"])
        curve = np.interp(grid, fpr, tpr)
        curve[0] = 0.0
        curve[-1] = 1.0
        interpolated.append(curve)
        auc_values.append(roc_auc_score(data["y_true"], data["y_score"]))
    if not interpolated:
        raise ValueError("No participant contains both classes for ROC analysis.")
    return grid, np.mean(interpolated, axis=0), float(np.mean(auc_values))


def holm_adjust(p_values: Iterable[float]) -> np.ndarray:
    p = np.asarray(list(p_values), dtype=float)
    order = np.argsort(p)
    adjusted_sorted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    adjusted_sorted = np.minimum(adjusted_sorted, 1.0)
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = adjusted_sorted
    return adjusted


def matched_rank_biserial(high: Sequence[float], low: Sequence[float]) -> float:
    differences = np.asarray(high, dtype=float) - np.asarray(low, dtype=float)
    differences = differences[differences != 0]
    if not len(differences):
        return 0.0
    ranks = pd.Series(np.abs(differences)).rank(method="average").to_numpy()
    positive = ranks[differences > 0].sum()
    negative = ranks[differences < 0].sum()
    return float((positive - negative) / (positive + negative))


def safe_wilcoxon(x: Sequence[float], y: Sequence[float]) -> tuple[float, float]:
    differences = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    if np.allclose(differences, 0.0):
        return 0.0, 1.0
    result = wilcoxon(x, y, alternative="two-sided", zero_method="wilcox", method="auto")
    return float(result.statistic), float(result.pvalue)


def bandpass_array(X: np.ndarray, sfreq: float, low: float, high: float) -> np.ndarray:
    sos = butter(4, [low, high], btype="bandpass", fs=sfreq, output="sos")
    return sosfiltfilt(sos, X, axis=-1).astype(np.float32)


def load_stew(
    root: Path,
    *,
    channels: Sequence[str] = CROSS_DATASET_CHANNELS,
    epoch_seconds: float = EPOCH_SECONDS,
    step_seconds: float = EPOCH_SECONDS,
) -> DatasetBundle:
    """Load STEW at its native 128 Hz with non-overlapping 2-second windows."""

    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(
            f"STEW root does not exist: {root}\n"
            "Pass --stew-root or set the STEW_ROOT environment variable."
        )
    sfreq = 128.0
    channel_indices = [STEW_CHANNELS.index(ch) for ch in channels]
    window = int(round(epoch_seconds * sfreq))
    step = int(round(step_seconds * sfreq))
    all_x: list[np.ndarray] = []
    all_y: list[int] = []
    all_groups: list[str] = []
    all_rows: list[str] = []
    all_trials: list[str] = []

    for file in sorted(root.glob("*.txt")):
        match = re.search(r"(.+?)_(lo|hi)(?:\.[^.]+)?$", file.name, flags=re.IGNORECASE)
        if not match:
            continue
        subject = match.group(1)
        condition = match.group(2).casefold()
        label = 0 if condition == "lo" else 1
        array = pd.read_csv(file, sep=r"\s+", header=None).to_numpy(dtype=float)
        if array.ndim != 2 or array.shape[1] < len(STEW_CHANNELS):
            raise ValueError(f"Unexpected STEW shape in {file}: {array.shape}")
        recording = array[:, channel_indices].T
        recording = sosfiltfilt(
            butter(4, [1.0, 40.0], btype="bandpass", fs=sfreq, output="sos"),
            recording,
            axis=-1,
        )
        recording -= recording.mean(axis=0, keepdims=True)  # common-average reference
        for window_index, start in enumerate(range(0, recording.shape[1] - window + 1, step)):
            epoch = recording[:, start : start + window]
            if np.isfinite(epoch).all() and np.ptp(epoch) > 0:
                all_x.append(epoch.astype(np.float32))
                all_y.append(label)
                all_groups.append(subject)
                all_rows.append(f"{subject}_{condition}_window-{window_index:03d}")
                all_trials.append("STEW-low" if label == 0 else "STEW-high")

    if not all_x:
        raise RuntimeError("No STEW low/high windows were extracted.")
    bundle = DatasetBundle(
        X=np.stack(all_x),
        y=np.asarray(all_y, dtype=int),
        groups=np.asarray(all_groups, dtype=str),
        row_ids=np.asarray(all_rows, dtype=str),
        trial_types=np.asarray(all_trials, dtype=str),
        info=make_info(channels, sfreq),
        sfreq=sfreq,
    )
    bundle.validate()
    return bundle
