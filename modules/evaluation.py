"""Case-level evaluation metrics against reference medical segmentations (P2)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from modules.dicom_reader import SeriesGeometry
from modules.volume import compute_volume_from_masks


@dataclass(frozen=True)
class EvaluationMetrics:
    """Overlap and volumetric agreement metrics for one segmented case."""

    tp: int
    fp: int
    fn: int
    tn: int
    dice: float
    iou: float
    sensitivity: float
    specificity: float
    precision: float
    pred_volume_ml: float | None
    ref_volume_ml: float | None
    volume_error_abs_ml: float | None
    volume_error_signed_ml: float | None
    volume_error_rel_pct: float | None
    notes: tuple[str, ...] = field(default_factory=tuple)


def evaluate_segmentation(
    predicted_mask: np.ndarray,
    reference_mask: np.ndarray,
    geometry: SeriesGeometry | None = None,
) -> EvaluationMetrics:
    """Compute Dice, IoU, sensitivity, precision, and volume error against a reference mask."""
    if predicted_mask.shape != reference_mask.shape:
        raise ValueError(
            f"Dimensions incompatibles entre masque prédit {predicted_mask.shape} "
            f"et masque de référence {reference_mask.shape}."
        )

    pred = predicted_mask > 0
    ref = reference_mask > 0

    tp = int(np.count_nonzero(pred & ref))
    fp = int(np.count_nonzero(pred & ~ref))
    fn = int(np.count_nonzero(~pred & ref))
    tn = int(np.count_nonzero(~pred & ~ref))

    notes: list[str] = []

    if (2 * tp + fp + fn) == 0:
        dice = 1.0
        iou = 1.0
        notes.append("Masque prédit et masque de référence tous deux vides.")
    else:
        dice = (2.0 * tp) / float(2 * tp + fp + fn)
        iou = tp / float(tp + fp + fn)

    if (tp + fn) == 0:
        sensitivity = 1.0 if fp == 0 else 0.0
        notes.append("Aucun pixel positif dans le masque de référence (sensibilité conventionnelle).")
    else:
        sensitivity = tp / float(tp + fn)

    if (tp + fp) == 0:
        precision = 1.0 if fn == 0 else 0.0
        notes.append("Aucun pixel positif prédit (précision conventionnelle).")
    else:
        precision = tp / float(tp + fp)

    if (tn + fp) == 0:
        specificity = 1.0 if fn == 0 else 0.0
        notes.append("Aucun pixel négatif dans la référence (spécificité conventionnelle).")
    else:
        specificity = tn / float(tn + fp)

    pred_vol_ml: float | None = None
    ref_vol_ml: float | None = None
    err_abs: float | None = None
    err_signed: float | None = None
    err_rel: float | None = None

    if geometry is not None and predicted_mask.ndim == 3:
        pred_report = compute_volume_from_masks(pred.astype(np.uint8), geometry, label="Prédiction")
        ref_report = compute_volume_from_masks(ref.astype(np.uint8), geometry, label="Référence")
        if pred_report.is_valid and ref_report.is_valid:
            pred_vol_ml = pred_report.total_volume_ml
            ref_vol_ml = ref_report.total_volume_ml
            assert pred_vol_ml is not None and ref_vol_ml is not None
            err_signed = pred_vol_ml - ref_vol_ml
            err_abs = abs(err_signed)
            if ref_vol_ml > 0:
                err_rel = (err_abs / ref_vol_ml) * 100.0
            else:
                notes.append("Volume de référence nul : erreur relative (%) non définie.")
        else:
            notes.append("Métriques volumiques omises en raison d'une géométrie DICOM incomplète.")

    return EvaluationMetrics(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        dice=float(dice),
        iou=float(iou),
        sensitivity=float(sensitivity),
        specificity=float(specificity),
        precision=float(precision),
        pred_volume_ml=pred_vol_ml,
        ref_volume_ml=ref_vol_ml,
        volume_error_abs_ml=err_abs,
        volume_error_signed_ml=err_signed,
        volume_error_rel_pct=err_rel,
        notes=tuple(notes),
    )


@dataclass(frozen=True)
class ExamEvaluationEntry:
    """Case-level evaluation record used for multi-exam benchmarking and confusion matrices."""

    exam_label: str
    reference_positive: bool
    predicted_positive: bool
    reference_label: str
    predicted_label: str
    largest_zone_text: str
    metrics: EvaluationMetrics
    elapsed_seconds: float | None = None


@dataclass(frozen=True)
class BatchEvaluationSummary:
    """Aggregated exam-level metrics, mean Dice, mean runtime, and 2x2 confusion matrix."""

    entries: tuple[ExamEvaluationEntry, ...]
    case_tp: int
    case_fn: int
    case_fp: int
    case_tn: int
    case_sensitivity: float | None
    case_specificity: float | None
    mean_dice: float | None
    mean_elapsed_seconds: float | None


def aggregate_batch_evaluation(entries: list[ExamEvaluationEntry] | tuple[ExamEvaluationEntry, ...]) -> BatchEvaluationSummary:
    """Aggregate case-level confusion matrix, sensitivity, specificity, mean Dice, and mean time."""
    seq = tuple(entries)
    if not seq:
        return BatchEvaluationSummary(
            entries=(),
            case_tp=0,
            case_fn=0,
            case_fp=0,
            case_tn=0,
            case_sensitivity=None,
            case_specificity=None,
            mean_dice=None,
            mean_elapsed_seconds=None,
        )

    tp = sum(1 for e in seq if e.reference_positive and e.predicted_positive)
    fn = sum(1 for e in seq if e.reference_positive and not e.predicted_positive)
    fp = sum(1 for e in seq if not e.reference_positive and e.predicted_positive)
    tn = sum(1 for e in seq if not e.reference_positive and not e.predicted_positive)

    case_sens = (tp / float(tp + fn)) if (tp + fn) > 0 else None
    case_spec = (tn / float(tn + fp)) if (tn + fp) > 0 else None
    mean_dice = float(np.mean([e.metrics.dice for e in seq]))
    timings = [e.elapsed_seconds for e in seq if e.elapsed_seconds is not None]
    mean_elapsed = float(np.mean(timings)) if timings else None

    return BatchEvaluationSummary(
        entries=seq,
        case_tp=tp,
        case_fn=fn,
        case_fp=fp,
        case_tn=tn,
        case_sensitivity=case_sens,
        case_specificity=case_spec,
        mean_dice=mean_dice,
        mean_elapsed_seconds=mean_elapsed,
    )
