"""PDF report generation with ReportLab, including parameters, annotated slices, and medical disclaimers."""

from __future__ import annotations

import io
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image as PilImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from config import (
    APP_NAME,
    APP_VERSION,
    DATA_PRIVACY_NOTE,
    MEDICAL_DISCLAIMER_LONG,
    AppConfig,
)
from modules.dicom_reader import DicomSeries
from modules.evaluation import EvaluationMetrics
from modules.preprocessing import PreprocessedSeries
from modules.segmentation import SeriesSegmentation, build_contour_overlay
from modules.volume import VolumeReport


def _fmt_num(value: float | None, decimals: int = 2, unit: str = "") -> str:
    if value is None:
        return "Non calculable"
    suffix = f" {unit}" if unit else ""
    return f"{value:.{decimals}f}{suffix}"


def _numpy_rgb_to_rl_image(rgb: np.ndarray, width_cm: float = 7.4) -> RLImage:
    """Convert an RGB uint8 NumPy array to a ReportLab flowable Image via in-memory PNG."""
    pil_img = PilImage.fromarray(rgb)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)
    h, w = rgb.shape[:2]
    aspect = float(h) / max(1.0, float(w))
    width_pt = width_cm * cm
    return RLImage(buf, width=width_pt, height=width_pt * aspect)


def _select_representative_slices(seg: SeriesSegmentation, max_slices: int = 4) -> list[int]:
    """Choose slices with the highest candidate pixel counts, or the middle slice if none."""
    scored = [
        (int(np.count_nonzero(sl.calculated_mask | sl.validated_mask)), idx)
        for idx, sl in enumerate(seg.slices)
    ]
    non_empty = [idx for count, idx in sorted(scored, reverse=True) if count > 0]
    if non_empty:
        return sorted(non_empty[:max_slices])
    if len(seg.slices) > 0:
        return [len(seg.slices) // 2]
    return []


def _styled_table(data: list[list[str]], col_widths: list[float] | None = None) -> Table:
    table = Table(data, colWidths=col_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A5F")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F4F6F9")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def generate_pdf_report(
    output_path: Path | str,
    series: DicomSeries,
    preprocessed: PreprocessedSeries,
    segmentation: SeriesSegmentation,
    calculated_volume: VolumeReport,
    validated_volume: VolumeReport,
    app_config: AppConfig,
    session_id: str | None = None,
    user_notes: str = "",
    evaluation_metrics: EvaluationMetrics | None = None,
    abc2_estimate: str = "",
) -> Path:
    """Export a complete non-diagnostic analysis PDF report with units, parameters, and annotated images."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    now = datetime.now()
    sess_id = session_id or f"SESS-{now.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=15,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "SectionTitle",
        parent=styles["Heading2"],
        fontSize=11.5,
        textColor=colors.HexColor("#1E3A5F"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "BodyCompact",
        parent=styles["BodyText"],
        fontSize=9,
        leading=12.5,
        textColor=colors.HexColor("#1E293B"),
    )
    warn_box_style = ParagraphStyle(
        "WarnBox",
        parent=styles["BodyText"],
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#7F1D1D"),
        backColor=colors.HexColor("#FEF2F2"),
        borderColor=colors.HexColor("#DC2626"),
        borderWidth=0.8,
        borderPadding=6,
    )

    story: list[object] = []

    # Title and mandatory medical disclaimer
    story.append(Paragraph(f"Rapport d'analyse expérimentale CT cérébral - {APP_NAME}", title_style))
    story.append(Paragraph(MEDICAL_DISCLAIMER_LONG, warn_box_style))
    story.append(Spacer(1, 0.3 * cm))

    # 1. Session & DICOM metadata (pseudonymized)
    story.append(Paragraph("1. Informations de session et géométrie DICOM", h2_style))
    geom = series.geometry
    spacing_xy_str = (
        f"{geom.row_spacing_mm:.3f} mm x {geom.col_spacing_mm:.3f} mm"
        if geom.row_spacing_mm and geom.col_spacing_mm
        else "Manquant / invalide"
    )
    nominal_e_str = (
        f"{geom.nominal_slice_spacing_mm:.3f} mm"
        if geom.nominal_slice_spacing_mm is not None
        else "Non déterminé / bloqué"
    )

    meta_rows = [
        ["Champ", "Valeur"],
        ["Identifiant de session", sess_id],
        ["Cas pseudonymisé", series.case_id],
        ["Date et heure du rapport", now.strftime("%Y-%m-%d %H:%M:%S")],
        ["Version du logiciel", APP_VERSION],
        ["Modalité / Calibration UH", f"{series.modality} / {'Calibré UH' if series.is_hu_calibrated else 'Incomplet'}"],
        ["Nombre de coupes / Dimensions", f"{geom.num_slices} coupes ({geom.rows} x {geom.columns} px)"],
        ["Orientation / Tri spatial", f"{geom.orientation_label} ({'Vérifié' if geom.is_spatial_order_verified else 'Repli'})"],
        ["Dimensions pixel (Δy x Δx)", spacing_xy_str],
        ["Espacement inter-coupes nominal (e)", nominal_e_str],
        ["Confidentialité", DATA_PRIVACY_NOTE],
    ]
    story.append(_styled_table(meta_rows, col_widths=[5.5 * cm, 11.5 * cm]))

    # 2. Method and parameters
    story.append(Paragraph("2. Méthode de traitement et paramètres appliqués", h2_style))
    p_cfg = preprocessed.config
    w_cfg = preprocessed.window
    h_cfg = segmentation.hemorrhage_config
    i_cfg = segmentation.ischemia_config

    unit_label = "UH" if series.is_hu_calibrated else "0-255 (non calibré)"
    brain_range = (
        f"[{p_cfg.brain_hu_min:.0f}, {p_cfg.brain_hu_max:.0f}] UH"
        if series.is_hu_calibrated
        else f"[{p_cfg.raster_brain_min:.0f}, {p_cfg.raster_brain_max:.0f}] (0-255)"
    )
    hem_range = (
        f"[{h_cfg.hu_min:.1f}, {h_cfg.hu_max:.1f}] UH"
        if series.is_hu_calibrated
        else f"[{h_cfg.raster_min:.1f}, {h_cfg.raster_max:.1f}] (0-255)"
    )
    isc_range = (
        f"[{i_cfg.hu_min:.1f}, {i_cfg.hu_max:.1f}] UH | Delta asymétrie >= {i_cfg.asymmetry_delta_hu:.1f} UH"
        if series.is_hu_calibrated
        else f"[{i_cfg.raster_min:.1f}, {i_cfg.raster_max:.1f}] | Delta asymétrie >= {i_cfg.raster_asymmetry_delta:.1f} (0-255)"
    )

    param_rows = [
        ["Étape", "Paramètres utilisés"],
        ["Fenêtrage d'affichage", f"Largeur W = {w_cfg.width:.1f}, Centre L = {w_cfg.center:.1f} ({unit_label})"],
        [
            "Prétraitement",
            f"Filtre médian : {'Oui' if p_cfg.enable_median_filter else 'Non'} (noyau {p_cfg.median_kernel_size}x{p_cfg.median_kernel_size}) | "
            f"Masque cérébral : {'Oui' if p_cfg.enable_brain_mask else 'Non'} {brain_range}",
        ],
        [
            "Piste hyperdense (hémorragie)",
            f"{'Activée' if segmentation.run_hemorrhage else 'Désactivée'} | "
            f"Plage {hem_range} | Aire min = {h_cfg.min_area_px} px",
        ],
        [
            "Piste hypodense (ischémie)",
            f"{'Activée' if segmentation.run_ischemia else 'Désactivée'} | Méthode : {i_cfg.method} | "
            f"Plage {isc_range} | Aire min = {i_cfg.min_area_px} px",
        ],
    ]
    story.append(_styled_table(param_rows, col_widths=[5.5 * cm, 11.5 * cm]))

    # 3. Quantitative measurements
    story.append(Paragraph("3. Mesures quantitatives et revue utilisateur", h2_style))
    vol_rows = [
        ["Ensemble mesuré", "Statut", "Pixels", "Surface totale (mm²)", "Volume (mm³)", "Volume (mL)"],
        [
            "Régions candidates calculées",
            "Valide" if calculated_volume.is_valid else "Bloqué / incomplet",
            str(calculated_volume.total_pixels),
            _fmt_num(calculated_volume.total_area_mm2, 2, "mm²"),
            _fmt_num(calculated_volume.total_volume_mm3, 2, "mm³"),
            _fmt_num(calculated_volume.total_volume_ml, 3, "mL"),
        ],
        [
            "Régions validées par l'utilisateur",
            "Valide" if validated_volume.is_valid else "Bloqué / incomplet",
            str(validated_volume.total_pixels),
            _fmt_num(validated_volume.total_area_mm2, 2, "mm²"),
            _fmt_num(validated_volume.total_volume_mm3, 2, "mm³"),
            _fmt_num(validated_volume.total_volume_ml, 3, "mL"),
        ],
    ]
    story.append(_styled_table(vol_rows, col_widths=[4.6 * cm, 2.8 * cm, 1.8 * cm, 2.8 * cm, 2.6 * cm, 2.4 * cm]))
    story.append(Spacer(1, 0.2 * cm))
    story.append(
        Paragraph(
            f"Modifications manuelles de masque enregistrées : {'Oui' if segmentation.has_manual_edits else 'Non'}.",
            body_style,
        )
    )
    if abc2_estimate.strip():
        story.append(
            Paragraph(
                f"Estimation manuelle de contrôle (ABC/2) saisie : {abc2_estimate.strip()}",
                body_style,
            )
        )

    all_cands = segmentation.all_candidates
    if all_cands:
        story.append(Spacer(1, 0.25 * cm))
        cand_header = "UH moy." if series.is_hu_calibrated else "Int. moy."
        cand_rows = [["ID", "Coupe", "Type de candidat", "Localisation", "Pixels", cand_header, "Statut"]]
        for c in all_cands[:30]:
            type_short = "Hyperdense" if c.anomaly_type == "hyperdense_hemorrhagic" else "Hypodense/asym."
            cand_rows.append(
                [
                    str(c.candidate_id),
                    str(c.slice_index + 1),
                    type_short,
                    c.location_label,
                    str(c.pixel_count),
                    f"{c.mean_hu:.1f}",
                    c.status,
                ]
            )
        story.append(_styled_table(cand_rows, col_widths=[1.0 * cm, 1.3 * cm, 3.0 * cm, 5.9 * cm, 1.6 * cm, 1.8 * cm, 2.4 * cm]))
        if len(all_cands) > 30:
            story.append(Paragraph(f"... ({len(all_cands) - 30} candidats supplémentaires non listés).", body_style))
    else:
        story.append(Paragraph("Aucune région candidate détectée avec les paramètres actuels.", body_style))

    # Optional evaluation metrics (P2)
    if evaluation_metrics is not None:
        story.append(Paragraph("4. Évaluation par rapport à une segmentation de référence", h2_style))
        eval_rows = [
            ["Métrique", "Valeur"],
            ["Dice", f"{evaluation_metrics.dice:.4f}"],
            ["IoU (Jaccard)", f"{evaluation_metrics.iou:.4f}"],
            ["Sensibilité", f"{evaluation_metrics.sensitivity:.4f}"],
            ["Précision", f"{evaluation_metrics.precision:.4f}"],
            ["Erreur absolue de volume", _fmt_num(evaluation_metrics.volume_error_abs_ml, 3, "mL")],
            ["Erreur relative de volume", _fmt_num(evaluation_metrics.volume_error_rel_pct, 2, "%")],
        ]
        story.append(_styled_table(eval_rows, col_widths=[6.0 * cm, 11.0 * cm]))

    # 5. Annotated images
    rep_indices = _select_representative_slices(segmentation, max_slices=4)
    if rep_indices:
        story.append(Paragraph("5. Coupes représentatives et superpositions", h2_style))
        story.append(
            Paragraph(
                "Légende des contours : bleu = masque cérébral, rouge = candidats hyperdenses (hémorragie), "
                "ambre = candidats hypodenses/asymétriques (ischémie), vert = régions validées par l'utilisateur.",
                body_style,
            )
        )
        story.append(Spacer(1, 0.2 * cm))

        for s_idx in rep_indices:
            prep_sl = preprocessed.slices[s_idx]
            seg_sl = segmentation.slices[s_idx]
            orig_rgb = np.stack([prep_sl.windowed] * 3, axis=-1)
            overlay_rgb = build_contour_overlay(
                prep_sl.windowed,
                seg_sl.calculated_mask,
                validated_mask=seg_sl.validated_mask,
                brain_mask=prep_sl.brain_mask if p_cfg.enable_brain_mask else None,
                hemorrhage_mask=seg_sl.hemorrhage_mask,
                ischemia_mask=seg_sl.ischemia_mask,
            )
            z_val = series.slices[s_idx].slice_location_z
            z_str = f"{z_val:.2f} mm" if z_val is not None else "N/A"
            img_table = Table(
                [
                    [
                        Paragraph(f"Coupe {s_idx + 1} (Z = {z_str}) - Fenêtrée (W={w_cfg.width:.0f}, L={w_cfg.center:.0f})", body_style),
                        Paragraph(f"Coupe {s_idx + 1} - Superposition des masques", body_style),
                    ],
                    [
                        _numpy_rgb_to_rl_image(orig_rgb, width_cm=7.8),
                        _numpy_rgb_to_rl_image(overlay_rgb, width_cm=7.8),
                    ],
                ],
                colWidths=[8.5 * cm, 8.5 * cm],
            )
            img_table.setStyle(
                TableStyle(
                    [
                        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ]
                )
            )
            story.append(img_table)
            story.append(Spacer(1, 0.25 * cm))

    # 6. Warnings, limitations, and notes
    story.append(Paragraph("6. Avertissements et limites de l'analyse", h2_style))
    combined_warnings = list(
        dict.fromkeys(
            list(series.warnings)
            + list(segmentation.warnings)
            + list(calculated_volume.warnings)
            + list(validated_volume.warnings)
        )
    )
    if combined_warnings:
        for w in combined_warnings:
            story.append(Paragraph(f"- {w}", body_style))
    else:
        story.append(Paragraph("- Aucun avertissement technique particulier signalé lors de cette session.", body_style))

    story.append(
        Paragraph(
            "- Limite méthodologique : les méthodes classiques reposent sur les densités UH et l'asymétrie "
            "hémisphérique ; elles ne suffisent pas à poser ou exclure un diagnostic d'AVC.",
            body_style,
        )
    )

    if user_notes.strip():
        story.append(Paragraph("7. Notes complémentaires de l'utilisateur", h2_style))
        story.append(Paragraph(user_notes.strip().replace("\n", "<br/>"), body_style))

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.6 * cm,
        title=f"Rapport AVC - {series.case_id}",
        author=APP_NAME,
    )
    doc.build(story)
    return out_path
