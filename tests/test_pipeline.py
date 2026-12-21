"""Automated acceptance tests covering R-01 through R-08 and core error guards."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pydicom.uid import generate_uid

from config import DEFAULT_CONFIG, HemorrhageConfig, IschemiaConfig, PreprocessingConfig, RASTER_DEFAULT_WINDOW, WindowConfig
from modules.dicom_reader import DicomLoadError, RasterImagesFoundError, load_dicom_series, load_raster_image_series
from modules.evaluation import ExamEvaluationEntry, aggregate_batch_evaluation, evaluate_segmentation
from modules.preprocessing import apply_windowing, preprocess_series
from modules.report import generate_pdf_report
from modules.segmentation import (
    apply_manual_brush,
    apply_manual_brush_line,
    build_contour_overlay,
    clear_manual_edits,
    segment_series,
    set_candidate_status,
    summarize_exam_analysis,
)
from modules.volume import compute_single_slice_volume, compute_volume_from_masks
from tests.synthetic_dicom import build_synthetic_head_phantom, write_synthetic_ct_slice


def test_r01_spatial_sorting_ignores_filenames(tmp_path: Path) -> None:
    series_dir = tmp_path / "r01_scrambled"
    build_synthetic_head_phantom(series_dir, num_slices=5, slice_thickness_mm=5.0, scramble_filenames=True)

    series = load_dicom_series(series_dir)
    z_positions = [s.slice_location_z for s in series.slices]
    assert z_positions == [0.0, 5.0, 10.0, 15.0, 20.0]
    assert series.geometry.is_spatial_order_verified is True


def test_r02_hu_conversion_per_slice_rescale(tmp_path: Path) -> None:
    study_uid = generate_uid()
    series_uid = generate_uid()

    hu0 = np.full((64, 64), 40.0, dtype=np.float32)
    hu0[10, 10] = -1000.0
    hu0[20, 20] = 75.0

    hu1 = np.full((64, 64), 30.0, dtype=np.float32)
    hu1[15, 15] = 80.0
    hu1[25, 25] = 0.0

    write_synthetic_ct_slice(
        tmp_path / "b.dcm",
        hu0,
        study_uid=study_uid,
        series_uid=series_uid,
        instance_number=1,
        z_position_mm=0.0,
        rescale_slope=1.0,
        rescale_intercept=-1024.0,
    )
    write_synthetic_ct_slice(
        tmp_path / "a.dcm",
        hu1,
        study_uid=study_uid,
        series_uid=series_uid,
        instance_number=2,
        z_position_mm=5.0,
        rescale_slope=2.0,
        rescale_intercept=-500.0,
    )

    series = load_dicom_series(tmp_path)
    assert series.is_hu_calibrated is True
    assert np.isclose(series.hu_volume[0, 10, 10], -1000.0, atol=1e-3)
    assert np.isclose(series.hu_volume[0, 20, 20], 75.0, atol=1e-3)
    assert np.isclose(series.hu_volume[1, 15, 15], 80.0, atol=1e-3)
    assert np.isclose(series.hu_volume[1, 25, 25], 0.0, atol=1e-3)
    # Raw pixels must remain distinct from calibrated HU
    assert not np.array_equal(series.raw_volume.astype(np.float32), series.hu_volume)


def test_r03_windowing_and_preprocessing_preserve_hu_matrix(tmp_path: Path) -> None:
    test_hu = np.array([[-50.0, 0.0, 40.0, 80.0, 300.0]], dtype=np.float32)
    win = apply_windowing(test_hu, width=80.0, center=40.0)
    assert win.dtype == np.uint8
    assert list(win[0]) == [0, 0, 128, 255, 255]
    # Input array untouched
    assert float(test_hu[0, 0]) == -50.0
    assert float(test_hu[0, 4]) == 300.0

    series_dir = tmp_path / "r03_series"
    build_synthetic_head_phantom(series_dir, num_slices=3)
    series = load_dicom_series(series_dir)
    hu_snapshot = series.hu_volume.copy()

    prep = preprocess_series(
        series,
        window_cfg=WindowConfig(width=80.0, center=40.0),
        prep_cfg=PreprocessingConfig(enable_median_filter=True, enable_brain_mask=True),
    )
    assert np.array_equal(series.hu_volume, hu_snapshot)
    assert prep.slices[1].windowed.dtype == np.uint8
    assert set(np.unique(prep.slices[1].brain_mask)).issubset({0, 1})

    # Independent toggle check (F-07)
    prep_no_med = preprocess_series(
        series,
        window_cfg=WindowConfig(width=80.0, center=40.0),
        prep_cfg=PreprocessingConfig(enable_median_filter=False, enable_brain_mask=False),
    )
    assert np.array_equal(prep_no_med.slices[0].windowed, prep_no_med.slices[0].filtered_display)
    assert np.all(prep_no_med.slices[0].brain_mask == 1)


def test_r04_binary_masks_detection_and_review_distinction(tmp_path: Path) -> None:
    series_dir = tmp_path / "r04_series"
    _, gt_hem, gt_isc = build_synthetic_head_phantom(series_dir, num_slices=5, size=256)
    series = load_dicom_series(series_dir)
    prep = preprocess_series(series)

    seg = segment_series(
        prep,
        hemorrhage_cfg=HemorrhageConfig(hu_min=50.0, hu_max=95.0, min_area_px=25),
        ischemia_cfg=IschemiaConfig(method="asymmetry", hu_min=10.0, hu_max=34.0, asymmetry_delta_hu=6.0, min_area_px=40),
        run_hemorrhage=True,
        run_ischemia=True,
    )

    calc_vol = seg.calculated_mask_volume
    val_vol = seg.validated_mask_volume
    assert calc_vol.shape == series.hu_volume.shape
    assert set(np.unique(calc_vol)).issubset({0, 1})
    assert set(np.unique(val_vol)).issubset({0, 1})
    # Before review, validated mask is empty while calculated mask contains candidates
    assert int(np.count_nonzero(calc_vol)) > 0
    assert int(np.count_nonzero(val_vol)) == 0

    hem_cands = [c for c in seg.all_candidates if c.anomaly_type == "hyperdense_hemorrhagic"]
    isc_cands = [c for c in seg.all_candidates if c.anomaly_type == "hypodense_ischemic"]
    assert len(hem_cands) >= 1
    assert len(isc_cands) >= 1

    # Accepting one candidate updates validated_mask while preserving calculated_mask
    assert set_candidate_status(seg, hem_cands[0].candidate_id, "accepted") is True
    assert int(np.count_nonzero(seg.validated_mask_volume)) == hem_cands[0].pixel_count
    assert int(np.count_nonzero(seg.calculated_mask_volume)) > int(np.count_nonzero(seg.validated_mask_volume))

    # Overlay output check
    overlay = build_contour_overlay(
        prep.slices[2].windowed,
        seg.slices[2].calculated_mask,
        validated_mask=seg.slices[2].validated_mask,
        brain_mask=prep.slices[2].brain_mask,
    )
    assert overlay.shape == (256, 256, 3)
    assert overlay.dtype == np.uint8

    # Exploratory kmeans check
    seg_km = segment_series(
        prep,
        ischemia_cfg=IschemiaConfig(method="kmeans", hu_min=10.0, hu_max=34.0, min_area_px=40),
        run_hemorrhage=False,
        run_ischemia=True,
    )
    assert int(np.count_nonzero(seg_km.ischemia_mask_volume)) > 0
    assert gt_hem.shape == gt_isc.shape


def test_r05_volume_exact_calculation_and_missing_geometry_warning(tmp_path: Path) -> None:
    # Direct formula check from specification: 1200 px, 0.5x0.5 mm, 5 mm => 300 mm^2, 1500 mm^3, 1.5 mL
    area_mm2, vol_mm3, vol_ml = compute_single_slice_volume(1200, 0.5, 0.5, 5.0)
    assert np.isclose(area_mm2, 300.0)
    assert np.isclose(vol_mm3, 1500.0)
    assert np.isclose(vol_ml, 1.5)

    # Full DICOM single-slice integration check
    hu = np.full((64, 64), 35.0, dtype=np.float32)
    single_dir = tmp_path / "r05_single"
    write_synthetic_ct_slice(
        single_dir / "slice.dcm",
        hu,
        study_uid=generate_uid(),
        series_uid=generate_uid(),
        instance_number=1,
        z_position_mm=0.0,
        pixel_spacing_yx=(0.5, 0.5),
        slice_thickness_mm=5.0,
    )
    series = load_dicom_series(single_dir)
    mask = np.zeros((1, 64, 64), dtype=np.uint8)
    mask[0, :30, :40] = 1  # 30 * 40 = 1200 pixels
    vol_rep = compute_volume_from_masks(mask, series.geometry)
    assert vol_rep.is_valid is True
    assert vol_rep.total_pixels == 1200
    assert np.isclose(vol_rep.total_area_mm2 or 0.0, 300.0)
    assert np.isclose(vol_rep.total_volume_mm3 or 0.0, 1500.0)
    assert np.isclose(vol_rep.total_volume_ml or 0.0, 1.5)

    # Missing PixelSpacing must block physical volume and emit warning
    missing_dir = tmp_path / "r05_missing_spacing"
    write_synthetic_ct_slice(
        missing_dir / "slice.dcm",
        hu,
        study_uid=generate_uid(),
        series_uid=generate_uid(),
        instance_number=1,
        z_position_mm=0.0,
        include_pixel_spacing=False,
    )
    bad_series = load_dicom_series(missing_dir)
    assert bad_series.geometry.is_volume_valid is False
    bad_vol = compute_volume_from_masks(mask, bad_series.geometry)
    assert bad_vol.is_valid is False
    assert bad_vol.total_volume_ml is None
    assert len(bad_vol.warnings) > 0


def test_r06_invalid_inputs_rejected_cleanly(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(DicomLoadError, match="vide"):
        load_dicom_series(empty_dir)

    png_dir = tmp_path / "png_only"
    png_dir.mkdir()
    Image.fromarray(np.zeros((32, 32), dtype=np.uint8)).save(png_dir / "scan.png")
    with pytest.raises(DicomLoadError, match="PNG/JPG"):
        load_dicom_series(png_dir)

    bad_dcm_dir = tmp_path / "corrupt"
    bad_dcm_dir.mkdir()
    (bad_dcm_dir / "broken.dcm").write_bytes(b"NOT_A_DICOM_FILE")
    with pytest.raises(DicomLoadError, match="DICOM"):
        load_dicom_series(bad_dcm_dir)

    mr_dir = tmp_path / "mr_modality"
    write_synthetic_ct_slice(
        mr_dir / "mr.dcm",
        np.zeros((32, 32), dtype=np.float32),
        study_uid=generate_uid(),
        series_uid=generate_uid(),
        instance_number=1,
        z_position_mm=0.0,
        modality="MR",
    )
    with pytest.raises(DicomLoadError, match="Modalité"):
        load_dicom_series(mr_dir)

    mixed_dir = tmp_path / "mixed"
    study = generate_uid()
    write_synthetic_ct_slice(
        mixed_dir / "s1.dcm",
        np.zeros((32, 32), dtype=np.float32),
        study_uid=study,
        series_uid=generate_uid(),
        instance_number=1,
        z_position_mm=0.0,
    )
    write_synthetic_ct_slice(
        mixed_dir / "s2.dcm",
        np.zeros((32, 32), dtype=np.float32),
        study_uid=study,
        series_uid=generate_uid(),
        instance_number=2,
        z_position_mm=5.0,
    )
    with pytest.raises(DicomLoadError, match="Série mixte"):
        load_dicom_series(mixed_dir)


def test_r07_evaluation_metrics_dice_iou_volume_error(tmp_path: Path) -> None:
    series_dir = tmp_path / "r07_series"
    _, gt_hem, _ = build_synthetic_head_phantom(series_dir, num_slices=5, size=256)
    series = load_dicom_series(series_dir)
    prep = preprocess_series(series)
    seg = segment_series(prep, run_hemorrhage=True, run_ischemia=False)

    exact = evaluate_segmentation(gt_hem, gt_hem, geometry=series.geometry)
    assert np.isclose(exact.dice, 1.0)
    assert np.isclose(exact.iou, 1.0)
    assert np.isclose(exact.sensitivity, 1.0)
    assert np.isclose(exact.specificity, 1.0)
    assert np.isclose(exact.precision, 1.0)
    assert np.isclose(exact.volume_error_abs_ml or 0.0, 0.0)

    metrics = evaluate_segmentation(seg.hemorrhage_mask_volume, gt_hem, geometry=series.geometry)
    assert 0.7 <= metrics.dice <= 1.0
    assert 0.6 <= metrics.iou <= 1.0
    assert 0.9 <= metrics.specificity <= 1.0
    assert metrics.volume_error_abs_ml is not None

    summary = summarize_exam_analysis(seg, series.geometry)
    assert summary.suspected_type_label == "Hémorragie suspectée"
    assert summary.total_volume_ml is not None and summary.total_volume_ml > 0
    assert summary.largest_zone_volume_ml is not None and summary.largest_zone_volume_ml > 0
    assert summary.affected_slices_text != "Aucune"


def test_r08_pdf_report_export(tmp_path: Path) -> None:
    series_dir = tmp_path / "r08_series"
    _, gt_hem, _ = build_synthetic_head_phantom(series_dir, num_slices=5, size=256)
    series = load_dicom_series(series_dir)
    prep = preprocess_series(series)
    seg = segment_series(prep, run_hemorrhage=True, run_ischemia=True)
    for c in seg.all_candidates[:1]:
        set_candidate_status(seg, c.candidate_id, "accepted")

    calc_vol = compute_volume_from_masks(seg.calculated_mask_volume, series.geometry, label="Calculées")
    val_vol = compute_volume_from_masks(seg.validated_mask_volume, series.geometry, label="Validées")
    metrics = evaluate_segmentation(seg.hemorrhage_mask_volume, gt_hem, geometry=series.geometry)

    pdf_out = tmp_path / "rapport_test.pdf"
    generated = generate_pdf_report(
        output_path=pdf_out,
        series=series,
        preprocessed=prep,
        segmentation=seg,
        calculated_volume=calc_vol,
        validated_volume=val_vol,
        app_config=DEFAULT_CONFIG,
        user_notes="Test automatisé de génération de rapport.",
        evaluation_metrics=metrics,
    )
    assert generated.exists()
    raw_bytes = generated.read_bytes()
    assert raw_bytes.startswith(b"%PDF-")
    assert len(raw_bytes) > 5000


def test_nested_dicom_folder_discovery(tmp_path: Path) -> None:
    nested = tmp_path / "patient_dir" / "study_01" / "series_01"
    build_synthetic_head_phantom(nested, num_slices=3, size=128)
    series = load_dicom_series(tmp_path / "patient_dir")
    assert series.geometry.num_slices == 3
    assert series.is_hu_calibrated is True


def test_exploratory_raster_jpeg_mode_blocks_physical_units(tmp_path: Path) -> None:
    raster_dir = tmp_path / "jpegs"
    raster_dir.mkdir()
    size = 256
    yy, xx = np.ogrid[:size, :size]
    cy, cx = size / 2.0, size / 2.0
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)

    img = np.zeros((size, size), dtype=np.uint8)
    img[(dist <= size * 0.39) & (dist > size * 0.34)] = 250  # skull rim
    img[dist <= size * 0.34] = 105  # brain parenchyma
    img[np.sqrt((yy - (cy - 20)) ** 2 + (xx - (cx - 35)) ** 2) <= 14] = 205  # hyperdense region
    img[np.sqrt((yy - (cy + 20)) ** 2 + (xx - (cx + 35)) ** 2) <= 16] = 55   # hypodense region

    Image.fromarray(img).save(raster_dir / "image4.jpeg")
    Image.fromarray(img).save(raster_dir / "image10.jpeg")

    # Strict DICOM import must still refuse JPEG files (R-06)
    with pytest.raises(RasterImagesFoundError):
        load_dicom_series(raster_dir)

    # Exploratory visual mode loads naturally sorted JPEGs without fake HU or volume
    series = load_raster_image_series(raster_dir)
    assert [s.file_path.name for s in series.slices] == ["image4.jpeg", "image10.jpeg"]
    assert series.is_hu_calibrated is False
    assert series.geometry.is_volume_valid is False

    prep = preprocess_series(series, window_cfg=RASTER_DEFAULT_WINDOW)
    seg = segment_series(prep, run_hemorrhage=True, run_ischemia=True)
    assert int(np.count_nonzero(seg.hemorrhage_mask_volume)) > 0
    assert int(np.count_nonzero(seg.ischemia_mask_volume)) > 0

    vol = compute_volume_from_masks(seg.calculated_mask_volume, series.geometry)
    assert vol.is_valid is False
    assert vol.total_volume_ml is None

    pdf = generate_pdf_report(
        tmp_path / "raster_report.pdf",
        series,
        prep,
        seg,
        vol,
        vol,
        DEFAULT_CONFIG,
    )
    assert pdf.exists() and pdf.read_bytes().startswith(b"%PDF-")


def test_manual_brush_stroke_and_clear(tmp_path: Path) -> None:
    series_dir = tmp_path / "brush_series"
    build_synthetic_head_phantom(series_dir, num_slices=3, size=128)
    series = load_dicom_series(series_dir)
    prep = preprocess_series(series)
    seg = segment_series(prep, run_hemorrhage=True, run_ischemia=False)

    sl0 = seg.slices[0]
    assert sl0.has_manual_edits is False
    apply_manual_brush(sl0, 64, 64, radius_px=4, erase=False)
    apply_manual_brush_line(sl0, 64, 64, 74, 64, radius_px=4, erase=False)
    assert sl0.has_manual_edits is True
    assert int(np.count_nonzero(sl0.validated_mask)) > 0

    clear_manual_edits(seg)
    assert sl0.has_manual_edits is False
    assert int(np.count_nonzero(sl0.validated_mask)) == 0


def test_batch_evaluation_aggregation_and_confusion_matrix(tmp_path: Path) -> None:
    pos_dir = tmp_path / "pos_case"
    _, gt_hem, _ = build_synthetic_head_phantom(pos_dir, num_slices=5, size=128)
    s_pos = load_dicom_series(pos_dir)
    seg_pos = segment_series(preprocess_series(s_pos), run_hemorrhage=True, run_ischemia=False)
    m_pos = evaluate_segmentation(seg_pos.calculated_mask_volume, gt_hem, geometry=s_pos.geometry)

    neg_dir = tmp_path / "neg_case"
    build_synthetic_head_phantom(neg_dir, num_slices=3, size=128)
    s_neg = load_dicom_series(neg_dir)
    empty_pred = np.zeros_like(s_neg.hu_volume, dtype=np.uint8)
    empty_ref = np.zeros_like(s_neg.hu_volume, dtype=np.uint8)
    m_neg = evaluate_segmentation(empty_pred, empty_ref, geometry=s_neg.geometry)

    batch = aggregate_batch_evaluation(
        [
            ExamEvaluationEntry("pos_case", True, True, "Lésion présente", "Hémorragie suspectée", "3,0 mL", m_pos, 0.4),
            ExamEvaluationEntry("neg_case", False, False, "Sain", "Aucun signal suspect majeur", "0,0 mL", m_neg, 0.2),
        ]
    )
    assert batch.case_tp == 1
    assert batch.case_tn == 1
    assert batch.case_fp == 0
    assert batch.case_fn == 0
    assert np.isclose(batch.case_sensitivity or 0.0, 1.0)
    assert np.isclose(batch.case_specificity or 0.0, 1.0)
    assert np.isclose(batch.mean_elapsed_seconds or 0.0, 0.3)


def test_local_auth_register_login_and_errors(tmp_path: Path) -> None:
    from modules.auth import AuthError, LocalAuthStore

    store = LocalAuthStore(tmp_path / "users.db")
    assert store.has_users() is False
    assert store.last_username() == ""

    with pytest.raises(AuthError):
        store.register("ab", "1234")
    with pytest.raises(AuthError):
        store.register("dr kossi", "1234")
    with pytest.raises(AuthError):
        store.register("drkossi", "12")

    acc = store.register("drkossi", "secret99", full_name="Dr. Kossi")
    assert acc.username == "drkossi"
    assert acc.full_name == "Dr. Kossi"
    assert store.has_users() is True
    assert store.last_username() == "drkossi"

    with pytest.raises(AuthError):
        store.register("DRKOSSI", "otherpass")
    with pytest.raises(AuthError):
        store.authenticate("drkossi", "wrongpass")
    with pytest.raises(AuthError):
        store.authenticate("unknown", "secret99")

    logged = store.authenticate("drkossi", "secret99")
    assert logged.user_id == acc.user_id
    assert logged.full_name == "Dr. Kossi"
