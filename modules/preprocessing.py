"""Image windowing, noise filtering, and brain parenchyma extraction."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from config import PreprocessingConfig, WindowConfig
from modules.dicom_reader import DicomSeries


@dataclass
class PreprocessedSlice:
    """Outputs of each preprocessing step for one CT slice (original UH stays untouched)."""

    windowed: np.ndarray  # uint8 [0..255]
    filtered_display: np.ndarray  # uint8 [0..255]
    hu_working: np.ndarray  # float32 working matrix for segmentation
    brain_mask: np.ndarray  # uint8 strictly {0, 1}
    window_width: float
    window_center: float
    median_applied: bool
    brain_mask_applied: bool


@dataclass
class PreprocessedSeries:
    """Preprocessed stack aligned slice-for-slice with a DicomSeries."""

    slices: tuple[PreprocessedSlice, ...]
    config: PreprocessingConfig
    window: WindowConfig
    is_hu_calibrated: bool = True

    @property
    def windowed_volume(self) -> np.ndarray:
        return np.stack([s.windowed for s in self.slices], axis=0)

    @property
    def filtered_display_volume(self) -> np.ndarray:
        return np.stack([s.filtered_display for s in self.slices], axis=0)

    @property
    def hu_working_volume(self) -> np.ndarray:
        return np.stack([s.hu_working for s in self.slices], axis=0)

    @property
    def brain_mask_volume(self) -> np.ndarray:
        return np.stack([s.brain_mask for s in self.slices], axis=0)


def apply_windowing(
    hu_slice: np.ndarray,
    width: float = 80.0,
    center: float = 40.0,
) -> np.ndarray:
    """Clip HU values to [L - W/2, L + W/2] and scale to uint8 [0, 255] without altering input."""
    if width <= 0:
        raise ValueError(f"La largeur de fenêtre W doit être strictement positive (reçu : {width}).")

    hu_min = float(center) - float(width) / 2.0
    hu_max = float(center) + float(width) / 2.0

    clipped = np.clip(hu_slice.astype(np.float32, copy=True), hu_min, hu_max)
    scaled = ((clipped - hu_min) / float(width)) * 255.0
    return np.rint(scaled).astype(np.uint8)


def apply_median_filter(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Apply an OpenCV median filter on a working copy without mutating the source array."""
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError(f"La taille du noyau médian doit être impaire >= 3 (reçu : {kernel_size}).")

    working = np.array(image, copy=True)
    if working.dtype not in (np.uint8, np.uint16, np.float32):
        working = working.astype(np.float32)

    if working.dtype == np.float32 and kernel_size > 5:
        raise ValueError("Le filtre médian OpenCV sur float32 supporte uniquement un noyau 3 ou 5.")

    return cv2.medianBlur(working, int(kernel_size))


def _fill_binary_holes(mask_u8: np.ndarray) -> np.ndarray:
    """Fill interior holes in a {0, 1} uint8 mask using OpenCV flood-fill from border."""
    h, w = mask_u8.shape
    padded = np.zeros((h + 2, w + 2), dtype=np.uint8)
    padded[1:-1, 1:-1] = (mask_u8 > 0).astype(np.uint8) * 255

    flood = padded.copy()
    cv2.floodFill(flood, None, (0, 0), 255)
    flood_inner = flood[1:-1, 1:-1]
    holes = cv2.bitwise_not(flood_inner)
    filled = ((mask_u8 > 0) | (holes > 0)).astype(np.uint8)
    return filled


def _select_brain_component(eroded_u8: np.ndarray) -> np.ndarray:
    """Select the dominant intracranial component, avoiding exterior border artifacts when possible."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(eroded_u8, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(eroded_u8, dtype=np.uint8)

    h, w = eroded_u8.shape
    internal_candidates: list[tuple[int, int]] = []
    all_candidates: list[tuple[int, int]] = []

    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area <= 0:
            continue
        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        bw = int(stats[label_id, cv2.CC_STAT_WIDTH])
        bh = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        touches_border = x == 0 or y == 0 or (x + bw) >= w or (y + bh) >= h

        all_candidates.append((area, label_id))
        if not touches_border:
            internal_candidates.append((area, label_id))

    if not all_candidates:
        return np.zeros_like(eroded_u8, dtype=np.uint8)

    max_any_area = max(area for area, _ in all_candidates)
    if internal_candidates:
        best_internal_area, best_internal_id = max(internal_candidates)
        # Prefer interior cranial component unless it is tiny noise compared to the main tissue block.
        if best_internal_area >= 0.15 * max_any_area:
            return (labels == best_internal_id).astype(np.uint8)

    _, best_id = max(all_candidates)
    return (labels == best_id).astype(np.uint8)


def extract_brain_mask(
    hu_slice: np.ndarray,
    cfg: PreprocessingConfig | None = None,
    is_hu_calibrated: bool = True,
) -> np.ndarray:
    """Isolate brain parenchyma via thresholding, erosion, connected components, and dilation.

    Uses Hounsfield bounds when calibrated, or exploratory 0-255 intensity bounds for PNG/JPG.
    Returns a binary uint8 mask containing strictly {0, 1}.
    """
    p_cfg = cfg or PreprocessingConfig()
    v_min = float(p_cfg.brain_hu_min if is_hu_calibrated else p_cfg.raster_brain_min)
    v_max = float(p_cfg.brain_hu_max if is_hu_calibrated else p_cfg.raster_brain_max)
    soft_tissue = ((hu_slice >= v_min) & (hu_slice <= v_max)).astype(np.uint8)

    if int(np.count_nonzero(soft_tissue)) == 0:
        return np.zeros(hu_slice.shape, dtype=np.uint8)

    k = max(3, int(p_cfg.morph_kernel_size))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    working = soft_tissue
    if p_cfg.erode_iterations > 0:
        working = cv2.erode(working, kernel, iterations=int(p_cfg.erode_iterations))

    if int(np.count_nonzero(working)) == 0:
        # Fallback without erosion for very small synthetic phantoms.
        working = soft_tissue

    brain = _select_brain_component(working)
    if int(np.count_nonzero(brain)) == 0:
        return np.zeros(hu_slice.shape, dtype=np.uint8)

    if p_cfg.dilate_iterations > 0:
        brain = cv2.dilate(brain, kernel, iterations=int(p_cfg.dilate_iterations))
        upper_guard = v_max + (20.0 if is_hu_calibrated else 8.0)
        brain = (brain & (hu_slice < upper_guard).astype(np.uint8)).astype(np.uint8)

    if p_cfg.fill_holes:
        brain = _fill_binary_holes(brain)

    return (brain > 0).astype(np.uint8)


def preprocess_slice(
    hu_slice: np.ndarray,
    window_cfg: WindowConfig | None = None,
    prep_cfg: PreprocessingConfig | None = None,
    is_hu_calibrated: bool = True,
) -> PreprocessedSlice:
    """Run windowing, optional 3x3 median filtering, and optional brain extraction on one slice."""
    w_cfg = window_cfg or WindowConfig()
    p_cfg = prep_cfg or PreprocessingConfig()

    windowed = apply_windowing(hu_slice, width=w_cfg.width, center=w_cfg.center)

    if p_cfg.enable_median_filter:
        filtered_display = apply_median_filter(windowed, kernel_size=p_cfg.median_kernel_size)
        hu_working = apply_median_filter(hu_slice.astype(np.float32, copy=True), kernel_size=p_cfg.median_kernel_size)
    else:
        filtered_display = windowed.copy()
        hu_working = hu_slice.astype(np.float32, copy=True)

    if p_cfg.enable_brain_mask:
        brain_mask = extract_brain_mask(hu_working, p_cfg, is_hu_calibrated=is_hu_calibrated)
    else:
        brain_mask = np.ones(hu_slice.shape, dtype=np.uint8)

    return PreprocessedSlice(
        windowed=windowed,
        filtered_display=filtered_display,
        hu_working=hu_working,
        brain_mask=(brain_mask > 0).astype(np.uint8),
        window_width=float(w_cfg.width),
        window_center=float(w_cfg.center),
        median_applied=bool(p_cfg.enable_median_filter),
        brain_mask_applied=bool(p_cfg.enable_brain_mask),
    )


def preprocess_series(
    series: DicomSeries,
    window_cfg: WindowConfig | None = None,
    prep_cfg: PreprocessingConfig | None = None,
) -> PreprocessedSeries:
    """Preprocess every slice in a DicomSeries while keeping series.hu_volume untouched."""
    w_cfg = window_cfg or WindowConfig()
    p_cfg = prep_cfg or PreprocessingConfig()
    processed = tuple(
        preprocess_slice(
            series.hu_volume[idx],
            window_cfg=w_cfg,
            prep_cfg=p_cfg,
            is_hu_calibrated=series.is_hu_calibrated,
        )
        for idx in range(series.hu_volume.shape[0])
    )
    return PreprocessedSeries(
        slices=processed,
        config=p_cfg,
        window=w_cfg,
        is_hu_calibrated=series.is_hu_calibrated,
    )
