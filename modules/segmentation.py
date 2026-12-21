"""Classical lesion candidate detection, binary masking, and human review state."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage
from sklearn.cluster import KMeans

from config import HemorrhageConfig, IschemiaConfig
from modules.dicom_reader import SeriesGeometry
from modules.preprocessing import PreprocessedSeries
from modules.volume import VolumeReport, compute_volume_from_masks


@dataclass
class CandidateRegion:
    """Metadata and review status for one detected candidate component on a slice."""

    candidate_id: int
    slice_index: int
    anomaly_type: str  # "hyperdense_hemorrhagic" | "hypodense_ischemic"
    anomaly_label_fr: str
    pixel_count: int
    mean_hu: float
    min_hu: float
    max_hu: float
    centroid_yx: tuple[float, float]
    bbox_xywh: tuple[int, int, int, int]
    location_label: str
    status: str = "calculated"  # "calculated" | "accepted" | "rejected"


@dataclass
class SliceSegmentation:
    """Segmentation masks, candidate list, and manual edit overlay for one slice."""

    slice_index: int
    hemorrhage_mask: np.ndarray  # uint8 {0, 1}
    ischemia_mask: np.ndarray  # uint8 {0, 1}
    calculated_mask: np.ndarray  # uint8 {0, 1} union of all auto candidates
    label_map: np.ndarray  # int32, 0 = background, >0 = candidate_id
    manual_add_mask: np.ndarray  # uint8 {0, 1}
    manual_erase_mask: np.ndarray  # uint8 {0, 1}
    candidates: list[CandidateRegion] = field(default_factory=list)
    has_manual_edits: bool = False

    @property
    def validated_mask(self) -> np.ndarray:
        """Return uint8 {0, 1} mask containing only user-accepted regions and manual edits."""
        mask = np.zeros_like(self.calculated_mask, dtype=np.uint8)
        for cand in self.candidates:
            if cand.status == "accepted":
                mask[self.label_map == cand.candidate_id] = 1
        if self.has_manual_edits:
            mask = ((mask | self.manual_add_mask) & (1 - self.manual_erase_mask)).astype(np.uint8)
        return (mask > 0).astype(np.uint8)


@dataclass
class SeriesSegmentation:
    """Full segmentation output across all slices, with traceable parameters."""

    slices: tuple[SliceSegmentation, ...]
    hemorrhage_config: HemorrhageConfig
    ischemia_config: IschemiaConfig
    run_hemorrhage: bool
    run_ischemia: bool
    is_hu_calibrated: bool = True
    warnings: tuple[str, ...] = field(default_factory=tuple)

    @property
    def calculated_mask_volume(self) -> np.ndarray:
        return np.stack([s.calculated_mask for s in self.slices], axis=0)

    @property
    def validated_mask_volume(self) -> np.ndarray:
        return np.stack([s.validated_mask for s in self.slices], axis=0)

    @property
    def hemorrhage_mask_volume(self) -> np.ndarray:
        return np.stack([s.hemorrhage_mask for s in self.slices], axis=0)

    @property
    def ischemia_mask_volume(self) -> np.ndarray:
        return np.stack([s.ischemia_mask for s in self.slices], axis=0)

    @property
    def all_candidates(self) -> list[CandidateRegion]:
        items: list[CandidateRegion] = []
        for s in self.slices:
            items.extend(s.candidates)
        return items

    @property
    def has_manual_edits(self) -> bool:
        return any(s.has_manual_edits for s in self.slices)


def _describe_location(centroid_x: float, brain_mask: np.ndarray) -> str:
    """Estimate hemisphere side relative to the brain parenchyma centroid."""
    ys, xs = np.nonzero(brain_mask)
    if len(xs) == 0:
        return "Localisation indéterminée"
    mid_x = float(np.mean(xs))
    margin = max(8.0, 0.04 * float(np.max(xs) - np.min(xs)))
    if centroid_x < mid_x - margin:
        return "Côté gauche de l'image (hémisphère droit si axial standard)"
    if centroid_x > mid_x + margin:
        return "Côté droit de l'image (hémisphère gauche si axial standard)"
    return "Zone médiane / centrale"


def _filter_connected_components(
    raw_mask_u8: np.ndarray,
    min_area_px: int,
    morph_kernel_size: int,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, tuple[float, float], tuple[int, int, int, int]]]]:
    """Apply morphological cleaning and filter small parasitic components.

    Returns (clean_binary_u8, filtered_labels_i32, component_summaries).
    """
    binary = (raw_mask_u8 > 0).astype(np.uint8)
    if int(np.count_nonzero(binary)) == 0:
        zeros = np.zeros_like(binary, dtype=np.uint8)
        return zeros, zeros.astype(np.int32), []

    k = max(3, int(morph_kernel_size))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    out_mask = np.zeros_like(binary, dtype=np.uint8)
    out_labels = np.zeros_like(labels, dtype=np.int32)
    kept: list[tuple[int, int, tuple[float, float], tuple[int, int, int, int]]] = []

    next_id = 1
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < int(min_area_px):
            continue
        comp = labels == label_id
        out_mask[comp] = 1
        out_labels[comp] = next_id
        cx, cy = float(centroids[label_id, 0]), float(centroids[label_id, 1])
        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        w = int(stats[label_id, cv2.CC_STAT_WIDTH])
        h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        kept.append((next_id, area, (cy, cx), (x, y, w, h)))
        next_id += 1

    return out_mask, out_labels, kept


def _erode_margin(mask_u8: np.ndarray, pixels: int) -> np.ndarray:
    """Shrink a binary mask inward by `pixels` to exclude skull/border partial-volume edge."""
    if pixels <= 0 or int(np.count_nonzero(mask_u8)) == 0:
        return (mask_u8 > 0).astype(np.uint8)
    k = 2 * int(pixels) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    eroded = cv2.erode((mask_u8 > 0).astype(np.uint8), kernel, iterations=1)
    return eroded if int(np.count_nonzero(eroded)) > 0 else (mask_u8 > 0).astype(np.uint8)


def segment_hemorrhage_slice(
    hu_slice: np.ndarray,
    brain_mask: np.ndarray,
    cfg: HemorrhageConfig | None = None,
    is_hu_calibrated: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, tuple[float, float], tuple[int, int, int, int]]]]:
    """Detect hyperdense candidate regions inside the brain mask with skull-edge safety margin."""
    h_cfg = cfg or HemorrhageConfig()
    brain_u8 = (brain_mask > 0).astype(np.uint8)
    brain_vals = hu_slice[brain_u8 > 0]
    if len(brain_vals) == 0:
        zeros = np.zeros_like(brain_u8, dtype=np.uint8)
        return zeros, zeros.astype(np.int32), []

    # Exclude 1-3 px inner border near cranial vault to suppress bone partial-volume false positives.
    margin_px = max(1, min(hu_slice.shape) // 130)
    search_mask = _erode_margin(brain_u8, margin_px) > 0

    if is_hu_calibrated:
        low = float(h_cfg.hu_min)
        high = float(h_cfg.hu_max)
        min_area = int(h_cfg.min_area_px)
    else:
        brain_med = float(np.median(brain_vals))
        low = max(float(h_cfg.raster_min), brain_med + float(h_cfg.raster_brain_delta))
        high = float(h_cfg.raster_max)
        min_area = max(int(h_cfg.min_area_px), int(round(0.0014 * len(brain_vals))))

    raw = (search_mask & (hu_slice >= low) & (hu_slice <= high)).astype(np.uint8)
    return _filter_connected_components(raw, min_area, h_cfg.morph_kernel_size)


def _normalized_brain_blur(hu_slice: np.ndarray, valid_mask: np.ndarray, ksize: int = 11) -> np.ndarray:
    """Compute local mean strictly over valid parenchyma pixels, ignoring CSF/blood/skull."""
    mask_f = (valid_mask > 0).astype(np.float32)
    masked_hu = hu_slice.astype(np.float32) * mask_f
    num = cv2.blur(masked_hu, (ksize, ksize))
    den = cv2.blur(mask_f, (ksize, ksize))
    out = np.zeros_like(masked_hu, dtype=np.float32)
    valid = den > 1e-4
    out[valid] = num[valid] / den[valid]
    return out


def _estimate_symmetry_axis(brain_mask: np.ndarray) -> tuple[float, float, float, float]:
    """Return (cx, cy, nx, ny) defining the brain symmetry midline normal for reflection."""
    ys, xs = np.nonzero(brain_mask > 0)
    cx = float(np.mean(xs))
    cy = float(np.mean(ys))
    m = cv2.moments((brain_mask > 0).astype(np.uint8))
    if m["m00"] <= 0:
        return cx, cy, 1.0, 0.0

    mu20 = float(m["mu20"] / m["m00"])
    mu02 = float(m["mu02"] / m["m00"])
    mu11 = float(m["mu11"] / m["m00"])
    cov = np.array([[mu20, mu11], [mu11, mu02]], dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(cov)
    lam_min, lam_max = float(eigvals[0]), float(eigvals[1])

    # Keep exact vertical symmetry for circular/isotropic phantoms or extreme aspect artifacts.
    if lam_min <= 1e-6 or (lam_max / lam_min) < 1.12:
        return cx, cy, 1.0, 0.0

    # Principal eigenvector is midline; minor eigenvector is its normal.
    nx, ny = float(eigvecs[0, 0]), float(eigvecs[1, 0])
    if nx < 0:
        nx, ny = -nx, -ny
    # Cap realistic axial head tilt to +-35 deg (cos(35 deg) ~= 0.819).
    if abs(nx) < 0.819:
        return cx, cy, 1.0, 0.0
    return cx, cy, nx, ny


def _mirror_across_axis(
    array: np.ndarray,
    cx: float,
    cy: float,
    nx: float,
    ny: float,
    interpolation: int,
) -> np.ndarray:
    """Reflect a 2D array across the line through (cx, cy) with unit normal (nx, ny)."""
    h, w = array.shape[:2]
    c_dot_n = cx * nx + cy * ny
    matrix = np.array(
        [
            [1.0 - 2.0 * nx * nx, -2.0 * nx * ny, 2.0 * c_dot_n * nx],
            [-2.0 * nx * ny, 1.0 - 2.0 * ny * ny, 2.0 * c_dot_n * ny],
        ],
        dtype=np.float32,
    )
    return cv2.warpAffine(array, matrix, (w, h), flags=interpolation, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def segment_ischemia_slice(
    hu_slice: np.ndarray,
    brain_mask: np.ndarray,
    cfg: IschemiaConfig | None = None,
    is_hu_calibrated: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, tuple[float, float], tuple[int, int, int, int]]]]:
    """Detect hypodense / asymmetric candidate regions inside the brain mask."""
    i_cfg = cfg or IschemiaConfig()
    brain = brain_mask > 0
    brain_vals = hu_slice[brain]
    if len(brain_vals) < max(100, i_cfg.min_area_px):
        zeros = np.zeros_like(brain_mask, dtype=np.uint8)
        return zeros, zeros.astype(np.int32), []

    brain_med = float(np.median(brain_vals))
    if is_hu_calibrated:
        i_min = float(i_cfg.hu_min)
        i_max = float(i_cfg.hu_max)
        delta_req = float(i_cfg.asymmetry_delta_hu)
        hyper_guard = 48.0
        min_area = int(i_cfg.min_area_px)
    else:
        # Avoid flagging near-black background/deep ventricles (< brain_med - 55) as ischemic parenchyma.
        i_min = max(float(i_cfg.raster_min), brain_med - 55.0)
        i_max = min(float(i_cfg.raster_max), brain_med - 6.0)
        delta_req = float(i_cfg.raster_asymmetry_delta)
        hyper_guard = brain_med + 26.0
        min_area = max(int(i_cfg.min_area_px), int(round(0.0025 * len(brain_vals))))

    if i_min >= i_max:
        zeros = np.zeros_like(brain_mask, dtype=np.uint8)
        return zeros, zeros.astype(np.int32), []

    method = i_cfg.method.lower().strip()
    if method == "kmeans":
        values = brain_vals.reshape(-1, 1).astype(np.float32)
        unique_count = int(len(np.unique(values)))
        if unique_count < 2:
            zeros = np.zeros_like(brain_mask, dtype=np.uint8)
            return zeros, zeros.astype(np.int32), []
        n_clusters = min(max(2, int(i_cfg.kmeans_clusters)), unique_count)
        km = KMeans(n_clusters=n_clusters, n_init=5, random_state=42)
        cluster_ids = km.fit_predict(values)
        centers = km.cluster_centers_.ravel()
        valid_clusters = [
            idx for idx, c in enumerate(centers) if i_min <= float(c) <= i_max
        ]
        raw = np.zeros_like(brain_mask, dtype=np.uint8)
        if valid_clusters:
            target_idx = min(valid_clusters, key=lambda idx: centers[idx])
            selected = np.isin(cluster_ids, [target_idx])
            raw_vals = np.zeros(len(values), dtype=np.uint8)
            raw_vals[selected] = 1
            raw[brain] = raw_vals
        raw = (
            raw & ((hu_slice >= i_min) & (hu_slice <= i_max)).astype(np.uint8)
        ).astype(np.uint8)
        return _filter_connected_components(raw, min_area, i_cfg.morph_kernel_size)

    # Inter-hemispheric comparison along tilted symmetry axis:
    # 1) Erode outer cortical sulci margin (2-4 px) to limit peripheral sulcal false positives.
    margin_px = max(2, min(hu_slice.shape) // 130)
    interior = _erode_margin(brain.astype(np.uint8), margin_px) > 0

    # 2) Exclude hyperdense clots and pure CSF from the reference parenchyma map
    # so a bright hemorrhage cannot artificially create a fake mirrored ischemia!
    ref_valid = brain & (hu_slice <= hyper_guard) & (hu_slice >= i_min)
    if int(np.count_nonzero(ref_valid)) < 100:
        ref_valid = brain

    blur_k = max(7, min(17, (min(hu_slice.shape) // 32) | 1))
    smoothed_ref = _normalized_brain_blur(hu_slice, ref_valid, ksize=blur_k)
    smoothed_test = _normalized_brain_blur(hu_slice, brain, ksize=max(7, blur_k - 4))

    cx, cy, nx, ny = _estimate_symmetry_axis(brain)
    mirrored_ref = _mirror_across_axis(smoothed_ref, cx, cy, nx, ny, cv2.INTER_LINEAR)
    mirrored_valid = _mirror_across_axis(ref_valid.astype(np.uint8), cx, cy, nx, ny, cv2.INTER_NEAREST) > 0

    comparable = interior & mirrored_valid
    hu_drop = mirrored_ref - smoothed_test
    raw = (
        comparable
        & (hu_slice >= i_min)
        & (hu_slice <= i_max)
        & (smoothed_test <= brain_med - 0.55 * delta_req)
        & (hu_drop >= delta_req)
    ).astype(np.uint8)

    return _filter_connected_components(raw, min_area, i_cfg.morph_kernel_size)


def segment_series(
    preprocessed: PreprocessedSeries,
    hemorrhage_cfg: HemorrhageConfig | None = None,
    ischemia_cfg: IschemiaConfig | None = None,
    run_hemorrhage: bool = True,
    run_ischemia: bool = True,
) -> SeriesSegmentation:
    """Run candidate segmentation over every slice in a PreprocessedSeries."""
    h_cfg = hemorrhage_cfg or HemorrhageConfig()
    i_cfg = ischemia_cfg or IschemiaConfig()
    is_hu = preprocessed.is_hu_calibrated

    warnings: list[str] = []
    if not is_hu:
        warnings.append(
            "Analyse effectuée en intensité visuelle (0-255) sur image PNG/JPG : seuils non calibrés en UH."
        )
    if run_hemorrhage:
        warnings.append(
            "Piste hyperdense : les calcifications, structures osseuses proches ou artefacts peuvent provoquer des faux positifs."
        )
    if run_ischemia:
        warnings.append(
            "Piste hypodense/asymétrique : l'ischémie précoce est subtile sur scanner et la comparaison suppose une symétrie cérébrale."
        )

    next_global_id = 1
    slice_results: list[SliceSegmentation] = []

    for s_idx, prep_slice in enumerate(preprocessed.slices):
        hu = prep_slice.hu_working
        brain = prep_slice.brain_mask
        h, w = hu.shape

        hem_mask = np.zeros((h, w), dtype=np.uint8)
        isc_mask = np.zeros((h, w), dtype=np.uint8)
        label_map = np.zeros((h, w), dtype=np.int32)
        candidates: list[CandidateRegion] = []

        if run_hemorrhage:
            hem_mask, hem_labels, hem_comps = segment_hemorrhage_slice(
                hu, brain, h_cfg, is_hu_calibrated=is_hu
            )
            for local_id, area, centroid_yx, bbox in hem_comps:
                comp_pixels = hem_labels == local_id
                hu_vals = hu[comp_pixels]
                cid = next_global_id
                next_global_id += 1
                label_map[comp_pixels] = cid
                candidates.append(
                    CandidateRegion(
                        candidate_id=cid,
                        slice_index=s_idx,
                        anomaly_type="hyperdense_hemorrhagic",
                        anomaly_label_fr="Région hyperdense candidate (piste hémorragique)",
                        pixel_count=area,
                        mean_hu=float(np.mean(hu_vals)),
                        min_hu=float(np.min(hu_vals)),
                        max_hu=float(np.max(hu_vals)),
                        centroid_yx=centroid_yx,
                        bbox_xywh=bbox,
                        location_label=_describe_location(centroid_yx[1], brain),
                        status="calculated",
                    )
                )

        if run_ischemia:
            isc_mask, isc_labels, isc_comps = segment_ischemia_slice(
                hu, brain, i_cfg, is_hu_calibrated=is_hu
            )
            for local_id, area, centroid_yx, bbox in isc_comps:
                # Keep hemorrhage priority if two tracks ever touch at an edge.
                comp_pixels = (isc_labels == local_id) & (label_map == 0)
                eff_area = int(np.count_nonzero(comp_pixels))
                if eff_area < int(i_cfg.min_area_px):
                    isc_mask[isc_labels == local_id] = 0
                    continue
                hu_vals = hu[comp_pixels]
                cid = next_global_id
                next_global_id += 1
                label_map[comp_pixels] = cid
                candidates.append(
                    CandidateRegion(
                        candidate_id=cid,
                        slice_index=s_idx,
                        anomaly_type="hypodense_ischemic",
                        anomaly_label_fr="Région hypodense/asymétrique candidate (piste ischémique)",
                        pixel_count=eff_area,
                        mean_hu=float(np.mean(hu_vals)),
                        min_hu=float(np.min(hu_vals)),
                        max_hu=float(np.max(hu_vals)),
                        centroid_yx=centroid_yx,
                        bbox_xywh=bbox,
                        location_label=_describe_location(centroid_yx[1], brain),
                        status="calculated",
                    )
                )

        calc_mask = ((hem_mask > 0) | (isc_mask > 0)).astype(np.uint8)
        slice_results.append(
            SliceSegmentation(
                slice_index=s_idx,
                hemorrhage_mask=(hem_mask > 0).astype(np.uint8),
                ischemia_mask=(isc_mask > 0).astype(np.uint8),
                calculated_mask=calc_mask,
                label_map=label_map,
                manual_add_mask=np.zeros((h, w), dtype=np.uint8),
                manual_erase_mask=np.zeros((h, w), dtype=np.uint8),
                candidates=candidates,
                has_manual_edits=False,
            )
        )

    return SeriesSegmentation(
        slices=tuple(slice_results),
        hemorrhage_config=h_cfg,
        ischemia_config=i_cfg,
        run_hemorrhage=run_hemorrhage,
        run_ischemia=run_ischemia,
        is_hu_calibrated=is_hu,
        warnings=tuple(warnings),
    )


def set_candidate_status(seg: SeriesSegmentation, candidate_id: int, status: str) -> bool:
    """Update review status ('calculated', 'accepted', 'rejected') for a given candidate ID."""
    if status not in ("calculated", "accepted", "rejected"):
        raise ValueError(f"Statut invalide : {status}")
    for sl in seg.slices:
        for cand in sl.candidates:
            if cand.candidate_id == candidate_id:
                cand.status = status
                return True
    return False


def set_all_candidates_status(seg: SeriesSegmentation, status: str) -> None:
    """Update review status for all detected candidates in a series."""
    if status not in ("calculated", "accepted", "rejected"):
        raise ValueError(f"Statut invalide : {status}")
    for sl in seg.slices:
        for cand in sl.candidates:
            cand.status = status


def apply_manual_brush(
    slice_seg: SliceSegmentation,
    center_x: int,
    center_y: int,
    radius_px: int = 6,
    erase: bool = False,
) -> None:
    """Apply a circular manual correction to the validated mask on one slice (P2 feature)."""
    r = max(1, int(radius_px))
    if erase:
        cv2.circle(slice_seg.manual_erase_mask, (int(center_x), int(center_y)), r, 1, thickness=-1)
        cv2.circle(slice_seg.manual_add_mask, (int(center_x), int(center_y)), r, 0, thickness=-1)
    else:
        cv2.circle(slice_seg.manual_add_mask, (int(center_x), int(center_y)), r, 1, thickness=-1)
        cv2.circle(slice_seg.manual_erase_mask, (int(center_x), int(center_y)), r, 0, thickness=-1)
    slice_seg.has_manual_edits = True


def apply_manual_brush_line(
    slice_seg: SliceSegmentation,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    radius_px: int = 6,
    erase: bool = False,
) -> None:
    """Apply a continuous manual brush stroke between two pixel coordinates on one slice."""
    r = max(1, int(radius_px))
    p0 = (int(x0), int(y0))
    p1 = (int(x1), int(y1))
    thickness = 2 * r
    if erase:
        cv2.line(slice_seg.manual_erase_mask, p0, p1, 1, thickness=thickness)
        cv2.line(slice_seg.manual_add_mask, p0, p1, 0, thickness=thickness)
        cv2.circle(slice_seg.manual_erase_mask, p1, r, 1, thickness=-1)
        cv2.circle(slice_seg.manual_add_mask, p1, r, 0, thickness=-1)
    else:
        cv2.line(slice_seg.manual_add_mask, p0, p1, 1, thickness=thickness)
        cv2.line(slice_seg.manual_erase_mask, p0, p1, 0, thickness=thickness)
        cv2.circle(slice_seg.manual_add_mask, p1, r, 1, thickness=-1)
        cv2.circle(slice_seg.manual_erase_mask, p1, r, 0, thickness=-1)
    slice_seg.has_manual_edits = True


def clear_manual_edits(seg: SeriesSegmentation) -> None:
    """Clear all manual pixel brush additions and erasures across the series."""
    for sl in seg.slices:
        sl.manual_add_mask.fill(0)
        sl.manual_erase_mask.fill(0)
        sl.has_manual_edits = False


def build_contour_overlay(
    gray_u8: np.ndarray,
    calculated_mask: np.ndarray,
    validated_mask: np.ndarray | None = None,
    brain_mask: np.ndarray | None = None,
    hemorrhage_mask: np.ndarray | None = None,
    ischemia_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Render RGB uint8 image with distinct contours for brain, hyperdense, hypodense, and validated masks."""
    rgb = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2RGB)

    if brain_mask is not None and int(np.count_nonzero(brain_mask)) > 0:
        contours, _ = cv2.findContours((brain_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb, contours, -1, (70, 145, 220), 1)

    def _paint_layer(layer_mask: np.ndarray, fill_rgb: tuple[int, int, int], edge_rgb: tuple[int, int, int]) -> None:
        nonlocal rgb
        if int(np.count_nonzero(layer_mask)) == 0:
            return
        m_bool = layer_mask > 0
        tint = rgb.copy()
        tint[m_bool] = (
            0.70 * rgb[m_bool].astype(np.float32) + 0.30 * np.array(fill_rgb, dtype=np.float32)
        ).astype(np.uint8)
        rgb = tint
        contours, _ = cv2.findContours(m_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb, contours, -1, edge_rgb, 1)

    if hemorrhage_mask is not None or ischemia_mask is not None:
        if ischemia_mask is not None:
            _paint_layer(ischemia_mask, (245, 158, 11), (245, 158, 11))  # Amber for hypodense
        if hemorrhage_mask is not None:
            _paint_layer(hemorrhage_mask, (239, 68, 68), (239, 68, 68))  # Coral-red for hyperdense
    elif int(np.count_nonzero(calculated_mask)) > 0:
        _paint_layer(calculated_mask, (235, 130, 35), (245, 158, 11))

    if validated_mask is not None and int(np.count_nonzero(validated_mask)) > 0:
        val_bool = validated_mask > 0
        tint = rgb.copy()
        tint[val_bool] = (
            0.65 * rgb[val_bool].astype(np.float32) + 0.35 * np.array([34, 197, 94], dtype=np.float32)
        ).astype(np.uint8)
        rgb = tint
        contours, _ = cv2.findContours(val_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb, contours, -1, (34, 197, 94), 2)

    return rgb


@dataclass(frozen=True)
class ExamAnalysisSummary:
    """High-level non-diagnostic summary for results panel and report view."""

    suspected_type_label: str
    badge_tone: str  # "neutral" | "danger" | "warning" | "mixed"
    total_pixels: int
    total_volume_ml: float | None
    largest_zone_pixels: int
    largest_zone_volume_ml: float | None
    affected_slices_text: str
    affected_slices: tuple[int, ...]


def summarize_exam_analysis(
    seg: SeriesSegmentation,
    geometry: SeriesGeometry,
    use_validated: bool = False,
) -> ExamAnalysisSummary:
    """Compute suspected profile, largest 3D connected zone, and affected slice span."""
    mask_3d = seg.validated_mask_volume if use_validated else seg.calculated_mask_volume
    hem_3d = seg.hemorrhage_mask_volume
    isc_3d = seg.ischemia_mask_volume

    if use_validated:
        hem_3d = (hem_3d > 0) & (mask_3d > 0)
        isc_3d = (isc_3d > 0) & (mask_3d > 0)

    has_hem = int(np.count_nonzero(hem_3d)) > 0
    has_isc = int(np.count_nonzero(isc_3d)) > 0
    total_px = int(np.count_nonzero(mask_3d))

    if has_hem and has_isc:
        label = "Anomalies mixtes suspectées"
        tone = "mixed"
    elif has_hem:
        label = "Hémorragie suspectée"
        tone = "danger"
    elif has_isc:
        label = "Ischémie suspectée"
        tone = "warning"
    elif total_px > 0:
        label = "Région validée manuellement"
        tone = "warning"
    else:
        label = "Aucun signal suspect majeur"
        tone = "neutral"

    total_vol_rep: VolumeReport = compute_volume_from_masks((mask_3d > 0).astype(np.uint8), geometry)
    total_vol_ml = total_vol_rep.total_volume_ml if total_vol_rep.is_valid else None

    largest_px = 0
    largest_ml: float | None = 0.0 if total_vol_rep.is_valid else None
    if total_px > 0:
        labeled_3d, n_comp = ndimage.label(mask_3d > 0, structure=np.ones((3, 3, 3), dtype=np.int8))
        best_vol = -1.0
        for cid in range(1, n_comp + 1):
            comp_mask = (labeled_3d == cid).astype(np.uint8)
            comp_px = int(np.count_nonzero(comp_mask))
            if total_vol_rep.is_valid:
                comp_rep = compute_volume_from_masks(comp_mask, geometry)
                comp_ml = comp_rep.total_volume_ml or 0.0
                if comp_ml > best_vol:
                    best_vol = comp_ml
                    largest_ml = comp_ml
                    largest_px = comp_px
            elif comp_px > largest_px:
                largest_px = comp_px

    active_slices = tuple(
        idx + 1 for idx in range(mask_3d.shape[0]) if int(np.count_nonzero(mask_3d[idx])) > 0
    )
    if not active_slices:
        slices_txt = "Aucune"
    elif len(active_slices) == 1:
        slices_txt = str(active_slices[0])
    elif active_slices[-1] - active_slices[0] + 1 == len(active_slices):
        slices_txt = f"{active_slices[0]} - {active_slices[-1]}"
    else:
        slices_txt = ", ".join(str(s) for s in active_slices[:6]) + ("..." if len(active_slices) > 6 else "")

    return ExamAnalysisSummary(
        suspected_type_label=label,
        badge_tone=tone,
        total_pixels=total_px,
        total_volume_ml=total_vol_ml,
        largest_zone_pixels=largest_px,
        largest_zone_volume_ml=largest_ml,
        affected_slices_text=slices_txt,
        affected_slices=active_slices,
    )
