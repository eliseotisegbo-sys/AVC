"""Surface and physical volume quantification from binary masks and DICOM geometry."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from modules.dicom_reader import SeriesGeometry


@dataclass(frozen=True)
class SliceVolumeMeasure:
    """Area and weighted volume contribution for a single slice."""

    slice_index: int
    pixel_count: int
    area_mm2: float
    slice_spacing_mm: float | None
    volume_mm3: float | None


@dataclass(frozen=True)
class VolumeReport:
    """Complete volumetric measurement summary with units and validity flags."""

    label: str
    is_valid: bool
    total_pixels: int
    row_spacing_mm: float | None
    col_spacing_mm: float | None
    nominal_slice_spacing_mm: float | None
    total_area_mm2: float | None
    total_volume_mm3: float | None
    total_volume_ml: float | None
    per_slice: tuple[SliceVolumeMeasure, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)


def _validate_binary_mask(mask: np.ndarray) -> None:
    """Verify a mask only contains binary {0, 1} values."""
    unique_vals = np.unique(mask)
    if not np.all(np.isin(unique_vals, [0, 1])):
        raise ValueError(f"Le masque doit être strictement binaire (0 et 1), valeurs trouvées : {unique_vals}")


def compute_slice_area_mm2(
    mask_2d: np.ndarray,
    row_spacing_mm: float,
    col_spacing_mm: float,
) -> tuple[int, float]:
    """Compute segmented pixel count and area in mm^2 for a 2D binary mask."""
    if mask_2d.ndim != 2:
        raise ValueError(f"Masque 2D attendu, dimensions reçues : {mask_2d.shape}")
    if row_spacing_mm <= 0 or col_spacing_mm <= 0:
        raise ValueError("Les dimensions physiques de pixel doivent être strictement positives.")

    _validate_binary_mask(mask_2d)
    n_pixels = int(np.count_nonzero(mask_2d))
    area_mm2 = float(n_pixels) * float(col_spacing_mm) * float(row_spacing_mm)
    return n_pixels, area_mm2


def compute_single_slice_volume(
    pixel_count: int,
    col_spacing_mm: float,
    row_spacing_mm: float,
    slice_spacing_mm: float,
    mm3_per_ml: float = 1000.0,
) -> tuple[float, float, float]:
    """Direct calculation helper returning (area_mm2, volume_mm3, volume_ml)."""
    if pixel_count < 0:
        raise ValueError("Le nombre de pixels doit être positif ou nul.")
    if col_spacing_mm <= 0 or row_spacing_mm <= 0 or slice_spacing_mm <= 0:
        raise ValueError("Les espacements physiques doivent être strictement positifs.")

    area_mm2 = float(pixel_count) * float(col_spacing_mm) * float(row_spacing_mm)
    volume_mm3 = area_mm2 * float(slice_spacing_mm)
    volume_ml = volume_mm3 / float(mm3_per_ml)
    return area_mm2, volume_mm3, volume_ml


def compute_volume_from_masks(
    masks_3d: np.ndarray,
    geometry: SeriesGeometry,
    label: str = "Régions candidates",
    mm3_per_ml: float = 1000.0,
) -> VolumeReport:
    """Quantify segmented areas (mm^2) and volume (mm^3, mL) without inventing missing geometry."""
    if masks_3d.ndim != 3:
        raise ValueError(f"Un volume de masques 3D est attendu, reçu : {masks_3d.shape}")

    expected_shape = (geometry.num_slices, geometry.rows, geometry.columns)
    if masks_3d.shape != expected_shape:
        raise ValueError(
            f"Dimensions du masque {masks_3d.shape} incompatibles avec la série {expected_shape}."
        )

    _validate_binary_mask(masks_3d)
    total_pixels = int(np.count_nonzero(masks_3d))

    warnings = list(geometry.warnings)
    dy = geometry.row_spacing_mm
    dx = geometry.col_spacing_mm

    if dy is None or dx is None or dy <= 0 or dx <= 0:
        warnings.append("Calcul de surface et de volume impossible : PixelSpacing manquant ou invalide.")
        return VolumeReport(
            label=label,
            is_valid=False,
            total_pixels=total_pixels,
            row_spacing_mm=dy,
            col_spacing_mm=dx,
            nominal_slice_spacing_mm=geometry.nominal_slice_spacing_mm,
            total_area_mm2=None,
            total_volume_mm3=None,
            total_volume_ml=None,
            per_slice=(),
            warnings=tuple(dict.fromkeys(warnings)),
        )

    if not geometry.is_volume_valid or any(e is None or e <= 0 for e in geometry.slice_spacings_mm):
        warnings.append(
            "Calcul volumique bloqué : espacement ou orientation entre coupes absent, irrégulier ou ambigu."
        )
        per_slice_areas: list[SliceVolumeMeasure] = []
        total_area = 0.0
        for idx in range(geometry.num_slices):
            n_px, area_mm2 = compute_slice_area_mm2(masks_3d[idx], dy, dx)
            total_area += area_mm2
            per_slice_areas.append(
                SliceVolumeMeasure(
                    slice_index=idx,
                    pixel_count=n_px,
                    area_mm2=area_mm2,
                    slice_spacing_mm=None,
                    volume_mm3=None,
                )
            )
        return VolumeReport(
            label=label,
            is_valid=False,
            total_pixels=total_pixels,
            row_spacing_mm=dy,
            col_spacing_mm=dx,
            nominal_slice_spacing_mm=None,
            total_area_mm2=total_area,
            total_volume_mm3=None,
            total_volume_ml=None,
            per_slice=tuple(per_slice_areas),
            warnings=tuple(dict.fromkeys(warnings)),
        )

    per_slice: list[SliceVolumeMeasure] = []
    total_area_mm2 = 0.0
    total_volume_mm3 = 0.0

    for idx in range(geometry.num_slices):
        e_i = geometry.slice_spacings_mm[idx]
        assert e_i is not None
        n_px, area_mm2 = compute_slice_area_mm2(masks_3d[idx], dy, dx)
        vol_i_mm3 = area_mm2 * float(e_i)
        total_area_mm2 += area_mm2
        total_volume_mm3 += vol_i_mm3
        per_slice.append(
            SliceVolumeMeasure(
                slice_index=idx,
                pixel_count=n_px,
                area_mm2=area_mm2,
                slice_spacing_mm=float(e_i),
                volume_mm3=vol_i_mm3,
            )
        )

    total_volume_ml = total_volume_mm3 / float(mm3_per_ml)
    return VolumeReport(
        label=label,
        is_valid=True,
        total_pixels=total_pixels,
        row_spacing_mm=dy,
        col_spacing_mm=dx,
        nominal_slice_spacing_mm=geometry.nominal_slice_spacing_mm,
        total_area_mm2=total_area_mm2,
        total_volume_mm3=total_volume_mm3,
        total_volume_ml=total_volume_ml,
        per_slice=tuple(per_slice),
        warnings=tuple(dict.fromkeys(warnings)),
    )
