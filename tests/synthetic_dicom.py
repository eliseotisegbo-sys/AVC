"""Synthetic CT DICOM generator strictly for software verification and demos."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid


def write_synthetic_ct_slice(
    path: Path,
    hu_array: np.ndarray,
    *,
    study_uid: str,
    series_uid: str,
    instance_number: int,
    z_position_mm: float,
    pixel_spacing_yx: tuple[float, float] = (0.5, 0.5),
    slice_thickness_mm: float = 5.0,
    rescale_slope: float = 1.0,
    rescale_intercept: float = -1024.0,
    modality: str = "CT",
    include_pixel_spacing: bool = True,
    include_spatial_tags: bool = True,
) -> None:
    """Create a synthetic single-slice DICOM file encoding exact HU via slope/intercept."""
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\x00" * 128)
    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = study_uid
    ds.SeriesInstanceUID = series_uid
    ds.Modality = modality
    ds.PatientID = "SYNTHETIC_DEMO"
    ds.InstanceNumber = instance_number

    rows, cols = hu_array.shape
    ds.Rows = rows
    ds.Columns = cols
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 1  # signed int16

    ds.RescaleSlope = float(rescale_slope)
    ds.RescaleIntercept = float(rescale_intercept)
    ds.SliceThickness = float(slice_thickness_mm)

    if include_pixel_spacing:
        ds.PixelSpacing = [float(pixel_spacing_yx[0]), float(pixel_spacing_yx[1])]

    if include_spatial_tags:
        ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        ds.ImagePositionPatient = [0.0, 0.0, float(z_position_mm)]
        ds.SliceLocation = float(z_position_mm)

    raw_pixels = np.rint((hu_array.astype(np.float64) - rescale_intercept) / rescale_slope).astype(np.int16)
    ds.PixelData = raw_pixels.tobytes()

    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(str(path), enforce_file_format=True)


def build_synthetic_head_phantom(
    output_dir: Path,
    *,
    num_slices: int = 5,
    size: int = 256,
    pixel_spacing_yx: tuple[float, float] = (0.5, 0.5),
    slice_thickness_mm: float = 5.0,
    scramble_filenames: bool = False,
) -> tuple[Path, np.ndarray, np.ndarray]:
    """Generate a synthetic CT brain series with skull, parenchyma, hyperdense and hypodense patches.

    Returns (output_dir, gt_hemorrhage_mask_3d, gt_ischemia_mask_3d).
    """
    study_uid = generate_uid()
    series_uid = generate_uid()

    yy, xx = np.ogrid[:size, :size]
    cy, cx = size / 2.0, size / 2.0
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)

    outer_r = size * 0.39
    inner_r = size * 0.34

    gt_hem = np.zeros((num_slices, size, size), dtype=np.uint8)
    gt_isc = np.zeros((num_slices, size, size), dtype=np.uint8)

    scrambled_names = [f"img_{idx:03d}.dcm" for idx in reversed(range(num_slices))]
    if scramble_filenames and num_slices >= 3:
        scrambled_names = [f"z_rand_{(idx * 7) % 97:02d}.dcm" for idx in range(num_slices)]

    for s_idx in range(num_slices):
        hu = np.full((size, size), -1000.0, dtype=np.float32)
        skull = (dist <= outer_r) & (dist > inner_r)
        brain = dist <= inner_r
        hu[skull] = 850.0
        hu[brain] = 36.0

        # Add focal hyperdense hemorrhage-like candidate in middle slices (left image side)
        if 1 <= s_idx <= max(1, num_slices - 2):
            hem_dist = np.sqrt((yy - (cy - size * 0.08)) ** 2 + (xx - (cx - size * 0.14)) ** 2)
            hem_patch = (hem_dist <= size * 0.055) & brain
            hu[hem_patch] = 72.0
            gt_hem[s_idx, hem_patch] = 1

            # Add focal hypodense ischemia-like candidate in contralateral side
            isc_dist = np.sqrt((yy - (cy + size * 0.08)) ** 2 + (xx - (cx + size * 0.14)) ** 2)
            isc_patch = (isc_dist <= size * 0.07) & brain
            hu[isc_patch] = 20.0
            gt_isc[s_idx, isc_patch] = 1

        fname = scrambled_names[s_idx] if scramble_filenames else f"slice_{s_idx:03d}.dcm"
        write_synthetic_ct_slice(
            output_dir / fname,
            hu,
            study_uid=study_uid,
            series_uid=series_uid,
            instance_number=(num_slices - s_idx) if scramble_filenames else (s_idx + 1),
            z_position_mm=float(s_idx) * slice_thickness_mm,
            pixel_spacing_yx=pixel_spacing_yx,
            slice_thickness_mm=slice_thickness_mm,
            rescale_slope=1.0,
            rescale_intercept=-1024.0,
        )

    return output_dir, gt_hem, gt_isc
