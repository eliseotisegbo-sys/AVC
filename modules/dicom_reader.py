"""DICOM loading, geometric validation, spatial sorting, and Hounsfield conversion."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import pydicom
from PIL import Image
from pydicom.errors import InvalidDicomError

from config import VolumeConfig


class DicomLoadError(Exception):
    """Raised when an input cannot be loaded as a valid, consistent CT DICOM series."""


class RasterImagesFoundError(DicomLoadError):
    """Raised when DICOM import receives PNG/JPG raster images lacking UH and DICOM geometry."""

    def __init__(self, message: str, raster_paths: list[Path]) -> None:
        super().__init__(message)
        self.raster_paths = raster_paths


@dataclass(frozen=True)
class SliceGeometry:
    """Physical metadata for a single CT slice."""

    file_path: Path
    instance_number: int | None
    rows: int
    columns: int
    row_spacing_mm: float | None  # dy (PixelSpacing[0])
    col_spacing_mm: float | None  # dx (PixelSpacing[1])
    slice_thickness_mm: float | None
    spacing_between_slices_mm: float | None
    image_position_patient: tuple[float, float, float] | None
    image_orientation_patient: tuple[float, float, float, float, float, float] | None
    slice_location_z: float | None
    rescale_slope: float | None
    rescale_intercept: float | None
    is_hu_calibrated: bool


@dataclass(frozen=True)
class SeriesGeometry:
    """Validated geometric summary for an ordered CT series."""

    rows: int
    columns: int
    num_slices: int
    row_spacing_mm: float | None  # dy
    col_spacing_mm: float | None  # dx
    slice_spacings_mm: tuple[float | None, ...]  # e_i per slice
    nominal_slice_spacing_mm: float | None
    orientation_label: str
    is_spatial_order_verified: bool
    is_volume_valid: bool
    warnings: tuple[str, ...] = field(default_factory=tuple)


@dataclass
class DicomSeries:
    """Loaded CT series keeping raw pixels and calibrated HU values strictly separated."""

    case_id: str
    series_uid: str
    modality: str
    raw_volume: np.ndarray  # shape (N, H, W), original dtype
    hu_volume: np.ndarray  # shape (N, H, W), float32 calibrated in Hounsfield Units
    slices: tuple[SliceGeometry, ...]
    geometry: SeriesGeometry
    source_description: str
    is_hu_calibrated: bool
    warnings: tuple[str, ...] = field(default_factory=tuple)


_NON_DICOM_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _pseudonymize_identifier(raw_id: str) -> str:
    """Return a short deterministic non-identifying hash for session traceability."""
    digest = hashlib.sha256(raw_id.encode("utf-8", errors="ignore")).hexdigest()[:10].upper()
    return f"CAS-{digest}"


def _parse_optional_float(value: object) -> float | None:
    """Convert a DICOM numeric field to float if present and finite."""
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if np.isfinite(parsed) else None


def _parse_optional_int(value: object) -> int | None:
    """Convert a DICOM integer field to int if present."""
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_float_tuple(value: object, expected_len: int) -> tuple[float, ...] | None:
    """Parse a multi-valued DICOM attribute into a fixed-length float tuple."""
    if value is None:
        return None
    try:
        items = tuple(float(v) for v in value)
    except (TypeError, ValueError):
        return None
    if len(items) != expected_len or not all(np.isfinite(x) for x in items):
        return None
    return items


def _orientation_label_from_iop(
    iop: tuple[float, float, float, float, float, float] | None,
) -> tuple[str, np.ndarray | None]:
    """Compute slice normal vector and anatomical plane label from ImageOrientationPatient."""
    if iop is None:
        return "Inconnue", None

    row_cos = np.array(iop[:3], dtype=np.float64)
    col_cos = np.array(iop[3:], dtype=np.float64)
    normal = np.cross(row_cos, col_cos)
    norm_len = float(np.linalg.norm(normal))
    if norm_len < 1e-6:
        return "Invalide", None

    normal = normal / norm_len
    abs_n = np.abs(normal)
    dominant = int(np.argmax(abs_n))
    if abs_n[dominant] < 0.85:
        return "Oblique", normal
    return ("Sagittal", "Coronal", "Axial")[dominant], normal


def _collect_candidate_files(
    source: Path | str | Sequence[Path | str],
) -> tuple[list[Path], bool, list[str]]:
    """Resolve input files from a directory or explicit file list.

    Returns (candidate_files, from_directory, ignored_notes).
    """
    if isinstance(source, (str, Path)):
        root = Path(source)
        if not root.exists():
            raise DicomLoadError(f"Le chemin sélectionné n'existe pas : {root}")
        if root.is_file():
            return [root], False, []

        entries = sorted(p for p in root.iterdir() if p.is_file())
        if not entries:
            # Also inspect nested subdirectories in case DICOM slices live under study/series folders.
            entries = sorted(p for p in root.rglob("*") if p.is_file())
            if not entries:
                raise DicomLoadError("Le dossier sélectionné est vide.")

        ignored_notes: list[str] = []
        candidates: list[Path] = []
        non_dicom_images: list[Path] = []
        for entry in entries:
            if entry.name.upper() == "DICOMDIR":
                ignored_notes.append("Fichier index DICOMDIR ignoré lors du chargement des coupes.")
                continue
            ext = entry.suffix.lower()
            if ext in _NON_DICOM_IMAGE_EXTS:
                non_dicom_images.append(entry)
                continue
            candidates.append(entry)

        if not candidates:
            if non_dicom_images:
                names_preview = ", ".join(p.name for p in non_dicom_images[:3])
                raise RasterImagesFoundError(
                    "Aucune coupe DICOM trouvée : le dossier contient uniquement des images "
                    f"({names_preview}). Les formats PNG/JPG ne permettent "
                    "pas de retrouver les unités Hounsfield ni la géométrie physique.",
                    non_dicom_images,
                )
            raise DicomLoadError("Aucun fichier exploitable trouvé dans le dossier.")

        if non_dicom_images:
            ignored_notes.append(
                f"Fichiers image non DICOM ignorés ({len(non_dicom_images)}) : "
                "seuls les fichiers DICOM servent aux mesures UH."
            )
        return candidates, True, ignored_notes

    paths = [Path(p) for p in source]
    if not paths:
        raise DicomLoadError("Aucun fichier sélectionné.")
    for p in paths:
        if not p.exists() or not p.is_file():
            raise DicomLoadError(f"Fichier introuvable ou invalide : {p}")
    return paths, False, []


def _read_single_dicom(
    path: Path,
    strict_read: bool,
) -> tuple[pydicom.Dataset, np.ndarray, SliceGeometry] | None:
    """Read and validate one DICOM file. Returns None only for benign non-DICOM files when scanning a folder."""
    ext = path.suffix.lower()
    if ext in _NON_DICOM_IMAGE_EXTS:
        raise RasterImagesFoundError(
            f"Le fichier '{path.name}' est une image matricielle ({ext}). "
            "Les fichiers PNG/JPG sont refusés pour les mesures en unités Hounsfield.",
            [path],
        )

    try:
        ds = pydicom.dcmread(str(path), force=False)
    except InvalidDicomError as exc:
        if strict_read or ext == ".dcm":
            raise DicomLoadError(
                f"Le fichier '{path.name}' n'est pas un fichier DICOM valide ou est corrompu."
            ) from exc
        return None
    except Exception as exc:
        raise DicomLoadError(f"Impossible de lire le fichier '{path.name}' : {exc}") from exc

    modality = str(ds.get("Modality", "")).strip().upper()
    if modality != "CT":
        label = modality if modality else "absente"
        raise DicomLoadError(
            f"Modalité non prise en charge dans '{path.name}' (modalité : {label}). "
            "Seuls les scanners cérébraux CT sont acceptés."
        )

    if "PixelData" not in ds:
        raise DicomLoadError(f"Le fichier '{path.name}' ne contient aucune donnée image (PixelData).")

    try:
        pixel_array = ds.pixel_array
    except Exception as exc:
        raise DicomLoadError(f"Décodage des pixels impossible pour '{path.name}' : {exc}") from exc

    if pixel_array.ndim != 2:
        raise DicomLoadError(
            f"Format d'image non pris en charge dans '{path.name}' (dimensions : {pixel_array.shape}). "
            "Chaque fichier doit contenir une coupe 2D."
        )

    rows, cols = int(pixel_array.shape[0]), int(pixel_array.shape[1])

    ps = _parse_float_tuple(ds.get("PixelSpacing"), 2)
    row_spacing = ps[0] if ps and ps[0] > 0 else None
    col_spacing = ps[1] if ps and ps[1] > 0 else None

    iop = _parse_float_tuple(ds.get("ImageOrientationPatient"), 6)
    ipp = _parse_float_tuple(ds.get("ImagePositionPatient"), 3)
    _, normal = _orientation_label_from_iop(iop)
    z_proj = float(np.dot(np.array(ipp, dtype=np.float64), normal)) if (ipp is not None and normal is not None) else None

    slope = _parse_optional_float(ds.get("RescaleSlope"))
    intercept = _parse_optional_float(ds.get("RescaleIntercept"))
    is_hu = slope is not None and intercept is not None

    slice_meta = SliceGeometry(
        file_path=path,
        instance_number=_parse_optional_int(ds.get("InstanceNumber")),
        rows=rows,
        columns=cols,
        row_spacing_mm=row_spacing,
        col_spacing_mm=col_spacing,
        slice_thickness_mm=_parse_optional_float(ds.get("SliceThickness")),
        spacing_between_slices_mm=_parse_optional_float(ds.get("SpacingBetweenSlices")),
        image_position_patient=ipp,  # type: ignore[arg-type]
        image_orientation_patient=iop,  # type: ignore[arg-type]
        slice_location_z=z_proj,
        rescale_slope=slope,
        rescale_intercept=intercept,
        is_hu_calibrated=is_hu,
    )
    return ds, pixel_array, slice_meta


def _validate_series_consistency(
    datasets: list[pydicom.Dataset],
    metas: list[SliceGeometry],
) -> tuple[str, list[str]]:
    """Verify uniform series UID, dimensions, orientation, and PixelSpacing across slices."""
    warnings: list[str] = []

    series_uids = {str(ds.get("SeriesInstanceUID", "")).strip() for ds in datasets}
    series_uids.discard("")
    if len(series_uids) > 1:
        raise DicomLoadError(
            f"Série mixte détectée ({len(series_uids)} SeriesInstanceUID différents). "
            "Veuillez importer une seule série CT homogène."
        )
    series_uid = next(iter(series_uids), "SERIE-INCONNUE")

    dims = {(m.rows, m.columns) for m in metas}
    if len(dims) > 1:
        raise DicomLoadError(
            f"Dimensions incompatibles entre les coupes de la série : {sorted(dims)}."
        )

    iops = [m.image_orientation_patient for m in metas if m.image_orientation_patient is not None]
    if len(iops) != len(metas) and len(iops) > 0:
        warnings.append("ImageOrientationPatient absente sur certaines coupes.")
    elif len(iops) > 1:
        ref = np.array(iops[0], dtype=np.float64)
        for other in iops[1:]:
            if np.max(np.abs(ref - np.array(other, dtype=np.float64))) > 1e-3:
                raise DicomLoadError(
                    "Orientation spatiale (ImageOrientationPatient) incohérente entre les coupes."
                )

    spacings = [(m.row_spacing_mm, m.col_spacing_mm) for m in metas]
    if any(dy is None or dx is None for dy, dx in spacings):
        warnings.append(
            "PixelSpacing absent ou invalide sur au moins une coupe : "
            "les mesures physiques de surface et de volume sont désactivées."
        )
    else:
        dy0, dx0 = spacings[0]
        assert dy0 is not None and dx0 is not None
        for dy, dx in spacings[1:]:
            assert dy is not None and dx is not None
            if abs(dy - dy0) > 1e-3 or abs(dx - dx0) > 1e-3:
                raise DicomLoadError("PixelSpacing incohérent entre les coupes de la série.")

    return series_uid, warnings


def _sort_slices(
    records: list[tuple[pydicom.Dataset, np.ndarray, SliceGeometry]],
) -> tuple[list[tuple[pydicom.Dataset, np.ndarray, SliceGeometry]], bool, list[str]]:
    """Order slices spatially via ImagePositionPatient projection, never by filename."""
    warnings: list[str] = []
    if len(records) == 1:
        spatial_ok = records[0][2].slice_location_z is not None
        return records, spatial_ok, warnings

    if all(rec[2].slice_location_z is not None for rec in records):
        ordered = sorted(records, key=lambda rec: rec[2].slice_location_z or 0.0)
        return ordered, True, warnings

    if all(rec[2].instance_number is not None for rec in records):
        warnings.append(
            "Position spatiale DICOM (ImagePositionPatient/ImageOrientationPatient) incomplète : "
            "tri de repli effectué via InstanceNumber. Le calcul volumique est désactivé."
        )
        ordered = sorted(records, key=lambda rec: rec[2].instance_number or 0)
        return ordered, False, warnings

    warnings.append(
        "Ni la position spatiale ni InstanceNumber ne sont disponibles sur toutes les coupes : "
        "ordre anatomique non garanti et calcul volumique désactivé."
    )
    return records, False, warnings


def _compute_slice_spacings(
    metas: list[SliceGeometry],
    is_spatial_verified: bool,
    vol_cfg: VolumeConfig,
) -> tuple[tuple[float | None, ...], float | None, bool, list[str]]:
    """Determine per-slice thickness/spacing e_i and verify physical volume eligibility."""
    warnings: list[str] = []
    n = len(metas)

    if any(m.row_spacing_mm is None or m.col_spacing_mm is None for m in metas):
        return tuple(None for _ in metas), None, False, warnings

    if n == 1:
        m = metas[0]
        e = m.spacing_between_slices_mm or m.slice_thickness_mm
        if e is None or e <= 0:
            warnings.append(
                "Coupe unique sans SliceThickness ni SpacingBetweenSlices valide : "
                "volume physique non calculable."
            )
            return (None,), None, False, warnings
        warnings.append(
            "Série à coupe unique : volume estimé à partir de l'épaisseur DICOM disponible."
        )
        return (e,), e, True, warnings

    if not is_spatial_verified:
        return tuple(None for _ in metas), None, False, warnings

    z_vals = [m.slice_location_z for m in metas]
    assert all(z is not None for z in z_vals)
    diffs = [abs((z_vals[i + 1] or 0.0) - (z_vals[i] or 0.0)) for i in range(n - 1)]

    if any(d <= 1e-4 for d in diffs):
        warnings.append(
            "Positions de coupes dupliquées ou superposées détectées : "
            "espacement ambigu, calcul volumique désactivé."
        )
        return tuple(None for _ in metas), None, False, warnings

    variation = max(diffs) - min(diffs)
    mean_spacing = float(np.mean(diffs))
    is_irregular = variation > vol_cfg.spacing_variation_tolerance_mm

    if is_irregular:
        msg = (
            f"Espacement inter-coupes irrégulier (min={min(diffs):.3f} mm, max={max(diffs):.3f} mm)."
        )
        if not vol_cfg.allow_irregular_spacing_with_warning:
            warnings.append(f"{msg} Calcul volumique bloqué par sécurité géométrique.")
            return tuple(None for _ in metas), None, False, warnings
        warnings.append(f"{msg} Mesure qualifiée par pondération locale entre coupes.")

    per_slice: list[float] = []
    for i in range(n):
        if i == 0:
            per_slice.append(diffs[0])
        elif i == n - 1:
            per_slice.append(diffs[-1])
        else:
            per_slice.append(0.5 * (diffs[i - 1] + diffs[i]))

    return tuple(per_slice), mean_spacing, True, warnings


def _convert_series_to_hu(
    arrays: list[np.ndarray],
    metas: list[SliceGeometry],
) -> tuple[np.ndarray, bool, list[str]]:
    """Convert raw pixel slices to float32 Hounsfield Units using per-slice rescale tags."""
    warnings: list[str] = []
    hu_slices: list[np.ndarray] = []
    all_calibrated = True

    for idx, (arr, meta) in enumerate(zip(arrays, metas), start=1):
        arr_f32 = arr.astype(np.float32)
        if meta.rescale_slope is not None and meta.rescale_intercept is not None:
            hu = arr_f32 * np.float32(meta.rescale_slope) + np.float32(meta.rescale_intercept)
        else:
            all_calibrated = False
            slope = meta.rescale_slope if meta.rescale_slope is not None else 1.0
            intercept = meta.rescale_intercept if meta.rescale_intercept is not None else 0.0
            hu = arr_f32 * np.float32(slope) + np.float32(intercept)
            warnings.append(
                f"Coupe {idx} : RescaleSlope ou RescaleIntercept manquant, calibration UH non garantie."
            )
        hu_slices.append(hu)

    return np.stack(hu_slices, axis=0), all_calibrated, warnings


def load_dicom_series(
    source: Path | str | Sequence[Path | str],
    volume_config: VolumeConfig | None = None,
) -> DicomSeries:
    """Load, validate, spatially sort, and calibrate a CT DICOM series into HU."""
    vol_cfg = volume_config or VolumeConfig()
    candidates, from_dir, initial_notes = _collect_candidate_files(source)

    records: list[tuple[pydicom.Dataset, np.ndarray, SliceGeometry]] = []
    for path in candidates:
        result = _read_single_dicom(path, strict_read=not from_dir)
        if result is not None:
            records.append(result)

    if not records:
        raise DicomLoadError("Aucune coupe CT DICOM valide n'a pu être chargée.")

    datasets = [r[0] for r in records]
    metas = [r[2] for r in records]
    series_uid, consistency_warnings = _validate_series_consistency(datasets, metas)

    ordered_records, is_spatial_verified, sort_warnings = _sort_slices(records)
    ordered_datasets = [r[0] for r in ordered_records]
    ordered_arrays = [r[1] for r in ordered_records]
    ordered_metas = [r[2] for r in ordered_records]

    spacings_per_slice, nominal_spacing, is_volume_valid, spacing_warnings = _compute_slice_spacings(
        ordered_metas, is_spatial_verified, vol_cfg
    )
    hu_volume, all_hu_calibrated, hu_warnings = _convert_series_to_hu(ordered_arrays, ordered_metas)

    first_iop = next(
        (m.image_orientation_patient for m in ordered_metas if m.image_orientation_patient is not None),
        None,
    )
    orientation_label, _ = _orientation_label_from_iop(first_iop)

    all_warnings = tuple(
        initial_notes + consistency_warnings + sort_warnings + spacing_warnings + hu_warnings
    )
    ref_meta = ordered_metas[0]
    geometry = SeriesGeometry(
        rows=ref_meta.rows,
        columns=ref_meta.columns,
        num_slices=len(ordered_metas),
        row_spacing_mm=ref_meta.row_spacing_mm,
        col_spacing_mm=ref_meta.col_spacing_mm,
        slice_spacings_mm=spacings_per_slice,
        nominal_slice_spacing_mm=nominal_spacing,
        orientation_label=orientation_label,
        is_spatial_order_verified=is_spatial_verified,
        is_volume_valid=is_volume_valid,
        warnings=all_warnings,
    )

    raw_volume = np.stack(ordered_arrays, axis=0)
    study_uid = str(ordered_datasets[0].get("StudyInstanceUID", "")).strip()
    case_seed = study_uid or series_uid
    source_desc = str(source) if isinstance(source, (str, Path)) else f"{len(ordered_metas)} fichier(s)"

    return DicomSeries(
        case_id=_pseudonymize_identifier(case_seed),
        series_uid=series_uid,
        modality="CT",
        raw_volume=raw_volume,
        hu_volume=hu_volume,
        slices=tuple(ordered_metas),
        geometry=geometry,
        source_description=source_desc,
        is_hu_calibrated=all_hu_calibrated,
        warnings=all_warnings,
    )


def _natural_sort_key(path: Path) -> list[int | str]:
    """Sort filenames naturally so image2.jpg precedes image10.jpg."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def load_raster_image_series(
    source: Path | str | Sequence[Path | str],
) -> DicomSeries:
    """Load PNG/JPG/BMP/TIFF images in exploratory visual-only mode (no UH, no physical volume)."""
    if isinstance(source, (str, Path)):
        root = Path(source)
        if not root.exists():
            raise DicomLoadError(f"Le chemin sélectionné n'existe pas : {root}")
        if root.is_file():
            image_paths = [root]
        else:
            image_paths = [
                p for p in root.iterdir() if p.is_file() and p.suffix.lower() in _NON_DICOM_IMAGE_EXTS
            ]
            if not image_paths:
                image_paths = [
                    p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in _NON_DICOM_IMAGE_EXTS
                ]
    else:
        image_paths = [Path(p) for p in source]

    valid_paths = sorted(
        (p for p in image_paths if p.exists() and p.is_file() and p.suffix.lower() in _NON_DICOM_IMAGE_EXTS),
        key=_natural_sort_key,
    )
    if not valid_paths:
        raise DicomLoadError("Aucune image PNG/JPG valide trouvée dans la sélection.")

    arrays: list[np.ndarray] = []
    warnings: list[str] = [
        "Mode exploratoire visuel (source PNG/JPG) : aucune unité Hounsfield (UH) réelle disponible.",
        "Aucune géométrie physique DICOM (PixelSpacing / espacement) : calcul de volume en mm²/mL désactivé.",
        "Ordre des coupes déduit des noms de fichiers uniquement (pas de position spatiale DICOM).",
    ]

    ref_shape: tuple[int, int] | None = None
    resized_count = 0
    for path in valid_paths:
        try:
            with Image.open(path) as img:
                gray = np.asarray(img.convert("L"), dtype=np.uint8)
        except Exception as exc:
            raise DicomLoadError(f"Impossible de lire l'image '{path.name}' : {exc}") from exc

        if ref_shape is None:
            ref_shape = (int(gray.shape[0]), int(gray.shape[1]))
        elif gray.shape[:2] != ref_shape:
            gray = cv2.resize(gray, (ref_shape[1], ref_shape[0]), interpolation=cv2.INTER_LINEAR)
            resized_count += 1
        arrays.append(gray)

    if resized_count > 0:
        warnings.append(
            f"{resized_count} image(s) redimensionnée(s) vers {ref_shape[1]}x{ref_shape[0]} px pour alignement visuel."
        )

    assert ref_shape is not None
    rows, cols = ref_shape
    raw_volume = np.stack(arrays, axis=0)
    working_volume = raw_volume.astype(np.float32)

    metas = tuple(
        SliceGeometry(
            file_path=p,
            instance_number=idx + 1,
            rows=rows,
            columns=cols,
            row_spacing_mm=None,
            col_spacing_mm=None,
            slice_thickness_mm=None,
            spacing_between_slices_mm=None,
            image_position_patient=None,
            image_orientation_patient=None,
            slice_location_z=None,
            rescale_slope=None,
            rescale_intercept=None,
            is_hu_calibrated=False,
        )
        for idx, p in enumerate(valid_paths)
    )

    all_warnings = tuple(warnings)
    geometry = SeriesGeometry(
        rows=rows,
        columns=cols,
        num_slices=len(valid_paths),
        row_spacing_mm=None,
        col_spacing_mm=None,
        slice_spacings_mm=tuple(None for _ in valid_paths),
        nominal_slice_spacing_mm=None,
        orientation_label="Inconnue (PNG/JPG)",
        is_spatial_order_verified=False,
        is_volume_valid=False,
        warnings=all_warnings,
    )

    seed = "|".join(p.name for p in valid_paths[:5])
    source_desc = str(source) if isinstance(source, (str, Path)) else f"{len(valid_paths)} image(s) JPG/PNG"

    return DicomSeries(
        case_id=f"VIS-{_pseudonymize_identifier(seed)[4:]}",
        series_uid="RASTER-NON-DICOM",
        modality="PNG/JPG (non calibré)",
        raw_volume=raw_volume,
        hu_volume=working_volume,
        slices=metas,
        geometry=geometry,
        source_description=source_desc,
        is_hu_calibrated=False,
        warnings=all_warnings,
    )
