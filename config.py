"""Centralized configuration for the AVC CT analysis prototype."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

APP_NAME = "Analyseur CT AVC - Prototype Pédagogique"
APP_VERSION = "1.0.0"

MEDICAL_DISCLAIMER_SHORT = (
    "Outil expérimental d'aide à l'analyse uniquement : aucun diagnostic, "
    "aucune valeur clinique autonome. Validation médicale obligatoire."
)

MEDICAL_DISCLAIMER_LONG = (
    "AVERTISSEMENT MÉDICAL ET PÉDAGOGIQUE : Ce logiciel est un prototype expérimental "
    "d'aide à l'analyse d'images de scanner cérébral (CT). Les régions affichées sont "
    "des zones candidates issues de méthodes classiques de traitement d'images. "
    "Elles ne constituent en aucun cas un diagnostic, une confirmation d'AVC, ni une "
    "recommandation thérapeutique. Toute interprétation clinique relève exclusivement "
    "d'un professionnel de santé qualifié."
)

DATA_PRIVACY_NOTE = (
    "Utiliser uniquement des examens anonymisés ou synthétiques. Aucune donnée "
    "n'est transmise vers un service externe. Les identifiants nominatifs du patient "
    "sont exclus par défaut des écrans et des rapports PDF."
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_IMAGES_DIR = DATA_DIR / "images"
DATA_RESULTS_DIR = DATA_DIR / "resultats"


@dataclass(frozen=True)
class WindowConfig:
    """Default brain CT display window parameters in Hounsfield Units."""

    width: float = 80.0
    center: float = 40.0


@dataclass(frozen=True)
class PreprocessingConfig:
    """Parameters for filtering and brain parenchyma extraction."""

    enable_median_filter: bool = True
    median_kernel_size: int = 3
    enable_brain_mask: bool = True
    brain_hu_min: float = -5.0
    brain_hu_max: float = 110.0
    raster_brain_min: float = 18.0
    raster_brain_max: float = 238.0
    morph_kernel_size: int = 5
    erode_iterations: int = 2
    dilate_iterations: int = 1
    fill_holes: bool = True


@dataclass(frozen=True)
class HemorrhageConfig:
    """Configurable thresholds for hyperdense (hemorrhagic candidate) detection."""

    hu_min: float = 50.0
    hu_max: float = 95.0
    raster_min: float = 174.0
    raster_max: float = 242.0
    raster_brain_delta: float = 34.0
    min_area_px: int = 25
    morph_kernel_size: int = 3


@dataclass(frozen=True)
class IschemiaConfig:
    """Configurable parameters for hypodense / asymmetric candidate detection."""

    method: str = "asymmetry"  # "asymmetry" or "kmeans"
    hu_min: float = 12.0
    hu_max: float = 34.0
    raster_min: float = 20.0
    raster_max: float = 125.0
    asymmetry_delta_hu: float = 6.0
    raster_asymmetry_delta: float = 22.0
    min_area_px: int = 60
    morph_kernel_size: int = 3
    kmeans_clusters: int = 3


RASTER_DEFAULT_WINDOW = WindowConfig(width=255.0, center=127.5)


@dataclass(frozen=True)
class VolumeConfig:
    """Physical geometry validation tolerances."""

    mm3_per_ml: float = 1000.0
    spacing_variation_tolerance_mm: float = 0.05
    allow_irregular_spacing_with_warning: bool = False


@dataclass(frozen=True)
class AppConfig:
    """Complete immutable configuration bundle for an analysis run."""

    app_name: str = APP_NAME
    app_version: str = APP_VERSION
    window: WindowConfig = field(default_factory=WindowConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    hemorrhage: HemorrhageConfig = field(default_factory=HemorrhageConfig)
    ischemia: IschemiaConfig = field(default_factory=IschemiaConfig)
    volume: VolumeConfig = field(default_factory=VolumeConfig)


DEFAULT_CONFIG = AppConfig()
