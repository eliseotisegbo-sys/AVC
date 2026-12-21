"""Generate a clearly labeled synthetic CT DICOM dataset in data/images/demo_synthetique."""

from __future__ import annotations

from pathlib import Path

from config import DATA_IMAGES_DIR
from tests.synthetic_dicom import build_synthetic_head_phantom


def main() -> None:
    target_dir: Path = DATA_IMAGES_DIR / "demo_synthetique"
    out_dir, gt_hem, gt_isc = build_synthetic_head_phantom(
        target_dir,
        num_slices=7,
        size=256,
        pixel_spacing_yx=(0.5, 0.5),
        slice_thickness_mm=5.0,
        scramble_filenames=True,
    )
    print(f"Jeu de démonstration synthétique généré dans : {out_dir}")
    print(f"Pixels hémorragie synthétique : {int(gt_hem.sum())} | ischémie synthétique : {int(gt_isc.sum())}")


if __name__ == "__main__":
    main()
