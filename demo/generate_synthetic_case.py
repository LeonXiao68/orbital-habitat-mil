#!/usr/bin/env python
"""Generate a synthetic noncontrast CT and tumor ROI for a smoke test of the pipeline.

The volume is 64 x 64 x 64 voxels (0.8 x 0.8 x 1.0 mm) with an ellipsoidal,
heterogeneous soft-tissue "tumor" in fat-like background. It contains no patient data;
the resulting probabilities are meaningless and only show that the pipeline runs.

python demo/generate_synthetic_case.py --output-dir demo/synthetic_case
"""
import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def make_synthetic_case(size=64, spacing=(0.8, 0.8, 1.0), seed=2026):
    rng = np.random.default_rng(seed)
    z, y, x = np.mgrid[0:size, 0:size, 0:size].astype(float)
    center = (size - 1) / 2.0
    px, py, pz = (x - center) * spacing[0], (y - center) * spacing[1], (z - center) * spacing[2]
    tumor = (px / 11.0) ** 2 + (py / 9.0) ** 2 + (pz / 7.0) ** 2 <= 1.0
    ct = -90.0 + 15.0 * rng.standard_normal(tumor.shape)                     # orbital-fat-like background
    texture = 35.0 + 2.5 * px + 20.0 * np.sin(py / 3.0) + 12.0 * rng.standard_normal(tumor.shape)
    ct[tumor] = texture[tumor]                                                  # heterogeneous soft tissue
    focus = tumor & ((px - 4.0) ** 2 + (py + 2.0) ** 2 + pz ** 2 <= 4.0)
    ct[focus] = 400.0 + 30.0 * rng.standard_normal(int(focus.sum()))          # small calcified focus
    image = sitk.GetImageFromArray(np.round(ct).astype(np.int16))
    image.SetSpacing(spacing)
    image.SetOrigin((-25.2, -25.2, -31.5))
    roi = sitk.GetImageFromArray(tumor.astype(np.uint8))
    roi.CopyInformation(image)
    return image, roi


def main():
    parser = argparse.ArgumentParser(description="Generate a synthetic CT/ROI pair for a smoke test.")
    parser.add_argument("--output-dir", default="demo/synthetic_case")
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    image, roi = make_synthetic_case()
    sitk.WriteImage(image, str(out / "ct.nii.gz"), True)
    sitk.WriteImage(roi, str(out / "roi.nii.gz"), True)
    print("Wrote %s and %s" % (out / "ct.nii.gz", out / "roi.nii.gz"))
    print("Next: python run_inference.py --ct %s --roi %s --age 50 --weights-dir weights --output-dir outputs/synthetic_case"
          % (out / "ct.nii.gz", out / "roi.nii.gz"))


if __name__ == "__main__":
    main()
