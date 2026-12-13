"""Locked single-case inference: Habitat_Rad, MIL_Rad and the age-combined model.

    PHabitat  = logistic(z(habitat features) . coef + intercept)      20 features
    PMIL      = logistic(z(MIL features) . coef + intercept)          18 features
    PCombined = logistic(b0 + b1 * age + b2 * PHabitat + b3 * PMIL)
    predicted class = malignant if PCombined >= threshold (0.273851; reported as 0.274)

All coefficients are read from models/locked_model_parameters.json at full double
precision; the manuscript reports them rounded to 3-4 decimals.
"""
from __future__ import annotations

import json
import math
import platform
import shutil
import tempfile
import time
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import SimpleITK as sitk

from . import __version__
from . import habitat_partitioning, mil_encoding

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PARAMETERS = REPO_ROOT / "models" / "locked_model_parameters.json"
DEFAULT_RADIOMICS_CONFIG = REPO_ROOT / "configs" / "pyradiomics_1834.yaml"


def load_parameters(path: Optional[Path] = None) -> dict:
    return json.loads(Path(path or DEFAULT_PARAMETERS).read_text(encoding="utf-8"))


def _standardize(values: Dict[str, float], block: dict) -> np.ndarray:
    x = np.asarray([float(values[name]) for name in block["feature_order"]], dtype=float)
    z = (x - np.asarray(block["mean"], dtype=float)) / np.asarray(block["sd"], dtype=float)
    if not np.isfinite(z).all():
        raise ValueError("Non-finite standardized features")
    return z


def habitat_probability(features: Dict[str, float], block: dict) -> float:
    """PHabitat from the 20 habitat radiomic features."""
    z = _standardize(features, block)
    return float(1.0 / (1.0 + np.exp(-(z @ np.asarray(block["coef"], dtype=float) + float(block["intercept"])))))


def mil_probability(features: Dict[str, float], block: dict) -> float:
    """PMIL from the 206 encoded MIL features (the model uses 18 of them)."""
    from scipy.special import expit
    z = _standardize(features, block)
    return float(expit(z @ np.asarray(block["coef"], dtype=float) + float(block["intercept"])))


def combined_prediction(age_years: float, p_habitat: float, p_mil: float, block: dict) -> dict:
    """Three-variable combined logistic model with the locked decision threshold."""
    values = [float(age_years), float(p_habitat), float(p_mil)]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Age and branch probabilities must be finite")
    age, p_h, p_m = values
    if not 0 <= age <= 120 or not 0 <= p_h <= 1 or not 0 <= p_m <= 1:
        raise ValueError("Age must be 0-120 years and branch probabilities must lie in [0, 1]")
    b0, b_age, b_habitat, b_mil = (float(b) for b in block["beta"])
    z = b0 + b_age * age + b_habitat * p_h + b_mil * p_m
    probability = 1 / (1 + math.exp(-z))
    threshold = float(block["threshold"])
    return {"PCombined": probability, "threshold": threshold, "predicted_class": int(probability >= threshold)}


def _software_versions() -> Dict[str, str]:
    import radiomics
    import sklearn
    import torch
    import torchvision
    return {"package": __version__, "python": platform.python_version(), "numpy": np.__version__,
            "SimpleITK": sitk.Version_VersionString(), "pyradiomics": str(radiomics.__version__),
            "scikit-learn": sklearn.__version__, "torch": torch.__version__, "torchvision": torchvision.__version__}


def predict_case(ct_path: Path, roi_path: Path, age_years: float, weights_dir: Path,
                 output_dir: Optional[Path] = None, parameters_path: Optional[Path] = None,
                 radiomics_config: Optional[Path] = None, device: str = "auto",
                 save_habitat_map: bool = True, largest_component: bool = False,
                 keep_intermediate: bool = False, verify_weights: bool = True) -> dict:
    """Run the full locked model on one CT examination.

    Parameters
    ----------
    ct_path : noncontrast CT in Hounsfield units (NIfTI or any SimpleITK-readable format).
    roi_path : binary tumor ROI on the same voxel grid as the CT.
    age_years : patient age in years.
    weights_dir : folder containing the three released CNN weight files.
    output_dir : if given, ``result.json`` (and ``habitat_map.nii.gz``) are written here.
    """
    started = time.time()
    params = load_parameters(parameters_path)
    config = Path(radiomics_config or DEFAULT_RADIOMICS_CONFIG)
    ct = sitk.ReadImage(str(ct_path))
    roi = habitat_partitioning.check_inputs(ct, sitk.ReadImage(str(roi_path)))
    if largest_component:
        roi = habitat_partitioning.largest_connected_component(roi)

    output_dir = Path(output_dir) if output_dir else None
    if keep_intermediate and output_dir is not None:
        workdir = output_dir / "intermediate"
        workdir.mkdir(parents=True, exist_ok=True)
        cleanup = False
    else:
        workdir = Path(tempfile.mkdtemp(prefix="habitat_mil_"))
        cleanup = True
    try:
        habitat = habitat_partitioning.run_habitat_branch(
            ct, roi, params["habitat_rad"]["feature_order"], config, workdir)
        p_habitat = habitat_probability(habitat.features, params["habitat_rad"])

        stack, slice_meta = mil_encoding.build_slice_stack(habitat.ct_1mm, habitat.roi_1mm)
        checksums = ({a: w["sha256"] for a, w in params["cnn_weights"].items()} if verify_weights else None)
        slice_probabilities = mil_encoding.predict_slice_probabilities(stack, Path(weights_dir), device, checksums)
        mil_features = mil_encoding.encode_prediction_distribution(slice_probabilities, params["mil_bag_of_words"])
        p_mil = mil_probability(mil_features, params["mil_rad"])

        combined = combined_prediction(age_years, p_habitat, p_mil, params["combined_model"])
        result = {
            "model": "Noncontrast CT habitat radiomics + 2.5D MIL, locked model version %s" % params["model_version"],
            "intended_use": "Research use only; not a medical device.",
            "inputs": {"ct": Path(ct_path).name, "roi": Path(roi_path).name, "age_years": float(age_years),
                       "largest_component_applied": bool(largest_component)},
            "PHabitat": p_habitat,
            "PMIL": p_mil,
            "PCombined": combined["PCombined"],
            "threshold": combined["threshold"],
            "predicted_class": combined["predicted_class"],
            "predicted_label": "malignant" if combined["predicted_class"] == 1 else "benign",
            "habitat_features": habitat.features,
            "mil_features": {n: float(mil_features[n]) for n in params["mil_rad"]["feature_order"]},
            "cnn_slice_probabilities": {a: slice_probabilities[5 * i:5 * i + 5]
                                        for i, a in enumerate(mil_encoding.ARCHITECTURES)},
            "quality_control": {"habitats": habitat.qc, "slices": slice_meta},
            "software": _software_versions(),
            "runtime_seconds": round(time.time() - started, 1),
        }
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            if save_habitat_map:
                sitk.WriteImage(habitat.habitat_map, str(output_dir / "habitat_map.nii.gz"), True)
                result["habitat_map"] = "habitat_map.nii.gz (1-mm grid; 0 = background, 1-3 = H1-H3)"
            (output_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
    finally:
        if cleanup:
            shutil.rmtree(workdir, ignore_errors=True)
