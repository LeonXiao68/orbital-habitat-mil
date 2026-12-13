"""Habitat partitioning and habitat radiomic feature extraction for one CT examination.

Steps of the locked habitat branch:

1. The CT (linear interpolation) and the tumor ROI (nearest-neighbour interpolation) are
   resampled to 1-mm isotropic voxels on a grid that keeps the origin and direction of the
   input CT.
2. Nineteen voxel-level local radiomic features are computed with PyRadiomics in a
   3 x 3 x 3 neighbourhood restricted to the tumor (kernel radius 1, masked kernel,
   fixed bin width of 5 HU).
3. Each feature is min-max scaled to [0, 1] within the tumor (constant features are set
   to 0), and tumor voxels are clustered with K-means (K = 3, n_init = 20, fixed
   random_state).
4. Clusters are relabelled H1, H2 and H3 in ascending order of mean attenuation.
5. The 20 habitat radiomic features of the Habitat_Rad model are extracted from H1-H3
   with PyRadiomics using configs/pyradiomics_1834.yaml.

Intermediate images are written to NIfTI and read back before use, as in the locked
pipeline, so that image geometry carries NIfTI (single-precision) header precision
before nearest-neighbour resampling decisions are made. This keeps results identical
to the reference implementation.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import SimpleITK as sitk
from radiomics import featureextractor
from sklearn.cluster import KMeans

TARGET_SPACING = (1.0, 1.0, 1.0)
N_HABITATS = 3
KMEANS_RANDOM_STATE = 20260827
KMEANS_N_INIT = 20
BIN_WIDTH_HU = 5

#: The 19 voxel-level local features (PyRadiomics class -> features), in locked column order.
VOXEL_FEATURES = {
    "firstorder": ["Entropy", "MeanAbsoluteDeviation", "Median"],
    "glcm": ["DifferenceAverage", "DifferenceEntropy", "DifferenceVariance", "Imc1", "Imc2",
             "InverseVariance", "JointEnergy", "JointEntropy", "SumEntropy"],
    "glrlm": ["LongRunEmphasis", "RunEntropy", "RunVariance"],
    "glszm": ["SizeZoneNonUniformityNormalized", "SmallAreaHighGrayLevelEmphasis"],
    "ngtdm": ["Contrast", "Strength"],
}

_SIMPLE_IMAGE_TYPES = {"original": "Original", "exponential": "Exponential", "square": "Square",
                       "squareroot": "SquareRoot", "logarithm": "Logarithm", "gradient": "Gradient"}

logging.getLogger("radiomics").setLevel(logging.ERROR)


@dataclass
class HabitatResult:
    """Output of :func:`run_habitat_branch`."""

    features: Dict[str, float]
    habitat_map: sitk.Image
    ct_1mm: sitk.Image
    roi_1mm: sitk.Image
    qc: Dict[str, object] = field(default_factory=dict)


# --------------------------------------------------------------------------- input / output
def write_and_reload(image: sitk.Image, path: Path) -> sitk.Image:
    """Write ``image`` to NIfTI and read it back (geometry then has NIfTI header precision)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(path), True)
    return sitk.ReadImage(str(path))


def check_inputs(ct: sitk.Image, roi: sitk.Image) -> sitk.Image:
    """Validate the CT and ROI and return the ROI as a uint8 0/1 image on the same grid."""
    if ct.GetDimension() != 3 or roi.GetDimension() != 3:
        raise ValueError("CT and ROI must be three-dimensional images")
    ct_array = sitk.GetArrayViewFromImage(ct)
    if not np.isfinite(ct_array).all():
        raise ValueError("The CT contains non-finite values")
    same_grid = (ct.GetSize() == roi.GetSize()
                 and np.allclose(ct.GetSpacing(), roi.GetSpacing(), rtol=0, atol=1e-5)
                 and np.allclose(ct.GetOrigin(), roi.GetOrigin(), rtol=0, atol=1e-4)
                 and np.allclose(ct.GetDirection(), roi.GetDirection(), rtol=0, atol=1e-5))
    if not same_grid:
        raise ValueError("The ROI must have the same size, spacing, origin and direction as the CT")
    values = np.unique(sitk.GetArrayViewFromImage(roi))
    if np.any(values < 0) or np.any(values != np.round(values)):
        raise ValueError("The ROI must be a binary (0/1) or non-negative integer label mask")
    if not np.any(values > 0):
        raise ValueError("The ROI is empty")
    mask = sitk.GetImageFromArray((sitk.GetArrayFromImage(roi) > 0).astype(np.uint8))
    mask.CopyInformation(roi)
    return mask


def largest_connected_component(mask: sitk.Image) -> sitk.Image:
    """Keep the largest 26-connected component of a binary mask (optional preprocessing)."""
    components = sitk.ConnectedComponent(sitk.Cast(mask > 0, sitk.sitkUInt8), True)
    ordered = sitk.RelabelComponent(components, sortByObjectSize=True)
    return sitk.Cast(ordered == 1, sitk.sitkUInt8)


# --------------------------------------------------------------------------- resampling
def isotropic_grid_size(image: sitk.Image) -> Tuple[int, int, int]:
    """Size of the 1-mm grid that covers the full field of view of ``image``."""
    size, spacing = image.GetSize(), image.GetSpacing()
    return tuple(int(math.ceil((size[i] - 1) * spacing[i] / TARGET_SPACING[i])) + 1 for i in range(3))


def resample_ct_to_1mm(ct: sitk.Image) -> sitk.Image:
    """Linear resampling of the CT to 1-mm voxels (float32, same origin and direction)."""
    resampler = sitk.ResampleImageFilter()
    resampler.SetSize(isotropic_grid_size(ct))
    resampler.SetOutputSpacing(TARGET_SPACING)
    resampler.SetOutputOrigin(ct.GetOrigin())
    resampler.SetOutputDirection(ct.GetDirection())
    resampler.SetTransform(sitk.Transform())
    resampler.SetInterpolator(sitk.sitkLinear)
    resampler.SetDefaultPixelValue(0.0)
    resampler.SetOutputPixelType(sitk.sitkFloat32)
    return resampler.Execute(ct)


def resample_roi_to_reference(roi: sitk.Image, reference: sitk.Image) -> sitk.Image:
    """Nearest-neighbour resampling of the ROI onto the 1-mm CT grid (uint8, 0/1)."""
    resampled = sitk.Resample(roi, reference, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    return sitk.Cast(resampled > 0, sitk.sitkUInt8)


# --------------------------------------------------------------------------- habitat partitioning
def _voxel_feature_extractor(feature_class: str, names: Sequence[str]):
    extractor = featureextractor.RadiomicsFeatureExtractor(
        binWidth=BIN_WIDTH_HU, normalize=False, resampledPixelSpacing=None, kernelRadius=1, maskedKernel=True)
    extractor.disableAllFeatures()
    extractor.enableFeaturesByName(**{feature_class: list(names)})
    extractor.settings.update({"voxelBased": True, "voxelBatch": 256, "kernelRadius": 1, "maskedKernel": True,
                               "binWidth": BIN_WIDTH_HU, "normalize": False, "resampledPixelSpacing": None})
    return extractor


def voxel_feature_matrix(ct_1mm: sitk.Image, roi_1mm: sitk.Image) -> Tuple[np.ndarray, np.ndarray]:
    """Return the (n_voxels x 19) matrix of voxel-level features and the boolean tumor array."""
    tumor = sitk.GetArrayFromImage(roi_1mm) > 0
    n_voxels = int(tumor.sum())
    if n_voxels == 0:
        raise ValueError("The ROI is empty after resampling to 1 mm")
    matrix = np.empty((n_voxels, sum(len(v) for v in VOXEL_FEATURES.values())), dtype=float)
    column = 0
    for feature_class, names in VOXEL_FEATURES.items():
        maps = _voxel_feature_extractor(feature_class, names).execute(ct_1mm, roi_1mm, voxelBased=True)
        for name in names:
            key = "original_%s_%s" % (feature_class, name)
            if key not in maps:
                raise KeyError("PyRadiomics did not return voxel feature %s" % key)
            feature_map = sitk.Resample(maps[key], ct_1mm, sitk.Transform(), sitk.sitkNearestNeighbor,
                                        0.0, sitk.sitkFloat64)
            matrix[:, column] = sitk.GetArrayFromImage(feature_map)[tumor]
            column += 1
    if not np.isfinite(matrix).all():
        raise ValueError("Non-finite voxel-level feature values")
    return matrix, tumor


def cluster_habitats(ct_1mm: sitk.Image, tumor: np.ndarray, matrix: np.ndarray) -> Tuple[sitk.Image, dict]:
    """K-means habitat clustering; returns a uint8 label map (0 = background, 1-3 = H1-H3)."""
    minimum, maximum = matrix.min(axis=0), matrix.max(axis=0)
    scaled = np.zeros_like(matrix)
    varying = maximum > minimum
    if np.any(varying):
        scaled[:, varying] = (matrix[:, varying] - minimum[varying]) / (maximum[varying] - minimum[varying])
    clusters = KMeans(n_clusters=N_HABITATS, random_state=KMEANS_RANDOM_STATE,
                      n_init=KMEANS_N_INIT).fit_predict(scaled)
    hu = sitk.GetArrayFromImage(ct_1mm)[tumor].astype(float)
    cluster_means = np.array([hu[clusters == k].mean() for k in range(N_HABITATS)])
    remap = np.empty(N_HABITATS, dtype=int)
    for habitat, cluster in enumerate(np.argsort(cluster_means), start=1):
        remap[cluster] = habitat
    labels = remap[clusters].astype(np.uint8)
    counts = np.bincount(labels, minlength=N_HABITATS + 1)[1:]
    if np.any(counts == 0):
        raise ValueError("At least one habitat is empty")
    label_array = np.zeros(tumor.shape, dtype=np.uint8)
    label_array[tumor] = labels
    habitat_map = sitk.GetImageFromArray(label_array)
    habitat_map.CopyInformation(ct_1mm)
    constant = [name for name, keep in zip(_voxel_feature_names(), varying) if not keep]
    qc = {"tumor_voxels_1mm": int(tumor.sum()),
          "habitat_voxels": {"H%d" % h: int(counts[h - 1]) for h in range(1, N_HABITATS + 1)},
          "habitat_mean_hu": {"H%d" % h: float(hu[labels == h].mean()) for h in range(1, N_HABITATS + 1)},
          "constant_voxel_features": constant}
    return habitat_map, qc


def _voxel_feature_names() -> List[str]:
    return ["original_%s_%s" % (c, n) for c, names in VOXEL_FEATURES.items() for n in names]


# --------------------------------------------------------------------------- habitat radiomics
def _image_type(prefix: str) -> str:
    if prefix.startswith("log-"):
        return "LoG"
    if prefix.startswith("wavelet-"):
        return "Wavelet"
    if prefix.startswith("lbp-"):
        return "LBP3D"
    return _SIMPLE_IMAGE_TYPES[prefix]


def extract_selected_features(image: sitk.Image, mask: sitk.Image, names: Sequence[str],
                              config_path: Path) -> Dict[str, float]:
    """Extract only the named PyRadiomics features (e.g. ``wavelet-LLH_glcm_Imc1``)."""
    groups: Dict[str, dict] = {}
    for name in names:
        prefix, feature_class, feature = name.rsplit("_", 2)
        image_type = _image_type(prefix)
        group = groups.setdefault(image_type, {"classes": {}, "sigma": set()})
        group["classes"].setdefault(feature_class, set()).add(feature)
        if image_type == "LoG":  # e.g. log-sigma-2-0-mm-3D -> sigma 2.0
            parts = prefix.split("-")
            group["sigma"].add(float(parts[2] + "." + parts[3]))
    values: Dict[str, float] = {}
    for image_type, group in groups.items():
        extractor = featureextractor.RadiomicsFeatureExtractor(str(config_path))
        extractor.disableAllImageTypes()
        extractor.enableImageTypeByName(image_type,
                                        customArgs={"sigma": sorted(group["sigma"])} if image_type == "LoG" else {})
        extractor.disableAllFeatures()
        extractor.enableFeaturesByName(**{k: sorted(v) for k, v in group["classes"].items()})
        output = extractor.execute(image, mask)
        values.update({n: float(output[n]) for n in names if n in output})
    missing = [n for n in names if n not in values]
    if missing:
        raise ValueError("Features not returned by PyRadiomics: %s" % ", ".join(missing))
    if not np.isfinite(list(values.values())).all():
        raise ValueError("Non-finite habitat radiomic feature values")
    return {n: values[n] for n in names}


# --------------------------------------------------------------------------- full branch
def run_habitat_branch(ct: sitk.Image, roi: sitk.Image, feature_order: Sequence[str], config_path: Path,
                       workdir: Path) -> HabitatResult:
    """Resample, partition into habitats and extract the selected habitat features.

    ``ct`` and ``roi`` are native-resolution images on the same grid (see :func:`check_inputs`).
    ``feature_order`` lists the Habitat_Rad features as ``H<k>__<pyradiomics feature name>``.
    """
    workdir = Path(workdir)
    ct_1mm = write_and_reload(resample_ct_to_1mm(ct), workdir / "ct_1mm.nii.gz")
    roi_1mm = write_and_reload(resample_roi_to_reference(roi, ct_1mm), workdir / "roi_1mm.nii.gz")
    matrix, tumor = voxel_feature_matrix(ct_1mm, roi_1mm)
    habitat_map, qc = cluster_habitats(ct_1mm, tumor, matrix)
    label_array = sitk.GetArrayFromImage(habitat_map)
    features: Dict[str, float] = {}
    for h in range(1, N_HABITATS + 1):
        tag = "H%d" % h
        mask = sitk.GetImageFromArray((label_array == h).astype(np.uint8))
        mask.CopyInformation(ct_1mm)
        mask = write_and_reload(mask, workdir / ("habitat_%s.nii.gz" % tag))
        names = [n.split("__", 1)[1] for n in feature_order if n.startswith(tag + "__")]
        if names:
            extracted = extract_selected_features(ct_1mm, mask, names, config_path)
            features.update({tag + "__" + k: v for k, v in extracted.items()})
    features = {n: features[n] for n in feature_order}
    return HabitatResult(features=features, habitat_map=habitat_map, ct_1mm=ct_1mm, roi_1mm=roi_1mm, qc=qc)
