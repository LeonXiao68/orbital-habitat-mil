"""2.5D slice sampling, CNN inference and multi-instance distribution encoding.

Steps of the locked 2.5D MIL branch (all on the 1-mm resampled CT and ROI):

1. The central slice is the axial slice with the largest ROI area; when several slices
   share the maximum, the one closest to the median index of the tied slices is used.
   Five slices are sampled at offsets -4, -2, 0, +2 and +4 mm.
2. A square crop whose side equals the longer side of the axial ROI bounding box is
   applied to all five slices (zero padding outside the image), min-max scaled to
   [-1, 1], resized to 224 x 224 pixels (nearest neighbour) and copied to 3 channels.
3. ResNet50, DenseNet201 and VGG19 (single-logit heads) give 3 x 5 = 15 slice-level
   probabilities of malignancy.
4. The 15 probabilities are encoded as a predicted likelihood histogram (PLH) and a
   TF-IDF bag of words (BoW): 101 probability terms (0.00-1.00, probabilities rounded to
   2 decimals) and 2 predicted-class terms (unrounded probabilities dichotomized at 0.5)
   per method, i.e. 206 candidate features.
"""
from __future__ import annotations

import hashlib
import pickle
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import SimpleITK as sitk

SLICE_OFFSETS = (-4, -2, 0, 2, 4)
CNN_INPUT_SIZE = 224
ARCHITECTURES = ("resnet50", "densenet201", "vgg19")
WEIGHT_FILES = {"resnet50": "resnet50_2p5d_locked.pth",
                "densenet201": "densenet201_2p5d_locked.pth",
                "vgg19": "vgg19_2p5d_locked.pth"}


# --------------------------------------------------------------------------- 2.5D slice sampling
def center_slice(mask_zyx: np.ndarray) -> Tuple[int, int, np.ndarray]:
    """Index of the largest-area axial slice (ties: closest to the median tied index)."""
    areas = mask_zyx.sum(axis=(1, 2), dtype=np.int64)
    maximum = int(areas.max())
    tied = np.flatnonzero(areas == maximum).astype(int)
    median = float(np.median(tied))
    center = min(tied.tolist(), key=lambda index: (abs(index - median), index))
    return int(center), maximum, tied


def square_box(mask_zyx: np.ndarray) -> dict:
    """Square axial crop box centred on the ROI bounding box (side = longer box side)."""
    _, ys, xs = np.where(mask_zyx)
    xmin, xmax = int(xs.min()), int(xs.max())
    ymin, ymax = int(ys.min()), int(ys.max())
    side = max(xmax - xmin + 1, ymax - ymin + 1)
    x_start = int(np.floor((xmin + xmax + 1) / 2.0 - side / 2.0))
    y_start = int(np.floor((ymin + ymax + 1) / 2.0 - side / 2.0))
    return {"xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax, "side": side,
            "x_start": x_start, "x_end": x_start + side, "y_start": y_start, "y_end": y_start + side}


def crop_with_zero_padding(array_yx: np.ndarray, box: dict) -> np.ndarray:
    """Crop ``box`` from a 2D slice, padding with 0 beyond the image boundary."""
    y0, y1, x0, x1 = box["y_start"], box["y_end"], box["x_start"], box["x_end"]
    result = np.zeros((box["side"], box["side"]), dtype=array_yx.dtype)
    sy0, sy1 = max(0, y0), min(array_yx.shape[0], y1)
    sx0, sx1 = max(0, x0), min(array_yx.shape[1], x1)
    if sy1 > sy0 and sx1 > sx0:
        result[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = array_yx[sy0:sy1, sx0:sx1]
    return result


def nearest_resize(array_yx: np.ndarray, target: int = CNN_INPUT_SIZE) -> np.ndarray:
    """Nearest-neighbour resize of a 2D array to ``target`` x ``target`` pixels."""
    rows = np.floor((np.arange(target, dtype=np.float64) + 0.5) * array_yx.shape[0] / target).astype(int)
    cols = np.floor((np.arange(target, dtype=np.float64) + 0.5) * array_yx.shape[1] / target).astype(int)
    rows = np.clip(rows, 0, array_yx.shape[0] - 1)
    cols = np.clip(cols, 0, array_yx.shape[1] - 1)
    return array_yx[np.ix_(rows, cols)]


def scale_to_unit_range(raw: np.ndarray) -> Optional[np.ndarray]:
    """Min-max scaling to [-1, 1]; returns None for a constant crop."""
    low, high = float(raw.min()), float(raw.max())
    if high == low:
        return None
    return (2.0 * (raw.astype(np.float32) - low) / (high - low) - 1.0).astype(np.float32)


def build_slice_stack(ct_1mm: sitk.Image, roi_1mm: sitk.Image) -> Tuple[np.ndarray, dict]:
    """Return the (5, 3, 224, 224) float32 CNN input stack and sampling metadata."""
    ct = sitk.GetArrayFromImage(ct_1mm)
    mask = sitk.GetArrayFromImage(roi_1mm) > 0
    if ct.shape != mask.shape or not mask.any():
        raise ValueError("CT and ROI must share the 1-mm grid and the ROI must not be empty")
    center, max_area, tied = center_slice(mask)
    box = square_box(mask)
    z_indices = [center + offset for offset in SLICE_OFFSETS]
    if min(z_indices) < 0 or max(z_indices) >= mask.shape[0]:
        raise ValueError("The sampled slices (central slice +/- 4 mm) extend beyond the CT volume")
    stack = []
    for z in z_indices:
        scaled = scale_to_unit_range(crop_with_zero_padding(ct[z], box).astype(np.float32))
        if scaled is None:
            raise ValueError("Constant image crop on slice %d" % z)
        rgb = np.repeat(nearest_resize(scaled, CNN_INPUT_SIZE)[:, :, None], 3, axis=2).astype(np.float32)
        stack.append(np.transpose(rgb, (2, 0, 1)))
    meta = {"central_slice_index": int(center), "central_slice_roi_area_mm2": int(max_area),
            "tied_slice_indices": tied.tolist(), "sampled_slice_indices": z_indices,
            "crop_side_mm": int(box["side"])}
    return np.stack(stack), meta


# --------------------------------------------------------------------------- CNN inference
def build_cnn(architecture: str):
    """torchvision backbone with a single-logit output layer (no pretrained download)."""
    import torch.nn as nn
    from torchvision import models
    if architecture == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 1)
    elif architecture == "densenet201":
        model = models.densenet201(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, 1)
    elif architecture == "vgg19":
        model = models.vgg19(weights=None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 1)
    else:
        raise ValueError("Unknown architecture: %s" % architecture)
    return model


def sha256sum(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _StateDictUnpickler(pickle.Unpickler):
    """Only allows the objects that make up a plain PyTorch state_dict (for old PyTorch)."""

    _ALLOWED = {("collections", "OrderedDict"), ("torch._utils", "_rebuild_tensor_v2"),
                ("torch._utils", "_rebuild_parameter")}

    def find_class(self, module, name):
        if (module, name) in self._ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError("Blocked object in weight file: %s.%s" % (module, name))


class _StateDictPickleModule:
    Unpickler = _StateDictUnpickler
    load = pickle.load


def load_state_dict(path: Path):
    """Load a plain state_dict without executing arbitrary pickled code."""
    import torch
    try:
        return torch.load(str(path), map_location="cpu", weights_only=True)
    except TypeError:  # PyTorch < 1.13 has no weights_only argument
        return torch.load(str(path), map_location="cpu", pickle_module=_StateDictPickleModule)


def load_cnn(architecture: str, weights_dir: Path, device, expected_sha256: Optional[str] = None):
    path = Path(weights_dir) / WEIGHT_FILES[architecture]
    if not path.is_file():
        raise FileNotFoundError("Missing CNN weights %s. Download the three .pth files from the GitHub "
                                "release into %s (see README)." % (path.name, Path(weights_dir)))
    if expected_sha256 and sha256sum(path) != expected_sha256:
        raise ValueError("SHA-256 mismatch for %s: the file is corrupted or not the released weights" % path.name)
    model = build_cnn(architecture)
    model.load_state_dict(load_state_dict(path), strict=True)
    return model.to(device).eval()


def resolve_device(device: str = "auto"):
    import torch
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def predict_slice_probabilities(stack: np.ndarray, weights_dir: Path, device: str = "auto",
                                checksums: Optional[Dict[str, str]] = None, batch_size: int = 16) -> List[float]:
    """Return 15 slice-level probabilities, ordered ResNet50, DenseNet201, VGG19 x offsets -4..+4."""
    import torch
    torch_device = resolve_device(device)
    probabilities: List[float] = []
    for architecture in ARCHITECTURES:
        model = load_cnn(architecture, weights_dir, torch_device, (checksums or {}).get(architecture))
        with torch.no_grad():
            for start in range(0, len(stack), batch_size):
                batch = torch.from_numpy(np.ascontiguousarray(stack[start:start + batch_size])).to(torch_device)
                probabilities.extend(torch.sigmoid(model(batch).reshape(-1)).cpu().numpy().tolist())
        del model
        if torch_device.type == "cuda":
            torch.cuda.empty_cache()
    return probabilities


# --------------------------------------------------------------------------- distribution encoding
def encode_prediction_distribution(probabilities: Sequence[float], bag_of_words: dict) -> Dict[str, float]:
    """Encode 15 slice probabilities into the 206 PLH and BoW candidate features.

    Implementation note: the PLH bin of each 2-decimal probability term is
    ``int(float(term) * 100)``. Because of binary floating point, the terms 0.29, 0.57
    and 0.58 fall into bins 28, 56 and 57. The locked model was trained on features
    computed in exactly this way, so the behaviour is kept for reproducibility. BoW
    features use the term strings themselves and are not affected.
    """
    raw = np.asarray(probabilities, dtype=float)
    if raw.shape != (15,) or not np.isfinite(raw).all() or np.any((raw < 0) | (raw > 1)):
        raise ValueError("Expected 15 finite probabilities in [0, 1]")
    terms = [format(Decimal(str(float(p))).quantize(Decimal(".01"), rounding=ROUND_HALF_UP), ".2f") for p in raw]
    probability_histogram = np.bincount((np.asarray(terms, dtype=float) * 100).astype(np.int64),
                                        minlength=101).astype(float)
    predicted = (raw >= 0.5).astype(int)
    class_histogram = np.bincount(predicted, minlength=2).astype(float)
    features: Dict[str, float] = {}
    for histogram, prefix in ((probability_histogram, "Hist_prob_"), (class_histogram, "Hist_pred_")):
        span = histogram.max() - histogram.min()
        if span == 0:
            raise ValueError("Constant per-patient histogram")
        scaled = (histogram - histogram.min()) / span
        names = ["%s%03d" % (prefix, i) if prefix == "Hist_prob_" else "%s%d" % (prefix, i)
                 for i in range(len(histogram))]
        features.update(zip(names, scaled))
    for key, document in (("probability", terms), ("prediction", [str(int(c)) for c in predicted])):
        vocabulary = bag_of_words[key]
        vector = np.asarray([document.count(t) for t in vocabulary["vocabulary_tokens_sorted"]], dtype=float)
        vector = vector * np.asarray(vocabulary["idf"], dtype=float)
        norm = np.linalg.norm(vector)
        vector = vector / norm if norm else vector
        features.update(zip(vocabulary["feature_names"], vector))
    if len(features) != 206:
        raise ValueError("Unexpected number of MIL features: %d" % len(features))
    return features
