"""Checks of the released model against the specification reported in the article.

Run from the repository root with ``python -m pytest tests`` or ``python tests/test_specification.py``.
The end-to-end test runs only if the three CNN weight files are present in ``weights/``
(or in the folder given by the environment variable ``HABITAT_MIL_WEIGHTS``).
"""
import json
import math
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PARAMS = json.loads((ROOT / "models" / "locked_model_parameters.json").read_text(encoding="utf-8"))


def test_habitat_rad_specification():
    block = PARAMS["habitat_rad"]
    assert len(block["feature_order"]) == 20
    counts = [sum(n.startswith(h + "__") for n in block["feature_order"]) for h in ("H1", "H2", "H3")]
    assert counts == [5, 9, 6]
    assert all(len(block[k]) == 20 for k in ("mean", "sd", "coef"))


def test_mil_rad_specification():
    order = PARAMS["mil_rad"]["feature_order"]
    assert len(order) == 18
    assert sum(n.startswith("Hist_") for n in order) == 11
    assert sum(n.startswith("Bow_") for n in order) == 7


def test_combined_model_matches_article():
    model = PARAMS["combined_model"]
    assert [round(b, 4) for b in model["beta"]] == [-10.2343, 0.0875, 2.8648, 6.379]
    assert round(model["threshold"], 3) == 0.274


def test_combined_prediction_formula():
    from src.inference import combined_prediction
    b0, b1, b2, b3 = PARAMS["combined_model"]["beta"]
    out = combined_prediction(50, 0.4, 0.3, PARAMS["combined_model"])
    assert abs(out["PCombined"] - 1 / (1 + math.exp(-(b0 + b1 * 50 + b2 * 0.4 + b3 * 0.3)))) < 1e-15


def test_mil_encoding_dimension():
    from src.mil_encoding import encode_prediction_distribution
    probabilities = [0.06, 0.13, 0.83, 0.93, 0.03, 0.0, 0.01, 0.66, 0.93, 0.0, 0.0, 0.75, 1.0, 0.12, 0.01]
    assert len(encode_prediction_distribution(probabilities, PARAMS["mil_bag_of_words"])) == 206


def test_synthetic_case_end_to_end():
    weights = Path(os.environ.get("HABITAT_MIL_WEIGHTS", str(ROOT / "weights")))
    if not all((weights / w["file"]).is_file() for w in PARAMS["cnn_weights"].values()):
        try:
            import pytest
            pytest.skip("CNN weights not found in %s" % weights)
        except ImportError:
            return "skipped (CNN weights not found in %s)" % weights
    import SimpleITK as sitk
    sys.path.insert(0, str(ROOT / "demo"))
    from generate_synthetic_case import make_synthetic_case
    from src.inference import predict_case
    with tempfile.TemporaryDirectory() as tmp:
        ct, roi = make_synthetic_case()
        sitk.WriteImage(ct, str(Path(tmp) / "ct.nii.gz"), True)
        sitk.WriteImage(roi, str(Path(tmp) / "roi.nii.gz"), True)
        result = predict_case(Path(tmp) / "ct.nii.gz", Path(tmp) / "roi.nii.gz", 50, weights, device="cpu")
    expected = {"PHabitat": 0.9964959315292143, "PMIL": 0.7584174272259248, "PCombined": 0.8618763610274255}
    for key, value in expected.items():
        assert abs(result[key] - value) < 1e-5, (key, result[key], value)
    assert result["predicted_class"] == 1


if __name__ == "__main__":
    for name, function in sorted(globals().items()):
        if name.startswith("test_"):
            outcome = function()
            print("PASS" if outcome is None else "SKIP", name, outcome or "")
