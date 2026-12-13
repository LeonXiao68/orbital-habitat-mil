# Orbital Habitat-MIL

**Locked inference code for noncontrast CT habitat radiomics and 2.5D multi-instance learning to distinguish malignant from benign orbital tumors**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](#installation)

This repository accompanies the article *Distinguishing malignant orbital tumors using noncontrast CT habitat radiomics and multi-instance learning: multicenter, multireader evaluation* (under review). It provides the code for **habitat partitioning**, **2.5D multi-instance learning (MIL) encoding** and **model inference**, together with the locked model parameters. The trained CNN weights are attached to the [v1.0.0 release](https://github.com/LeonXiao68/orbital-habitat-mil/releases/tag/v1.0.0).

> **Research use only.** This software is not a medical device and must not be used for clinical decision-making.

## Contents

- [Scope](#scope)
- [Pipeline](#pipeline)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Model weights](#model-weights)
- [Quick start with a synthetic case](#quick-start-with-a-synthetic-case)
- [Running on your own data](#running-on-your-own-data)
- [Output](#output)
- [Implementation notes](#implementation-notes)
- [Verification](#verification)
- [Citation](#citation)
- [License](#license)

## Scope

**Included:** a single-case pipeline that takes a noncontrast CT, a tumor region of interest (ROI) and the patient's age and returns the Habitat_Rad probability (PHabitat), the MIL_Rad probability (PMIL), the combined-model probability of malignancy (PCombined) and the predicted class, plus the locked parameters, the PyRadiomics configuration and a synthetic demo case.

**Not included:** patient data, model development code (feature selection, classifier training, cross-validation), the comparison whole-tumor radiomics model, the automated nnU-Net segmentation model and the workstation graphical interface.

## Pipeline

```mermaid
flowchart LR
    A["Noncontrast CT + tumor ROI"] --> B["1-mm isotropic resampling"]
    B --> C["19 voxel-level features<br/>3x3x3 neighbourhood"]
    C --> D["K-means, K = 3<br/>H1-H3 by mean HU"]
    D --> E["20 habitat radiomic features"]
    E --> F["Habitat_Rad: PHabitat"]
    B --> G["5 axial slices<br/>-4, -2, 0, +2, +4 mm"]
    G --> H["ResNet50, DenseNet201, VGG19<br/>15 slice probabilities"]
    H --> I["PLH + BoW encoding<br/>18 of 206 features"]
    I --> J["MIL_Rad: PMIL"]
    F --> K["Combined model with age"]
    J --> K
    K --> L["PCombined >= 0.274: malignant"]
```

| Step | Locked specification |
|---|---|
| Resampling | 1 x 1 x 1 mm; CT by linear and ROI by nearest-neighbour interpolation; origin and direction of the input CT preserved |
| Voxel-level features | 19 PyRadiomics features (first order, GLCM, GLRLM, GLSZM, NGTDM) in a 3 x 3 x 3 neighbourhood restricted to the tumor (kernel radius 1, masked kernel), fixed bin width 5 HU |
| Habitat partitioning | per-feature min-max scaling to [0, 1] within the tumor (constant features set to 0); K-means with K = 3, `n_init = 20`, `random_state = 20260827`; clusters relabelled H1-H3 in ascending order of mean attenuation |
| Habitat radiomics | 20 features (H1: 5, H2: 9, H3: 6) from original and filtered images, PyRadiomics 3.0.1, [`configs/pyradiomics_1834.yaml`](configs/pyradiomics_1834.yaml) |
| 2.5D sampling | axial slice with the largest ROI area (ties: closest to the median tied index); offsets -4, -2, 0, +2, +4 mm; square crop with side equal to the longer side of the axial ROI bounding box, zero padding; min-max scaling to [-1, 1]; 224 x 224 pixels (nearest neighbour); 3 identical channels |
| CNNs | ResNet50, DenseNet201 and VGG19 (ImageNet-initialized, fine-tuned, single-logit output) |
| MIL encoding | predicted likelihood histogram (PLH) and TF-IDF bag of words (BoW) over 101 probability terms (0.00-1.00) and 2 predicted-class terms (threshold 0.5): 206 candidate features, of which the model uses 18 (11 PLH, 7 BoW) |
| Models | Habitat_Rad and MIL_Rad: L2-regularized logistic regression on z-scored features. Combined model: logit(P) = -10.2343 + 0.0875 x age + 2.8648 x PHabitat + 6.3790 x PMIL; malignant if P >= 0.274 |

## Repository structure

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── run_inference.py                  # command-line entry point (one case)
├── configs/
│   └── pyradiomics_1834.yaml         # PyRadiomics settings (1-mm input, bin width 5 HU, 19 filters)
├── models/
│   ├── locked_model_parameters.json  # Habitat_Rad, MIL_Rad, bag-of-words and combined-model parameters
│   └── README.md
├── src/
│   ├── habitat_partitioning.py       # resampling, voxel features, K-means habitats, habitat radiomics
│   ├── mil_encoding.py               # 2.5D slice sampling, CNN inference, PLH/BoW encoding
│   └── inference.py                  # standardization, branch models and combined model
├── weights/
│   ├── README.md                     # put the three downloaded .pth files here
│   └── SHA256SUMS.txt
├── demo/
│   └── generate_synthetic_case.py    # synthetic CT/ROI for a smoke test (no patient data)
└── tests/
    └── test_specification.py         # checks against the specification in the article
```

## Installation

Verified environment: Python 3.10.12 (Linux x86_64) with NumPy 1.21.6, SciPy 1.7.3, scikit-learn 1.0.2, PyWavelets 1.3.0, SimpleITK 2.1.1.1, trimesh 3.21.7, PyRadiomics 3.0.1, PyTorch 1.12.1 and torchvision 0.13.1.

```bash
git clone https://github.com/LeonXiao68/orbital-habitat-mil.git
cd orbital-habitat-mil
conda create -n habitat-mil python=3.10 -y      # or: python3.10 -m venv .venv
conda activate habitat-mil
pip install numpy==1.21.6 "setuptools<70" wheel
pip install --no-build-isolation -r requirements.txt
```

Notes:

- **Software versions in the study.** Habitat features were computed with Python 3.7.12, PyRadiomics 3.0.1 (Supplementary Appendix S3), NumPy 1.21.6, SciPy 1.7.3, scikit-learn 1.0.2 (K-means), SimpleITK 2.1.1.1 and trimesh 3.21.7. These versions are pinned here because K-means habitat labels and radiomic feature values can change between library versions. The CNNs were trained with Python 3.11.9, PyTorch 2.4.0 and torchvision 0.19.0, and the MIL classifiers with scikit-learn 1.5.1 (Supplementary Appendix S4). This repository runs both branches in one verified Python 3.10.12 environment: the CNN weights are standard `state_dict`s, and the Habitat_Rad and MIL_Rad logistic regressions are applied from their exported coefficients, so the training versions of PyTorch and scikit-learn are not needed for inference (see [Verification](#verification)).
- PyRadiomics 3.0.1 publishes binary wheels only up to Python 3.7. On newer Python versions pip compiles it from source, which needs NumPy installed beforehand (hence `--no-build-isolation`) and a C compiler (gcc on Linux, Xcode Command Line Tools on macOS, Microsoft C++ Build Tools on Windows). With Python 3.7 the same requirements install from binary wheels.
- `trimesh` is needed by the PyRadiomics LBP3D filter. Without it PyRadiomics skips LBP3D features silently, and inference stops with a "features not returned" error.
- A GPU is optional. On a 4-core CPU one case takes about 0.5-1.5 min, mostly for voxel-level radiomics.
- On Windows, use ASCII-only paths for the input files, the output folder and the temporary folder; older SimpleITK builds, including the pinned 2.1.1.1, cannot open paths with non-ASCII characters.

## Model weights

Download the three files from the [v1.0.0 release](https://github.com/LeonXiao68/orbital-habitat-mil/releases/tag/v1.0.0) into `weights/`:

```bash
for f in resnet50_2p5d_locked.pth densenet201_2p5d_locked.pth vgg19_2p5d_locked.pth; do
  curl -L -o weights/$f https://github.com/LeonXiao68/orbital-habitat-mil/releases/download/v1.0.0/$f
done
cd weights && sha256sum -c SHA256SUMS.txt && cd ..
```

| File | Size | SHA-256 |
|---|---|---|
| `resnet50_2p5d_locked.pth` | 94.3 MB | `683341e79798ed707b153019cbbe7665cf83f48f08a2d93c9b08e8df38c39b9c` |
| `densenet201_2p5d_locked.pth` | 73.7 MB | `c85eb72c27447eff77071eccc7f7e9bce5293f86b14b7f68c1cc3297a9f26e14` |
| `vgg19_2p5d_locked.pth` | 558.3 MB | `d6bc3b8b22bf9fd0a1e8191ef482d844984df07233186b596cc08fc1065e3a9c` |

The files are plain PyTorch `state_dict`s: no optimizer state or training metadata. `run_inference.py` verifies the checksums before loading and loads the weights without executing pickled code (`weights_only=True` on PyTorch >= 1.13, a restricted unpickler otherwise).

## Quick start with a synthetic case

```bash
python demo/generate_synthetic_case.py --output-dir demo/synthetic_case
python run_inference.py --ct demo/synthetic_case/ct.nii.gz --roi demo/synthetic_case/roi.nii.gz \
    --age 50 --weights-dir weights --output-dir outputs/synthetic_case
```

The synthetic case is an ellipsoidal heterogeneous "tumor" in a 64 x 64 x 64 volume and contains no patient data, so its probabilities have no clinical meaning. In the verified environment it gives PHabitat = 0.996496, PMIL = 0.758417 and PCombined = 0.861876; agreement to about 6 decimals indicates a working installation (CNN outputs can differ in the last digits between CPU, GPU and PyTorch versions).

## Running on your own data

```bash
python run_inference.py --ct path/to/ct.nii.gz --roi path/to/roi.nii.gz --age 63 \
    --weights-dir weights --output-dir outputs/case_001
```

| Argument | Description |
|---|---|
| `--ct` | Noncontrast CT in Hounsfield units, 3D NIfTI (or another SimpleITK-readable format). The study used thin-slice reconstructions of 1.25 mm or less. Convert DICOM first, for example with `dcm2niix`. |
| `--roi` | Tumor ROI on exactly the same voxel grid as the CT (nonzero = tumor). In the study the ROI covered the whole tumor, including cystic, necrotic and calcified components, delineated on axial images. |
| `--age` | Age in years. |
| `--weights-dir` | Folder with the three `.pth` files (default `weights`). |
| `--output-dir` | Folder for `result.json` and `habitat_map.nii.gz` (default `outputs`). |
| `--device` | `auto` (default), `cpu` or `cuda`. |
| `--largest-component` | Keep only the largest 26-connected component of the ROI (useful for automated segmentations). |
| `--keep-intermediate` | Keep the 1-mm CT, 1-mm ROI and habitat masks in `<output-dir>/intermediate`. |
| `--no-habitat-map` | Do not write `habitat_map.nii.gz`. |
| `--skip-weight-check` | Skip SHA-256 verification of the weights. |

The central slice +/- 4 mm must lie inside the CT volume. From Python:

```python
from src.inference import predict_case

result = predict_case("ct.nii.gz", "roi.nii.gz", age_years=63, weights_dir="weights", output_dir="outputs/case_001")
print(result["PCombined"], result["predicted_label"])
```

## Output

`result.json`:

| Field | Meaning |
|---|---|
| `PHabitat` | Habitat_Rad probability of malignancy |
| `PMIL` | MIL_Rad probability of malignancy |
| `PCombined` | combined-model probability of malignancy |
| `threshold` | locked decision threshold, 0.273851 (reported as 0.274) |
| `predicted_class`, `predicted_label` | 1 / `malignant` if `PCombined >= threshold`, otherwise 0 / `benign` |
| `habitat_features`, `mil_features` | model inputs before standardization |
| `cnn_slice_probabilities` | the 15 slice-level CNN probabilities |
| `quality_control` | tumor and habitat voxel counts, mean HU per habitat, sampled slices |
| `software` | package versions used for the run |

`habitat_map.nii.gz` is a label map on the 1-mm grid (same origin and direction as the input CT): 0 = background, 1 = H1, 2 = H2, 3 = H3.

## Implementation notes

- **Precision.** The model runs with full double-precision parameters from [`models/locked_model_parameters.json`](models/locked_model_parameters.json). The article reports them rounded to 3-4 decimals (for example, the threshold 0.273851 is reported as 0.274); the rounded values are listed under `as_reported_in_manuscript`.
- **Intermediate images.** As in the locked pipeline, the 1-mm CT, the 1-mm ROI and the habitat masks are written to NIfTI and read back before use, so that image geometry has NIfTI header precision before nearest-neighbour resampling decisions are made.
- **PLH binning.** Each 2-decimal probability term is assigned to histogram bin `int(float(term) * 100)`. Because of binary floating point, the terms 0.29, 0.57 and 0.58 fall into bins 28, 56 and 57. The locked model was trained on features computed this way, so the behaviour is kept to reproduce it exactly. Bag-of-words features use the term strings and are not affected. As a result, the selected feature `Hist_prob_057` in `models/locked_model_parameters.json` counts the term 0.58; Supplementary Table S5c of the article lists it as `Hist_prob_058` / PLH (0.58) (see [`models/README.md`](models/README.md)).
- **Determinism.** K-means uses a fixed `random_state`; habitat features are deterministic for a given software environment.

## Verification

Before release, this package was compared with the original locked implementation:

- **Random inputs:** 40,000 inputs for the combined model and 20,000 each for Habitat_Rad and for the MIL encoding with MIL_Rad. Maximum absolute differences in PCombined, PHabitat and PMIL were 0, all 206 encoded MIL features were identical, and the predicted class agreed in every case.
- **Two de-identified study cases** (not distributed), run on a different operating system and Python and PyTorch versions than the original runs: identical 1-mm CT, 1-mm ROI and habitat labels; the 20 habitat features agreed within 2 x 10^-14; PHabitat, PMIL and PCombined agreed within 6 x 10^-17, with the same predicted class.
- **CNN weights:** every tensor is bitwise identical to the model state of the training checkpoints, and forward outputs on random input were identical.

## Citation

Citation details (authors, journal and DOI) will be added here when the article is published.

## License

The code and model weights are released under the [MIT License](LICENSE). PyRadiomics, PyTorch, torchvision, SimpleITK and scikit-learn are distributed under their own licenses.

## Contact

Questions and bug reports: please open an issue in this repository.
