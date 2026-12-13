#!/usr/bin/env python
"""Single-case inference with the locked habitat radiomics + 2.5D MIL model.

Example
-------
python run_inference.py --ct case/ct.nii.gz --roi case/roi.nii.gz --age 50 \
    --weights-dir weights --output-dir outputs/case
"""
import argparse
import json
import sys

from src.inference import predict_case


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--ct", required=True, help="noncontrast CT in Hounsfield units (NIfTI)")
    parser.add_argument("--roi", required=True, help="binary tumor ROI on the same voxel grid as --ct (NIfTI)")
    parser.add_argument("--age", required=True, type=float, help="patient age in years")
    parser.add_argument("--weights-dir", default="weights", help="folder with the three released .pth files")
    parser.add_argument("--output-dir", default="outputs", help="folder for result.json and habitat_map.nii.gz")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="device for the CNNs")
    parser.add_argument("--no-habitat-map", action="store_true", help="do not save habitat_map.nii.gz")
    parser.add_argument("--largest-component", action="store_true",
                        help="keep only the largest 26-connected ROI component before inference")
    parser.add_argument("--keep-intermediate", action="store_true",
                        help="keep resampled CT/ROI and habitat masks in <output-dir>/intermediate")
    parser.add_argument("--skip-weight-check", action="store_true", help="skip SHA-256 verification of the weights")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    result = predict_case(args.ct, args.roi, args.age, args.weights_dir, output_dir=args.output_dir,
                          device=args.device, save_habitat_map=not args.no_habitat_map,
                          largest_component=args.largest_component, keep_intermediate=args.keep_intermediate,
                          verify_weights=not args.skip_weight_check)
    summary = {k: result[k] for k in ("PHabitat", "PMIL", "PCombined", "threshold", "predicted_class",
                                      "predicted_label", "runtime_seconds")}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
