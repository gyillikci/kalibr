#!/usr/bin/env python3
"""
Calibrate camera intrinsics from image folder.

Usage:
    python -m kalibr_standalone.scripts.calibrate_camera \\
        --images ./calibration_data/cam0 \\
        --target target.yaml \\
        --model pinhole-radtan

    # Multiple cameras (stereo)
    python -m kalibr_standalone.scripts.calibrate_camera \\
        --images ./data/cam0 ./data/cam1 \\
        --target target.yaml \\
        --model pinhole-radtan pinhole-radtan
"""

import argparse
import os
import sys


CAMERA_MODELS = [
    'pinhole-radtan',
    'pinhole-equi',
    'pinhole-fov',
    'omni-none',
    'omni-radtan',
    'eucm-none',
    'ds-none'
]


def main():
    parser = argparse.ArgumentParser(
        description='Calibrate camera intrinsics and extrinsics from image folders',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Camera models:
    pinhole-radtan  - Pinhole with radial-tangential distortion
    pinhole-equi    - Pinhole with equidistant (fisheye) distortion
    pinhole-fov     - Pinhole with FOV distortion
    omni-none       - Omnidirectional without distortion
    omni-radtan     - Omnidirectional with radial-tangential distortion
    eucm-none       - Extended Unified Camera Model
    ds-none         - Double Sphere model

Examples:
    # Single camera calibration
    %(prog)s --images ./data/cam0 --target target.yaml

    # Stereo camera calibration
    %(prog)s --images ./data/cam0 ./data/cam1 --target target.yaml \\
             --model pinhole-radtan pinhole-radtan

    # Fisheye camera
    %(prog)s --images ./data/cam0 --target target.yaml --model pinhole-equi
"""
    )

    parser.add_argument('--images', nargs='+', required=True,
                       help='Path(s) to image folder(s)')
    parser.add_argument('--target', required=True,
                       help='Calibration target YAML file')
    parser.add_argument('--model', nargs='+', default=['pinhole-radtan'],
                       choices=CAMERA_MODELS,
                       help='Camera model(s) (default: pinhole-radtan)')
    parser.add_argument('--output', '-o', default=None,
                       help='Output path (default: based on image folder)')
    parser.add_argument('--from-to', nargs=2, type=float, default=None,
                       metavar=('START', 'END'),
                       help='Use images from START to END seconds')
    parser.add_argument('--freq', type=float, default=None,
                       help='Maximum image frequency [Hz]')
    parser.add_argument('--approx-sync', type=float, default=0.02,
                       help='Time tolerance for image sync [s] (default: 0.02)')
    parser.add_argument('--no-shuffle', action='store_true',
                       help='Do not shuffle dataset processing order')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Verbose output')

    args = parser.parse_args()

    # Validate arguments
    if len(args.model) == 1 and len(args.images) > 1:
        args.model = args.model * len(args.images)
    elif len(args.model) != len(args.images):
        parser.error("Number of models must match number of image folders")

    # Import calibration module
    try:
        from ..calibration import CameraCalibrator
    except ImportError as e:
        print(f"Error: Could not import calibration module: {e}")
        print("Make sure Kalibr is properly built and in your Python path.")
        sys.exit(1)

    # Determine output path
    if args.output is None:
        args.output = os.path.splitext(args.images[0])[0]

    print("\n" + "=" * 60)
    print("CAMERA CALIBRATION")
    print("=" * 60)
    print(f"Image folders: {args.images}")
    print(f"Target config: {args.target}")
    print(f"Camera models: {args.model}")
    print(f"Output: {args.output}")
    print("=" * 60 + "\n")

    try:
        # Create calibrator
        calibrator = CameraCalibrator(
            target_yaml=args.target,
            camera_model=args.model[0],  # Use first model for now
            verbose=args.verbose
        )

        # Run calibration
        results = calibrator.calibrate(
            image_folders=args.images,
            from_to=args.from_to,
            frequency=args.freq,
            approx_sync_tol=args.approx_sync,
            shuffle=not args.no_shuffle
        )

        # Save results
        calibrator.save_results(args.output)

        # Print summary
        print("\n" + "=" * 60)
        print("CALIBRATION RESULTS")
        print("=" * 60)
        calibrator.print_results()

        print("\n" + "=" * 60)
        print("Output files:")
        print(f"  Camera chain: {args.output}-camchain.yaml")
        print(f"  Detailed results: {args.output}-results-cam.txt")
        print(f"  Report: {args.output}-report-cam.pdf")
        print("=" * 60)

    except Exception as e:
        print(f"\nError during calibration: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
