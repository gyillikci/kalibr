#!/usr/bin/env python3
"""
Calibrate IMU-camera extrinsics and temporal alignment.

Usage:
    python -m kalibr_standalone.scripts.calibrate_imu_camera \\
        --images ./calibration_data/cam0 \\
        --imu ./calibration_data/imu.csv \\
        --target target.yaml \\
        --imu-yaml imu.yaml \\
        --cam-chain camchain.yaml
"""

import argparse
import os
import sys


def main():
    parser = argparse.ArgumentParser(
        description='Calibrate IMU-camera spatial and temporal parameters',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Required files:
    --cam-chain: Camera chain calibration from kalibr_standalone calibrate_camera
                 (output: *-camchain.yaml)

    --imu-yaml:  IMU parameters file with noise characteristics:
                   accelerometer_noise_density: 0.006
                   accelerometer_random_walk: 0.0002
                   gyroscope_noise_density: 0.0004
                   gyroscope_random_walk: 4.0e-06
                   update_rate: 200.0

    --target:    Calibration target configuration (same as camera calibration)

Examples:
    # Basic IMU-camera calibration
    %(prog)s --images ./data/cam0 --imu ./data/imu.csv \\
             --target target.yaml --imu-yaml imu.yaml \\
             --cam-chain camchain.yaml

    # Disable temporal calibration
    %(prog)s --images ./data/cam0 --imu ./data/imu.csv \\
             --target target.yaml --imu-yaml imu.yaml \\
             --cam-chain camchain.yaml --no-time-calibration
"""
    )

    parser.add_argument('--images', nargs='+', required=True,
                       help='Path(s) to image folder(s)')
    parser.add_argument('--imu', required=True,
                       help='Path to IMU CSV file')
    parser.add_argument('--target', required=True,
                       help='Calibration target YAML file')
    parser.add_argument('--imu-yaml', required=True,
                       help='IMU parameters YAML file')
    parser.add_argument('--cam-chain', required=True,
                       help='Camera chain YAML from camera calibration')
    parser.add_argument('--output', '-o', default=None,
                       help='Output path (default: based on image folder)')
    parser.add_argument('--from-to', nargs=2, type=float, default=None,
                       metavar=('START', 'END'),
                       help='Use data from START to END seconds')
    parser.add_argument('--no-time-calibration', action='store_true',
                       help='Disable temporal calibration')
    parser.add_argument('--max-iter', type=int, default=30,
                       help='Maximum optimization iterations (default: 30)')
    parser.add_argument('--timeoffset-padding', type=float, default=0.03,
                       help='Max timeoffset change [s] (default: 0.03)')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Verbose output')

    args = parser.parse_args()

    # Import calibration module
    try:
        from ..calibration import ImuCameraCalibrator
    except ImportError as e:
        print(f"Error: Could not import calibration module: {e}")
        print("Make sure Kalibr is properly built and in your Python path.")
        sys.exit(1)

    # Determine output path
    if args.output is None:
        args.output = os.path.splitext(args.images[0])[0]

    print("\n" + "=" * 60)
    print("IMU-CAMERA CALIBRATION")
    print("=" * 60)
    print(f"Image folders: {args.images}")
    print(f"IMU data: {args.imu}")
    print(f"Target config: {args.target}")
    print(f"IMU config: {args.imu_yaml}")
    print(f"Camera chain: {args.cam_chain}")
    print(f"Output: {args.output}")
    print("=" * 60 + "\n")

    try:
        # Create calibrator
        calibrator = ImuCameraCalibrator(
            camera_chain_yaml=args.cam_chain,
            imu_yaml=args.imu_yaml,
            target_yaml=args.target,
            verbose=args.verbose
        )

        # Run calibration
        results = calibrator.calibrate(
            image_folders=args.images,
            imu_csv=args.imu,
            from_to=args.from_to,
            no_time_calibration=args.no_time_calibration,
            max_iterations=args.max_iter,
            timeoffset_padding=args.timeoffset_padding
        )

        # Save results
        calibrator.save_results(args.output)

        print("\n" + "=" * 60)
        print("Output files:")
        print(f"  Camera-IMU chain: {args.output}-camchain-imucam.yaml")
        print(f"  IMU calibration: {args.output}-imu.yaml")
        print(f"  Detailed results: {args.output}-results-imucam.txt")
        print(f"  Report: {args.output}-report-imucam.pdf")
        print("=" * 60)

    except Exception as e:
        print(f"\nError during calibration: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
