#!/usr/bin/env python3
"""
Record calibration data from Orange Cube (MAVLink) and USB camera.

Usage:
    python -m kalibr_standalone.scripts.record_data --output ./calibration_data

    # With custom settings
    python -m kalibr_standalone.scripts.record_data \\
        --output ./calibration_data \\
        --imu-port /dev/ttyACM0 \\
        --camera-device 0 \\
        --resolution 1280 720 \\
        --fps 30 \\
        --duration 60

    # Multiple cameras
    python -m kalibr_standalone.scripts.record_data \\
        --output ./calibration_data \\
        --camera-device 0 1 \\
        --resolution 640 480
"""

import argparse
import os
import sys
import time


def main():
    parser = argparse.ArgumentParser(
        description='Record calibration data from Orange Cube and USB camera(s)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic recording (60 seconds)
    %(prog)s --output ./my_calibration_data --duration 60

    # Record until Ctrl+C
    %(prog)s --output ./my_calibration_data

    # Multiple cameras
    %(prog)s --output ./stereo_data --camera-device 0 1

    # Custom IMU connection (UDP)
    %(prog)s --output ./data --imu-port udp:localhost:14550

Tips for good calibration data:
    - Move the calibration target slowly and smoothly
    - Cover all corners of the camera frame
    - Include rotation around all axes
    - Avoid motion blur (move slowly)
    - Ensure good lighting on the calibration target
    - Record at least 60-120 seconds of data
"""
    )

    parser.add_argument('--output', '-o', required=True,
                       help='Output directory for recorded data')
    parser.add_argument('--imu-port', default='/dev/ttyACM0',
                       help='MAVLink connection (serial port or UDP address)')
    parser.add_argument('--imu-baudrate', type=int, default=921600,
                       help='Serial baudrate for IMU (default: 921600)')
    parser.add_argument('--camera-device', nargs='+', type=int, default=[0],
                       help='Camera device ID(s) (default: 0)')
    parser.add_argument('--resolution', nargs=2, type=int, default=[1280, 720],
                       metavar=('WIDTH', 'HEIGHT'),
                       help='Camera resolution (default: 1280 720)')
    parser.add_argument('--fps', type=int, default=30,
                       help='Camera FPS (default: 30)')
    parser.add_argument('--duration', type=float, default=None,
                       help='Recording duration in seconds (default: until Ctrl+C)')
    parser.add_argument('--image-format', choices=['png', 'jpg'], default='png',
                       help='Image format (default: png)')
    parser.add_argument('--no-imu', action='store_true',
                       help='Disable IMU recording (camera only)')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Verbose output')

    args = parser.parse_args()

    # Import here to avoid slow startup for --help
    from ..data_capture import OrangeCubeIMU, USBCamera, DataRecorder
    from ..utils.logging import setup_logging

    # Setup logging
    import logging
    setup_logging(logging.DEBUG if args.verbose else logging.INFO)

    # Create output directory
    os.makedirs(args.output, exist_ok=True)

    # Create cameras
    cameras = {}
    for i, dev_id in enumerate(args.camera_device):
        cam_name = f'cam{i}'
        print(f"Initializing {cam_name} (device {dev_id})...")
        cameras[cam_name] = USBCamera(
            device_id=dev_id,
            resolution=tuple(args.resolution),
            fps=args.fps,
            grayscale=True
        )

    # Create IMU
    imu = None
    if not args.no_imu:
        print(f"Initializing IMU ({args.imu_port})...")
        imu = OrangeCubeIMU(
            connection_string=args.imu_port,
            baudrate=args.imu_baudrate
        )

    # Create recorder
    recorder = DataRecorder(
        output_dir=args.output,
        cameras=cameras,
        imu=imu,
        image_format=args.image_format
    )

    print("\n" + "=" * 60)
    print("CALIBRATION DATA RECORDING")
    print("=" * 60)
    print(f"Output directory: {args.output}")
    print(f"Cameras: {list(cameras.keys())}")
    print(f"Resolution: {args.resolution[0]}x{args.resolution[1]} @ {args.fps} fps")
    if imu:
        print(f"IMU: {args.imu_port}")
    else:
        print("IMU: disabled")
    if args.duration:
        print(f"Duration: {args.duration} seconds")
    else:
        print("Duration: until Ctrl+C")
    print("=" * 60)

    print("\nInstructions:")
    print("  1. Hold the calibration target in front of the camera")
    print("  2. Move it slowly through the entire field of view")
    print("  3. Include rotations around all axes")
    print("  4. Avoid motion blur - move smoothly and slowly")
    print("")

    try:
        recorder.start()

        if args.duration:
            print(f"Recording for {args.duration} seconds...")
            start_time = time.time()
            while time.time() - start_time < args.duration:
                status = recorder.get_status()
                elapsed = status['elapsed_seconds']
                frame_counts = status['frame_counts']
                imu_count = status['imu_count']
                frames_str = ', '.join(f"{k}:{v}" for k, v in frame_counts.items())
                print(f"\r[{elapsed:.1f}s] Frames: {frames_str}, IMU: {imu_count}    ",
                      end='', flush=True)
                time.sleep(0.5)
        else:
            print("Recording... Press Ctrl+C to stop.\n")
            while True:
                status = recorder.get_status()
                elapsed = status['elapsed_seconds']
                frame_counts = status['frame_counts']
                imu_count = status['imu_count']
                frames_str = ', '.join(f"{k}:{v}" for k, v in frame_counts.items())
                print(f"\r[{elapsed:.1f}s] Frames: {frames_str}, IMU: {imu_count}    ",
                      end='', flush=True)
                time.sleep(0.5)

    except KeyboardInterrupt:
        print("\n\nStopping recording...")

    finally:
        recorder.stop()

    print("\n" + "=" * 60)
    print("Recording complete!")
    print(f"Data saved to: {args.output}")
    print("=" * 60)

    # Print next steps
    print("\nNext steps:")
    print("  1. Create/check your target.yaml (calibration target parameters)")
    print("  2. Create/check your imu.yaml (IMU noise parameters)")
    print("  3. Run camera calibration:")
    print(f"     python -m kalibr_standalone.scripts.calibrate_camera \\")
    print(f"         --images {args.output}/cam0 \\")
    print(f"         --target target.yaml")
    print("  4. Run IMU-camera calibration:")
    print(f"     python -m kalibr_standalone.scripts.calibrate_imu_camera \\")
    print(f"         --images {args.output}/cam0 \\")
    print(f"         --imu {args.output}/imu.csv \\")
    print(f"         --target target.yaml \\")
    print(f"         --imu-yaml imu.yaml \\")
    print(f"         --cam-chain camchain.yaml")


if __name__ == '__main__':
    main()
