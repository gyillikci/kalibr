"""
Synchronized data recorder for camera and IMU capture.

Records camera images and IMU data with synchronized timestamps
for calibration with Kalibr.

Usage:
    from kalibr_standalone.data_capture import DataRecorder, OrangeCubeIMU, USBCamera

    imu = OrangeCubeIMU('/dev/ttyACM0')
    camera = USBCamera(device_id=0)

    recorder = DataRecorder(
        output_dir='./calibration_data',
        cameras={'cam0': camera},
        imu=imu
    )

    recorder.start()
    # Move the calibration target around...
    recorder.stop()

    # Data saved to:
    # ./calibration_data/
    #   cam0/
    #     1234567890.png
    #     1234567891.png
    #     ...
    #     timestamps.txt
    #   imu.csv
    #   recording_info.yaml
"""

import os
import cv2
import csv
import yaml
import time
import threading
import queue
import numpy as np
from typing import Dict, Optional
from datetime import datetime

from .mavlink_imu import MAVLinkIMU
from .usb_camera import USBCamera
from ..utils.time import Time
from ..utils.logging import get_logger

logger = get_logger('recorder')


class DataRecorder:
    """
    Synchronized data recorder for camera and IMU.

    Records data to a directory structure compatible with Kalibr:
    - Images saved as PNG files with timestamp filenames
    - IMU data saved as CSV
    - Metadata saved as YAML
    """

    def __init__(
        self,
        output_dir: str,
        cameras: Dict[str, USBCamera] = None,
        imu: MAVLinkIMU = None,
        image_format: str = 'png',
        jpeg_quality: int = 95,
        save_color: bool = False,
        max_queue_size: int = 1000
    ):
        """
        Initialize data recorder.

        Args:
            output_dir: Directory to save recorded data
            cameras: Dict mapping camera names to USBCamera instances
            imu: MAVLinkIMU instance
            image_format: Image format ('png' or 'jpg')
            jpeg_quality: JPEG quality if using jpg format
            save_color: Save color images (default: grayscale)
            max_queue_size: Maximum queue size for async saving
        """
        self.output_dir = output_dir
        self.cameras = cameras or {}
        self.imu = imu
        self.image_format = image_format.lower()
        self.jpeg_quality = jpeg_quality
        self.save_color = save_color
        self.max_queue_size = max_queue_size

        self._running = False
        self._recording = False
        self._save_thread = None
        self._image_queue = queue.Queue(maxsize=max_queue_size)
        self._imu_data = []
        self._imu_lock = threading.Lock()

        # Statistics
        self._frame_counts = {name: 0 for name in self.cameras}
        self._imu_count = 0
        self._start_time = None
        self._dropped_frames = 0

        # Timestamp files
        self._timestamp_files = {}

    def _setup_directories(self):
        """Create output directory structure."""
        os.makedirs(self.output_dir, exist_ok=True)

        # Create camera directories
        for cam_name in self.cameras:
            cam_dir = os.path.join(self.output_dir, cam_name)
            os.makedirs(cam_dir, exist_ok=True)
            logger.info(f"Created camera directory: {cam_dir}")

    def _setup_callbacks(self):
        """Setup callbacks for cameras and IMU."""
        # Camera callbacks
        for cam_name, camera in self.cameras.items():
            def make_callback(name):
                def callback(timestamp, frame):
                    if self._recording:
                        self._on_camera_frame(name, timestamp, frame)
                return callback
            camera.set_callback(make_callback(cam_name))

        # IMU callback
        if self.imu:
            def imu_callback(timestamp, omega, alpha):
                if self._recording:
                    self._on_imu_data(timestamp, omega, alpha)
            self.imu.set_callback(imu_callback)

    def _on_camera_frame(self, cam_name: str, timestamp: Time, frame: np.ndarray):
        """Handle incoming camera frame."""
        timestamp_ns = timestamp.to_nsec()

        # Queue frame for async saving
        try:
            self._image_queue.put_nowait((cam_name, timestamp_ns, frame.copy()))
            self._frame_counts[cam_name] += 1
        except queue.Full:
            self._dropped_frames += 1
            logger.warning(f"Frame dropped for {cam_name} - queue full")

    def _on_imu_data(self, timestamp: Time, omega: np.ndarray, alpha: np.ndarray):
        """Handle incoming IMU data."""
        timestamp_ns = timestamp.to_nsec()

        with self._imu_lock:
            self._imu_data.append((timestamp_ns, omega.copy(), alpha.copy()))
            self._imu_count += 1

    def _save_loop(self):
        """Background thread for saving images."""
        while self._running or not self._image_queue.empty():
            try:
                cam_name, timestamp_ns, frame = self._image_queue.get(timeout=0.1)
                self._save_image(cam_name, timestamp_ns, frame)
                self._image_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Error saving image: {e}")

    def _save_image(self, cam_name: str, timestamp_ns: int, frame: np.ndarray):
        """Save a single image."""
        cam_dir = os.path.join(self.output_dir, cam_name)

        # Filename is timestamp in nanoseconds
        ext = 'jpg' if self.image_format == 'jpg' else 'png'
        filename = f"{timestamp_ns}.{ext}"
        filepath = os.path.join(cam_dir, filename)

        # Convert to color if needed
        if self.save_color and len(frame.shape) == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

        # Save image
        if self.image_format == 'jpg':
            cv2.imwrite(filepath, frame, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        else:
            cv2.imwrite(filepath, frame)

        # Write to timestamps file
        if cam_name not in self._timestamp_files:
            ts_file = os.path.join(cam_dir, 'timestamps.txt')
            self._timestamp_files[cam_name] = open(ts_file, 'w')
            self._timestamp_files[cam_name].write("# timestamp_ns filename\n")

        self._timestamp_files[cam_name].write(f"{timestamp_ns} {filename}\n")

    def _save_imu_data(self):
        """Save IMU data to CSV file."""
        if not self._imu_data:
            logger.warning("No IMU data to save")
            return

        csv_path = os.path.join(self.output_dir, 'imu.csv')

        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['timestamp', 'omega_x', 'omega_y', 'omega_z',
                           'alpha_x', 'alpha_y', 'alpha_z'])

            with self._imu_lock:
                for timestamp_ns, omega, alpha in self._imu_data:
                    writer.writerow([
                        timestamp_ns,
                        omega[0], omega[1], omega[2],
                        alpha[0], alpha[1], alpha[2]
                    ])

        logger.info(f"Saved {len(self._imu_data)} IMU measurements to {csv_path}")

    def _save_metadata(self):
        """Save recording metadata."""
        elapsed = time.time() - self._start_time if self._start_time else 0

        metadata = {
            'recording_info': {
                'timestamp': datetime.now().isoformat(),
                'duration_seconds': elapsed,
            },
            'cameras': {},
            'imu': {}
        }

        # Camera info
        for cam_name, camera in self.cameras.items():
            info = camera.get_camera_info()
            metadata['cameras'][cam_name] = {
                'device_id': camera.device_id,
                'resolution': list(camera.resolution),
                'fps': camera.fps,
                'frame_count': self._frame_counts.get(cam_name, 0),
                'actual_fps': self._frame_counts.get(cam_name, 0) / elapsed if elapsed > 0 else 0
            }

        # IMU info
        if self.imu:
            metadata['imu'] = {
                'connection': self.imu.connection_string,
                'message_count': self._imu_count,
                'rate_hz': self._imu_count / elapsed if elapsed > 0 else 0
            }

        metadata['statistics'] = {
            'dropped_frames': self._dropped_frames
        }

        yaml_path = os.path.join(self.output_dir, 'recording_info.yaml')
        with open(yaml_path, 'w') as f:
            yaml.dump(metadata, f, default_flow_style=False)

        logger.info(f"Saved metadata to {yaml_path}")

    def start(self) -> bool:
        """
        Start recording.

        This starts the cameras and IMU, and begins saving data to disk.

        Returns:
            True if started successfully
        """
        if self._running:
            logger.warning("Already running")
            return True

        # Setup
        self._setup_directories()
        self._setup_callbacks()

        # Reset state
        self._imu_data = []
        self._frame_counts = {name: 0 for name in self.cameras}
        self._imu_count = 0
        self._dropped_frames = 0
        self._timestamp_files = {}

        # Start save thread
        self._running = True
        self._save_thread = threading.Thread(target=self._save_loop, daemon=True)
        self._save_thread.start()

        # Start cameras
        for cam_name, camera in self.cameras.items():
            if not camera.start():
                logger.error(f"Failed to start camera {cam_name}")
                self.stop()
                return False

        # Start IMU
        if self.imu:
            if not self.imu.start():
                logger.error("Failed to start IMU")
                self.stop()
                return False

        # Begin recording
        self._start_time = time.time()
        self._recording = True

        logger.info("Recording started")
        return True

    def stop(self):
        """Stop recording and save all data."""
        self._recording = False

        # Stop cameras
        for camera in self.cameras.values():
            camera.stop()

        # Stop IMU
        if self.imu:
            self.imu.stop()

        # Stop save thread
        self._running = False
        if self._save_thread:
            self._save_thread.join(timeout=10.0)

        # Wait for queue to empty
        self._image_queue.join()

        # Close timestamp files
        for f in self._timestamp_files.values():
            f.close()

        # Save IMU data and metadata
        self._save_imu_data()
        self._save_metadata()

        elapsed = time.time() - self._start_time if self._start_time else 0
        logger.info(f"Recording stopped after {elapsed:.1f}s")
        logger.info(f"  Camera frames: {self._frame_counts}")
        logger.info(f"  IMU messages: {self._imu_count}")
        logger.info(f"  Dropped frames: {self._dropped_frames}")

    def pause(self):
        """Pause recording (keeps cameras/IMU running but stops saving)."""
        self._recording = False
        logger.info("Recording paused")

    def resume(self):
        """Resume recording."""
        self._recording = True
        logger.info("Recording resumed")

    def get_status(self) -> dict:
        """Get current recording status."""
        elapsed = time.time() - self._start_time if self._start_time else 0
        return {
            'running': self._running,
            'recording': self._recording,
            'elapsed_seconds': elapsed,
            'frame_counts': self._frame_counts.copy(),
            'imu_count': self._imu_count,
            'dropped_frames': self._dropped_frames,
            'queue_size': self._image_queue.qsize()
        }

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()


def record_calibration_data(
    output_dir: str,
    imu_connection: str = '/dev/ttyACM0',
    camera_device: int = 0,
    duration_seconds: float = None,
    resolution: tuple = (1280, 720),
    fps: int = 30
) -> str:
    """
    Convenience function to record calibration data.

    Args:
        output_dir: Directory to save data
        imu_connection: MAVLink connection string for IMU
        camera_device: Camera device ID
        duration_seconds: Recording duration (None for manual stop)
        resolution: Camera resolution
        fps: Camera FPS

    Returns:
        Path to the output directory
    """
    from .mavlink_imu import OrangeCubeIMU
    from .usb_camera import USBCamera

    # Create devices
    imu = OrangeCubeIMU(imu_connection)
    camera = USBCamera(
        device_id=camera_device,
        resolution=resolution,
        fps=fps
    )

    # Create recorder
    recorder = DataRecorder(
        output_dir=output_dir,
        cameras={'cam0': camera},
        imu=imu
    )

    try:
        recorder.start()

        if duration_seconds:
            print(f"Recording for {duration_seconds} seconds...")
            print("Move the calibration target slowly through the camera view.")
            time.sleep(duration_seconds)
        else:
            print("Recording... Press Ctrl+C to stop.")
            print("Move the calibration target slowly through the camera view.")
            while True:
                time.sleep(1)
                status = recorder.get_status()
                print(f"\rFrames: {status['frame_counts']['cam0']}, "
                      f"IMU: {status['imu_count']}", end='', flush=True)

    except KeyboardInterrupt:
        print("\nStopping...")

    finally:
        recorder.stop()

    return output_dir
