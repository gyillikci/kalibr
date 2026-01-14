"""
Kalibr Standalone - ROS-free camera and IMU calibration toolkit

This module provides a ROS-independent interface for:
- Capturing data from Orange Cube (MAVLink) and USB cameras
- Reading calibration datasets from CSV/image files
- Running camera and IMU calibration

Usage:
    # Data capture
    from kalibr_standalone.data_capture import OrangeCubeIMU, USBCamera, DataRecorder

    # Dataset reading
    from kalibr_standalone.dataset_readers import ImageFolderReader, CsvImuReader

    # Calibration
    from kalibr_standalone.calibration import CameraCalibrator, ImuCameraCalibrator
"""

__version__ = "1.0.0"
__author__ = "Kalibr Standalone Project"
