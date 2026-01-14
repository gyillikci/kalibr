"""
Data capture modules for Kalibr Standalone.

Provides real-time data capture from:
- Orange Cube flight controller via MAVLink (IMU data)
- USB cameras via OpenCV
- Synchronized recording of camera + IMU data
"""

from .mavlink_imu import OrangeCubeIMU, MAVLinkIMU
from .usb_camera import USBCamera
from .recorder import DataRecorder

__all__ = [
    'OrangeCubeIMU',
    'MAVLinkIMU',
    'USBCamera',
    'DataRecorder'
]
