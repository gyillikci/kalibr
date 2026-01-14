"""
USB camera capture module for Kalibr calibration.

Uses OpenCV to capture images from USB cameras with precise timestamping.

Usage:
    from kalibr_standalone.data_capture import USBCamera

    cam = USBCamera(device_id=0, resolution=(1280, 720), fps=30)
    cam.start()

    # Get latest frame
    timestamp, frame = cam.get_latest()

    # Or register a callback
    def on_frame(timestamp, frame):
        cv2.imshow('Camera', frame)
    cam.set_callback(on_frame)

    cam.stop()
"""

import cv2
import time
import threading
import numpy as np
from typing import Optional, Callable, Tuple, List
from collections import deque

from ..utils.time import Time
from ..utils.logging import get_logger

logger = get_logger('usb_camera')


class USBCamera:
    """
    USB camera capture with timestamping.

    Captures frames from a USB camera using OpenCV and provides
    nanosecond timestamps for calibration.
    """

    def __init__(
        self,
        device_id: int = 0,
        resolution: Tuple[int, int] = (1280, 720),
        fps: int = 30,
        grayscale: bool = True,
        auto_exposure: bool = True,
        exposure_time: Optional[float] = None,
        buffer_size: int = 1000,
        backend: int = None
    ):
        """
        Initialize USB camera.

        Args:
            device_id: Camera device ID (0 for first camera)
            resolution: (width, height) tuple
            fps: Frames per second
            grayscale: Convert frames to grayscale
            auto_exposure: Enable auto exposure
            exposure_time: Manual exposure time in ms (if auto_exposure=False)
            buffer_size: Number of frames to buffer
            backend: OpenCV backend (None for auto, cv2.CAP_V4L2, cv2.CAP_DSHOW, etc.)
        """
        self.device_id = device_id
        self.resolution = resolution
        self.fps = fps
        self.grayscale = grayscale
        self.auto_exposure = auto_exposure
        self.exposure_time = exposure_time
        self.buffer_size = buffer_size
        self.backend = backend

        self._capture = None
        self._running = False
        self._thread = None
        self._callback = None
        self._frame_buffer = deque(maxlen=buffer_size)
        self._lock = threading.Lock()

        # Statistics
        self._frame_count = 0
        self._start_time = None
        self._dropped_frames = 0

    def _open_camera(self) -> bool:
        """Open the camera device."""
        try:
            if self.backend is not None:
                self._capture = cv2.VideoCapture(self.device_id, self.backend)
            else:
                # Try V4L2 backend on Linux, otherwise default
                try:
                    self._capture = cv2.VideoCapture(self.device_id, cv2.CAP_V4L2)
                except:
                    self._capture = cv2.VideoCapture(self.device_id)

            if not self._capture.isOpened():
                logger.error(f"Failed to open camera {self.device_id}")
                return False

            # Set resolution
            self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
            self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])

            # Set FPS
            self._capture.set(cv2.CAP_PROP_FPS, self.fps)

            # Set buffer size to minimum to reduce latency
            self._capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            # Configure exposure
            if not self.auto_exposure:
                self._capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # Manual mode
                if self.exposure_time:
                    self._capture.set(cv2.CAP_PROP_EXPOSURE, self.exposure_time)
            else:
                self._capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)  # Auto mode

            # Log actual settings
            actual_width = self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)
            actual_height = self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
            actual_fps = self._capture.get(cv2.CAP_PROP_FPS)

            logger.info(f"Camera {self.device_id} opened: {int(actual_width)}x{int(actual_height)} @ {actual_fps} fps")

            return True

        except Exception as e:
            logger.error(f"Failed to open camera: {e}")
            return False

    def start(self) -> bool:
        """
        Start capturing frames.

        Returns:
            True if started successfully
        """
        if self._running:
            logger.warning("Already running")
            return True

        if not self._open_camera():
            return False

        self._running = True
        self._start_time = time.time()
        self._frame_count = 0
        self._dropped_frames = 0

        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

        logger.info("Camera capture started")
        return True

    def stop(self):
        """Stop capturing frames."""
        self._running = False

        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None

        if self._capture:
            self._capture.release()
            self._capture = None

        elapsed = time.time() - self._start_time if self._start_time else 0
        rate = self._frame_count / elapsed if elapsed > 0 else 0

        logger.info(f"Camera capture stopped. {self._frame_count} frames in {elapsed:.1f}s "
                   f"({rate:.1f} fps), {self._dropped_frames} dropped")

    def _capture_loop(self):
        """Main capture loop running in a thread."""
        while self._running:
            try:
                # Get timestamp before capture for more accurate timing
                capture_time = time.time()

                ret, frame = self._capture.read()

                if not ret:
                    self._dropped_frames += 1
                    continue

                # Convert timestamp to nanoseconds
                timestamp_ns = int(capture_time * 1e9)

                # Convert to grayscale if needed
                if self.grayscale and len(frame.shape) == 3:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                self._store_frame(timestamp_ns, frame)

            except Exception as e:
                if self._running:
                    logger.error(f"Error in capture loop: {e}")
                    self._dropped_frames += 1

    def _store_frame(self, timestamp_ns: int, frame: np.ndarray):
        """Store frame in buffer and call callback."""
        self._frame_count += 1

        frame_data = (timestamp_ns, frame.copy())

        with self._lock:
            self._frame_buffer.append(frame_data)

        if self._callback:
            try:
                ts = Time.from_nsec(timestamp_ns)
                self._callback(ts, frame)
            except Exception as e:
                logger.error(f"Callback error: {e}")

    def set_callback(self, callback: Callable[[Time, np.ndarray], None]):
        """
        Set callback for new frames.

        Args:
            callback: Function(timestamp, frame) called for each frame
        """
        self._callback = callback

    def get_latest(self) -> Optional[Tuple[Time, np.ndarray]]:
        """
        Get the latest frame.

        Returns:
            Tuple of (timestamp, frame) or None if no data
        """
        with self._lock:
            if not self._frame_buffer:
                return None
            ts_ns, frame = self._frame_buffer[-1]
            return (Time.from_nsec(ts_ns), frame.copy())

    def get_frame(self) -> Optional[Tuple[Time, np.ndarray]]:
        """Alias for get_latest()."""
        return self.get_latest()

    def get_buffer(self) -> List[Tuple[int, np.ndarray]]:
        """
        Get all buffered frames.

        Returns:
            List of (timestamp_ns, frame) tuples
        """
        with self._lock:
            return [(ts, frame.copy()) for ts, frame in self._frame_buffer]

    def clear_buffer(self):
        """Clear the frame buffer."""
        with self._lock:
            self._frame_buffer.clear()

    def get_statistics(self) -> dict:
        """Get capture statistics."""
        elapsed = time.time() - self._start_time if self._start_time else 0
        return {
            'frame_count': self._frame_count,
            'elapsed_time': elapsed,
            'fps': self._frame_count / elapsed if elapsed > 0 else 0,
            'dropped_frames': self._dropped_frames,
            'buffer_size': len(self._frame_buffer),
            'running': self._running
        }

    def get_camera_info(self) -> dict:
        """Get camera information."""
        if self._capture is None:
            return {'status': 'not connected'}

        return {
            'device_id': self.device_id,
            'width': int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'fps': self._capture.get(cv2.CAP_PROP_FPS),
            'exposure': self._capture.get(cv2.CAP_PROP_EXPOSURE),
            'gain': self._capture.get(cv2.CAP_PROP_GAIN),
            'brightness': self._capture.get(cv2.CAP_PROP_BRIGHTNESS),
            'contrast': self._capture.get(cv2.CAP_PROP_CONTRAST),
            'backend': self._capture.getBackendName() if hasattr(self._capture, 'getBackendName') else 'unknown'
        }

    def set_exposure(self, exposure_ms: float):
        """Set manual exposure time in milliseconds."""
        if self._capture:
            self._capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            self._capture.set(cv2.CAP_PROP_EXPOSURE, exposure_ms)
            self.auto_exposure = False
            self.exposure_time = exposure_ms

    def set_auto_exposure(self, enabled: bool = True):
        """Enable or disable auto exposure."""
        if self._capture:
            if enabled:
                self._capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
            else:
                self._capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            self.auto_exposure = enabled

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()


class MultiCamera:
    """
    Multi-camera capture for stereo or multi-camera setups.

    Captures synchronized frames from multiple USB cameras.
    """

    def __init__(
        self,
        device_ids: List[int],
        resolution: Tuple[int, int] = (1280, 720),
        fps: int = 30,
        grayscale: bool = True
    ):
        """
        Initialize multi-camera capture.

        Args:
            device_ids: List of camera device IDs
            resolution: (width, height) tuple
            fps: Frames per second
            grayscale: Convert frames to grayscale
        """
        self.device_ids = device_ids
        self.cameras = {}

        for dev_id in device_ids:
            self.cameras[dev_id] = USBCamera(
                device_id=dev_id,
                resolution=resolution,
                fps=fps,
                grayscale=grayscale
            )

    def start(self) -> bool:
        """Start all cameras."""
        success = True
        for dev_id, camera in self.cameras.items():
            if not camera.start():
                logger.error(f"Failed to start camera {dev_id}")
                success = False
        return success

    def stop(self):
        """Stop all cameras."""
        for camera in self.cameras.values():
            camera.stop()

    def get_latest(self) -> dict:
        """
        Get the latest frame from each camera.

        Returns:
            Dict mapping device_id to (timestamp, frame) tuples
        """
        frames = {}
        for dev_id, camera in self.cameras.items():
            result = camera.get_latest()
            if result:
                frames[dev_id] = result
        return frames

    def set_callback(self, device_id: int, callback: Callable):
        """Set callback for a specific camera."""
        if device_id in self.cameras:
            self.cameras[device_id].set_callback(callback)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
