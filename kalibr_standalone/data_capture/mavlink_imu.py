"""
MAVLink IMU reader for Orange Cube and other flight controllers.

Uses pymavlink to communicate with the flight controller and retrieve
high-rate IMU data for calibration.

Installation:
    pip install pymavlink

Usage:
    from kalibr_standalone.data_capture import OrangeCubeIMU

    imu = OrangeCubeIMU('/dev/ttyACM0', baudrate=921600)
    imu.start()

    # Get latest IMU data
    timestamp, omega, alpha = imu.get_latest()

    # Or register a callback
    def on_imu(timestamp, omega, alpha):
        print(f"IMU: {omega}, {alpha}")
    imu.set_callback(on_imu)

    imu.stop()
"""

import time
import threading
import queue
import numpy as np
from typing import Optional, Callable, Tuple, List
from collections import deque

from ..utils.time import Time
from ..utils.logging import get_logger

logger = get_logger('mavlink_imu')


class MAVLinkIMU:
    """
    Base class for MAVLink-based IMU data capture.

    Connects to a MAVLink-enabled device and captures RAW_IMU or
    SCALED_IMU messages at high rate.
    """

    # MAVLink message IDs
    MSG_RAW_IMU = 27
    MSG_SCALED_IMU = 26
    MSG_SCALED_IMU2 = 116
    MSG_SCALED_IMU3 = 129
    MSG_HIGHRES_IMU = 105

    def __init__(
        self,
        connection_string: str,
        baudrate: int = 921600,
        source_system: int = 255,
        source_component: int = 0,
        imu_id: int = 0,
        use_raw: bool = False,
        buffer_size: int = 10000
    ):
        """
        Initialize MAVLink IMU reader.

        Args:
            connection_string: MAVLink connection string
                - Serial: '/dev/ttyACM0' or '/dev/ttyUSB0'
                - UDP: 'udp:localhost:14550'
                - TCP: 'tcp:localhost:5760'
            baudrate: Serial baudrate (default 921600 for Orange Cube)
            source_system: MAVLink source system ID
            source_component: MAVLink source component ID
            imu_id: Which IMU to use (0=primary, 1=secondary, 2=tertiary)
            use_raw: Use RAW_IMU instead of SCALED_IMU
            buffer_size: Size of the data buffer
        """
        self.connection_string = connection_string
        self.baudrate = baudrate
        self.source_system = source_system
        self.source_component = source_component
        self.imu_id = imu_id
        self.use_raw = use_raw
        self.buffer_size = buffer_size

        self._connection = None
        self._running = False
        self._thread = None
        self._callback = None
        self._data_buffer = deque(maxlen=buffer_size)
        self._lock = threading.Lock()

        # Calibration/scaling factors (can be overridden)
        self._gyro_scale = 1.0  # rad/s per raw unit
        self._accel_scale = 1.0  # m/s^2 per raw unit

        # Statistics
        self._message_count = 0
        self._start_time = None
        self._last_timestamp = None

    def connect(self) -> bool:
        """
        Establish MAVLink connection.

        Returns:
            True if connection successful
        """
        try:
            from pymavlink import mavutil

            logger.info(f"Connecting to {self.connection_string} at {self.baudrate} baud...")

            if self.connection_string.startswith('/dev/') or \
               self.connection_string.startswith('COM'):
                # Serial connection
                self._connection = mavutil.mavlink_connection(
                    self.connection_string,
                    baud=self.baudrate,
                    source_system=self.source_system,
                    source_component=self.source_component
                )
            else:
                # Network connection (UDP/TCP)
                self._connection = mavutil.mavlink_connection(
                    self.connection_string,
                    source_system=self.source_system,
                    source_component=self.source_component
                )

            # Wait for heartbeat
            logger.info("Waiting for heartbeat...")
            self._connection.wait_heartbeat(timeout=10)
            logger.info(f"Connected to system {self._connection.target_system}, "
                       f"component {self._connection.target_component}")

            return True

        except ImportError:
            logger.error("pymavlink not installed. Run: pip install pymavlink")
            return False
        except Exception as e:
            logger.error(f"Connection failed: {e}")
            return False

    def _request_data_stream(self):
        """Request high-rate IMU data from the flight controller."""
        if self._connection is None:
            return

        from pymavlink import mavutil

        # Request RAW_IMU at maximum rate
        self._connection.mav.request_data_stream_send(
            self._connection.target_system,
            self._connection.target_component,
            mavutil.mavlink.MAV_DATA_STREAM_RAW_SENSORS,
            200,  # Request 200 Hz (actual rate depends on FC)
            1     # Start streaming
        )

        # Also request SCALED_IMU
        self._connection.mav.request_data_stream_send(
            self._connection.target_system,
            self._connection.target_component,
            mavutil.mavlink.MAV_DATA_STREAM_EXTRA1,
            200,
            1
        )

        logger.info("Requested high-rate IMU data streams")

    def start(self) -> bool:
        """
        Start capturing IMU data.

        Returns:
            True if started successfully
        """
        if self._running:
            logger.warning("Already running")
            return True

        if self._connection is None:
            if not self.connect():
                return False

        self._request_data_stream()

        self._running = True
        self._start_time = time.time()
        self._message_count = 0
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

        logger.info("IMU capture started")
        return True

    def stop(self):
        """Stop capturing IMU data."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None

        if self._connection:
            # Stop data streams
            from pymavlink import mavutil
            self._connection.mav.request_data_stream_send(
                self._connection.target_system,
                self._connection.target_component,
                mavutil.mavlink.MAV_DATA_STREAM_ALL,
                0,
                0  # Stop
            )

        elapsed = time.time() - self._start_time if self._start_time else 0
        rate = self._message_count / elapsed if elapsed > 0 else 0
        logger.info(f"IMU capture stopped. {self._message_count} messages in {elapsed:.1f}s "
                   f"({rate:.1f} Hz)")

    def _capture_loop(self):
        """Main capture loop running in a thread."""
        while self._running:
            try:
                msg = self._connection.recv_match(blocking=True, timeout=0.1)
                if msg is None:
                    continue

                msg_type = msg.get_type()

                # Process IMU messages based on imu_id
                if self.imu_id == 0:
                    if msg_type == 'RAW_IMU' and self.use_raw:
                        self._process_raw_imu(msg)
                    elif msg_type == 'SCALED_IMU' and not self.use_raw:
                        self._process_scaled_imu(msg)
                    elif msg_type == 'HIGHRES_IMU':
                        self._process_highres_imu(msg)
                elif self.imu_id == 1:
                    if msg_type == 'SCALED_IMU2':
                        self._process_scaled_imu(msg)
                elif self.imu_id == 2:
                    if msg_type == 'SCALED_IMU3':
                        self._process_scaled_imu(msg)

            except Exception as e:
                if self._running:
                    logger.error(f"Error in capture loop: {e}")

    def _process_raw_imu(self, msg):
        """Process RAW_IMU message."""
        # RAW_IMU: raw sensor values
        # xacc, yacc, zacc in milli-g (need to convert to m/s^2)
        # xgyro, ygyro, zgyro in milli-rad/s (need to convert to rad/s)
        timestamp_us = msg.time_usec
        timestamp_ns = timestamp_us * 1000

        # Convert from milli-units
        omega = np.array([
            msg.xgyro * 0.001,  # mrad/s -> rad/s
            msg.ygyro * 0.001,
            msg.zgyro * 0.001
        ]) * self._gyro_scale

        alpha = np.array([
            msg.xacc * 0.001 * 9.80665,  # milli-g -> m/s^2
            msg.yacc * 0.001 * 9.80665,
            msg.zacc * 0.001 * 9.80665
        ]) * self._accel_scale

        self._store_measurement(timestamp_ns, omega, alpha)

    def _process_scaled_imu(self, msg):
        """Process SCALED_IMU message."""
        # SCALED_IMU: calibrated sensor values
        # xacc, yacc, zacc in milli-g
        # xgyro, ygyro, zgyro in milli-rad/s
        timestamp_ms = msg.time_boot_ms
        timestamp_ns = timestamp_ms * 1000000

        omega = np.array([
            msg.xgyro * 0.001,  # mrad/s -> rad/s
            msg.ygyro * 0.001,
            msg.zgyro * 0.001
        ])

        alpha = np.array([
            msg.xacc * 0.001 * 9.80665,  # milli-g -> m/s^2
            msg.yacc * 0.001 * 9.80665,
            msg.zacc * 0.001 * 9.80665
        ])

        self._store_measurement(timestamp_ns, omega, alpha)

    def _process_highres_imu(self, msg):
        """Process HIGHRES_IMU message."""
        # HIGHRES_IMU: high resolution IMU (if available)
        # Already in SI units (rad/s, m/s^2)
        timestamp_us = msg.time_usec
        timestamp_ns = timestamp_us * 1000

        omega = np.array([msg.xgyro, msg.ygyro, msg.zgyro])
        alpha = np.array([msg.xacc, msg.yacc, msg.zacc])

        self._store_measurement(timestamp_ns, omega, alpha)

    def _store_measurement(self, timestamp_ns: int, omega: np.ndarray, alpha: np.ndarray):
        """Store IMU measurement in buffer and call callback."""
        self._message_count += 1
        self._last_timestamp = timestamp_ns

        measurement = (timestamp_ns, omega.copy(), alpha.copy())

        with self._lock:
            self._data_buffer.append(measurement)

        if self._callback:
            try:
                ts = Time.from_nsec(timestamp_ns)
                self._callback(ts, omega, alpha)
            except Exception as e:
                logger.error(f"Callback error: {e}")

    def set_callback(self, callback: Callable[[Time, np.ndarray, np.ndarray], None]):
        """
        Set callback for new IMU measurements.

        Args:
            callback: Function(timestamp, omega, alpha) called for each measurement
        """
        self._callback = callback

    def get_latest(self) -> Optional[Tuple[Time, np.ndarray, np.ndarray]]:
        """
        Get the latest IMU measurement.

        Returns:
            Tuple of (timestamp, omega, alpha) or None if no data
        """
        with self._lock:
            if not self._data_buffer:
                return None
            ts_ns, omega, alpha = self._data_buffer[-1]
            return (Time.from_nsec(ts_ns), omega, alpha)

    def get_buffer(self) -> List[Tuple[int, np.ndarray, np.ndarray]]:
        """
        Get all buffered measurements.

        Returns:
            List of (timestamp_ns, omega, alpha) tuples
        """
        with self._lock:
            return list(self._data_buffer)

    def clear_buffer(self):
        """Clear the data buffer."""
        with self._lock:
            self._data_buffer.clear()

    def get_statistics(self) -> dict:
        """Get capture statistics."""
        elapsed = time.time() - self._start_time if self._start_time else 0
        return {
            'message_count': self._message_count,
            'elapsed_time': elapsed,
            'rate_hz': self._message_count / elapsed if elapsed > 0 else 0,
            'buffer_size': len(self._data_buffer),
            'running': self._running
        }

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()


class OrangeCubeIMU(MAVLinkIMU):
    """
    IMU reader specifically configured for Orange Cube flight controller.

    The Orange Cube (CubePilot) has three IMUs:
    - IMU0: ICM20948 (primary)
    - IMU1: ICM20602 (secondary)
    - IMU2: ICM20649 (tertiary)

    Default connection is USB serial at 921600 baud.
    """

    def __init__(
        self,
        connection_string: str = '/dev/ttyACM0',
        baudrate: int = 921600,
        imu_id: int = 0,
        **kwargs
    ):
        """
        Initialize Orange Cube IMU reader.

        Args:
            connection_string: Serial port (default /dev/ttyACM0 for USB)
            baudrate: Serial baudrate (default 921600)
            imu_id: Which IMU to use (0=ICM20948, 1=ICM20602, 2=ICM20649)
            **kwargs: Additional arguments passed to MAVLinkIMU
        """
        super().__init__(
            connection_string=connection_string,
            baudrate=baudrate,
            imu_id=imu_id,
            use_raw=False,  # Use calibrated data from flight controller
            **kwargs
        )

    def connect(self) -> bool:
        """Connect to Orange Cube with specific configuration."""
        if not super().connect():
            return False

        # Request high-rate IMU streaming
        self._configure_high_rate_streaming()
        return True

    def _configure_high_rate_streaming(self):
        """Configure Orange Cube for high-rate IMU streaming."""
        if self._connection is None:
            return

        from pymavlink import mavutil

        # Set SCHED_LOOP_RATE parameter for higher update rate
        # Note: This requires parameter write access

        # Request all sensor streams at high rate
        for stream_id in [
            mavutil.mavlink.MAV_DATA_STREAM_RAW_SENSORS,
            mavutil.mavlink.MAV_DATA_STREAM_EXTENDED_STATUS,
            mavutil.mavlink.MAV_DATA_STREAM_EXTRA1,
            mavutil.mavlink.MAV_DATA_STREAM_EXTRA2,
        ]:
            self._connection.mav.request_data_stream_send(
                self._connection.target_system,
                self._connection.target_component,
                stream_id,
                400,  # 400 Hz
                1
            )

        # Use SET_MESSAGE_INTERVAL for more precise control
        # Request SCALED_IMU at 2.5ms interval (400 Hz)
        try:
            self._connection.mav.command_long_send(
                self._connection.target_system,
                self._connection.target_component,
                mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
                0,
                26,   # SCALED_IMU message ID
                2500, # 2500 microseconds = 400 Hz
                0, 0, 0, 0, 0
            )
            logger.info("Requested 400 Hz SCALED_IMU stream")
        except Exception as e:
            logger.warning(f"Could not set message interval: {e}")

    def get_imu_info(self) -> dict:
        """Get information about the Orange Cube IMUs."""
        return {
            'imu0': {
                'name': 'ICM20948',
                'type': 'primary',
                'gyro_range': '±2000 dps',
                'accel_range': '±16g'
            },
            'imu1': {
                'name': 'ICM20602',
                'type': 'secondary',
                'gyro_range': '±2000 dps',
                'accel_range': '±16g'
            },
            'imu2': {
                'name': 'ICM20649',
                'type': 'tertiary',
                'gyro_range': '±4000 dps',
                'accel_range': '±30g'
            },
            'selected': f'imu{self.imu_id}'
        }
