"""
CSV IMU dataset reader.

Reads IMU data from CSV files with the format:
timestamp,omega_x,omega_y,omega_z,alpha_x,alpha_y,alpha_z

Where:
- timestamp: nanoseconds since epoch
- omega_x/y/z: angular velocity (rad/s)
- alpha_x/y/z: linear acceleration (m/s^2)
"""

import os
import csv
import numpy as np
from typing import Optional, Tuple, List
from .base import ImuDatasetReader

# Try to import aslam_cv for Time class, fall back to custom implementation
try:
    import aslam_cv as acv
    Time = acv.Time
except ImportError:
    from ..utils.time import Time


class CsvImuReader(ImuDatasetReader):
    """
    Read IMU data from a CSV file.

    Expected CSV format (header is optional):
        timestamp,omega_x,omega_y,omega_z,alpha_x,alpha_y,alpha_z
        1234567890123456789,0.001,-0.002,0.003,0.1,0.2,9.81
        ...

    Alternative formats supported:
        - timestamp,gx,gy,gz,ax,ay,az
        - # comments are ignored
        - Header row is auto-detected
    """

    def __init__(
        self,
        csv_file: str,
        from_to: Optional[Tuple[float, float]] = None,
        perform_synchronization: bool = False,
        gyro_unit: str = 'rad/s',
        accel_unit: str = 'm/s^2'
    ):
        """
        Initialize CSV IMU reader.

        Args:
            csv_file: Path to CSV file containing IMU data
            from_to: Optional tuple (start_time, end_time) in seconds relative to first message
            perform_synchronization: Whether to perform timestamp correction
            gyro_unit: Unit of gyroscope data ('rad/s' or 'deg/s')
            accel_unit: Unit of accelerometer data ('m/s^2' or 'g')
        """
        self.csv_file = csv_file
        self.perform_synchronization = perform_synchronization

        if not os.path.exists(csv_file):
            raise RuntimeError(f"IMU CSV file does not exist: {csv_file}")

        # Unit conversion factors
        self.gyro_scale = 1.0 if gyro_unit == 'rad/s' else np.pi / 180.0
        self.accel_scale = 1.0 if accel_unit == 'm/s^2' else 9.80665

        # Load data
        self.timestamps, self.omega, self.alpha = self._load_csv()

        if len(self.timestamps) == 0:
            raise RuntimeError(f"No IMU data found in {csv_file}")

        # Sort by timestamp
        sorted_indices = np.argsort(self.timestamps)
        self.timestamps = self.timestamps[sorted_indices]
        self.omega = self.omega[sorted_indices]
        self.alpha = self.alpha[sorted_indices]

        # Create indices
        self.indices = list(range(len(self.timestamps)))

        # Apply time truncation if specified
        if from_to:
            self.indices = self._truncate_from_time(from_to)

        # Setup timestamp corrector if needed
        if perform_synchronization:
            try:
                import sm
                self.timestamp_corrector = sm.DoubleTimestampCorrector()
            except ImportError:
                self.timestamp_corrector = None

    def _load_csv(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Load IMU data from CSV file."""
        timestamps = []
        omega_data = []
        alpha_data = []

        # Column name mappings
        timestamp_cols = ['timestamp', 'time', 't', 'ts', 'time_ns', 'timestamp_ns']
        omega_x_cols = ['omega_x', 'gx', 'gyro_x', 'wx', 'angular_velocity_x']
        omega_y_cols = ['omega_y', 'gy', 'gyro_y', 'wy', 'angular_velocity_y']
        omega_z_cols = ['omega_z', 'gz', 'gyro_z', 'wz', 'angular_velocity_z']
        alpha_x_cols = ['alpha_x', 'ax', 'accel_x', 'linear_acceleration_x']
        alpha_y_cols = ['alpha_y', 'ay', 'accel_y', 'linear_acceleration_y']
        alpha_z_cols = ['alpha_z', 'az', 'accel_z', 'linear_acceleration_z']

        with open(self.csv_file, 'r') as f:
            # Try to detect if first row is header
            first_line = f.readline().strip()
            f.seek(0)

            # Check if first line looks like a header
            has_header = False
            if first_line and not first_line.startswith('#'):
                parts = first_line.lower().split(',')
                if any(col in parts for col in timestamp_cols):
                    has_header = True

            reader = csv.reader(f)
            col_indices = None

            for i, row in enumerate(reader):
                # Skip empty rows and comments
                if not row or row[0].strip().startswith('#'):
                    continue

                # Handle header row
                if i == 0 and has_header:
                    header = [c.strip().lower() for c in row]
                    col_indices = self._find_columns(
                        header,
                        timestamp_cols, omega_x_cols, omega_y_cols, omega_z_cols,
                        alpha_x_cols, alpha_y_cols, alpha_z_cols
                    )
                    continue

                # If no header, assume standard order
                if col_indices is None:
                    col_indices = (0, 1, 2, 3, 4, 5, 6)

                try:
                    ts_idx, ox_idx, oy_idx, oz_idx, ax_idx, ay_idx, az_idx = col_indices

                    ts = int(float(row[ts_idx]))
                    ox = float(row[ox_idx]) * self.gyro_scale
                    oy = float(row[oy_idx]) * self.gyro_scale
                    oz = float(row[oz_idx]) * self.gyro_scale
                    ax = float(row[ax_idx]) * self.accel_scale
                    ay = float(row[ay_idx]) * self.accel_scale
                    az = float(row[az_idx]) * self.accel_scale

                    timestamps.append(ts)
                    omega_data.append([ox, oy, oz])
                    alpha_data.append([ax, ay, az])

                except (ValueError, IndexError) as e:
                    print(f"Warning: Skipping invalid row {i}: {row} ({e})")
                    continue

        return (
            np.array(timestamps, dtype=np.int64),
            np.array(omega_data, dtype=np.float64),
            np.array(alpha_data, dtype=np.float64)
        )

    def _find_columns(self, header, ts_cols, ox_cols, oy_cols, oz_cols,
                      ax_cols, ay_cols, az_cols) -> Tuple[int, ...]:
        """Find column indices from header."""
        def find_col(candidates):
            for col in candidates:
                if col in header:
                    return header.index(col)
            return None

        ts_idx = find_col(ts_cols)
        ox_idx = find_col(ox_cols)
        oy_idx = find_col(oy_cols)
        oz_idx = find_col(oz_cols)
        ax_idx = find_col(ax_cols)
        ay_idx = find_col(ay_cols)
        az_idx = find_col(az_cols)

        # If any column not found, use default order
        if None in [ts_idx, ox_idx, oy_idx, oz_idx, ax_idx, ay_idx, az_idx]:
            return (0, 1, 2, 3, 4, 5, 6)

        return (ts_idx, ox_idx, oy_idx, oz_idx, ax_idx, ay_idx, az_idx)

    def _truncate_from_time(self, from_to: Tuple[float, float]) -> List[int]:
        """Filter indices based on time range."""
        if from_to[0] >= from_to[1]:
            raise RuntimeError("Start time must be less than end time")

        start_time = self.timestamps[0]
        start_ns = int(from_to[0] * 1e9) + start_time
        end_ns = int(from_to[1] * 1e9) + start_time

        valid_indices = []
        for idx in self.indices:
            ts = self.timestamps[idx]
            if start_ns <= ts <= end_ns:
                valid_indices.append(idx)

        print(f"CsvImuReader: truncated {len(self.indices) - len(valid_indices)} / "
              f"{len(self.indices)} messages")
        return valid_indices

    def numMessages(self) -> int:
        """Return the number of IMU messages."""
        return len(self.indices)

    def getMessage(self, idx: int):
        """
        Get an IMU measurement by index.

        Returns:
            Tuple of (timestamp, omega, alpha)
        """
        actual_idx = self.indices[idx]
        ts_ns = self.timestamps[actual_idx]

        # Create timestamp
        secs = int(ts_ns // 1000000000)
        nsecs = int(ts_ns % 1000000000)
        timestamp = Time(secs, nsecs)

        omega = self.omega[actual_idx].copy()
        alpha = self.alpha[actual_idx].copy()

        return (timestamp, omega, alpha)

    def getTimestamp(self, idx: int) -> int:
        """Get timestamp in nanoseconds for an index."""
        actual_idx = self.indices[idx]
        return self.timestamps[actual_idx]

    def getRawData(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get all raw IMU data as numpy arrays.

        Returns:
            Tuple of (timestamps, omega, alpha) arrays
        """
        indices = np.array(self.indices)
        return (
            self.timestamps[indices].copy(),
            self.omega[indices].copy(),
            self.alpha[indices].copy()
        )
