"""
Image folder dataset reader.

Reads images from a folder structure where filenames contain timestamps.
Supports formats:
- timestamp.png (e.g., 1234567890123456789.png)
- timestamp_framenum.png
- frame_XXXXX_timestamp.png
"""

import os
import re
import cv2
import numpy as np
from typing import Optional, Tuple, List
from .base import ImageDatasetReader

# Try to import aslam_cv for Time class, fall back to custom implementation
try:
    import aslam_cv as acv
    Time = acv.Time
except ImportError:
    from ..utils.time import Time


class ImageFolderReader(ImageDatasetReader):
    """
    Read images from a folder with timestamp-based filenames.

    Expected folder structure:
        cam0/
            1234567890.png  (timestamp in nanoseconds)
            1234567891.png
            ...

    Or with a timestamps.txt file:
        cam0/
            timestamps.txt  (format: timestamp filename)
            image_0000.png
            image_0001.png
            ...
    """

    def __init__(
        self,
        image_folder: str,
        from_to: Optional[Tuple[float, float]] = None,
        frequency: Optional[float] = None,
        timestamp_file: Optional[str] = None,
        perform_synchronization: bool = False
    ):
        """
        Initialize image folder reader.

        Args:
            image_folder: Path to folder containing images
            from_to: Optional tuple (start_time, end_time) in seconds relative to first image
            frequency: Optional max frequency in Hz (will skip images to match)
            timestamp_file: Optional path to timestamps.txt file
            perform_synchronization: Whether to perform timestamp correction
        """
        self.image_folder = image_folder
        self.perform_synchronization = perform_synchronization

        if not os.path.isdir(image_folder):
            raise RuntimeError(f"Image folder does not exist: {image_folder}")

        # Load timestamps and filenames
        if timestamp_file and os.path.exists(timestamp_file):
            self.timestamps, self.filenames = self._load_timestamp_file(timestamp_file)
        else:
            # Try to find timestamps.txt in the folder
            ts_file = os.path.join(image_folder, 'timestamps.txt')
            if os.path.exists(ts_file):
                self.timestamps, self.filenames = self._load_timestamp_file(ts_file)
            else:
                # Parse timestamps from filenames
                self.timestamps, self.filenames = self._parse_filenames()

        if len(self.timestamps) == 0:
            raise RuntimeError(f"No images found in {image_folder}")

        # Sort by timestamp
        sorted_pairs = sorted(zip(self.timestamps, self.filenames))
        self.timestamps = [p[0] for p in sorted_pairs]
        self.filenames = [p[1] for p in sorted_pairs]

        # Create indices
        self.indices = list(range(len(self.timestamps)))

        # Apply time truncation if specified
        if from_to:
            self.indices = self._truncate_from_time(from_to)

        # Apply frequency filtering if specified
        if frequency:
            self.indices = self._truncate_from_freq(frequency)

        # Setup timestamp corrector if needed
        if perform_synchronization:
            try:
                import sm
                self.timestamp_corrector = sm.DoubleTimestampCorrector()
                # Would need actual message arrival times for proper synchronization
                # For file-based reading, we just use the stored timestamps
            except ImportError:
                self.timestamp_corrector = None

    def _load_timestamp_file(self, filepath: str) -> Tuple[List[int], List[str]]:
        """Load timestamps from a file."""
        timestamps = []
        filenames = []

        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue

                parts = line.split()
                if len(parts) >= 2:
                    # Format: timestamp filename
                    ts = int(parts[0])
                    fn = parts[1]
                elif len(parts) == 1:
                    # Just timestamp, assume sequential naming
                    ts = int(parts[0])
                    fn = f"{ts}.png"
                else:
                    continue

                # Check if file exists
                full_path = os.path.join(self.image_folder, fn)
                if os.path.exists(full_path):
                    timestamps.append(ts)
                    filenames.append(fn)

        return timestamps, filenames

    def _parse_filenames(self) -> Tuple[List[int], List[str]]:
        """Parse timestamps from image filenames."""
        timestamps = []
        filenames = []

        # Supported image extensions
        extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif')

        for fn in sorted(os.listdir(self.image_folder)):
            if not fn.lower().endswith(extensions):
                continue

            # Try to extract timestamp from filename
            ts = self._extract_timestamp(fn)
            if ts is not None:
                timestamps.append(ts)
                filenames.append(fn)

        return timestamps, filenames

    def _extract_timestamp(self, filename: str) -> Optional[int]:
        """
        Extract timestamp from filename.

        Supports formats:
        - 1234567890123456789.png (nanosecond timestamp)
        - 1234567890.123456789.png (seconds.nanoseconds)
        - frame_00001_1234567890123456789.png
        - 1234567890123456789_00001.png
        """
        # Remove extension
        name = os.path.splitext(filename)[0]

        # Pattern 1: Pure nanosecond timestamp (13-19 digits)
        match = re.search(r'(\d{13,19})', name)
        if match:
            return int(match.group(1))

        # Pattern 2: seconds.nanoseconds format
        match = re.search(r'(\d{10})\.(\d{9})', name)
        if match:
            secs = int(match.group(1))
            nsecs = int(match.group(2))
            return secs * 1000000000 + nsecs

        # Pattern 3: seconds_nanoseconds format
        match = re.search(r'(\d{10})_(\d{9})', name)
        if match:
            secs = int(match.group(1))
            nsecs = int(match.group(2))
            return secs * 1000000000 + nsecs

        # Pattern 4: Just seconds (10 digits) - convert to nanoseconds
        match = re.search(r'^(\d{10})$', name)
        if match:
            return int(match.group(1)) * 1000000000

        return None

    def _truncate_from_time(self, from_to: Tuple[float, float]) -> List[int]:
        """Filter indices based on time range."""
        if from_to[0] >= from_to[1]:
            raise RuntimeError("Start time must be less than end time")

        start_time = min(self.timestamps)
        start_ns = int(from_to[0] * 1e9) + start_time
        end_ns = int(from_to[1] * 1e9) + start_time

        valid_indices = []
        for idx in self.indices:
            ts = self.timestamps[idx]
            if start_ns <= ts <= end_ns:
                valid_indices.append(idx)

        print(f"ImageFolderReader: truncated {len(self.indices) - len(valid_indices)} / "
              f"{len(self.indices)} images (time range)")
        return valid_indices

    def _truncate_from_freq(self, freq: float) -> List[int]:
        """Filter indices based on frequency."""
        if freq <= 0:
            raise RuntimeError(f"Frequency must be positive, got {freq}")

        min_interval_ns = int(1e9 / freq)
        valid_indices = []
        last_ts = -1

        for idx in self.indices:
            ts = self.timestamps[idx]
            if last_ts < 0 or (ts - last_ts) >= min_interval_ns:
                valid_indices.append(idx)
                last_ts = ts

        print(f"ImageFolderReader: truncated {len(self.indices) - len(valid_indices)} / "
              f"{len(self.indices)} images (frequency)")
        return valid_indices

    def numImages(self) -> int:
        """Return the number of images."""
        return len(self.indices)

    def getImage(self, idx: int):
        """
        Get an image by index.

        Returns:
            Tuple of (timestamp, image_data)
        """
        actual_idx = self.indices[idx]
        ts_ns = self.timestamps[actual_idx]
        filename = self.filenames[actual_idx]

        # Load image
        filepath = os.path.join(self.image_folder, filename)
        img = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)

        if img is None:
            raise RuntimeError(f"Failed to load image: {filepath}")

        # Convert to grayscale if needed
        if len(img.shape) == 3:
            if img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
            elif img.shape[2] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Handle 16-bit images
        if img.dtype == np.uint16:
            img = (img / 256).astype(np.uint8)

        # Create timestamp
        secs = ts_ns // 1000000000
        nsecs = ts_ns % 1000000000
        timestamp = Time(secs, nsecs)

        return (timestamp, img)

    def getTimestamp(self, idx: int) -> int:
        """Get timestamp in nanoseconds for an index."""
        actual_idx = self.indices[idx]
        return self.timestamps[actual_idx]

    def getFilename(self, idx: int) -> str:
        """Get filename for an index."""
        actual_idx = self.indices[idx]
        return self.filenames[actual_idx]
