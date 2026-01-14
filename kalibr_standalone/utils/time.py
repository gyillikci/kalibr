"""
Time class compatible with aslam_cv.Time.

This provides a fallback when aslam_cv is not available.
"""

import time as _time


class Time:
    """
    Timestamp class compatible with aslam_cv.Time.

    Stores time as seconds and nanoseconds for high precision.
    """

    def __init__(self, secs: int = 0, nsecs: int = 0):
        """
        Initialize a Time object.

        Args:
            secs: Seconds component
            nsecs: Nanoseconds component (0-999999999)
        """
        # Normalize nanoseconds
        if nsecs >= 1000000000:
            secs += nsecs // 1000000000
            nsecs = nsecs % 1000000000
        elif nsecs < 0:
            secs -= 1 + (-nsecs) // 1000000000
            nsecs = 1000000000 - ((-nsecs) % 1000000000)

        self._secs = int(secs)
        self._nsecs = int(nsecs)

    @classmethod
    def now(cls) -> 'Time':
        """Create a Time object with the current time."""
        t = _time.time()
        secs = int(t)
        nsecs = int((t - secs) * 1e9)
        return cls(secs, nsecs)

    @classmethod
    def from_sec(cls, secs: float) -> 'Time':
        """Create a Time object from seconds (float)."""
        s = int(secs)
        ns = int((secs - s) * 1e9)
        return cls(s, ns)

    @classmethod
    def from_nsec(cls, nsecs: int) -> 'Time':
        """Create a Time object from nanoseconds."""
        s = nsecs // 1000000000
        ns = nsecs % 1000000000
        return cls(s, ns)

    @property
    def secs(self) -> int:
        """Get seconds component."""
        return self._secs

    @property
    def nsecs(self) -> int:
        """Get nanoseconds component."""
        return self._nsecs

    def to_sec(self) -> float:
        """Convert to seconds (float)."""
        return self._secs + self._nsecs / 1e9

    def to_nsec(self) -> int:
        """Convert to nanoseconds (int)."""
        return self._secs * 1000000000 + self._nsecs

    def __repr__(self) -> str:
        return f"Time(secs={self._secs}, nsecs={self._nsecs})"

    def __str__(self) -> str:
        return f"{self._secs}.{self._nsecs:09d}"

    def __eq__(self, other) -> bool:
        if isinstance(other, Time):
            return self._secs == other._secs and self._nsecs == other._nsecs
        return False

    def __lt__(self, other) -> bool:
        if isinstance(other, Time):
            if self._secs != other._secs:
                return self._secs < other._secs
            return self._nsecs < other._nsecs
        return NotImplemented

    def __le__(self, other) -> bool:
        return self == other or self < other

    def __gt__(self, other) -> bool:
        if isinstance(other, Time):
            if self._secs != other._secs:
                return self._secs > other._secs
            return self._nsecs > other._nsecs
        return NotImplemented

    def __ge__(self, other) -> bool:
        return self == other or self > other

    def __sub__(self, other) -> 'Time':
        if isinstance(other, Time):
            ns = self.to_nsec() - other.to_nsec()
            return Time.from_nsec(ns)
        return NotImplemented

    def __add__(self, other) -> 'Time':
        if isinstance(other, Time):
            ns = self.to_nsec() + other.to_nsec()
            return Time.from_nsec(ns)
        return NotImplemented

    def __hash__(self) -> int:
        return hash((self._secs, self._nsecs))
