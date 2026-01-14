"""
Abstract base classes for dataset readers.

These interfaces are compatible with the original Kalibr BagImageDatasetReader
and BagImuDatasetReader, allowing seamless integration with the calibration algorithms.
"""

from abc import ABC, abstractmethod
import numpy as np


class DatasetReaderIterator:
    """Generic iterator for dataset readers."""

    def __init__(self, dataset, indices=None):
        self.dataset = dataset
        if indices is None:
            self.indices = np.arange(len(dataset))
        else:
            self.indices = indices
        self.iter = iter(self.indices)

    def __iter__(self):
        return self

    def __next__(self):
        idx = next(self.iter)
        return self.dataset[idx]

    # Python 2.x compatibility
    def next(self):
        return self.__next__()


class ImageDatasetReader(ABC):
    """
    Abstract base class for image dataset readers.

    Implementations must provide methods to:
    - Get the number of images
    - Get an image by index (returns timestamp and image data)
    - Iterate over all images
    """

    @abstractmethod
    def numImages(self) -> int:
        """Return the number of images in the dataset."""
        pass

    @abstractmethod
    def getImage(self, idx: int):
        """
        Get an image by index.

        Args:
            idx: Image index

        Returns:
            Tuple of (timestamp, image_data) where:
            - timestamp: aslam_cv.Time object
            - image_data: numpy array (grayscale)
        """
        pass

    def __len__(self):
        return self.numImages()

    def __getitem__(self, idx):
        return self.getImage(idx)

    def __iter__(self):
        return self.readDataset()

    def readDataset(self):
        """Return an iterator over the dataset."""
        return DatasetReaderIterator(self)

    def readDatasetShuffle(self):
        """Return an iterator over the dataset in random order."""
        indices = np.arange(self.numImages())
        np.random.shuffle(indices)
        return DatasetReaderIterator(self, indices)


class ImuDatasetReader(ABC):
    """
    Abstract base class for IMU dataset readers.

    Implementations must provide methods to:
    - Get the number of IMU messages
    - Get an IMU measurement by index (returns timestamp, omega, alpha)
    - Iterate over all measurements
    """

    @abstractmethod
    def numMessages(self) -> int:
        """Return the number of IMU messages in the dataset."""
        pass

    @abstractmethod
    def getMessage(self, idx: int):
        """
        Get an IMU measurement by index.

        Args:
            idx: Message index

        Returns:
            Tuple of (timestamp, omega, alpha) where:
            - timestamp: aslam_cv.Time object
            - omega: numpy array [wx, wy, wz] angular velocity (rad/s)
            - alpha: numpy array [ax, ay, az] linear acceleration (m/s^2)
        """
        pass

    def __len__(self):
        return self.numMessages()

    def __getitem__(self, idx):
        return self.getMessage(idx)

    def __iter__(self):
        return self.readDataset()

    def readDataset(self):
        """Return an iterator over the dataset."""
        return DatasetReaderIterator(self)

    def readDatasetShuffle(self):
        """Return an iterator over the dataset in random order."""
        indices = np.arange(self.numMessages())
        np.random.shuffle(indices)
        return DatasetReaderIterator(self, indices)
