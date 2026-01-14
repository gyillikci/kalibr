"""
Logging utilities for Kalibr Standalone.
"""

import logging
import sys


def setup_logging(level: int = logging.INFO, log_file: str = None):
    """
    Setup logging for Kalibr Standalone.

    Args:
        level: Logging level (default: INFO)
        log_file: Optional file path to write logs to
    """
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)

    # Root logger
    root_logger = logging.getLogger('kalibr_standalone')
    root_logger.setLevel(level)
    root_logger.addHandler(console_handler)

    # File handler if specified
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    return root_logger


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger with the given name.

    Args:
        name: Logger name (will be prefixed with 'kalibr_standalone.')

    Returns:
        Logger instance
    """
    return logging.getLogger(f'kalibr_standalone.{name}')
