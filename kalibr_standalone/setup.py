#!/usr/bin/env python3
"""
Setup script for Kalibr Standalone.

Install with:
    pip install -e .
"""

from setuptools import setup, find_packages

setup(
    name='kalibr_standalone',
    version='1.0.0',
    description='ROS-free camera and IMU calibration using Kalibr algorithms',
    author='Kalibr Standalone Project',
    packages=find_packages(),
    python_requires='>=3.6',
    install_requires=[
        'numpy',
        'opencv-python',
        'pyyaml',
        'pymavlink',
        'matplotlib',
    ],
    extras_require={
        'dev': [
            'pytest',
            'black',
            'flake8',
        ],
    },
    entry_points={
        'console_scripts': [
            'kalibr_record=kalibr_standalone.scripts.record_data:main',
            'kalibr_calibrate_camera_standalone=kalibr_standalone.scripts.calibrate_camera:main',
            'kalibr_calibrate_imu_camera_standalone=kalibr_standalone.scripts.calibrate_imu_camera:main',
        ],
    },
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: BSD License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.6',
        'Programming Language :: Python :: 3.7',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Topic :: Scientific/Engineering',
    ],
)
