# Kalibr Standalone

**ROS-free camera and IMU calibration using Kalibr's algorithms**

This module provides a complete workflow for camera and IMU calibration without any ROS dependencies. It's designed for use with:

- **Orange Cube** (CubePilot) flight controller via MAVLink
- **USB cameras** via OpenCV
- Any IMU that can output CSV data
- Any camera that can save timestamped images

## Features

- **MAVLink IMU capture**: Direct communication with Orange Cube (or any MAVLink-compatible flight controller)
- **USB camera capture**: Multi-camera support with precise timestamping
- **Synchronized recording**: Record camera and IMU data simultaneously
- **ROS-free dataset readers**: Read calibration data from CSV + image folders
- **Full Kalibr calibration**: Camera intrinsics, extrinsics, and IMU-camera calibration

## Installation

### Prerequisites

1. **Build Kalibr** (the core C++ libraries are still needed):
   ```bash
   cd kalibr
   mkdir build && cd build
   cmake ..
   make -j4
   ```

2. **Install Python dependencies**:
   ```bash
   pip install pymavlink opencv-python numpy pyyaml matplotlib
   ```

3. **Add to Python path**:
   ```bash
   export PYTHONPATH=$PYTHONPATH:/path/to/kalibr/kalibr_standalone
   ```

## Quick Start

### 1. Record Calibration Data

Connect your Orange Cube via USB and plug in your camera:

```bash
# Record for 60 seconds
python -m kalibr_standalone.scripts.record_data \
    --output ./calibration_data \
    --imu-port /dev/ttyACM0 \
    --camera-device 0 \
    --duration 60
```

**Tips for good data:**
- Move the calibration target slowly and smoothly
- Cover all corners of the camera field of view
- Include rotations around all three axes
- Avoid motion blur (move slowly!)
- Record 60-120 seconds of data

### 2. Calibrate Camera Intrinsics

```bash
python -m kalibr_standalone.scripts.calibrate_camera \
    --images ./calibration_data/cam0 \
    --target configs/example_target_aprilgrid.yaml \
    --model pinhole-radtan
```

Output: `cam0-camchain.yaml`

### 3. Calibrate IMU-Camera Extrinsics

```bash
python -m kalibr_standalone.scripts.calibrate_imu_camera \
    --images ./calibration_data/cam0 \
    --imu ./calibration_data/imu.csv \
    --target configs/example_target_aprilgrid.yaml \
    --imu-yaml configs/example_imu_orangecube.yaml \
    --cam-chain cam0-camchain.yaml
```

Output: `cam0-camchain-imucam.yaml`

## Data Formats

### IMU CSV Format

```csv
timestamp,omega_x,omega_y,omega_z,alpha_x,alpha_y,alpha_z
1234567890000000000,0.001,-0.002,0.003,0.1,0.2,9.81
```

- `timestamp`: Nanoseconds since epoch
- `omega_x/y/z`: Angular velocity in rad/s
- `alpha_x/y/z`: Linear acceleration in m/s²

### Image Folder Format

```
cam0/
├── 1234567890000000000.png
├── 1234567890033333333.png
├── ...
└── timestamps.txt  (optional)
```

Images should be named with their timestamp in nanoseconds.

## Python API

### Data Capture

```python
from kalibr_standalone.data_capture import OrangeCubeIMU, USBCamera, DataRecorder

# Create devices
imu = OrangeCubeIMU('/dev/ttyACM0')
camera = USBCamera(device_id=0, resolution=(1280, 720))

# Record data
recorder = DataRecorder(
    output_dir='./my_data',
    cameras={'cam0': camera},
    imu=imu
)

with recorder:
    import time
    time.sleep(60)  # Record for 60 seconds
```

### Dataset Readers

```python
from kalibr_standalone.dataset_readers import ImageFolderReader, CsvImuReader

# Read images
images = ImageFolderReader('./calibration_data/cam0')
for timestamp, image in images:
    print(f"Image at {timestamp}: {image.shape}")

# Read IMU data
imu = CsvImuReader('./calibration_data/imu.csv')
for timestamp, omega, alpha in imu:
    print(f"IMU at {timestamp}: gyro={omega}, accel={alpha}")
```

### Calibration

```python
from kalibr_standalone.calibration import CameraCalibrator, ImuCameraCalibrator

# Camera calibration
cam_cal = CameraCalibrator(
    target_yaml='target.yaml',
    camera_model='pinhole-radtan'
)
results = cam_cal.calibrate(['./data/cam0'])
cam_cal.save_results('./output')

# IMU-camera calibration
imu_cal = ImuCameraCalibrator(
    camera_chain_yaml='camchain.yaml',
    imu_yaml='imu.yaml',
    target_yaml='target.yaml'
)
results = imu_cal.calibrate(
    image_folders=['./data/cam0'],
    imu_csv='./data/imu.csv'
)
imu_cal.save_results('./output')
```

## Configuration Files

### Calibration Target (AprilGrid)

```yaml
target_type: 'aprilgrid'
tagCols: 6
tagRows: 6
tagSize: 0.088      # meters
tagSpacing: 0.3     # fraction of tagSize
```

### IMU Parameters

```yaml
accelerometer_noise_density: 0.004
accelerometer_random_walk: 0.0002
gyroscope_noise_density: 0.0003
gyroscope_random_walk: 0.000004
update_rate: 200.0
```

## Camera Models

| Model | Description |
|-------|-------------|
| `pinhole-radtan` | Pinhole with radial-tangential distortion |
| `pinhole-equi` | Pinhole with equidistant (fisheye) distortion |
| `pinhole-fov` | Pinhole with FOV distortion |
| `omni-none` | Omnidirectional without distortion |
| `omni-radtan` | Omnidirectional with radial-tangential |
| `eucm-none` | Extended Unified Camera Model |
| `ds-none` | Double Sphere model |

## Orange Cube Connection

### USB Connection

The Orange Cube appears as `/dev/ttyACM0` when connected via USB.

```bash
# Check connection
ls -la /dev/ttyACM*

# If permission denied, add yourself to dialout group
sudo usermod -a -G dialout $USER
# Then log out and back in
```

### MAVLink over Network

You can also connect via UDP if using a companion computer:

```bash
python -m kalibr_standalone.scripts.record_data \
    --imu-port udp:localhost:14550 \
    ...
```

## Troubleshooting

### "No IMU data received"

1. Check the connection string (`/dev/ttyACM0` or UDP address)
2. Verify baudrate (921600 for Orange Cube USB)
3. Make sure the flight controller is sending IMU data

### "Could not initialize intrinsics"

1. Ensure the calibration target is visible in images
2. Check target.yaml matches your actual target
3. Try with `--verbose` to see extraction process

### "Cameras not connected through mutual observations"

For multi-camera setups:
1. Ensure cameras have overlapping field of view
2. Increase `--approx-sync` tolerance
3. Check timestamps are synchronized

## License

This module is part of Kalibr and follows the same license terms.
