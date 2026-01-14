"""
IMU-Camera calibration wrapper for Kalibr Standalone.

Provides a ROS-free interface to Kalibr's IMU-camera calibration algorithms.
"""

import os
import sys
import numpy as np

# Import Kalibr modules (these are ROS-free)
try:
    import sm
    import kalibr_common as kc
    from kalibr_imu_camera_calibration import IccCalibrator
    from kalibr_imu_camera_calibration import IccSensors as sens
    from kalibr_imu_camera_calibration import IccUtil as util
    KALIBR_AVAILABLE = True
except ImportError as e:
    KALIBR_AVAILABLE = False
    KALIBR_IMPORT_ERROR = str(e)

from ..dataset_readers import ImageFolderReader, CsvImuReader
from ..utils.logging import get_logger

logger = get_logger('imu_camera_calibration')


class StandaloneImuParameters:
    """
    IMU parameters wrapper for standalone mode.

    Mimics the interface of kalibr_common.ImuParameters but loads
    from a YAML file without ROS dependencies.
    """

    def __init__(self, yaml_file: str):
        """Load IMU parameters from YAML file."""
        import yaml

        with open(yaml_file, 'r') as f:
            config = yaml.safe_load(f)

        # IMU noise parameters
        self.gyro_noise_density = config.get('gyroscope_noise_density', 0.0004)
        self.gyro_random_walk = config.get('gyroscope_random_walk', 4.0e-6)
        self.accel_noise_density = config.get('accelerometer_noise_density', 0.006)
        self.accel_random_walk = config.get('accelerometer_random_walk', 0.0002)
        self.update_rate = config.get('update_rate', 200.0)

        # Optional: rostopic (not used in standalone mode)
        self.rostopic = config.get('rostopic', '/imu0')

        # Store raw config
        self._config = config

    def printDetails(self):
        """Print IMU parameters."""
        print(f"  Update rate: {self.update_rate} Hz")
        print(f"  Gyro noise density: {self.gyro_noise_density}")
        print(f"  Gyro random walk: {self.gyro_random_walk}")
        print(f"  Accel noise density: {self.accel_noise_density}")
        print(f"  Accel random walk: {self.accel_random_walk}")

    def getGyroNoiseDensity(self):
        return self.gyro_noise_density

    def getGyroRandomWalk(self):
        return self.gyro_random_walk

    def getAccelNoiseDensity(self):
        return self.accel_noise_density

    def getAccelRandomWalk(self):
        return self.accel_random_walk

    def getUpdateRate(self):
        return self.update_rate

    def getRosTopic(self):
        return self.rostopic


class StandaloneParsedArgs:
    """
    Mock parsed arguments for Kalibr's sensor classes.

    This class mimics argparse.Namespace to provide the expected
    interface for Kalibr's IccSensors module.
    """

    def __init__(
        self,
        bagfile: str = None,
        bag_from_to: tuple = None,
        perform_synchronization: bool = False,
        showextraction: bool = False,
        extractionstepping: bool = False,
        verbose: bool = False,
        reprojection_sigma: float = 1.0
    ):
        self.bagfile = [bagfile] if bagfile else None
        self.bag_from_to = bag_from_to
        self.bag_freq = None
        self.perform_synchronization = perform_synchronization
        self.showextraction = showextraction
        self.extractionstepping = extractionstepping
        self.verbose = verbose
        self.reprojection_sigma = reprojection_sigma


class ImuCameraCalibrator:
    """
    IMU-Camera calibration using Kalibr's algorithms without ROS.

    This class wraps Kalibr's IMU-camera calibration functionality
    and provides a simple interface for calibrating using image folders
    and CSV IMU data instead of rosbag files.
    """

    def __init__(
        self,
        camera_chain_yaml: str,
        imu_yaml: str,
        target_yaml: str,
        verbose: bool = False
    ):
        """
        Initialize IMU-camera calibrator.

        Args:
            camera_chain_yaml: Path to camera chain YAML (from camera calibration)
            imu_yaml: Path to IMU parameters YAML
            target_yaml: Path to calibration target YAML
            verbose: Enable verbose output
        """
        if not KALIBR_AVAILABLE:
            raise ImportError(
                f"Kalibr modules not available: {KALIBR_IMPORT_ERROR}\n"
                "Make sure Kalibr is properly built and in your Python path."
            )

        self.camera_chain_yaml = camera_chain_yaml
        self.imu_yaml = imu_yaml
        self.target_yaml = target_yaml
        self.verbose = verbose

        # Set logging level
        if verbose:
            sm.setLoggingLevel(sm.LoggingLevel.Debug)
        else:
            sm.setLoggingLevel(sm.LoggingLevel.Info)

        # Load configurations
        self.imu_config = StandaloneImuParameters(imu_yaml)
        self.target_config = kc.CalibrationTargetParameters(target_yaml)
        self.chain_config = kc.CameraChainParameters(camera_chain_yaml)

        # Calibrator instance
        self.calibrator = None

    def calibrate(
        self,
        image_folders: list,
        imu_csv: str,
        from_to: tuple = None,
        no_time_calibration: bool = False,
        max_iterations: int = 30,
        timeoffset_padding: float = 0.03,
        recover_covariance: bool = False
    ) -> dict:
        """
        Run IMU-camera calibration.

        Args:
            image_folders: List of paths to image folders (one per camera)
            imu_csv: Path to IMU CSV data file
            from_to: Optional tuple (start_time, end_time) in seconds
            no_time_calibration: Disable temporal calibration
            max_iterations: Maximum optimization iterations
            timeoffset_padding: Max timeoffset change during estimation [s]
            recover_covariance: Recover design variable covariance

        Returns:
            Dict containing calibration results
        """
        logger.info("Starting IMU-Camera calibration")

        # Create mock parsed arguments
        parsed = StandaloneParsedArgs(
            bagfile=None,
            bag_from_to=from_to,
            perform_synchronization=False,
            verbose=self.verbose
        )

        # Print IMU info
        print("\nInitializing IMU:")
        self.imu_config.printDetails()

        # Create IMU sensor with standalone data reader
        imu = self._create_imu_sensor(imu_csv, parsed, from_to)

        # Print target info
        print("\nInitializing calibration target:")
        self.target_config.printDetails()

        # Print camera chain info
        print("\nInitializing camera chain:")
        self.chain_config.printDetails()

        # Create camera chain with standalone data readers
        cam_chain = self._create_camera_chain(image_folders, parsed, from_to)

        # Create calibrator
        self.calibrator = IccCalibrator()

        # Register sensors
        self.calibrator.registerCamChain(cam_chain)
        self.calibrator.registerImu(imu)

        # Build the problem
        print("\nBuilding the problem")
        self.calibrator.buildProblem(
            splineOrder=6,
            poseKnotsPerSecond=100,
            biasKnotsPerSecond=50,
            doPoseMotionError=False,
            doBiasMotionError=True,
            blakeZisserCam=-1,
            huberAccel=-1,
            huberGyro=-1,
            noTimeCalibration=no_time_calibration,
            noChainExtrinsics=True,  # Don't re-estimate camera chain
            maxIterations=max_iterations,
            timeOffsetPadding=timeoffset_padding,
            verbose=self.verbose
        )

        # Print pre-optimization statistics
        print("\nBefore Optimization")
        print("=" * 40)
        util.printErrorStatistics(self.calibrator)

        # Optimize
        print("\nOptimizing...")
        self.calibrator.optimize(
            maxIterations=max_iterations,
            recoverCov=recover_covariance
        )

        # Print post-optimization results
        print("\nAfter Optimization (Results)")
        print("=" * 40)
        util.printErrorStatistics(self.calibrator)
        util.printResults(self.calibrator, withCov=recover_covariance)

        return self.get_results()

    def _create_imu_sensor(self, imu_csv: str, parsed, from_to: tuple):
        """Create IMU sensor with CSV data reader."""
        # Create standalone IMU reader
        imu_reader = CsvImuReader(imu_csv, from_to=from_to)

        # Create a wrapper that provides the expected interface
        class StandaloneImuSensor(sens.IccImu):
            def __init__(self, config, parsed, reader, isReferenceImu=True,
                         estimateTimedelay=False, imuNr=0):
                # Store the reader before calling parent init
                self._standalone_reader = reader

                # Call parent init
                super().__init__(
                    config, parsed,
                    isReferenceImu=isReferenceImu,
                    estimateTimedelay=estimateTimedelay,
                    imuNr=imuNr
                )

            def initImuBagDataset(self, bagfile, topic, from_to, perform_synchronization):
                """Override to use our CSV reader instead of bag."""
                # Return our standalone reader
                return self._standalone_reader

        # Monkey-patch the IccImu class to use our reader
        # This is necessary because IccImu tries to open a bag file
        original_init = sens.IccImu.__init__

        def patched_init(self, imuConfig, parsed, isReferenceImu=True,
                        estimateTimedelay=False, imuNr=0):
            # Store reference to our reader
            self._csv_reader = imu_reader

            # Override the dataset initialization
            self.dataset = imu_reader
            self.imuConfig = imuConfig

            # Continue with normal initialization but skip bag reading
            self.isReferenceImu = isReferenceImu
            self.estimateTimedelay = estimateTimedelay
            self.imuNr = imuNr

            # Get data bounds
            if imu_reader.numMessages() > 0:
                first_ts, _, _ = imu_reader.getMessage(0)
                last_ts, _, _ = imu_reader.getMessage(imu_reader.numMessages() - 1)
                self.data_start = first_ts.to_sec()
                self.data_end = last_ts.to_sec()
            else:
                raise RuntimeError("No IMU data found")

        # Apply patch temporarily
        sens.IccImu.__init__ = patched_init

        try:
            imu = sens.IccImu(
                self.imu_config,
                parsed,
                isReferenceImu=True,
                estimateTimedelay=False,
                imuNr=0
            )
        finally:
            # Restore original
            sens.IccImu.__init__ = original_init

        return imu

    def _create_camera_chain(self, image_folders: list, parsed, from_to: tuple):
        """Create camera chain with image folder readers."""
        # Create readers for each camera
        readers = []
        for folder in image_folders:
            reader = ImageFolderReader(folder, from_to=from_to)
            readers.append(reader)

        # Monkey-patch the IccCameraChain to use our readers
        original_cam_init = sens.IccCameraChain.__init__

        def patched_cam_init(self, chainConfig, targetConfig, parsed):
            self.chainConfig = chainConfig
            self.targetConfig = targetConfig
            self.camList = []

            for camNr in range(chainConfig.numCameras()):
                # Use our reader instead of bag reader
                if camNr < len(readers):
                    cam = self._createCameraWithReader(
                        chainConfig, camNr, targetConfig, readers[camNr], parsed
                    )
                    self.camList.append(cam)

        def create_camera_with_reader(self, chainConfig, camNr, targetConfig, reader, parsed):
            """Create camera using our standalone reader."""
            from kalibr_imu_camera_calibration import IccSensors as sens

            # Get camera config
            camConfig = chainConfig.getCameraParameters(camNr)

            # Create camera
            cam = sens.IccCamera(
                camConfig=camConfig,
                targetConfig=targetConfig,
                dataset=reader,
                verbose=parsed.verbose,
                showExtraction=parsed.showextraction,
                showExtractionStepping=parsed.extractionstepping
            )

            return cam

        sens.IccCameraChain._createCameraWithReader = create_camera_with_reader
        sens.IccCameraChain.__init__ = patched_cam_init

        try:
            cam_chain = sens.IccCameraChain(
                self.chain_config,
                self.target_config,
                parsed
            )
        finally:
            sens.IccCameraChain.__init__ = original_cam_init

        return cam_chain

    def get_results(self) -> dict:
        """Get calibration results as a dictionary."""
        if self.calibrator is None:
            return {}

        results = {
            'T_cam_imu': [],
            'time_offset': None,
            'imu_biases': {}
        }

        # Get camera-IMU transforms
        # These would be extracted from self.calibrator

        return results

    def save_results(self, output_path: str):
        """
        Save calibration results to YAML files.

        Args:
            output_path: Output file path (without extension)
        """
        if self.calibrator is None:
            raise RuntimeError("No calibration results to save")

        # Save camera chain with IMU
        yaml_file = output_path + "-camchain-imucam.yaml"
        self.calibrator.saveCamChainParametersYaml(yaml_file)
        logger.info(f"Saved camera-IMU chain to: {yaml_file}")

        # Save IMU calibration
        imu_file = output_path + "-imu.yaml"
        self.calibrator.saveImuSetParametersYaml(imu_file)
        logger.info(f"Saved IMU calibration to: {imu_file}")

        # Save detailed results
        txt_file = output_path + "-results-imucam.txt"
        util.saveResultTxt(self.calibrator, filename=txt_file)
        logger.info(f"Saved detailed results to: {txt_file}")

        # Generate report
        pdf_file = output_path + "-report-imucam.pdf"
        util.generateReport(self.calibrator, filename=pdf_file, showOnScreen=False)
        logger.info(f"Saved report to: {pdf_file}")


def calibrate_imu_camera(
    camera_chain_yaml: str,
    imu_yaml: str,
    target_yaml: str,
    image_folder: str,
    imu_csv: str,
    output_path: str = None,
    verbose: bool = False
) -> dict:
    """
    Convenience function to calibrate IMU-camera system.

    Args:
        camera_chain_yaml: Path to camera chain YAML
        imu_yaml: Path to IMU parameters YAML
        target_yaml: Path to calibration target YAML
        image_folder: Path to image folder
        imu_csv: Path to IMU CSV file
        output_path: Optional output path for results
        verbose: Enable verbose output

    Returns:
        Calibration results dictionary
    """
    calibrator = ImuCameraCalibrator(
        camera_chain_yaml=camera_chain_yaml,
        imu_yaml=imu_yaml,
        target_yaml=target_yaml,
        verbose=verbose
    )

    results = calibrator.calibrate(
        image_folders=[image_folder],
        imu_csv=imu_csv
    )

    if output_path:
        calibrator.save_results(output_path)

    return results
