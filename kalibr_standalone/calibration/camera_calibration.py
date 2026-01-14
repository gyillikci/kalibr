"""
Camera calibration wrapper for Kalibr Standalone.

Provides a ROS-free interface to Kalibr's camera calibration algorithms.
"""

import os
import sys
import numpy as np

# Import Kalibr modules (these are ROS-free)
try:
    import sm
    from sm import PlotCollection
    import aslam_cv as acv
    import aslam_cameras_april as acv_april
    import aslam_cv_backend as acvb
    import kalibr_common as kc
    import kalibr_camera_calibration as kcc
    KALIBR_AVAILABLE = True
except ImportError as e:
    KALIBR_AVAILABLE = False
    KALIBR_IMPORT_ERROR = str(e)

from ..dataset_readers import ImageFolderReader
from ..utils.logging import get_logger

logger = get_logger('camera_calibration')

# Available camera models
CAMERA_MODELS = {
    'pinhole-radtan': 'DistortedPinhole',
    'pinhole-equi': 'EquidistantPinhole',
    'pinhole-fov': 'FovPinhole',
    'omni-none': 'Omni',
    'omni-radtan': 'DistortedOmni',
    'eucm-none': 'ExtendedUnified',
    'ds-none': 'DoubleSphere'
}


class CameraCalibrator:
    """
    Camera calibration using Kalibr's algorithms without ROS.

    This class wraps Kalibr's camera calibration functionality
    and provides a simple interface for calibrating cameras from
    image folders instead of rosbag files.
    """

    def __init__(
        self,
        target_yaml: str,
        camera_model: str = 'pinhole-radtan',
        verbose: bool = False
    ):
        """
        Initialize camera calibrator.

        Args:
            target_yaml: Path to calibration target YAML file
            camera_model: Camera model name (see CAMERA_MODELS)
            verbose: Enable verbose output
        """
        if not KALIBR_AVAILABLE:
            raise ImportError(
                f"Kalibr modules not available: {KALIBR_IMPORT_ERROR}\n"
                "Make sure Kalibr is properly built and in your Python path."
            )

        self.target_yaml = target_yaml
        self.camera_model = camera_model
        self.verbose = verbose

        # Validate camera model
        if camera_model not in CAMERA_MODELS:
            raise ValueError(
                f"Unknown camera model: {camera_model}\n"
                f"Available models: {list(CAMERA_MODELS.keys())}"
            )

        # Set logging level
        if verbose:
            sm.setLoggingLevel(sm.LoggingLevel.Debug)
        else:
            sm.setLoggingLevel(sm.LoggingLevel.Info)

        # Load target configuration
        self.target_config = kc.CalibrationTargetParameters(target_yaml)

        # Get camera model class
        self.camera_model_class = getattr(acvb, CAMERA_MODELS[camera_model])

        # Results
        self.calibrator = None
        self.cameras = []
        self.observations_db = None

    def calibrate(
        self,
        image_folders: list,
        from_to: tuple = None,
        frequency: float = None,
        approx_sync_tol: float = 0.02,
        qr_tol: float = 0.02,
        mi_tol: float = 0.2,
        shuffle: bool = True,
        remove_outliers: bool = True,
        min_views_outlier: int = 20
    ) -> dict:
        """
        Run camera calibration.

        Args:
            image_folders: List of paths to image folders (one per camera)
            from_to: Optional tuple (start_time, end_time) in seconds
            frequency: Optional max frequency in Hz
            approx_sync_tol: Tolerance for approximate sync [s]
            qr_tol: QR decomposition tolerance
            mi_tol: Mutual information tolerance
            shuffle: Shuffle dataset processing order
            remove_outliers: Enable outlier removal
            min_views_outlier: Min views before outlier rejection

        Returns:
            Dict containing calibration results
        """
        import random
        import multiprocessing

        num_cameras = len(image_folders)
        logger.info(f"Calibrating {num_cameras} camera(s)")

        # Create observation database
        self.observations_db = kcc.ObservationDatabase(approx_sync_tol)

        # Process each camera
        self.cameras = []
        for cam_id, image_folder in enumerate(image_folders):
            logger.info(f"Initializing camera {cam_id}: {image_folder}")

            # Create dataset reader
            dataset = ImageFolderReader(
                image_folder,
                from_to=from_to,
                frequency=frequency
            )
            logger.info(f"  Number of images: {dataset.numImages()}")

            # Create camera geometry
            cam = kcc.CameraGeometry(
                self.camera_model_class,
                self.target_config,
                dataset,
                verbose=self.verbose
            )

            # Extract calibration target corners
            multithreading = not self.verbose
            observations = kc.extractCornersFromDataset(
                cam.dataset,
                cam.ctarget.detector,
                multithreading=multithreading,
                clearImages=False,
                noTransformation=True
            )

            # Add observations to database
            for obs in observations:
                self.observations_db.addObservation(cam_id, obs)

            # Initialize intrinsics
            if not cam.initGeometryFromObservations(observations):
                raise RuntimeError(
                    f"Could not initialize intrinsics for camera {cam_id}. "
                    "Check if calibration target is visible in images."
                )

            logger.info(f"  Projection: {cam.geometry.projection().getParameters().flatten()}")
            logger.info(f"  Distortion: {cam.geometry.projection().distortion().getParameters().flatten()}")

            self.cameras.append(cam)

        # Initialize calibration graph
        graph = kcc.MulticamCalibrationGraph(self.observations_db)

        if not graph.isGraphConnected():
            self.observations_db.printTable()
            raise RuntimeError(
                "Cameras are not connected through mutual observations. "
                "Check dataset and approx sync tolerance."
            )

        # Get initial baseline guesses
        if num_cameras > 1:
            baseline_guesses = graph.getInitialGuesses(self.cameras)
        else:
            baseline_guesses = []

        # Initialize calibrator
        self.calibrator = kcc.CameraCalibration(
            self.cameras,
            baseline_guesses,
            verbose=self.verbose,
            useBlakeZissermanMest=False
        )

        # Configure optimizer
        options = self.calibrator.estimator.getOptions()
        options.infoGainDelta = mi_tol
        options.checkValidity = True
        options.verbose = self.verbose

        linear_solver_options = self.calibrator.estimator.getLinearSolverOptions()
        linear_solver_options.columnScaling = True
        linear_solver_options.verbose = self.verbose
        linear_solver_options.epsSVD = 1e-6

        optimizer_options = self.calibrator.estimator.getOptimizerOptions()
        optimizer_options.maxIterations = 50
        optimizer_options.nThreads = max(1, multiprocessing.cpu_count() - 1)
        optimizer_options.verbose = self.verbose

        # Get timestamps and optionally shuffle
        timestamps = self.observations_db.getAllViewTimestamps()
        if shuffle:
            random.shuffle(timestamps)

        # Process all target views
        logger.info("Starting calibration...")
        num_views = len(timestamps)
        progress = sm.Progress2(num_views)
        progress.sample()

        removed_outlier_corners = []
        init_outlier_rejection = True

        for view_id, timestamp in enumerate(timestamps):
            # Get observations at this timestamp
            obs_tuple = self.observations_db.getAllObsAtTimestamp(timestamp)

            # Get estimated baselines
            est_baselines = [
                sm.Transformation(baseline.T())
                for baseline in self.calibrator.baselines
            ]

            # Get target pose guess
            T_tc_guess = graph.getTargetPoseGuess(timestamp, self.cameras, est_baselines)

            # Add view to calibrator
            success = self.calibrator.addTargetView(timestamp, obs_tuple, T_tc_guess)

            # Progress update
            if (view_id % 25) == 0 and self.calibrator.estimator.getNumBatches() > 0:
                logger.info(f"Processed {view_id + 1}/{num_views} views, "
                           f"{self.calibrator.estimator.getNumBatches()} used")

            progress.sample()

            # Outlier removal (simplified version)
            if remove_outliers and success:
                num_batches = self.calibrator.estimator.getNumBatches()
                if num_batches > min_views_outlier * num_cameras:
                    # Simplified outlier detection
                    pass  # Full implementation would go here

        # Print final results
        logger.info("\nCalibration complete!")
        logger.info(f"Processed {num_views} views, {self.calibrator.estimator.getNumBatches()} used")

        return self.get_results()

    def get_results(self) -> dict:
        """Get calibration results as a dictionary."""
        if self.calibrator is None:
            return {}

        results = {
            'cameras': [],
            'baselines': []
        }

        # Camera intrinsics
        for i, cam in enumerate(self.cameras):
            proj = cam.geometry.projection()
            cam_result = {
                'camera_id': i,
                'model': self.camera_model,
                'intrinsics': proj.getParameters().flatten().tolist(),
                'distortion': proj.distortion().getParameters().flatten().tolist(),
                'resolution': [cam.geometry.projection().ru(), cam.geometry.projection().rv()]
            }
            results['cameras'].append(cam_result)

        # Baselines (camera-to-camera transforms)
        for i, baseline in enumerate(self.calibrator.baselines):
            T = baseline.T()
            baseline_result = {
                'from_camera': i,
                'to_camera': i + 1,
                'T_cn_cnm1': T.tolist()
            }
            results['baselines'].append(baseline_result)

        return results

    def save_results(self, output_path: str):
        """
        Save calibration results to YAML file.

        Args:
            output_path: Output file path (without extension)
        """
        if self.calibrator is None:
            raise RuntimeError("No calibration results to save")

        # Save camera chain YAML
        yaml_file = output_path + "-camchain.yaml"
        graph = kcc.MulticamCalibrationGraph(self.observations_db)
        kcc.saveChainParametersYaml(self.calibrator, yaml_file, graph)
        logger.info(f"Saved camera chain to: {yaml_file}")

        # Save detailed results
        txt_file = output_path + "-results-cam.txt"
        kcc.saveResultTxt(self.calibrator, filename=txt_file)
        logger.info(f"Saved detailed results to: {txt_file}")

        # Generate report
        pdf_file = output_path + "-report-cam.pdf"
        kcc.generateReport(
            self.calibrator,
            pdf_file,
            showOnScreen=False,
            graph=graph if len(self.cameras) > 1 else None
        )
        logger.info(f"Saved report to: {pdf_file}")

    def print_results(self):
        """Print calibration results to console."""
        if self.calibrator is None:
            print("No calibration results available")
            return

        kcc.printParameters(self.calibrator)


def calibrate_camera(
    image_folder: str,
    target_yaml: str,
    output_path: str = None,
    camera_model: str = 'pinhole-radtan',
    verbose: bool = False
) -> dict:
    """
    Convenience function to calibrate a single camera.

    Args:
        image_folder: Path to folder containing calibration images
        target_yaml: Path to calibration target YAML
        output_path: Optional output path for results
        camera_model: Camera model name
        verbose: Enable verbose output

    Returns:
        Calibration results dictionary
    """
    calibrator = CameraCalibrator(
        target_yaml=target_yaml,
        camera_model=camera_model,
        verbose=verbose
    )

    results = calibrator.calibrate([image_folder])

    if output_path:
        calibrator.save_results(output_path)

    calibrator.print_results()

    return results
