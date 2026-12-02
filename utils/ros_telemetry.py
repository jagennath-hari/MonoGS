"""ROS images and scalar telemetry for external viewers such as PlotJuggler."""

import csv
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from evo import EvoException
from evo.core import metrics, trajectory
from evo.core.metrics import PoseRelation
from evo.core.trajectory import PosePath3D
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from geometry_msgs.msg import Point
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import Float64


class RosTelemetry:
    METRICS = (
        "frame_idx", "data_ms", "tracking_ms", "frontend_ms", "fps",
        "tracking_loss", "gaussian_count", "keyframe_count", "ate_rmse_m",
    )

    def __init__(self, node, config):
        self.node = node
        options = config.get("Telemetry", {})
        self.enabled = options.get("enabled", True)
        self.has_ground_truth = config["Dataset"]["type"] in ("tum", "replica", "euroc")
        self.image_every = options.get("image_every_n_frames", 1)
        self.ate_every = options.get("ate_every_n_keyframes", 5)
        for name, value in (("image_every_n_frames", self.image_every),
                            ("ate_every_n_keyframes", self.ate_every)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"Telemetry.{name} must be a positive integer")
        self.last_frame_finished = None
        self.last_ate_frame = None
        self.history_file = None
        self.history_values = {}
        self.history_started = time.perf_counter()
        if not self.enabled:
            return
        if options.get("history_csv", True):
            result_dir = config["Results"].get("save_dir")
            directory = Path(result_dir or options.get("history_dir", "results"))
            if not result_dir:
                directory /= "telemetry-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            directory.mkdir(parents=True, exist_ok=True)
            self.history_file = (directory / "metrics.csv").open("w", newline="")
            self.history_writer = csv.writer(self.history_file)
            self.history_writer.writerow(["time", *self.METRICS])
            self.history_file.flush()
            node.get_logger().info(f"Full metric history: {directory / 'metrics.csv'}")
        # Keep the latest sparse metric (especially ATE) available when a viewer
        # subscribes after startup or switches to its metrics tab.
        scalar_qos = QoSProfile(
            depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.publishers = {
            name: node.create_publisher(Float64, f"/monoGS/metrics/{name}", scalar_qos)
            for name in self.METRICS
        }
        self.rgb_pub = node.create_publisher(Image, "/monoGS/rgb", 1)
        self.depth_pub = node.create_publisher(Image, "/monoGS/depth", 1)
        if self.has_ground_truth:
            self.comparison_pub = node.create_publisher(
                MarkerArray, "/monoGS/trajectory_comparison", scalar_qos,
            )

    def metric(self, name, value):
        if self.enabled and np.isfinite(value):
            self.history_values[name] = float(value)
            if self.history_file is not None:
                # Each row is the latest known metric snapshot. ATE is not
                # fabricated before the first evaluation, then held until updated.
                self.history_writer.writerow([
                    time.perf_counter() - self.history_started,
                    *(self.history_values.get(key, float("nan")) for key in self.METRICS),
                ])
                self.history_file.flush()
            self.publishers[name].publish(Float64(data=float(value)))

    def publish_images(self, viewpoint, frame_idx):
        if not self.enabled or frame_idx % self.image_every:
            return
        stamp = self.node.get_clock().now().to_msg()
        if self.rgb_pub.get_subscription_count():
            rgb = viewpoint.original_image.detach().permute(1, 2, 0).cpu().numpy()
            rgb = np.ascontiguousarray(np.clip(rgb * 255, 0, 255), dtype=np.uint8)
            self._image(self.rgb_pub, rgb, "rgb8", stamp)
        if viewpoint.depth is not None and self.depth_pub.get_subscription_count():
            depth = np.ascontiguousarray(viewpoint.depth, dtype="<f4")
            self._image(self.depth_pub, depth, "32FC1", stamp)

    @staticmethod
    def _image(publisher, array, encoding, stamp):
        msg = Image()
        msg.header.stamp = stamp
        msg.header.frame_id = "camera"
        msg.height, msg.width = array.shape[:2]
        msg.encoding = encoding
        msg.is_bigendian = False
        msg.step = array.strides[0]
        msg.data = array.tobytes()
        publisher.publish(msg)

    def publish_step(self, frame_idx, started, data_ms, tracking_ms, tracking_loss=None):
        if not self.enabled:
            return
        now = time.perf_counter()
        self.metric("frame_idx", frame_idx)
        self.metric("data_ms", data_ms)
        self.metric("tracking_ms", tracking_ms)
        self.metric("frontend_ms", (now - started) * 1000)
        if self.last_frame_finished is not None and now > self.last_frame_finished:
            self.metric("fps", 1.0 / (now - self.last_frame_finished))
        self.last_frame_finished = now
        if tracking_loss is not None:
            self.metric("tracking_loss", tracking_loss)

    def publish_map(self, gaussians, keyframe_count):
        if not self.enabled:
            return
        self.metric("keyframe_count", keyframe_count)
        if gaussians is not None:
            self.metric("gaussian_count", gaussians.get_xyz.shape[0])

    def publish_ate(self, cameras, keyframe_ids, monocular=False, final=False):
        if not self.enabled or not self.has_ground_truth or len(keyframe_ids) < 3:
            return
        if not final and (len(keyframe_ids) % self.ate_every
                          or self.last_ate_frame == keyframe_ids[-1]):
            return
        try:
            reference, estimate = [], []
            for idx in keyframe_ids:
                camera = cameras[idx]
                for poses, rotation, translation in (
                    (reference, camera.R_gt, camera.T_gt),
                    (estimate, camera.R, camera.T),
                ):
                    transform = np.eye(4)
                    transform[:3, :3] = rotation.detach().cpu().numpy()
                    transform[:3, 3] = translation.detach().cpu().numpy()
                    poses.append(np.linalg.inv(transform))
            reference = PosePath3D(poses_se3=reference)
            estimate, rotation, translation, scale = trajectory.align_trajectory(
                PosePath3D(poses_se3=estimate), reference, correct_scale=monocular,
                return_parameters=True,
            )
            error = metrics.APE(PoseRelation.translation_part)
            error.process_data((reference, estimate))
            self.metric("ate_rmse_m", error.get_statistic(metrics.StatisticsType.rmse))
            self.publish_trajectory_comparison(cameras, rotation, translation, scale)
        except (EvoException, ValueError, np.linalg.LinAlgError) as exc:
            # A stationary/degenerate early trajectory may not be alignable yet.
            self.node.get_logger().debug(f"ATE telemetry not available yet: {exc}")
            return
        self.last_ate_frame = keyframe_ids[-1]

    def publish_trajectory_comparison(self, cameras, rotation, translation, scale):
        """Overlay all processed camera positions using the current ATE alignment."""
        estimated, ground_truth = [], []
        for idx in sorted(cameras):
            camera = cameras[idx]
            # Camera stores world-to-camera extrinsics; camera center is -R^T t.
            r_est = camera.R.detach().cpu().numpy()
            t_est = camera.T.detach().cpu().numpy()
            r_gt = camera.R_gt.detach().cpu().numpy()
            t_gt = camera.T_gt.detach().cpu().numpy()
            estimated.append(scale * (rotation @ (-r_est.T @ t_est)) + translation)
            ground_truth.append(-r_gt.T @ t_gt)
        stamp = self.node.get_clock().now().to_msg()
        message = MarkerArray()
        for marker_id, (label, points, color) in enumerate((
            ("Estimated (ATE aligned)", estimated, (0.12, 0.47, 0.90)),
            ("Ground truth", ground_truth, (0.17, 0.80, 0.25)),
        )):
            marker = Marker()
            marker.header.stamp = stamp
            # This is a separate comparison frame, not the unaligned SLAM map.
            marker.header.frame_id = "ground_truth"
            marker.ns = label
            marker.id = marker_id
            marker.type = Marker.LINE_STRIP
            marker.action = Marker.ADD
            marker.pose.orientation.w = 1.0
            marker.scale.x = 0.01
            marker.color.r, marker.color.g, marker.color.b = color
            marker.color.a = 1.0
            marker.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in points]
            message.markers.append(marker)
        self.comparison_pub.publish(message)
