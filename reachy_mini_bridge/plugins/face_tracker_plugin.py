"""FaceTrackerPlugin — Hailo 8 NPU face detection for head tracking.

Uses the SCRFD model on Hailo NPU to detect faces and publishes
head tracking targets to the HeadTargetBus.
"""

import asyncio
import logging
import os
import time

from ..head_target import HeadTarget
from ..plugin import Plugin

logger = logging.getLogger(__name__)


class FaceTrackerPlugin(Plugin):
    """Hailo NPU face tracking plugin."""

    name = "face_tracker"

    def __init__(self, app):
        super().__init__(app)
        cfg = app.config.plugins.face_tracker
        self._hef_path = os.path.expanduser(cfg.hef_path)
        self._confidence_threshold = cfg.confidence_threshold
        self._max_yaw = cfg.max_yaw
        self._max_pitch = cfg.max_pitch
        self._smoothing_alpha = cfg.smoothing_alpha
        self._deadzone = cfg.deadzone
        self._face_lost_delay = cfg.face_lost_delay
        self._camera_index = cfg.camera_index
        self._enabled_mode = cfg.enabled

        self._tracker = None
        self._camera = None

        # Smoothing state
        self._smooth_x = 0.0
        self._smooth_y = 0.0
        self._last_face_time = 0.0

    def setup(self) -> bool:
        """Check Hailo NPU availability and HEF model file."""
        # Check hailo_platform import
        try:
            from .hailo_head_tracker import is_hailo_available
            if not is_hailo_available():
                if self._enabled_mode == "true":
                    raise RuntimeError("Face tracker required but Hailo NPU not found")
                logger.info("Hailo NPU not detected, face tracker skipped")
                return False
        except ImportError:
            if self._enabled_mode == "true":
                raise RuntimeError("Face tracker requires hailo_platform and opencv-python")
            logger.info("hailo_platform not installed, face tracker skipped")
            return False

        # Check HEF model file
        if not os.path.exists(self._hef_path):
            if self._enabled_mode == "true":
                raise FileNotFoundError(f"HEF model not found: {self._hef_path}")
            logger.info(f"HEF model not found ({self._hef_path}), face tracker skipped")
            return False

        # Check camera
        try:
            import cv2
            cap = cv2.VideoCapture(self._camera_index)
            if not cap.isOpened():
                cap.release()
                if self._enabled_mode == "true":
                    raise RuntimeError(f"Camera {self._camera_index} not available")
                logger.info(f"Camera {self._camera_index} not available, face tracker skipped")
                return False
            cap.release()
        except ImportError:
            if self._enabled_mode == "true":
                raise RuntimeError("Face tracker requires opencv-python")
            return False

        return True

    async def start(self):
        from .hailo_head_tracker import HailoHeadTracker
        from .camera import Camera

        # Initialize camera
        self._camera = Camera(camera_index=self._camera_index, target_fps=25.0)
        if not self._camera.open():
            logger.error("Failed to open camera for face tracking")
            return

        # Initialize Hailo tracker
        try:
            self._tracker = HailoHeadTracker(
                hef_path=self._hef_path,
                confidence_threshold=self._confidence_threshold,
            )
        except Exception as e:
            logger.error(f"Failed to initialize Hailo tracker: {e}")
            self._camera.close()
            return

        logger.info("Face tracker plugin started")
        try:
            while self._running:
                frame = self._camera.get_frame()
                if frame is None:
                    await asyncio.sleep(0.04)  # ~25Hz
                    continue

                # Run face detection
                eye_center, _roll = self._tracker.get_head_position(frame)

                now = time.monotonic()

                if eye_center is not None:
                    # face_x in [-1, 1], face_y in [-1, 1]
                    face_x, face_y = float(eye_center[0]), float(eye_center[1])
                    self._last_face_time = now

                    # EMA smoothing
                    self._smooth_x += self._smoothing_alpha * (face_x - self._smooth_x)
                    self._smooth_y += self._smoothing_alpha * (face_y - self._smooth_y)

                    # Deadzone: ignore tiny movements
                    if (abs(face_x - self._smooth_x) < self._deadzone
                            and abs(face_y - self._smooth_y) < self._deadzone):
                        pass  # keep previous smooth values

                    # Convert to yaw/pitch degrees
                    # Negative x = face is to the left = robot should turn left (positive yaw)
                    yaw = -self._smooth_x * self._max_yaw
                    pitch = -self._smooth_y * self._max_pitch

                    self.app.head_targets.publish(HeadTarget(
                        yaw=yaw,
                        pitch=pitch,
                        confidence=0.9,
                        source="face",
                        timestamp=now,
                    ))

                elif (now - self._last_face_time) > self._face_lost_delay:
                    # Face lost for too long — publish zero-confidence
                    self.app.head_targets.publish(HeadTarget(
                        yaw=0.0,
                        pitch=0.0,
                        confidence=0.0,
                        source="face",
                        timestamp=now,
                    ))

                await asyncio.sleep(0.04)  # ~25Hz

        finally:
            if self._tracker:
                self._tracker.close()
            if self._camera:
                self._camera.close()
            logger.info("Face tracker plugin stopped")

    async def stop(self):
        self._running = False
