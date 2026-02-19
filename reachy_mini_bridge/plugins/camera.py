"""Thread-safe OpenCV camera wrapper.

Captures frames from a camera device (CSI or USB) in a background
thread and provides the latest frame to consumers.
"""

import logging
import threading
import time
from typing import Optional

import cv2
import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


class Camera:
    """Thread-safe camera capture using OpenCV.

    Runs a background thread that continuously grabs frames from
    the camera. Consumers call get_frame() to get the latest frame.
    """

    def __init__(self, camera_index: int = 0, target_fps: float = 25.0) -> None:
        self._camera_index = camera_index
        self._target_fps = target_fps
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame: Optional[NDArray[np.uint8]] = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def open(self) -> bool:
        """Open camera device and start capture thread."""
        try:
            self._cap = cv2.VideoCapture(self._camera_index)
            if not self._cap.isOpened():
                logger.error(f"Failed to open camera {self._camera_index}")
                return False

            # Read a test frame
            ret, frame = self._cap.read()
            if not ret:
                logger.error("Failed to read test frame from camera")
                self._cap.release()
                return False

            h, w = frame.shape[:2]
            logger.info(f"Camera opened: index={self._camera_index}, resolution={w}x{h}")

            self._running = True
            self._thread = threading.Thread(target=self._capture_loop, daemon=True)
            self._thread.start()
            return True

        except Exception as e:
            logger.error(f"Camera open error: {e}")
            return False

    def close(self) -> None:
        """Stop capture thread and release camera."""
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._cap:
            self._cap.release()
            self._cap = None

    def get_frame(self) -> Optional[NDArray[np.uint8]]:
        """Get the latest captured frame, or None if unavailable."""
        with self._lock:
            return self._frame

    def _capture_loop(self) -> None:
        """Background thread: continuously grab frames."""
        interval = 1.0 / self._target_fps

        while self._running and self._cap and self._cap.isOpened():
            start = time.monotonic()

            ret, frame = self._cap.read()
            if ret:
                with self._lock:
                    self._frame = frame
            else:
                logger.debug("Camera frame read failed")

            elapsed = time.monotonic() - start
            sleep_time = interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
