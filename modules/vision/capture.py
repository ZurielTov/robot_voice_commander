"""
Video capture module using OpenCV.
Runs capture in a background thread to avoid blocking the pipeline.
"""

from __future__ import annotations

import logging
import threading
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class VideoCapture:
    """
    Thread-safe video capture.
    Continuously reads frames in a background thread so callers
    always get the latest frame without waiting.
    """

    def __init__(self, config: dict) -> None:
        self._cfg = config
        self._index: int = config["camera_index"]
        self._width: int = config["frame_width"]
        self._height: int = config["frame_height"]
        self._fps: int = config["fps"]
        self._show_preview: bool = config.get("show_preview", False)

        self._cap: Optional[cv2.VideoCapture] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

        logger.info("VideoCapture initialised (camera=%d)", self._index)

    def start(self) -> None:
        """Open the camera and start the capture thread."""
        self._cap = cv2.VideoCapture(self._index)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open camera at index {self._index}")

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        self._cap.set(cv2.CAP_PROP_FPS, self._fps)

        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        logger.info(
            "Camera started (%dx%d @ %d fps)", self._width, self._height, self._fps
        )

    def _capture_loop(self) -> None:
        while self._running:
            ret, frame = self._cap.read()
            if not ret:
                logger.warning("Frame read failed — retrying…")
                continue
            with self._lock:
                self._latest_frame = frame
            if self._show_preview:
                cv2.imshow("Robot Vision Preview", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    self._running = False
                    break

    def get_frame(self) -> Optional[np.ndarray]:
        """Returns the most recent frame (BGR numpy array) or None."""
        with self._lock:
            return self._latest_frame.copy() if self._latest_frame is not None else None

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        if self._cap:
            self._cap.release()
        cv2.destroyAllWindows()
        logger.info("VideoCapture stopped")

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_):
        self.stop()
