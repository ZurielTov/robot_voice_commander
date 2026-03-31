"""
Object detection module using YOLO v11 (ultralytics).
Returns structured detections that the context builder can consume.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox: dict[str, float]         # x1, y1, x2, y2 (pixel coords)
    center: dict[str, float]       # cx, cy (pixel coords)

    def to_text(self) -> str:
        """Human-readable description for LLM context."""
        return (
            f"{self.class_name} "
            f"(conf={self.confidence:.2f}, "
            f"center=({self.center['cx']:.0f},{self.center['cy']:.0f}))"
        )


@dataclass
class DetectionResult:
    detections: list[Detection] = field(default_factory=list)
    frame_width: int = 0
    frame_height: int = 0

    @property
    def object_names(self) -> list[str]:
        return list({d.class_name for d in self.detections})

    def to_context_text(self) -> str:
        """Produces a text summary suitable for injection into the LLM prompt."""
        if not self.detections:
            return "No objects detected in the scene."
        lines = ["Detected objects in the scene:"]
        for i, det in enumerate(self.detections, 1):
            lines.append(f"  {i}. {det.to_text()}")
        return "\n".join(lines)


class ObjectDetector:
    """Wraps YOLO v11 for real-time object detection."""

    def __init__(self, config: dict) -> None:
        self._cfg = config
        self._conf: float = config["confidence_threshold"]
        self._iou: float = config["iou_threshold"]
        self._max_det: int = config["max_detections"]
        self._device: str = config["device"]
        self._classes_of_interest: Optional[list[int]] = config.get("classes_of_interest")

        logger.info("Loading YOLO model '%s' on %s…", config["model"], self._device)
        from ultralytics import YOLO  # lazy import — not needed for parser-only runs
        self._model = YOLO(config["model"])
        logger.info("YOLO model ready")

    def detect(self, frame: np.ndarray) -> DetectionResult:
        """
        Runs inference on a BGR numpy frame.
        Returns a DetectionResult with all detections above the confidence threshold.
        """
        if frame is None:
            return DetectionResult()

        h, w = frame.shape[:2]

        results = self._model.predict(
            source=frame,
            conf=self._conf,
            iou=self._iou,
            max_det=self._max_det,
            device=self._device,
            classes=self._classes_of_interest,
            verbose=False,
        )

        detections: list[Detection] = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                cls_name = self._model.names[cls_id]

                detections.append(
                    Detection(
                        class_id=cls_id,
                        class_name=cls_name,
                        confidence=round(conf, 3),
                        bbox={"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                        center={"cx": (x1 + x2) / 2, "cy": (y1 + y2) / 2},
                    )
                )

        result_obj = DetectionResult(
            detections=detections,
            frame_width=w,
            frame_height=h,
        )

        if detections:
            logger.debug(
                "Detected %d object(s): %s",
                len(detections),
                ", ".join(result_obj.object_names),
            )

        return result_obj

    def annotate_frame(self, frame: np.ndarray, result: DetectionResult) -> np.ndarray:
        """Draws bounding boxes on the frame for visual debugging."""
        import cv2

        annotated = frame.copy()
        for det in result.detections:
            x1, y1 = int(det.bbox["x1"]), int(det.bbox["y1"])
            x2, y2 = int(det.bbox["x2"]), int(det.bbox["y2"])
            label = f"{det.class_name} {det.confidence:.2f}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 80), 2)
            cv2.putText(
                annotated, label, (x1, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 80), 1,
            )
        return annotated
