"""
Context builder module.
Merges transcription text and YOLO detections into a unified prompt context.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from modules.vision.detector import DetectionResult

logger = logging.getLogger(__name__)


@dataclass
class PipelineContext:
    """Carries all information through a single pipeline cycle."""
    raw_audio_duration: float = 0.0
    transcription: str = ""
    transcription_language: str = ""
    transcription_confidence: float = 0.0
    detection_result: Optional[DetectionResult] = None
    scene_context_text: str = ""
    llm_raw_response: str = ""
    parsed_command: object = None          # RobotCommand | None
    parse_error: Optional[str] = None
    cycle_id: int = 0

    @property
    def success(self) -> bool:
        return self.parsed_command is not None and self.parse_error is None


class ContextBuilder:
    """
    Builds the scene context string that is injected into the LLM system prompt.
    Combines YOLO detections with any additional spatial metadata.
    """

    def build(
        self,
        detection_result: Optional[DetectionResult],
        transcription: str,
    ) -> str:
        """
        Returns a concise text description of the scene for the LLM.
        """
        parts: list[str] = []

        if detection_result and detection_result.detections:
            parts.append(detection_result.to_context_text())
            parts.append(
                f"Frame resolution: {detection_result.frame_width}x{detection_result.frame_height} px"
            )
        else:
            parts.append("No objects currently detected in the visual field.")

        context = "\n".join(parts)
        logger.debug("Scene context built:\n%s", context)
        return context
