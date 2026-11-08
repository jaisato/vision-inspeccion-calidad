"""Servicio de inspeccion: deteccion + politica de calidad de negocio."""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from vision.config import Settings
from vision.detectors.base import Detection, Detector
from vision.detectors.classic import ClassicDetector


@dataclass(frozen=True)
class InspectionResult:
    decision: str  # "apto" | "rechazado"
    reason: str
    detections: list[Detection]
    latency_ms: float
    image_size: tuple[int, int]
    detector: str

    def to_dict(self) -> dict:
        return {
            "decision": self.decision,
            "reason": self.reason,
            "detections": [d.to_dict() for d in self.detections],
            "latency_ms": self.latency_ms,
            "image_size": {"width": self.image_size[1], "height": self.image_size[0]},
            "detector": self.detector,
        }


def build_detector(settings: Settings) -> Detector:
    if settings.detector_backend == "classic":
        return ClassicDetector(
            diff_threshold=settings.classic_diff_threshold,
            min_area_px=settings.classic_min_area_px,
            major_area_px=settings.major_area_px,
            major_length_px=settings.major_length_px,
        )
    if settings.detector_backend == "onnx":
        from vision.detectors.onnx_yolo import OnnxYoloDetector  # import perezoso

        return OnnxYoloDetector(
            model_path=settings.onnx_model_path,
            input_size=settings.onnx_input_size,
            conf_threshold=settings.onnx_conf_threshold,
            iou_threshold=settings.onnx_iou_threshold,
            major_area_px=settings.major_area_px,
            major_length_px=settings.major_length_px,
        )
    raise ValueError(f"Backend de deteccion desconocido: {settings.detector_backend}")


class InspectionService:
    def __init__(self, detector: Detector, settings: Settings) -> None:
        self.detector = detector
        self.settings = settings

    def inspect(self, image: np.ndarray) -> InspectionResult:
        start = time.perf_counter()
        detections = self.detector.detect(image)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        decision, reason = self._decide(detections)
        return InspectionResult(
            decision=decision,
            reason=reason,
            detections=detections,
            latency_ms=latency_ms,
            image_size=(int(image.shape[0]), int(image.shape[1])),
            detector=self.detector.name,
        )

    def _decide(self, detections: list[Detection]) -> tuple[str, str]:
        """Politica de calidad configurable."""
        majors = [d for d in detections if d.severity == "major"]
        minors = [d for d in detections if d.severity == "minor"]
        if self.settings.reject_on_major and majors:
            return "rechazado", f"{len(majors)} defecto(s) grave(s) detectado(s)"
        if len(minors) > self.settings.max_minor_defects:
            return (
                "rechazado",
                f"{len(minors)} defectos leves (maximo permitido: "
                f"{self.settings.max_minor_defects})",
            )
        if detections:
            return (
                "apto",
                f"{len(majors)} defecto(s) grave(s) y {len(minors)} leve(s) "
                "permitidos por la política",
            )
        return "apto", "Sin defectos detectados"


def annotate(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Dibuja las detecciones sobre la imagen (para inspeccion visual/depuracion)."""
    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    for det in detections:
        x, y, w, h = det.bbox
        color = (0, 0, 255) if det.severity == "major" else (0, 165, 255)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
        label = f"{det.defect_type} {det.confidence:.2f}"
        cv2.putText(canvas, label, (x, max(y - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    return canvas
