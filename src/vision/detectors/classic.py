"""Detector clasico con OpenCV (sin modelo entrenado).

Idea: los defectos son anomalias LOCALES mas oscuras que su entorno. Se estima
el fondo con un filtro de mediana grande y se analiza la diferencia:
  1. background = medianBlur(gray, 31)   -> textura/iluminacion sin defectos
  2. diff = background - gray            -> resalta zonas anormalmente oscuras
  3. umbral + morfologia                 -> mascara binaria de candidatos
  4. contornos + geometria               -> tipo (elongado=scratch, compacto=pit),
                                            severidad y confianza por contraste.

Ventajas en fabrica: interpretable, sin datos de entrenamiento, ~5 ms/imagen en CPU.
El backend "onnx" (YOLO) se puede activar despues sin cambiar la API.
"""

from __future__ import annotations

import cv2
import numpy as np

from vision.detectors.base import Detection


class ClassicDetector:
    name = "classic"

    def __init__(
        self,
        diff_threshold: int = 25,
        min_area_px: int = 30,
        major_area_px: int = 400,
        major_length_px: int = 80,
    ) -> None:
        self.diff_threshold = diff_threshold
        self.min_area_px = min_area_px
        self.major_area_px = major_area_px
        self.major_length_px = major_length_px

    def detect(self, image: np.ndarray) -> list[Detection]:
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        background = cv2.medianBlur(gray, 31)
        diff = cv2.subtract(background, gray)  # solo anomalias oscuras
        _, mask = cv2.threshold(diff, self.diff_threshold, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[Detection] = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < self.min_area_px:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            # La elongacion se mide sobre el rectangulo ROTADO de area minima:
            # un aranazo diagonal tiene bbox casi cuadrado, pero su rect rotado
            # es largo y estrecho (esto evita clasificarlo como picadura).
            (_, (rw, rh), _) = cv2.minAreaRect(contour)
            elongation = max(rw, rh) / max(min(rw, rh), 1.0)
            defect_type = "scratch" if elongation >= 3.0 else "pit"

            # Contraste medio dentro del contorno, calculado solo sobre su bbox. Con una
            # mascara del tamano de la imagen por contorno, el coste era contornos x
            # pixeles: una imagen ruidosa de 40 MP (el maximo admitido) con miles de
            # contornos ocupaba la CPU durante minutos. El resultado es identico.
            contour_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(contour_mask, [contour], -1, 255, -1, offset=(-x, -y))
            roi = diff[y : y + h, x : x + w]
            mean_contrast = float(cv2.mean(roi, mask=contour_mask)[0])
            confidence = float(np.clip(mean_contrast / 60.0, 0.05, 0.99))

            is_major = area >= self.major_area_px or max(rw, rh) >= self.major_length_px
            detections.append(
                Detection(
                    defect_type=defect_type,
                    bbox=(int(x), int(y), int(w), int(h)),
                    area_px=area,
                    confidence=round(confidence, 3),
                    severity="major" if is_major else "minor",
                )
            )
        detections.sort(key=lambda d: d.area_px, reverse=True)
        return detections
