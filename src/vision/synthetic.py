"""Generador de imagenes sinteticas de superficie industrial con defectos.

Simula capturas de una camara sobre chapa metalica: textura base con ruido y
gradiente de iluminacion, y defectos tipicos de fabricacion:
  - "scratch": arañazo (linea oscura fina, orientacion aleatoria)
  - "pit":     picadura/poro (mancha oscura compacta)
  - "ok":      superficie sin defecto

Devuelve tambien la verdad-terreno (bboxes) para tests y para generar datasets
de entrenamiento de modelos YOLO.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class GroundTruth:
    defect_type: str
    bbox: tuple[int, int, int, int]  # x, y, w, h


def _base_surface(size: int, rng: np.random.Generator) -> np.ndarray:
    """Textura metalica: gris medio + ruido gaussiano + gradiente de iluminacion."""
    base = np.full((size, size), 150.0)
    noise = rng.normal(0, 6, (size, size))
    gradient = np.linspace(-12, 12, size)[None, :].repeat(size, axis=0)
    img = np.clip(base + noise + gradient, 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(img, (3, 3), 0)


def _add_scratch(img: np.ndarray, rng: np.random.Generator) -> GroundTruth:
    size = img.shape[0]
    x1, y1 = int(rng.integers(20, size - 90)), int(rng.integers(20, size - 90))
    length = int(rng.integers(60, 110))
    angle = rng.uniform(0, np.pi)
    x2 = int(np.clip(x1 + length * np.cos(angle), 5, size - 5))
    y2 = int(np.clip(y1 + length * np.sin(angle), 5, size - 5))
    darkness = int(rng.integers(55, 85))
    cv2.line(img, (x1, y1), (x2, y2), color=darkness, thickness=2)
    x, y = min(x1, x2), min(y1, y2)
    w, h = abs(x2 - x1) + 3, abs(y2 - y1) + 3
    return GroundTruth("scratch", (x, y, max(w, 4), max(h, 4)))


def _add_pit(img: np.ndarray, rng: np.random.Generator) -> GroundTruth:
    size = img.shape[0]
    cx, cy = int(rng.integers(30, size - 30)), int(rng.integers(30, size - 30))
    radius = int(rng.integers(6, 14))
    darkness = int(rng.integers(50, 80))
    cv2.circle(img, (cx, cy), radius, color=darkness, thickness=-1)
    cv2.GaussianBlur(img, (3, 3), 0, dst=img)
    return GroundTruth("pit", (cx - radius, cy - radius, radius * 2, radius * 2))


def generate_sample(
    defect: str = "ok", size: int = 256, seed: int = 42
) -> tuple[np.ndarray, list[GroundTruth]]:
    """Genera (imagen_gris_uint8, lista_de_ground_truth)."""
    rng = np.random.default_rng(seed)
    img = _base_surface(size, rng)
    truths: list[GroundTruth] = []
    if defect == "scratch":
        truths.append(_add_scratch(img, rng))
    elif defect == "pit":
        truths.append(_add_pit(img, rng))
    elif defect == "both":
        truths.append(_add_scratch(img, rng))
        truths.append(_add_pit(img, rng))
    elif defect != "ok":
        raise ValueError(f"Tipo de defecto desconocido: {defect}")
    return img, truths


def encode_png(img: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("No se pudo codificar la imagen")
    return buffer.tobytes()
