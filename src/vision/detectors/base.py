"""Contratos comunes de los detectores (patron strategy)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Detection:
    defect_type: str          # scratch | pit | unknown
    bbox: tuple[int, int, int, int]  # x, y, w, h
    area_px: float
    confidence: float         # [0, 1]
    severity: str             # minor | major

    def to_dict(self) -> dict:
        return asdict(self)


class Detector(Protocol):
    name: str

    def detect(self, image: np.ndarray) -> list[Detection]: ...
