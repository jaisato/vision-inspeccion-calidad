from vision.config import Settings
from vision.detectors.base import Detection
from vision.service import InspectionService, annotate


class StubDetector:
    name = "stub"

    def __init__(self, detections):
        self._detections = detections

    def detect(self, image):
        return self._detections


def _det(severity: str, defect_type: str = "pit") -> Detection:
    return Detection(defect_type=defect_type, bbox=(10, 10, 20, 20), area_px=200.0,
                     confidence=0.9, severity=severity)


def _service(detections, **overrides):
    settings = Settings(environment="test", **overrides)
    return InspectionService(StubDetector(detections), settings)


def test_sin_defectos_apto():
    from vision.synthetic import generate_sample

    img, _ = generate_sample("ok", seed=1)
    result = _service([]).inspect(img)
    assert result.decision == "apto"
    assert result.latency_ms >= 0


def test_defecto_grave_rechaza():
    from vision.synthetic import generate_sample

    img, _ = generate_sample("ok", seed=1)
    result = _service([_det("major")]).inspect(img)
    assert result.decision == "rechazado"
    assert "grave" in result.reason


def test_leves_dentro_de_tolerancia():
    from vision.synthetic import generate_sample

    img, _ = generate_sample("ok", seed=1)
    result = _service([_det("minor"), _det("minor")], max_minor_defects=2).inspect(img)
    assert result.decision == "apto"


def test_demasiados_leves_rechaza():
    from vision.synthetic import generate_sample

    img, _ = generate_sample("ok", seed=1)
    result = _service([_det("minor")] * 3, max_minor_defects=2).inspect(img)
    assert result.decision == "rechazado"


def test_annotate_devuelve_bgr():
    from vision.synthetic import generate_sample

    img, _ = generate_sample("scratch", seed=2)
    canvas = annotate(img, [_det("major", "scratch")])
    assert canvas.ndim == 3 and canvas.shape[2] == 3


def test_major_defect_is_not_reported_as_minor_when_rejection_disabled():
    import numpy as np
    result = _service([_det("major")], reject_on_major=False).inspect(
        np.zeros((32, 32), dtype=np.uint8)
    )
    assert result.decision == "apto"
    assert "1 defecto(s) grave(s)" in result.reason
    assert "0 leve(s)" in result.reason
