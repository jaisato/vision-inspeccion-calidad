import numpy as np
import pytest

from vision.config import Settings
from vision.detectors.onnx_yolo import OnnxYoloDetector
from vision.service import build_detector


class _FakeSession:
    def __init__(self, output):
        self._output = output

    def run(self, _names, _feeds):
        return [self._output]


def _detector(rows) -> OnnxYoloDetector:
    # Sin onnxruntime ni modelo: se inyecta una sesion falsa con la salida YOLO (1, 4+C, N)
    det = OnnxYoloDetector.__new__(OnnxYoloDetector)
    det.session = _FakeSession(np.array(rows, dtype=np.float32).T[None])
    det.input_name = "images"
    det.input_size = 640
    det.conf_threshold = 0.35
    det.iou_threshold = 0.45
    det.major_area_px = 400
    det.major_length_px = 80
    return det


def test_cajas_fuera_de_la_imagen_se_recortan():
    # cx, cy, w, h (espacio 640x640), score scratch, score pit
    rows = [[10, 10, 60, 60, 0.9, 0.1], [630, 300, 40, 20, 0.1, 0.8]]
    detections = _detector(rows).detect(np.zeros((320, 320), dtype=np.uint8))
    assert len(detections) == 2
    for d in detections:
        x, y, w, h = d.bbox
        assert x >= 0 and y >= 0 and w > 0 and h > 0
        assert x + w <= 320 and y + h <= 320
    assert {d.defect_type for d in detections} == {"scratch", "pit"}


def test_sin_predicciones_por_encima_del_umbral():
    detections = _detector([[100, 100, 20, 20, 0.1, 0.2]]).detect(
        np.zeros((64, 64), dtype=np.uint8)
    )
    assert detections == []


def test_nms_por_clase_conserva_defectos_distintos_solapados():
    # Una picadura dentro de un arañazo: misma zona, clases distintas.
    rows = [[320, 320, 200, 40, 0.9, 0.05], [320, 320, 190, 38, 0.05, 0.6]]
    detections = _detector(rows).detect(np.zeros((640, 640), dtype=np.uint8))
    assert sorted(d.defect_type for d in detections) == ["pit", "scratch"]


def test_nms_sigue_eliminando_duplicados_de_la_misma_clase():
    rows = [[320, 320, 200, 40, 0.9, 0.05], [322, 321, 198, 40, 0.8, 0.05]]
    detections = _detector(rows).detect(np.zeros((640, 640), dtype=np.uint8))
    assert [(d.defect_type, d.confidence) for d in detections] == [("scratch", 0.9)]


def test_aranazo_largo_y_fino_es_grave_aunque_su_area_sea_pequena():
    # 90x4 px: area 360 (< 400), pero 90 px de largo (>= 80), como en el detector clasico
    largo = _detector([[320, 320, 90, 4, 0.9, 0.05]]).detect(np.zeros((640, 640), dtype=np.uint8))
    corto = _detector([[320, 320, 70, 4, 0.9, 0.05]]).detect(np.zeros((640, 640), dtype=np.uint8))
    assert [(d.defect_type, d.severity) for d in largo] == [("scratch", "major")]
    assert [(d.defect_type, d.severity) for d in corto] == [("scratch", "minor")]


def test_el_largo_de_un_aranazo_es_la_diagonal_y_el_de_una_picadura_el_lado_mayor():
    rows = [[200, 200, 60, 60, 0.9, 0.05], [450, 450, 60, 60, 0.05, 0.9]]
    det = _detector(rows)
    det.major_area_px = 10_000  # solo decide el largo
    det.major_length_px = 70
    detections = det.detect(np.zeros((640, 640), dtype=np.uint8))
    severity = {d.defect_type: d.severity for d in detections}
    # Diagonal de 60x60 = 84.9 px >= 70; el diametro de la picadura es 60 px < 70
    assert severity == {"scratch": "major", "pit": "minor"}


def test_build_detector_pasa_el_umbral_de_largo_al_backend_onnx(monkeypatch):
    ort = pytest.importorskip("onnxruntime")

    class _Session:
        def __init__(self, *_args, **_kwargs):
            pass

        def get_inputs(self):
            class _Input:
                name = "images"

            return [_Input()]

    monkeypatch.setattr(ort, "InferenceSession", _Session)
    detector = build_detector(
        Settings(detector_backend="onnx", major_area_px=500, major_length_px=33)
    )
    assert isinstance(detector, OnnxYoloDetector)
    assert (detector.major_area_px, detector.major_length_px) == (500, 33)
