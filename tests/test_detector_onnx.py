import numpy as np

from vision.detectors.onnx_yolo import OnnxYoloDetector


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
