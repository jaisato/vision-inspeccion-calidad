import numpy as np
import pytest

from vision.config import Settings
from vision.detectors.onnx_yolo import (
    LETTERBOX_FILL,
    OnnxYoloDetector,
    letterbox,
    model_input_size,
)
from vision.service import build_detector


class _FakeSession:
    def __init__(self, output):
        self._output = output
        self.feeds = []

    def run(self, _names, feeds):
        self.feeds.append(feeds)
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
                shape = [1, 3, 640, 640]

            return [_Input()]

    monkeypatch.setattr(ort, "InferenceSession", _Session)
    detector = build_detector(
        Settings(detector_backend="onnx", major_area_px=500, major_length_px=33)
    )
    assert isinstance(detector, OnnxYoloDetector)
    assert (detector.major_area_px, detector.major_length_px) == (500, 33)


def test_letterbox_conserva_la_proporcion_y_centra_con_relleno_gris():
    lienzo, escala, izquierda, arriba = letterbox(np.full((160, 320, 3), 200, np.uint8), 640)
    assert lienzo.shape == (640, 640, 3)
    assert (escala, izquierda, arriba) == (2.0, 0, 160)
    assert (lienzo[:160] == LETTERBOX_FILL).all() and (lienzo[480:] == LETTERBOX_FILL).all()
    assert (lienzo[160:480] == 200).all()


def test_letterbox_reparte_un_relleno_impar_como_ultralytics():
    lienzo, _, izquierda, arriba = letterbox(np.zeros((100, 300, 3), np.uint8), 640)
    assert lienzo.shape == (640, 640, 3)
    assert (izquierda, arriba) == (0, 213)  # 213 arriba y 214 abajo para 213 px de imagen


def test_el_modelo_recibe_la_imagen_sin_deformar():
    """Antes se estiraba a 640x640: en una imagen apaisada los defectos llegaban al modelo
    deformados. Ahora va escalada por su lado mayor y centrada en el lienzo."""
    det = _detector([[100, 100, 20, 20, 0.1, 0.2]])
    det.detect(np.full((160, 320), 200, dtype=np.uint8))
    (blob,) = det.session.feeds[0].values()
    assert blob.shape == (1, 3, 640, 640)
    assert np.allclose(blob[0, :, :160], LETTERBOX_FILL / 255.0)
    assert np.allclose(blob[0, :, 160:480], 200 / 255.0)


def test_el_modelo_recibe_una_imagen_en_color_en_rgb():
    """OpenCV entrega las imagenes en color en BGR y el modelo se entrena y se exporta en
    RGB: el rojo tiene que llegarle en el primer canal. La API decodifica en gris, donde
    el orden no se nota, asi que solo lo ve quien llama al detector con una imagen en color."""
    det = _detector([[100, 100, 20, 20, 0.1, 0.2]])
    rojo = np.zeros((64, 64, 3), dtype=np.uint8)
    rojo[..., 2] = 255  # BGR
    det.detect(rojo)
    (blob,) = det.session.feeds[0].values()
    assert np.allclose(blob[0, 0], 1.0)
    assert np.allclose(blob[0, 1:], 0.0)


def test_las_cajas_de_una_imagen_no_cuadrada_vuelven_a_su_sitio():
    """Una caja de 40x40 en el centro del lienzo es un cuadrado de 20x20 en una imagen de
    320x160 (escala 2 y 160 px de relleno arriba). Con la imagen estirada salia de 20x10."""
    detections = _detector([[320, 320, 40, 40, 0.05, 0.9]]).detect(
        np.zeros((160, 320), dtype=np.uint8)
    )
    assert [(d.defect_type, d.bbox) for d in detections] == [("pit", (150, 70, 20, 20))]


class _SessionWithInput:
    def __init__(self, shape):
        self._shape = shape

    def get_inputs(self):
        return [type("Input", (), {"name": "images", "shape": self._shape})()]


def test_el_tamano_de_entrada_lo_fija_el_modelo_si_es_estatico(caplog):
    # train_yolo.py --imgsz 1024 exporta una entrada fija de 1024x1024: con el 640 de
    # VISION_ONNX_INPUT_SIZE, onnxruntime rechazaba cada inferencia (500 en /inspect).
    assert model_input_size(_SessionWithInput([1, 3, 1024, 1024]), 640) == 1024
    assert "no coincide" in caplog.text
    assert model_input_size(_SessionWithInput([1, 3, 640, 640]), 640) == 640


def test_con_entrada_dinamica_se_usa_el_tamano_configurado():
    assert model_input_size(_SessionWithInput(["batch", 3, "height", "width"]), 800) == 800
    assert model_input_size(_SessionWithInput([1, 3, None, None]), 640) == 640


def test_entrada_fija_no_cuadrada_falla_al_arrancar():
    with pytest.raises(ValueError, match="cuadradas"):
        model_input_size(_SessionWithInput([1, 3, 480, 640]), 640)
