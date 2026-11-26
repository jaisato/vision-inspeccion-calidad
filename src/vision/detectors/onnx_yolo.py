"""Backend ONNX para modelos YOLO (v8/v11) exportados.

Se activa con VISION_DETECTOR_BACKEND=onnx y un fichero .onnx entrenado con
`scripts/train_yolo.py`. Import perezoso de onnxruntime: la dependencia solo
se exige si el backend se usa.
"""

from __future__ import annotations

import logging
import math

import cv2
import numpy as np

from vision.detectors.base import Detection

logger = logging.getLogger(__name__)

CLASS_NAMES = ["scratch", "pit"]
# Gris con el que Ultralytics rellena el lienzo al hacer letterbox.
LETTERBOX_FILL = 114


def letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    """Imagen en un lienzo de size x size sin deformarla, como la prepara Ultralytics.

    Se escala por el lado mayor, conservando la proporcion, y se centra con un relleno
    gris. Devuelve el lienzo, la escala aplicada y el relleno izquierdo y superior, que
    es lo que hace falta para llevar las cajas del modelo a la imagen original.
    """
    h0, w0 = image.shape[:2]
    ratio = min(size / h0, size / w0)
    new_w, new_h = max(1, round(w0 * ratio)), max(1, round(h0 * ratio))
    if (new_w, new_h) != (w0, h0):
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_x, pad_y = (size - new_w) / 2, (size - new_h) / 2
    left, right = round(pad_x - 0.1), round(pad_x + 0.1)
    top, bottom = round(pad_y - 0.1), round(pad_y + 0.1)
    canvas = cv2.copyMakeBorder(
        image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(LETTERBOX_FILL,) * 3
    )
    return canvas, ratio, left, top


def defect_length(defect_type: str, width: int, height: int) -> float:
    """Largo aproximado del defecto a partir de su caja, para la regla de severidad.

    El detector clasico usa el lado mayor del rectangulo rotado de area minima: el
    largo de un arañazo o el diametro de una picadura. Con solo la caja alineada a los
    ejes, un arañazo recto la recorre de esquina a esquina (su largo es la diagonal) y
    una picadura compacta ocupa la caja entera (su diametro es el lado mayor).
    """
    if defect_type == "scratch":
        return math.hypot(width, height)
    return float(max(width, height))


def model_input_size(session, configured: int) -> int:
    """Lado del lienzo de entrada: el que fija el modelo ONNX o, si es dinamico, el configurado.

    `scripts/train_yolo.py --imgsz N` exporta un modelo de entrada fija N x N, pero el
    detector usaba siempre VISION_ONNX_INPUT_SIZE (640 por defecto): con un modelo de
    1024, cada /inspect fallaba en onnxruntime por dimensiones invalidas (un 500). Si
    el modelo declara alto y ancho fijos, mandan esos; un modelo exportado con
    `dynamic=True` (dimensiones simbolicas) usa el valor configurado.
    """
    shape = list(session.get_inputs()[0].shape)
    dims = shape[2:] if len(shape) == 4 else []
    if len(dims) == 2 and all(isinstance(d, int) and d > 0 for d in dims):
        height, width = dims
        if height != width:
            raise ValueError(
                f"El modelo ONNX espera una entrada de {width}x{height}; "
                "el letterbox solo admite entradas cuadradas"
            )
        if height != configured:
            logger.warning(
                "VISION_ONNX_INPUT_SIZE=%d no coincide con la entrada del modelo (%d): se usa %d",
                configured,
                height,
                height,
            )
        return height
    return configured


class OnnxYoloDetector:
    name = "onnx"

    def __init__(
        self,
        model_path: str,
        input_size: int = 640,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        major_area_px: int = 400,
        major_length_px: int = 80,
    ) -> None:
        import onnxruntime as ort  # import perezoso

        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = model_input_size(self.session, input_size)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.major_area_px = major_area_px
        self.major_length_px = major_length_px

    def detect(self, image: np.ndarray) -> list[Detection]:
        # RGB y letterbox, la entrada con la que Ultralytics entrena y exporta el modelo.
        # Antes se estiraba la imagen al cuadrado: con una camara de 1920x1080 los
        # defectos llegaban al modelo deformados (un poro, como una elipse) y las cajas
        # se reescalaban con dos factores distintos.
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB if image.ndim == 2 else cv2.COLOR_BGR2RGB)
        h0, w0 = rgb.shape[:2]
        canvas, ratio, left, top = letterbox(rgb, self.input_size)
        blob = canvas.astype(np.float32).transpose(2, 0, 1)[None] / 255.0  # NCHW

        output = self.session.run(None, {self.input_name: blob})[0]
        preds = output[0].T  # (1, 4 + num_classes, num_boxes) -> (num_boxes, 4 + num_classes)

        boxes, scores, class_ids = [], [], []
        for row in preds:
            class_scores = row[4:]
            class_id = int(np.argmax(class_scores))
            score = float(class_scores[class_id])
            if score < self.conf_threshold:
                continue
            cx, cy, w, h = (float(v) for v in row[:4])
            # Del lienzo a la imagen original (sin el relleno y deshaciendo la escala). Las
            # cajas de YOLO pueden salirse de la pieza o caer en el relleno: se recortan a
            # la imagen para no devolver coordenadas negativas ni areas fuera de ella.
            x1 = min(max((cx - w / 2 - left) / ratio, 0.0), w0)
            y1 = min(max((cy - h / 2 - top) / ratio, 0.0), h0)
            x2 = min(max((cx + w / 2 - left) / ratio, 0.0), w0)
            y2 = min(max((cy + h / 2 - top) / ratio, 0.0), h0)
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            boxes.append([int(x1), int(y1), int(x2 - x1), int(y2 - y1)])
            scores.append(score)
            class_ids.append(class_id)

        if not boxes:
            return []
        # NMS por clase, como el predict de Ultralytics (agnostic_nms=False). Con
        # NMSBoxes, que ignora la clase, una picadura dentro de un arañazo (cajas
        # solapadas) eliminaba a la de menor confianza y el defecto desaparecia.
        keep = cv2.dnn.NMSBoxesBatched(
            boxes, scores, class_ids, self.conf_threshold, self.iou_threshold
        )
        detections: list[Detection] = []
        for i in np.array(keep).flatten() if len(keep) else []:
            x, y, w, h = boxes[i]
            area = float(w * h)
            defect_type = (
                CLASS_NAMES[class_ids[i]] if class_ids[i] < len(CLASS_NAMES) else "unknown"
            )
            # La misma regla que el detector clasico: grave por area O por largo. Solo se
            # miraba el area, asi que VISION_MAJOR_LENGTH_PX no tenia efecto con este
            # backend y un arañazo largo y fino pasaba como leve.
            is_major = (
                area >= self.major_area_px
                or defect_length(defect_type, w, h) >= self.major_length_px
            )
            detections.append(
                Detection(
                    defect_type=defect_type,
                    bbox=(x, y, w, h),
                    area_px=area,
                    confidence=round(scores[i], 3),
                    severity="major" if is_major else "minor",
                )
            )
        return detections
