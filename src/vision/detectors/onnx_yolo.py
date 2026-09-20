"""Backend ONNX para modelos YOLO (v8/v11) exportados.

Se activa con VISION_DETECTOR_BACKEND=onnx y un fichero .onnx entrenado con
`scripts/train_yolo.py`. Import perezoso de onnxruntime: la dependencia solo
se exige si el backend se usa.
"""

from __future__ import annotations

import cv2
import numpy as np

from vision.detectors.base import Detection

CLASS_NAMES = ["scratch", "pit"]


class OnnxYoloDetector:
    name = "onnx"

    def __init__(
        self,
        model_path: str,
        input_size: int = 640,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        major_area_px: int = 400,
    ) -> None:
        import onnxruntime as ort  # import perezoso

        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.major_area_px = major_area_px

    def detect(self, image: np.ndarray) -> list[Detection]:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
        h0, w0 = bgr.shape[:2]
        blob = cv2.resize(bgr, (self.input_size, self.input_size)).astype(np.float32) / 255.0
        blob = blob.transpose(2, 0, 1)[None]  # NCHW

        output = self.session.run(None, {self.input_name: blob})[0]
        preds = np.squeeze(output).T  # (num_boxes, 4 + num_classes)

        boxes, scores, class_ids = [], [], []
        scale_x, scale_y = w0 / self.input_size, h0 / self.input_size
        for row in preds:
            class_scores = row[4:]
            class_id = int(np.argmax(class_scores))
            score = float(class_scores[class_id])
            if score < self.conf_threshold:
                continue
            cx, cy, w, h = row[:4]
            x = int((cx - w / 2) * scale_x)
            y = int((cy - h / 2) * scale_y)
            boxes.append([x, y, int(w * scale_x), int(h * scale_y)])
            scores.append(score)
            class_ids.append(class_id)

        keep = cv2.dnn.NMSBoxes(boxes, scores, self.conf_threshold, self.iou_threshold)
        detections: list[Detection] = []
        for i in np.array(keep).flatten() if len(keep) else []:
            x, y, w, h = boxes[i]
            area = float(w * h)
            detections.append(
                Detection(
                    defect_type=(
                        CLASS_NAMES[class_ids[i]]
                        if class_ids[i] < len(CLASS_NAMES)
                        else "unknown"
                    ),
                    bbox=(x, y, w, h),
                    area_px=area,
                    confidence=round(scores[i], 3),
                    severity="major" if area >= self.major_area_px else "minor",
                )
            )
        return detections
