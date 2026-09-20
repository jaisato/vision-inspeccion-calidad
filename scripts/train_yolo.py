"""Entrena YOLO (ultralytics) sobre el dataset sintetico y exporta a ONNX.

Requiere GPU o paciencia en CPU. NO forma parte del CI; el servicio funciona
con el backend "classic" sin necesidad de este modelo.

    pip install ultralytics
    python scripts/generate_dataset.py --out data/dataset
    python scripts/train_yolo.py --data data/dataset/dataset.yaml --epochs 50

El fichero exportado models/defectos.onnx se activa con:
    VISION_DETECTOR_BACKEND=onnx
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/dataset/dataset.yaml")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--out", default="models/defectos.onnx")
    args = parser.parse_args()

    from ultralytics import YOLO  # import perezoso: dependencia solo de entrenamiento

    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=16)
    exported = model.export(format="onnx", imgsz=args.imgsz, opset=12)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(exported, args.out)
    print(f"Modelo ONNX exportado en {args.out}")


if __name__ == "__main__":
    main()
