"""Genera un dataset sintetico en formato YOLO para entrenar el backend ONNX.

Uso:
    python scripts/generate_dataset.py --out data/dataset --train 400 --val 100

Estructura resultante (formato ultralytics):
    data/dataset/images/{train,val}/*.png
    data/dataset/labels/{train,val}/*.txt   (clase cx cy w h normalizados)
    data/dataset/dataset.yaml
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, "src")

import cv2  # noqa: E402

from vision.synthetic import generate_sample  # noqa: E402

CLASSES = {"scratch": 0, "pit": 1}
TRAIN_START_SEED = 1000
VAL_START_SEED = 9000


def split_start_seeds(n_train: int) -> tuple[int, int]:
    """Semilla inicial de train y de val, sin piezas compartidas entre los dos splits.

    Cada imagen sale de `generate_sample(seed=inicio + i)`: dos splits con tramos de
    semillas solapados comparten piezas identicas. Con los inicios fijos (1000 y 9000)
    bastaba `--train 8001` para que la ultima pieza de train fuese la primera de val, y
    cuantas mas, mas validacion sobre imagenes vistas al entrenar (metricas infladas).
    Val sigue empezando en 9000 mientras quepa, asi que los datasets de siempre no
    cambian; si no, empieza justo despues de train.
    """
    return TRAIN_START_SEED, max(VAL_START_SEED, TRAIN_START_SEED + n_train)


def write_split(out: Path, split: str, count: int, start_seed: int) -> None:
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    rng = random.Random(start_seed)
    for i in range(count):
        defect = rng.choice(["scratch", "pit", "both", "ok"])
        image, truths = generate_sample(defect, size=256, seed=start_seed + i)
        name = f"{split}_{i:05d}"
        cv2.imwrite(str(out / "images" / split / f"{name}.png"), image)
        size = image.shape[0]
        lines = []
        for t in truths:
            x, y, w, h = t.bbox
            cx, cy = (x + w / 2) / size, (y + h / 2) / size
            lines.append(
                f"{CLASSES[t.defect_type]} {cx:.6f} {cy:.6f} {w / size:.6f} {h / size:.6f}"
            )
        (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/dataset")
    parser.add_argument("--train", type=int, default=400)
    parser.add_argument("--val", type=int, default=100)
    args = parser.parse_args()

    out = Path(args.out)
    train_seed, val_seed = split_start_seeds(args.train)
    write_split(out, "train", args.train, start_seed=train_seed)
    write_split(out, "val", args.val, start_seed=val_seed)
    (out / "dataset.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\n"
        f"names:\n  0: scratch\n  1: pit\n"
    )
    print(f"Dataset generado en {out} ({args.train} train / {args.val} val)")


if __name__ == "__main__":
    main()
