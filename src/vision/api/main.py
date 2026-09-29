"""API de inspeccion visual en linea de produccion."""

from __future__ import annotations

import io
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from vision import __version__
from vision.config import Settings, get_settings
from vision.image_header import read_image_size
from vision.logging_conf import configure_logging
from vision.service import InspectionService, annotate, build_detector

_UNSUPPORTED_IMAGE = "No se pudo decodificar la imagen (formatos: png/jpg/bmp/tiff)"


def _decode_image(content: bytes, max_pixels: int) -> np.ndarray:
    # Dimensiones leidas de la cabecera ANTES de decodificar: un fichero de pocos KB
    # puede expandirse a un bitmap de cientos de MB (bomba de descompresion).
    size = read_image_size(content)
    if size is None:
        raise HTTPException(415, _UNSUPPORTED_IMAGE)
    width, height = size
    if width * height > max_pixels:
        raise HTTPException(413, f"Imagen de {width}x{height} px > {max_pixels} px")
    array = np.frombuffer(content, dtype=np.uint8)
    try:
        image = cv2.imdecode(array, cv2.IMREAD_GRAYSCALE)
    except cv2.error:  # p. ej. un lado > 2^20 px, limite interno de OpenCV
        image = None
    if image is None:
        raise HTTPException(415, _UNSUPPORTED_IMAGE)
    return image


def _encode_annotated(image: np.ndarray, detections) -> tuple[bool, np.ndarray]:
    return cv2.imencode(".png", annotate(image, detections))


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings
        app.state.service = InspectionService(build_detector(settings), settings)
        app.state.counters = {"inspected": 0, "rejected": 0}
        yield

    app = FastAPI(
        title="Vision Inspeccion de Calidad",
        description=(
            "Deteccion de defectos superficiales (arañazos, picaduras) "
            "en imagenes de produccion."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    async def _read_image(settings: Settings, file: UploadFile) -> np.ndarray:
        max_bytes = settings.max_upload_mb * 1024 * 1024
        content = await file.read(max_bytes + 1)  # nunca carga en memoria mas del limite
        if len(content) > max_bytes:
            raise HTTPException(413, f"Imagen > {settings.max_upload_mb} MB")
        if not content:
            raise HTTPException(422, "Fichero vacio")
        # Decodificar y detectar es CPU intensivo: fuera del event loop para no bloquear
        # /health ni las peticiones concurrentes mientras se procesa una imagen grande.
        return await run_in_threadpool(_decode_image, content, settings.max_image_pixels)

    # async (no bloquea): si fuese sync, Starlette lo despacharia por el mismo pool de
    # hilos que la inferencia y con el pool lleno el healthcheck de Docker caducaria.
    @app.get("/health", tags=["sistema"])
    async def health(request: Request):
        return {
            "status": "ok",
            "version": __version__,
            "detector": request.app.state.service.detector.name,
            "environment": settings.environment,
        }

    @app.get("/stats", tags=["sistema"])
    async def stats(request: Request):
        counters = request.app.state.counters
        rate = counters["rejected"] / counters["inspected"] if counters["inspected"] else 0.0
        return {**counters, "rejection_rate": round(rate, 4)}

    @app.post("/inspect", tags=["inspeccion"])
    async def inspect(request: Request, file: UploadFile):
        image = await _read_image(settings, file)
        result = await run_in_threadpool(request.app.state.service.inspect, image)
        counters = request.app.state.counters
        counters["inspected"] += 1
        if result.decision == "rechazado":
            counters["rejected"] += 1
        return result.to_dict()

    @app.post("/inspect/annotated", tags=["inspeccion"])
    async def inspect_annotated(request: Request, file: UploadFile):
        """Devuelve la imagen PNG con las detecciones dibujadas (depuracion/HMI)."""
        image = await _read_image(settings, file)
        result = await run_in_threadpool(request.app.state.service.inspect, image)
        ok, buffer = await run_in_threadpool(_encode_annotated, image, result.detections)
        if not ok:
            raise HTTPException(500, "Error codificando la imagen anotada")
        headers = {
            "X-Decision": result.decision,
            "X-Defects": str(len(result.detections)),
        }
        return StreamingResponse(
            io.BytesIO(buffer.tobytes()), media_type="image/png", headers=headers
        )

    return app


app = create_app()
