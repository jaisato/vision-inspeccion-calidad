"""API de inspeccion visual en linea de produccion."""

from __future__ import annotations

import io
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse

from vision import __version__
from vision.config import Settings, get_settings
from vision.logging_conf import configure_logging
from vision.service import InspectionService, annotate, build_detector


def _decode_image(content: bytes) -> np.ndarray:
    array = np.frombuffer(content, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise HTTPException(415, "No se pudo decodificar la imagen (formatos: png/jpg/bmp/tiff)")
    return image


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
        content = await file.read()
        if len(content) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(413, f"Imagen > {settings.max_upload_mb} MB")
        if not content:
            raise HTTPException(422, "Fichero vacio")
        return _decode_image(content)

    @app.get("/health", tags=["sistema"])
    def health(request: Request):
        return {
            "status": "ok",
            "version": __version__,
            "detector": request.app.state.service.detector.name,
            "environment": settings.environment,
        }

    @app.get("/stats", tags=["sistema"])
    def stats(request: Request):
        counters = request.app.state.counters
        rate = counters["rejected"] / counters["inspected"] if counters["inspected"] else 0.0
        return {**counters, "rejection_rate": round(rate, 4)}

    @app.post("/inspect", tags=["inspeccion"])
    async def inspect(request: Request, file: UploadFile):
        image = await _read_image(settings, file)
        result = request.app.state.service.inspect(image)
        counters = request.app.state.counters
        counters["inspected"] += 1
        if result.decision == "rechazado":
            counters["rejected"] += 1
        return result.to_dict()

    @app.post("/inspect/annotated", tags=["inspeccion"])
    async def inspect_annotated(request: Request, file: UploadFile):
        """Devuelve la imagen PNG con las detecciones dibujadas (depuracion/HMI)."""
        image = await _read_image(settings, file)
        result = request.app.state.service.inspect(image)
        canvas = annotate(image, result.detections)
        ok, buffer = cv2.imencode(".png", canvas)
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
