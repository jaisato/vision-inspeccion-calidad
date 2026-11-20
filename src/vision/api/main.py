"""API de inspeccion visual en linea de produccion."""

from __future__ import annotations

import io
from contextlib import asynccontextmanager

import cv2
import numpy as np
from anyio import CapacityLimiter, to_thread
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse

from vision import __version__
from vision.config import Settings, get_settings
from vision.image_header import read_image_size
from vision.logging_conf import configure_logging
from vision.service import InspectionResult, InspectionService, annotate, build_detector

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
        # Inspecciones a la vez. Una imagen del maximo admitido (40 Mpx, que en PNG
        # pueden ser pocos KB) ocupa unos 200 MB entre decodificarla y detectar; con el
        # pool de AnyIO (40 hilos) bastaban cinco subidas simultaneas para pasar el
        # limite de 1 GB del contenedor de produccion y que el OOM tumbara la API.
        app.state.inspection_limiter = CapacityLimiter(settings.max_concurrent_inspections)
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

    async def _read_upload(settings: Settings, file: UploadFile) -> bytes:
        max_bytes = settings.max_upload_mb * 1024 * 1024
        content = await file.read(max_bytes + 1)  # nunca carga en memoria mas del limite
        if len(content) > max_bytes:
            raise HTTPException(413, f"Imagen > {settings.max_upload_mb} MB")
        if not content:
            raise HTTPException(422, "Fichero vacio")
        return content

    async def _inspect_upload(
        request: Request, file: UploadFile, annotated: bool = False
    ) -> tuple[InspectionResult, tuple[bool, np.ndarray] | None]:
        """Decodifica, inspecciona y, si se pide, anota la imagen subida.

        Es CPU intensivo: va fuera del event loop, para no bloquear /health ni las
        peticiones concurrentes, y bajo el tope de inspecciones a la vez. Todo en una
        sola llamada: con una por paso, la imagen ya decodificada esperaba turno ocupando
        su memoria.
        """
        content = await _read_upload(settings, file)
        service = request.app.state.service

        def run() -> tuple[InspectionResult, tuple[bool, np.ndarray] | None]:
            image = _decode_image(content, settings.max_image_pixels)
            result = service.inspect(image)
            encoded = _encode_annotated(image, result.detections) if annotated else None
            return result, encoded

        return await to_thread.run_sync(run, limiter=request.app.state.inspection_limiter)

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
        result, _ = await _inspect_upload(request, file)
        counters = request.app.state.counters
        counters["inspected"] += 1
        if result.decision == "rechazado":
            counters["rejected"] += 1
        return result.to_dict()

    @app.post("/inspect/annotated", tags=["inspeccion"])
    async def inspect_annotated(request: Request, file: UploadFile):
        """Devuelve la imagen PNG con las detecciones dibujadas (depuracion/HMI)."""
        result, (ok, buffer) = await _inspect_upload(request, file, annotated=True)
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
