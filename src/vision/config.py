"""Configuracion 12-factor. Prefijo de entorno: VISION_."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VISION_", env_file=".env", extra="ignore")

    app_name: str = "vision-inspeccion-calidad"
    environment: str = "dev"
    log_level: str = "INFO"

    # Backend de deteccion: "classic" (OpenCV, sin modelo) | "onnx" (YOLO exportado)
    detector_backend: str = "classic"
    onnx_model_path: str = "models/defectos.onnx"
    onnx_input_size: int = 640
    onnx_conf_threshold: float = 0.35
    onnx_iou_threshold: float = 0.45

    # Parametros del detector clasico
    classic_diff_threshold: int = 25
    classic_min_area_px: int = 30

    # Politica de calidad (decision apto/rechazado)
    reject_on_major: bool = True
    max_minor_defects: int = 2
    major_area_px: int = 400
    major_length_px: int = 80

    max_upload_mb: int = 10
    # Tope de ancho x alto, leido de la cabecera antes de decodificar (bombas de descompresion)
    max_image_pixels: int = 40_000_000
    # Inspecciones a la vez (decodificar + detectar + anotar); las demas esperan turno.
    # Cada una de max_image_pixels ocupa unos 200 MB: 2 caben de sobra en el 1 GB del
    # contenedor de produccion.
    max_concurrent_inspections: int = Field(default=2, ge=1)


@lru_cache
def get_settings() -> Settings:
    return Settings()
