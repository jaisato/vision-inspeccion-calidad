# 🔍 Visión Inspección de Calidad

Servicio de **visión artificial para control de calidad industrial** (Industria 4.0): recibe imágenes de piezas desde la línea de producción, **detecta y localiza defectos superficiales** (arañazos, picaduras/poros), clasifica su severidad y aplica una **política de calidad configurable** que decide `apto` / `rechazado` en milisegundos y en CPU.

> **Por qué este proyecto**: la visión artificial es una de las especializaciones IA más demandadas en España (manufactura, automoción, agroalimentario) y las ofertas piden justo esta combinación: OpenCV + deep learning (YOLO/ONNX) + servicio de inferencia productivo de baja latencia. El proyecto incluye además el ciclo completo de datos: generador de dataset sintético → entrenamiento YOLO → export ONNX → despliegue.

---

## ✨ Qué hace

- **`POST /inspect`**: imagen → lista de defectos con tipo (`scratch`/`pit`), *bounding box*, área, confianza y severidad (`minor`/`major`) + decisión de calidad con motivo + latencia.
- **`POST /inspect/annotated`**: devuelve la imagen PNG con las detecciones dibujadas (para HMI/depuración; decisión en cabeceras `X-Decision`).
- **Dos backends de detección intercambiables** (patrón strategy, sin cambiar la API):

| Backend | Cómo funciona | Cuándo usarlo |
|---|---|---|
| `classic` (por defecto) | Estimación de fondo por mediana + análisis de anomalías oscuras + geometría de contornos (OpenCV) | Arranque inmediato, sin datos etiquetados, interpretable, ~5 ms/imagen CPU |
| `onnx` | Modelo YOLO entrenado y exportado a ONNX Runtime (entrada en RGB y con letterbox, como la prepara Ultralytics: sin deformar imágenes no cuadradas) | Cuando hay dataset real; mayor recall en defectos complejos |

- **Política de calidad de negocio configurable**: rechazo por defecto grave, tolerancia de N defectos leves (`VISION_MAX_MINOR_DEFECTS`), umbrales de gravedad por área/longitud.
- **Generador de datos sintéticos** con verdad-terreno: permite testear el detector de forma objetiva y generar datasets YOLO (`scripts/generate_dataset.py`) sin una sola foto real.
- **Ciclo de entrenamiento documentado**: `scripts/train_yolo.py` entrena ultralytics YOLO sobre el dataset sintético (o el tuyo) y exporta `models/defectos.onnx`.

## 🏗️ Arquitectura

```
 cámara/PLC ──imagen──▶ API FastAPI ──▶ InspectionService
                                            │
                                ┌───────────┴───────────┐  (strategy por config)
                                ▼                       ▼
                        ClassicDetector          OnnxYoloDetector
                     (mediana+contornos)      (ONNX Runtime, NMS)
                                └───────────┬───────────┘
                                            ▼
                                   política de calidad
                                  (severidad, tolerancias)
                                            │
                          JSON {decision, detections[], latency_ms}
```

```
src/vision/
├── synthetic.py            # Generador de superficies y defectos con ground truth
├── detectors/classic.py    # Detector OpenCV (documentado paso a paso)
├── detectors/onnx_yolo.py  # Backend YOLO/ONNX (import perezoso)
├── service.py              # Orquestación + política de calidad + anotación
└── api/main.py             # Endpoints + contadores de producción
```

## 🚀 Arranque local con Docker

```bash
docker compose up --build -d      # API en http://localhost:8030 (docs en /docs)
make demo                         # genera una pieza defectuosa y la inspecciona
```

Salida de la demo:

```json
{
  "decision": "rechazado",
  "reason": "1 defecto(s) grave(s) detectado(s)",
  "detections": [
    {"defect_type": "scratch", "bbox": [63, 95, 88, 3], "area_px": 174.5,
     "confidence": 0.71, "severity": "major"},
    {"defect_type": "pit", "bbox": [140, 62, 24, 24], "area_px": 420.0,
     "confidence": 0.66, "severity": "major"}
  ],
  "latency_ms": 4.8,
  "detector": "classic"
}
```

Ver la imagen anotada: `curl -X POST http://localhost:8030/inspect/annotated -F "file=@/tmp/pieza.png" -o anotada.png`.

**Activar el backend YOLO/ONNX** (opcional):

```bash
make dataset                                   # dataset sintético formato YOLO
pip install ultralytics && python scripts/train_yolo.py --epochs 50
VISION_DETECTOR_BACKEND=onnx docker compose up -d
```

## ⚙️ Configuración

| Variable | Por defecto | Descripción |
|---|---|---|
| `VISION_DETECTOR_BACKEND` | `classic` | `classic` \| `onnx` |
| `VISION_ONNX_MODEL_PATH` | `models/defectos.onnx` | Modelo exportado |
| `VISION_ONNX_INPUT_SIZE` | `640` | Lado de entrada del modelo; solo se usa si el ONNX tiene dimensiones dinámicas (con entrada fija, la del propio modelo, p. ej. la de `train_yolo.py --imgsz`) |
| `VISION_CLASSIC_DIFF_THRESHOLD` | `25` | Sensibilidad del detector clásico |
| `VISION_CLASSIC_MIN_AREA_PX` | `30` | Área mínima de un candidato |
| `VISION_MAJOR_AREA_PX` / `VISION_MAJOR_LENGTH_PX` | `400` / `80` | Umbral de defecto grave |
| `VISION_MAX_MINOR_DEFECTS` | `2` | Tolerancia de defectos leves |
| `VISION_MAX_IMAGE_PIXELS` | `40000000` | Máximo de píxeles (ancho × alto, leído de la cabecera antes de decodificar); si se supera → 413 |
| `VISION_MAX_CONCURRENT_INSPECTIONS` | `2` | Inspecciones a la vez (decodificar + detectar + anotar); las demás esperan turno. Una imagen de 40 Mpx ocupa unos 200 MB mientras se inspecciona |

## ✅ Tests automatizados

```bash
make install && make test
```

Cobertura: generador sintético (determinismo, verdad-terreno, PNG válido), **detector clásico contra verdad-terreno** (detecta el arañazo donde realmente está —solape de bboxes—, distingue scratch/pit, cero falsos positivos en superficie limpia y **robustez: ≥ 90 % de acierto en 20 semillas distintas**), política de calidad (4 escenarios con detector stub) y API completa (apto/rechazado, imagen corrupta 415, PNG anotado con cabeceras, contadores). Todo determinista, sin GPU y sin ficheros externos.

## 🔁 CI/CD (GitHub Actions)

- **`ci.yml`**: en cada push/PR invoca el workflow reutilizable [`python-ci`](https://github.com/jaisato/.github/blob/main/.github/workflows/python-ci.yml) de `jaisato/.github`: `ruff` + `pytest` + build Docker de validación. El fichero solo contiene las entradas propias del repo (versión de Python, comando de instalación, flags).
- **`deploy.yml`** (tag `vX.Y.Z`): build+push a **GHCR** → túnel **WireGuard** → SSH al VPS de netcup → despliegue con smoke test y rollback (`deploy/scripts/deploy.sh`).

## 🏭 Despliegue a producción (VPS netcup + VPN)

Guía completa: [`deploy/DESPLIEGUE_NETCUP.md`](deploy/DESPLIEGUE_NETCUP.md). Igual que el resto de la suite: `setup-vps.sh` → peers WireGuard → login GHCR → `/opt/vision-inspeccion-calidad` + `.env` → tags para desplegar. La API queda tras Caddy (TLS) **solo accesible desde la VPN** — patrón habitual cuando la planta se conecta por red privada al servidor.

En planta real, el cliente de línea (PLC/cámara industrial) enviaría la imagen por la VPN; a ~5 ms/inferencia en CPU, un VPS de 4 vCPU soporta varias líneas simultáneas. Para latencias más exigentes, el mismo contenedor corre en un equipo *edge* junto a la línea.

## 🧠 Decisiones de diseño

- **Detector clásico como base y YOLO como mejora**: en proyectos industriales reales se entrega valor el día 1 sin esperar al etiquetado; el contrato `Detector` permite subir a deep learning sin tocar API ni tests de política.
- **Datos sintéticos con verdad-terreno**: los tests del detector son objetivos (solape con bbox real), no aserciones vagas.
- **Decisión de negocio separada de la detección**: los umbrales de calidad los cambia el responsable de planta por variables de entorno, no un data scientist tocando código.

## 🗺️ Posibles extensiones

Métricas Prometheus (defectos/hora por línea), stream RTSP en vez de HTTP, calibración de cámara y mm² reales en vez de px, *active learning* (las piezas dudosas alimentan el dataset), y despliegue edge con Jetson/ONNX quantizado.

---
*Proyecto de portfolio orientado a **Computer Vision Engineer / ML Engineer** en industria. Licencia MIT.*
