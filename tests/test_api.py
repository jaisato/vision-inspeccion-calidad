import io
import struct
import zlib

import cv2
import pytest
from fastapi.testclient import TestClient

from vision.api.main import create_app
from vision.config import Settings
from vision.synthetic import encode_png, generate_sample


def _upload(client, path: str, payload: bytes, name: str = "pieza.png"):
    return client.post(path, files={"file": (name, io.BytesIO(payload))})


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["detector"] == "classic"


def test_inspeccion_pieza_correcta(client):
    img, _ = generate_sample("ok", seed=61)
    resp = _upload(client, "/inspect", encode_png(img))
    assert resp.status_code == 200
    body = resp.json()
    assert body["decision"] == "apto"
    assert body["detections"] == []
    assert body["image_size"] == {"width": 256, "height": 256}


def test_inspeccion_pieza_con_aranazo(client):
    img, _ = generate_sample("scratch", seed=71)
    body = _upload(client, "/inspect", encode_png(img)).json()
    assert len(body["detections"]) >= 1
    assert body["detections"][0]["defect_type"] == "scratch"
    assert body["latency_ms"] > 0


def test_bytes_corruptos_415(client):
    resp = _upload(client, "/inspect", b"esto-no-es-una-imagen")
    assert resp.status_code == 415


def test_fichero_vacio_422(client):
    resp = _upload(client, "/inspect", b"")
    assert resp.status_code == 422


def test_endpoint_anotado_devuelve_png(client):
    img, _ = generate_sample("both", seed=81)
    resp = _upload(client, "/inspect/annotated", encode_png(img))
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/png"
    assert resp.headers["x-decision"] in {"apto", "rechazado"}
    assert resp.content[:8] == b"\x89PNG\r\n\x1a\n"


def test_stats_acumula(client):
    img, _ = generate_sample("ok", seed=91)
    payload = encode_png(img)
    _upload(client, "/inspect", payload)
    _upload(client, "/inspect", payload)
    stats = client.get("/stats").json()
    assert stats["inspected"] >= 2
    assert 0.0 <= stats["rejection_rate"] <= 1.0


def _png_header(width: int, height: int) -> bytes:
    """Firma + chunk IHDR de un PNG que declara esas dimensiones, sin datos de imagen."""
    ihdr = b"IHDR" + struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + ihdr + struct.pack(">I", zlib.crc32(ihdr))


def _prohibir_decodificar(monkeypatch):
    def imdecode(*args, **kwargs):
        raise AssertionError("la imagen no debe llegar a decodificarse")

    monkeypatch.setattr(cv2, "imdecode", imdecode)


def test_bomba_de_descompresion_413_sin_decodificar(client, monkeypatch):
    _prohibir_decodificar(monkeypatch)
    resp = _upload(client, "/inspect", _png_header(30_000, 30_000))  # 33 bytes -> 900 MP
    assert resp.status_code == 413
    assert "30000x30000" in resp.json()["detail"]


@pytest.mark.parametrize(("max_pixels", "status"), [(256 * 256, 200), (256 * 256 - 1, 413)])
def test_limite_de_pixeles_configurable(max_pixels, status):
    payload = encode_png(generate_sample("ok", seed=61)[0])  # 256 x 256 px
    app = create_app(Settings(environment="test", max_image_pixels=max_pixels))
    with TestClient(app) as c:
        assert _upload(c, "/inspect", payload).status_code == status


def test_formato_no_aceptado_415_sin_decodificar(client, monkeypatch):
    _prohibir_decodificar(monkeypatch)
    resp = _upload(client, "/inspect", b"P5\n30000 30000\n255\n")  # PGM que OpenCV abriria
    assert resp.status_code == 415


def test_lado_por_encima_del_limite_de_opencv_415(client):
    # 2^21 x 1 px cabe en el tope de pixeles, pero cv2.imdecode lanza cv2.error
    bmp = b"BM" + struct.pack("<IHHI", 54, 0, 0, 54)
    bmp += struct.pack("<IiiHHIIiiII", 40, 2**21, 1, 1, 24, 0, 0, 0, 0, 0, 0)
    assert _upload(client, "/inspect", bmp).status_code == 415


def test_fichero_mayor_que_el_limite_413():
    app = create_app(Settings(environment="test", max_upload_mb=1))
    with TestClient(app) as c:
        assert _upload(c, "/inspect", b"\x00" * (1024 * 1024 + 1)).status_code == 413


def test_inspeccion_se_ejecuta_fuera_del_event_loop(client):
    import asyncio

    service = client.app.state.service
    original = service.inspect
    en_event_loop = []

    def inspect(image):
        try:
            asyncio.get_running_loop()
            en_event_loop.append(True)
        except RuntimeError:
            en_event_loop.append(False)
        return original(image)

    service.inspect = inspect
    img, _ = generate_sample("ok", seed=61)
    assert _upload(client, "/inspect", encode_png(img)).status_code == 200
    assert en_event_loop == [False]


def test_health_responde_con_el_pool_de_hilos_ocupado():
    """/health no compite con la inferencia por el pool de hilos de AnyIO."""
    import threading

    import anyio.to_thread

    with TestClient(create_app(Settings(environment="test"))) as c:
        # Un solo hilo en el pool: una inspeccion en curso lo ocupa por completo.
        c.portal.call(
            lambda: setattr(anyio.to_thread.current_default_thread_limiter(), "total_tokens", 1)
        )
        service = c.app.state.service
        original = service.inspect
        started, release = threading.Event(), threading.Event()
        timed_out = []

        def inspect(image):
            started.set()
            timed_out.append(not release.wait(5))
            return original(image)

        service.inspect = inspect
        img, _ = generate_sample("ok", seed=62)
        worker = threading.Thread(target=_upload, args=(c, "/inspect", encode_png(img)))
        worker.start()
        try:
            assert started.wait(5)
            assert c.get("/health").status_code == 200
        finally:
            release.set()
            worker.join()
        assert timed_out == [False]


@pytest.mark.parametrize("tope", [1, 2])
def test_las_inspecciones_simultaneas_no_pasan_del_tope(tope):
    """Cada inspeccion de una imagen grande ocupa cientos de MB: sin tope, el pool de
    AnyIO (40 hilos) dejaba correr a la vez las que llegaran y el OOM tumbaba la API."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    settings = Settings(environment="test", max_concurrent_inspections=tope)
    payload = encode_png(generate_sample("ok", seed=63)[0])
    with TestClient(create_app(settings)) as c:
        service = c.app.state.service
        original = service.inspect
        candado = threading.Lock()
        en_curso, maximo = [0], [0]

        def inspect(image):
            with candado:
                en_curso[0] += 1
                maximo[0] = max(maximo[0], en_curso[0])
            time.sleep(0.2)
            with candado:
                en_curso[0] -= 1
            return original(image)

        service.inspect = inspect
        with ThreadPoolExecutor(max_workers=4) as pool:
            rutas = ["/inspect", "/inspect/annotated", "/inspect", "/inspect/annotated"]
            respuestas = list(pool.map(lambda ruta: _upload(c, ruta, payload), rutas))
    assert [r.status_code for r in respuestas] == [200] * 4
    assert maximo[0] == tope


def test_el_tope_de_inspecciones_simultaneas_es_al_menos_uno():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Settings(max_concurrent_inspections=0)
