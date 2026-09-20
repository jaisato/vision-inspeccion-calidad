import io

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
