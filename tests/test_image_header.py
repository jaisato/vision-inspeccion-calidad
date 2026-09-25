import struct

import cv2
import numpy as np
import pytest

from vision.image_header import read_image_size

# 40 px de ancho x 30 de alto: dimensiones distintas para detectar ejes cruzados
IMAGEN = (np.arange(30 * 40) % 251).astype(np.uint8).reshape(30, 40)


def _encode(ext: str, *params: int) -> bytes:
    ok, buffer = cv2.imencode(ext, IMAGEN, list(params))
    assert ok
    return buffer.tobytes()


@pytest.mark.parametrize(
    ("ext", "params"),
    [
        (".png", ()),
        (".jpg", ()),
        (".jpg", (cv2.IMWRITE_JPEG_PROGRESSIVE, 1)),
        (".bmp", ()),
        (".tiff", ()),
    ],
)
def test_lee_ancho_y_alto_de_los_formatos_aceptados(ext, params):
    assert read_image_size(_encode(ext, *params)) == (40, 30)


def test_jpeg_ignora_el_sof_de_una_miniatura_embebida():
    # Una miniatura EXIF (segmento APP1) trae su propio SOF: hay que saltar el segmento entero
    sof = b"\xff\xc0\x00\x0b\x08" + struct.pack(">HH", 9999, 9999) + b"\x01\x01\x11\x00"
    payload = b"Exif\x00\x00\xff\xd8" + sof + b"\xff\xd9"
    app1 = b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload
    jpeg = _encode(".jpg")
    assert read_image_size(jpeg[:2] + app1 + jpeg[2:]) == (40, 30)


def test_bmp_de_arriba_abajo_usa_el_alto_absoluto():
    bmp = bytearray(_encode(".bmp"))
    struct.pack_into("<i", bmp, 22, -30)  # alto negativo = filas de arriba abajo
    assert read_image_size(bytes(bmp)) == (40, 30)


def test_tiff_big_endian():
    entries = struct.pack(">HHIHH", 256, 3, 1, 40, 0) + struct.pack(">HHIHH", 257, 3, 1, 30, 0)
    tiff = b"MM\x00*" + struct.pack(">IH", 8, 2) + entries + struct.pack(">I", 0)
    assert read_image_size(tiff) == (40, 30)


@pytest.mark.parametrize("ext", [".png", ".jpg", ".bmp", ".tiff"])
def test_cabecera_truncada_devuelve_none(ext):
    assert read_image_size(_encode(ext)[:12]) is None


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"esto-no-es-una-imagen",
        b"P5\n40 30\n255\n",  # PGM: OpenCV lo abriria, pero no es un formato aceptado
        b"\x89PNG\r\n\x1a\n" + struct.pack(">I4sII", 13, b"IHDR", 0, 30),  # ancho 0
    ],
)
def test_formato_no_aceptado_o_dimensiones_invalidas_devuelve_none(data):
    assert read_image_size(data) is None
