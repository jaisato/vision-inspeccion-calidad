"""Dimensiones de una imagen leidas de su cabecera, sin decodificar el bitmap.

Permite rechazar "bombas de descompresion" (un fichero pequeno que se expande a un
bitmap enorme) antes de llamar a cv2.imdecode. Solo reconoce los formatos que acepta
la API (PNG, JPEG, BMP y TIFF) y lee los campos igual que los decodificadores de OpenCV.
"""

from __future__ import annotations

import re
import struct

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_TIFF_BYTE_ORDER = {b"II*\x00": "<", b"MM\x00*": ">"}
# Marcadores SOFn (0xC4 = DHT, 0xC8 = JPG y 0xCC = DAC no son SOF)
_JPEG_SOF_MARKERS = frozenset(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}
_JPEG_FILL = re.compile(rb"\xff+")


def read_image_size(data: bytes) -> tuple[int, int] | None:
    """Devuelve (ancho, alto) segun la cabecera, o None si no se reconoce o no es valida."""
    if data.startswith(_PNG_SIGNATURE):
        parse = _png_size
    elif data.startswith(b"\xff\xd8\xff"):
        parse = _jpeg_size
    elif data.startswith(b"BM"):
        parse = _bmp_size
    elif data[:4] in _TIFF_BYTE_ORDER:
        parse = _tiff_size
    else:
        return None
    try:
        size = parse(data)
    except struct.error:  # cabecera truncada
        return None
    if size is None or min(size) <= 0:
        return None
    return size


def _png_size(data: bytes) -> tuple[int, int] | None:
    # El primer chunk es siempre IHDR: longitud, "IHDR", ancho y alto (big-endian)
    if data[12:16] != b"IHDR":
        return None
    return struct.unpack_from(">II", data, 16)


def _jpeg_size(data: bytes) -> tuple[int, int] | None:
    # Recorre los segmentos hasta el primer SOFn, que declara alto y ancho
    pos = 2
    while True:
        pos = data.find(b"\xff", pos)  # como libjpeg, ignora bytes sobrantes entre segmentos
        if pos < 0:
            return None
        pos = _JPEG_FILL.match(data, pos).end()  # 0xFF de relleno antes del marcador
        if pos >= len(data):
            return None
        marker = data[pos]
        pos += 1
        if marker in _JPEG_SOF_MARKERS:
            height, width = struct.unpack_from(">HH", data, pos + 3)
            return width, height
        if marker in (0xD9, 0xDA):  # EOI o SOS sin SOF previo
            return None
        if marker in (0x00, 0x01) or 0xD0 <= marker <= 0xD8:
            continue  # sin campo de longitud
        (length,) = struct.unpack_from(">H", data, pos)
        pos += length


def _bmp_size(data: bytes) -> tuple[int, int] | None:
    # Como OpenCV: cabecera OS/2 de 12 bytes con campos de 16 bits; si no, 32 bits con signo
    (header_size,) = struct.unpack_from("<I", data, 14)
    if header_size == 12:
        return struct.unpack_from("<HH", data, 18)
    if header_size >= 36:
        width, height = struct.unpack_from("<ii", data, 18)
        return width, abs(height)  # alto negativo = filas de arriba abajo
    return None


def _tiff_size(data: bytes) -> tuple[int, int] | None:
    # Primer IFD: entradas de 12 bytes (tag, tipo, cuenta, valor); 256 = ancho, 257 = alto
    order = _TIFF_BYTE_ORDER[data[:4]]
    (ifd,) = struct.unpack_from(order + "I", data, 4)
    (count,) = struct.unpack_from(order + "H", data, ifd)
    size: dict[int, int] = {}
    for entry in range(ifd + 2, ifd + 2 + 12 * count, 12):
        tag, field_type, values = struct.unpack_from(order + "HHI", data, entry)
        if tag not in (256, 257):
            continue
        if values != 1 or field_type not in (3, 4):  # un unico SHORT o LONG
            return None
        (value,) = struct.unpack_from(order + ("H" if field_type == 3 else "I"), data, entry + 8)
        size[tag] = max(value, size.get(tag, 0))  # tags duplicados: el mayor
    if len(size) != 2:
        return None
    return size[256], size[257]
