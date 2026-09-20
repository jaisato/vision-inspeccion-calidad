import numpy as np
import pytest

from vision.synthetic import encode_png, generate_sample


def test_dimensiones_y_tipo():
    img, truths = generate_sample("ok", size=256, seed=1)
    assert img.shape == (256, 256)
    assert img.dtype == np.uint8
    assert truths == []


def test_determinista_con_semilla():
    a, _ = generate_sample("scratch", seed=5)
    b, _ = generate_sample("scratch", seed=5)
    assert np.array_equal(a, b)


def test_scratch_incluye_ground_truth():
    _, truths = generate_sample("scratch", seed=3)
    assert len(truths) == 1
    assert truths[0].defect_type == "scratch"
    x, y, w, h = truths[0].bbox
    assert w > 0 and h > 0


def test_both_genera_dos_defectos():
    _, truths = generate_sample("both", seed=7)
    assert {t.defect_type for t in truths} == {"scratch", "pit"}


def test_defecto_desconocido():
    with pytest.raises(ValueError):
        generate_sample("grieta", seed=1)


def test_encode_png_bytes_validos():
    img, _ = generate_sample("ok", seed=1)
    data = encode_png(img)
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
