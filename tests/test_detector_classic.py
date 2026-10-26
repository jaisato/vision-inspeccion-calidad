from vision.detectors.classic import ClassicDetector
from vision.synthetic import generate_sample


def _overlaps(bbox_a, bbox_b) -> bool:
    ax, ay, aw, ah = bbox_a
    bx, by, bw, bh = bbox_b
    return not (ax + aw < bx or bx + bw < ax or ay + ah < by or by + bh < ay)


def test_superficie_limpia_sin_detecciones():
    detector = ClassicDetector()
    img, _ = generate_sample("ok", seed=11)
    assert detector.detect(img) == []


def test_detecta_scratch_en_posicion_correcta():
    detector = ClassicDetector()
    img, truths = generate_sample("scratch", seed=21)
    detections = detector.detect(img)
    assert detections, "debe detectar el arañazo"
    assert any(_overlaps(d.bbox, truths[0].bbox) for d in detections)
    assert detections[0].defect_type == "scratch"


def test_detecta_pit_como_compacto():
    detector = ClassicDetector()
    img, truths = generate_sample("pit", seed=31)
    detections = detector.detect(img)
    assert detections, "debe detectar la picadura"
    principal = detections[0]
    assert principal.defect_type == "pit"
    assert _overlaps(principal.bbox, truths[0].bbox)


def test_detecta_ambos_defectos():
    detector = ClassicDetector()
    img, _ = generate_sample("both", seed=41)
    detections = detector.detect(img)
    assert len(detections) >= 2
    assert {d.defect_type for d in detections} >= {"scratch", "pit"}


def test_confianza_en_rango():
    detector = ClassicDetector()
    img, _ = generate_sample("both", seed=51)
    for det in detector.detect(img):
        assert 0.0 <= det.confidence <= 1.0
        assert det.severity in {"minor", "major"}


def test_robusto_en_multiples_semillas():
    """El detector debe encontrar el defecto sintetico en la gran mayoria de casos."""
    detector = ClassicDetector()
    hits = 0
    total = 20
    for seed in range(100, 100 + total):
        img, _ = generate_sample("scratch", seed=seed)
        if detector.detect(img):
            hits += 1
    assert hits >= total * 0.9


def test_confianza_calculada_en_el_bbox_igual_que_con_mascara_completa():
    # El contraste se calcula sobre el bbox de cada contorno (no una mascara del
    # tamano de la imagen por contorno); debe dar lo mismo que el calculo completo.
    import cv2
    import numpy as np

    detector = ClassicDetector()
    img, _ = generate_sample("scratch", seed=21)
    detections = detector.detect(img)
    assert detections

    diff = cv2.subtract(cv2.medianBlur(img, 31), img)
    _, mask = cv2.threshold(diff, detector.diff_threshold, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=2
    )
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    expected = {}
    for contour in contours:
        if cv2.contourArea(contour) < detector.min_area_px:
            continue
        full = np.zeros_like(img)
        cv2.drawContours(full, [contour], -1, 255, -1)
        contrast = cv2.mean(diff, mask=full)[0]
        expected[cv2.boundingRect(contour)] = round(float(np.clip(contrast / 60.0, 0.05, 0.99)), 3)

    assert {d.bbox: d.confidence for d in detections} == expected
