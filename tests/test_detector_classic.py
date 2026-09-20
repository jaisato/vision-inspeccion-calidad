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
