import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "generate_dataset.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("generate_dataset", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_train_y_val_no_comparten_semillas_aunque_train_sea_grande():
    script = _load_script()
    for n_train in (1, 400, 8000, 8001, 20_000):
        train_start, val_start = script.split_start_seeds(n_train)
        # tramo de train: [train_start, train_start + n_train)
        assert val_start >= train_start + n_train


def test_el_dataset_por_defecto_conserva_sus_semillas():
    assert _load_script().split_start_seeds(400) == (1000, 9000)


def test_splits_generados_sin_imagenes_repetidas(tmp_path):
    script = _load_script()
    train_seed, val_seed = script.split_start_seeds(3)
    script.write_split(tmp_path, "train", 3, start_seed=train_seed)
    script.write_split(tmp_path, "val", 2, start_seed=val_seed)
    train = {p.read_bytes() for p in (tmp_path / "images" / "train").glob("*.png")}
    val = {p.read_bytes() for p in (tmp_path / "images" / "val").glob("*.png")}
    assert len(train) == 3 and len(val) == 2
    assert not train & val
