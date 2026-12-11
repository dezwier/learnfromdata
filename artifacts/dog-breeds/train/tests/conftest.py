import json
import random
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

BREEDS = ["Akita", "Beagle", "Pug"]
PER_SPLIT = {"Train": 4, "Valid": 2, "Test": 2}


@pytest.fixture
def tiny_dogs(tmp_path):
    """Train/Valid/Test with 3 breed folders of small random JPEGs."""
    rng = random.Random(0)
    for split, n in PER_SPLIT.items():
        for breed in BREEDS:
            folder = tmp_path / split / breed
            folder.mkdir(parents=True)
            for i in range(n):
                img = Image.new("RGB", (64, 48))
                img.putdata([tuple(rng.randrange(256) for _ in range(3)) for _ in range(64 * 48)])
                img.save(folder / f"{i}.jpg")
    return tmp_path


@pytest.fixture
def trained_scratch(tiny_dogs, tmp_path):
    """A Task 2 scratch run: 1 epoch on tiny_dogs. Returns the run folder."""
    import subprocess
    out = tmp_path / "run_scratch"
    subprocess.run(
        [sys.executable, "train.py", "--data", str(tiny_dogs), "--model", "scratch", "--out", str(out),
         "--epochs", "1", "--batch", "4", "--workers", "0"],
        check=True, cwd=Path(__file__).resolve().parents[1])
    return out


@pytest.fixture
def some_jpg(tmp_path):
    path = tmp_path / "some.jpg"
    rng = random.Random(1)
    img = Image.new("RGB", (80, 60))
    img.putdata([tuple(rng.randrange(256) for _ in range(3)) for _ in range(80 * 60)])
    img.save(path)
    return path


@pytest.fixture
def breeds_json(tmp_path):
    path = tmp_path / "breeds.json"
    path.write_text(json.dumps(BREEDS))
    return path


@pytest.fixture(scope="session")
def tiny_runs(tmp_path_factory):
    """Both models trained 1 epoch on a tiny dataset and exported. Returns (runs_dir, onnx_dir)."""
    import os
    import subprocess
    root = tmp_path_factory.mktemp("tiny_runs")
    rng = random.Random(0)
    for split, n in PER_SPLIT.items():
        for breed in BREEDS:
            folder = root / "data" / split / breed
            folder.mkdir(parents=True)
            for i in range(n):
                img = Image.new("RGB", (64, 48))
                img.putdata([tuple(rng.randrange(256) for _ in range(3)) for _ in range(64 * 48)])
                img.save(folder / f"{i}.jpg")
    here = Path(__file__).resolve().parents[1]
    env = dict(os.environ, DOGS_NO_PRETRAINED="1")
    for model, extra in [("scratch", []), ("finetuned", ["--frozen-epochs", "1"])]:
        subprocess.run([sys.executable, "train.py", "--data", str(root / "data"), "--model", model,
                        "--out", str(root / "runs" / model), "--epochs", "1", "--batch", "4",
                        "--workers", "0", *extra], check=True, cwd=here, env=env)
        subprocess.run([sys.executable, "export.py", "--run", str(root / "runs" / model),
                        "--data", str(root / "data"), "--out", str(root / "onnx")], check=True, cwd=here, env=env)
    return root / "runs", root / "onnx"
