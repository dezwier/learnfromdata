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
