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
