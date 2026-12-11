import subprocess
import sys
from pathlib import Path

import pytest

TRAIN_DIR = Path(__file__).resolve().parents[1]
BREEDS = {"n01-Akita": 20, "n02-Beagle": 13, "n03-Pug": 7}


@pytest.fixture
def images(tmp_path):
    root = tmp_path / "Images"
    for breed, n in BREEDS.items():
        (root / breed).mkdir(parents=True)
        for i in range(n):
            (root / breed / f"{i:03d}.jpg").write_bytes(f"{breed}{i}".encode())
    return root


def split(images, out, *flags, check=True):
    return subprocess.run([sys.executable, "split.py", "--images", str(images), "--out", str(out), *flags],
                          cwd=TRAIN_DIR, capture_output=True, text=True, check=check)


def listing(out):
    return {s: {b.name: sorted(f.name for f in b.iterdir()) for b in (out / s).iterdir()}
            for s in ("Train", "Valid", "Test")}


def test_counts_per_split_and_same_breeds(images, tmp_path):
    out = tmp_path / "dogs"
    r = split(images, out, "--valid", "0.2", "--test", "0.25")
    got = listing(out)
    assert all(set(got[s]) == set(BREEDS) for s in got)
    # Akita 20 -> valid 4, test 5, train 11; Pug 7 -> valid 1, test 2, train 4
    assert [len(got[s]["n01-Akita"]) for s in ("Train", "Valid", "Test")] == [11, 4, 5]
    assert [len(got[s]["n03-Pug"]) for s in ("Train", "Valid", "Test")] == [4, 1, 2]
    for breed, n in BREEDS.items():
        files = [f for s in got for f in got[s][breed]]
        assert len(files) == n and len(set(files)) == n  # nothing lost or duplicated
    assert "3 breeds" in r.stdout and "Train 22, Valid 8, Test 10" in r.stdout
    first = got["Train"]["n01-Akita"][0]
    assert (out / "Train" / "n01-Akita" / first).read_bytes().startswith(b"n01-Akita")


def test_deterministic_by_seed(images, tmp_path):
    split(images, tmp_path / "a", "--seed", "3")
    split(images, tmp_path / "b", "--seed", "3")
    split(images, tmp_path / "c", "--seed", "4")
    assert listing(tmp_path / "a") == listing(tmp_path / "b")
    assert listing(tmp_path / "a") != listing(tmp_path / "c")


def test_refuses_non_empty_out(images, tmp_path):
    out = tmp_path / "dogs"
    out.mkdir()
    (out / "keep.txt").write_text("x")
    r = split(images, out, check=False)
    assert r.returncode != 0 and "not empty" in r.stderr
    assert not (out / "Train").exists()


def test_hard_link_flag(images, tmp_path):
    out = tmp_path / "dogs"
    split(images, out, "--link")
    name = listing(out)["Train"]["n03-Pug"][0]
    assert (out / "Train" / "n03-Pug" / name).stat().st_nlink == 2
