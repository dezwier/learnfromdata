import json
import subprocess
import sys
from pathlib import Path

import pytest

TRAIN_DIR = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["scratch", "finetuned"])
def test_train_smoke(tiny_dogs, tmp_path, name, monkeypatch):
    # finetuned without downloading weights in tests
    monkeypatch.setenv("DOGS_NO_PRETRAINED", "1")
    out = tmp_path / "run" / name
    subprocess.run(
        [sys.executable, "train.py", "--data", str(tiny_dogs), "--model", name, "--out", str(out),
         "--epochs", "1", "--frozen-epochs", "1", "--batch", "4", "--workers", "0"],
        check=True, cwd=TRAIN_DIR)
    h = json.loads((out / "history.json").read_text())
    assert h["model"] == name
    assert h["classes"] == ["Akita", "Beagle", "Pug"] and len(h["per_breed_acc"]) == 3
    assert 0 <= h["test_top1"] <= h["test_top5"] <= 1 and h["epochs"][-1]["valid_acc"] >= 0
    assert [e["epoch"] for e in h["epochs"]] == list(range(1, 1 + (2 if name == "finetuned" else 1)))
    assert all(c["true"] != c["pred"] for c in h["confusions"]) and len(h["confusions"]) <= 20
    assert h["params"] > 0 and h["train_seconds"] >= 0 and h["device"] == "cpu" and h["gpu"] is None
    ckpt = __import__("torch").load(out / "best.pt")
    assert ckpt["classes"] == h["classes"] and ckpt["model"] == name and "state_dict" in ckpt


def test_limit_batches(tiny_dogs, tmp_path):
    out = tmp_path / "limited"
    subprocess.run(
        [sys.executable, "train.py", "--data", str(tiny_dogs), "--model", "scratch", "--out", str(out),
         "--epochs", "1", "--batch", "2", "--workers", "0", "--limit-batches", "1"],
        check=True, cwd=TRAIN_DIR)
    assert (out / "history.json").exists()
