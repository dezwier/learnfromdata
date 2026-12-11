import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

TRAIN_DIR = Path(__file__).resolve().parents[1]


def package(data, runs, onnx, out, *flags):
    subprocess.run([sys.executable, "package.py", "--data", str(data), "--runs", str(runs),
                    "--onnx", str(onnx), "--out", str(out), *flags], check=True, cwd=TRAIN_DIR)


def test_package(tiny_runs, tiny_dogs, tmp_path):
    runs, onnx = tiny_runs
    data = tiny_dogs
    out = tmp_path / "model"
    package(data, runs, onnx, out)
    assert json.loads((out / "breeds.json").read_text()) == ["Akita", "Beagle", "Pug"]
    metrics = json.loads((out / "metrics.json").read_text())
    assert "placeholder" not in metrics
    assert metrics["generated"].endswith("Z")
    assert metrics["dataset"] == {"train": [4, 4, 4], "valid": [2, 2, 2], "test": [2, 2, 2]}
    assert set(metrics["models"]) == {"finetuned", "scratch"}
    for name, m in metrics["models"].items():
        assert m["onnx_bytes"] == (out / f"{name}.onnx").stat().st_size > 0
        assert m["variant"] in {"fp32", "fp16", "int8"}
        assert "classes" not in m
        assert m["shipped"]["variant"] == m["variant"]
        assert m["shipped"]["bytes"] == m["onnx_bytes"]
        assert 0 <= m["shipped"]["test_top1"] <= 1
        assert "gpu" in m and m["gpu"] is None  # CPU run
        assert {"epochs", "test_top1", "test_top5", "per_breed_acc", "confusions", "params"} <= set(m)
    for i in range(3):
        assert max(Image.open(out / "samples" / f"{i:03d}.jpg").size) == 300
    assert not (out / "samples" / "003.jpg").exists()


def test_package_placeholder_flag(tiny_runs, tiny_dogs, tmp_path):
    runs, onnx = tiny_runs
    package(tiny_dogs, runs, onnx, tmp_path / "model", "--placeholder")
    assert json.loads((tmp_path / "model" / "metrics.json").read_text())["placeholder"] is True
