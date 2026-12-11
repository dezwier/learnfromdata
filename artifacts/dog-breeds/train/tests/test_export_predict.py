import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
from PIL import Image

TRAIN_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRAIN_DIR))

import predict  # noqa: E402
import data  # noqa: E402
from data import eval_transform, load_rgb  # noqa: E402


def run(*args, **kw):
    return subprocess.run([sys.executable, *map(str, args)], cwd=TRAIN_DIR, **kw)


def test_export_and_predict(trained_scratch, tiny_dogs, tmp_path, some_jpg, breeds_json):
    run("export.py", "--run", trained_scratch, "--data", tiny_dogs, "--out", tmp_path, check=True)
    sess = ort.InferenceSession(str(tmp_path / "scratch.onnx"))
    assert [o.name for o in sess.get_outputs()] == ["logits", "cams", "block1", "block2", "block3", "block4", "block5"]
    assert sess.get_inputs()[0].name == "image" and sess.get_inputs()[0].shape == [1, 3, 224, 224]
    meta = json.loads((tmp_path / "scratch.export.json").read_text())
    assert set(meta) == {"variant", "bytes", "test_top1"}
    assert meta["variant"] in {"fp32", "fp16", "int8"}
    assert meta["bytes"] == (tmp_path / "scratch.onnx").stat().st_size
    assert sorted(p.name for p in tmp_path.glob("*.onnx")) == ["scratch.onnx"]
    out = run("predict.py", some_jpg, "--model", tmp_path / "scratch.onnx", "--breeds", breeds_json,
              "--top", "3", "--cam-out", tmp_path / "cam.png", capture_output=True, text=True, check=True).stdout
    assert len(out.strip().splitlines()) == 3
    assert Image.open(tmp_path / "cam.png").size == Image.open(some_jpg).size
    js = run("predict.py", some_jpg, "--model", tmp_path / "scratch.onnx", "--breeds", breeds_json,
             "--cam-out", tmp_path / "cam2.png", "--json", capture_output=True, text=True, check=True).stdout
    probs = json.loads(js)["probs"]
    assert len(probs) == 3 and abs(sum(probs) - 1) < 1e-4


def test_predict_preprocess_matches_eval_transform(some_jpg):
    assert np.allclose(predict.preprocess(Image.open(some_jpg))[0], eval_transform()(load_rgb(some_jpg)).numpy(), atol=1e-5)


def test_preprocess_alpha_and_grey(tmp_path):
    rgba = Image.new("RGBA", (30, 20), (255, 0, 0, 100))
    rgba.save(tmp_path / "a.png")
    Image.new("L", (30, 20), 99).save(tmp_path / "g.png")
    for name in ("a.png", "g.png"):
        got = predict.preprocess(Image.open(tmp_path / name))
        assert got.shape == (1, 3, 224, 224)
        assert np.allclose(got[0], eval_transform()(load_rgb(tmp_path / name)).numpy(), atol=1e-5)


def test_preprocess_pa_and_16bit_match_data_load_rgb(tmp_path, monkeypatch):
    rgba = Image.new("RGBA", (30, 20), (255, 0, 0, 255))
    rgba.putpixel((0, 0), (0, 0, 0, 0))
    pa = rgba.convert("PA")  # Pillow cannot save PA, so data.load_rgb gets it through a patched open
    Image.fromarray(np.full((20, 30), 257 * 100, dtype=np.uint16)).save(tmp_path / "g16.png")
    with monkeypatch.context() as m:
        m.setattr(data.Image, "open", lambda f: pa)
        expected_pa = eval_transform()(load_rgb("ignored.png")).numpy()
    assert np.allclose(predict.preprocess(pa)[0], expected_pa, atol=1e-5)
    assert predict.load_rgb(pa).getpixel((0, 0)) == (255, 255, 255)
    got = predict.preprocess(Image.open(tmp_path / "g16.png"))
    assert np.allclose(got[0], eval_transform()(load_rgb(tmp_path / "g16.png")).numpy(), atol=1e-5)
    assert predict.load_rgb(Image.open(tmp_path / "g16.png")).getpixel((3, 3)) == (100, 100, 100)


def test_predict_respects_exif(trained_scratch, tiny_dogs, tmp_path, breeds_json):
    run("export.py", "--run", trained_scratch, "--data", tiny_dogs, "--out", tmp_path, check=True)
    photo = tmp_path / "rot.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 clockwise when displayed
    Image.new("RGB", (80, 40), (200, 100, 50)).save(photo, exif=exif)
    run("predict.py", photo, "--model", tmp_path / "scratch.onnx", "--breeds", breeds_json,
        "--cam-out", tmp_path / "cam.png", check=True, capture_output=True)
    assert Image.open(tmp_path / "cam.png").size == (40, 80)
