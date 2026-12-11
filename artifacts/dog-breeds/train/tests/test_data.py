import shutil

import numpy as np
import pytest
from PIL import Image

import data


def test_load_rgb_alpha_and_grey(tmp_path):
    rgba = Image.new("RGBA", (4, 4), (255, 0, 0, 255))
    rgba.putpixel((0, 0), (0, 0, 0, 0))
    rgba.save(tmp_path / "a.png")
    Image.new("L", (4, 4), 100).save(tmp_path / "g.png")
    a = data.load_rgb(tmp_path / "a.png")
    g = data.load_rgb(tmp_path / "g.png")
    assert a.mode == "RGB" and g.mode == "RGB"
    assert a.getpixel((0, 0)) == (255, 255, 255)
    assert a.getpixel((1, 1)) == (255, 0, 0)


def test_load_rgb_exif_rotation(tmp_path):
    img = Image.new("RGB", (40, 20), (10, 20, 30))
    exif = Image.Exif()
    exif[0x0112] = 6
    img.save(tmp_path / "r.jpg", exif=exif)
    assert data.load_rgb(tmp_path / "r.jpg").size == (20, 40)


def test_load_rgb_accepts_file_object(tmp_path):
    Image.new("RGB", (8, 8)).save(tmp_path / "f.png")
    with open(tmp_path / "f.png", "rb") as fh:
        assert data.load_rgb(fh).mode == "RGB"


def test_eval_transform_shape_and_norm():
    t = data.eval_transform()(Image.new("RGB", (300, 100), (255, 255, 255)))
    assert tuple(t.shape) == (3, 224, 224)
    assert abs(t[0, 0, 0].item() - (1 - 0.485) / 0.229) < 1e-5


def test_train_transform_shape():
    t = data.train_transform()(Image.new("RGB", (300, 100), (255, 0, 0)))
    assert tuple(t.shape) == (3, 224, 224)


def test_make_loaders(tiny_dogs):
    train, valid, test, classes = data.make_loaders(tiny_dogs, batch_size=4, workers=0)
    assert classes == ["Akita", "Beagle", "Pug"]
    assert len(train.dataset) == 12 and len(valid.dataset) == 6 and len(test.dataset) == 6
    x, y = next(iter(train))
    assert x.shape[1:] == (3, 224, 224) and y.dtype.is_floating_point is False


@pytest.mark.parametrize("split", ["Valid", "Test"])
def test_make_loaders_rejects_mismatched_breed_folders(tiny_dogs, tmp_path, split):
    copy = tmp_path / "copy"
    shutil.copytree(tiny_dogs, copy)
    (copy / split / "Pug").rename(copy / split / "Poodle")
    with pytest.raises(ValueError) as e:
        data.make_loaders(copy, batch_size=4, workers=0)
    msg = str(e.value)
    assert split in msg and "Pug" in msg and "Poodle" in msg


def pa_image():
    """A PA image (palette + alpha); Pillow cannot save one, so tests hand it over in memory."""
    rgba = Image.new("RGBA", (4, 4), (255, 0, 0, 255))
    rgba.putpixel((0, 0), (0, 0, 0, 0))
    return rgba.convert("PA")


def test_load_rgb_pa_composites_on_white(monkeypatch):
    pa = pa_image()
    assert pa.mode == "PA"
    monkeypatch.setattr(data.Image, "open", lambda f: pa)
    img = data.load_rgb("ignored.png")
    assert img.mode == "RGB"
    assert img.getpixel((0, 0)) == (255, 255, 255)
    assert img.getpixel((1, 1)) == (255, 0, 0)


def test_load_rgb_16bit_grey_is_scaled_not_clipped(tmp_path):
    Image.fromarray(np.full((4, 4), 257 * 100, dtype=np.uint16)).save(tmp_path / "g16.png")
    assert Image.open(tmp_path / "g16.png").mode.startswith("I")
    assert data.load_rgb(tmp_path / "g16.png").getpixel((2, 2)) == (100, 100, 100)
