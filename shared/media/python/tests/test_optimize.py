import gzip
import io
import shutil
import subprocess

import pytest
from lfd_media import MediaConfig, MediaStore
from lfd_media.optimize import image_webp, mp4_name, standard_image, thumbnail_webp, video_mp4, webp_name
from PIL import Image

from test_media import BUCKET, FakeS3


def _picture(fmt, size=(3000, 2000), mode="RGB"):
    import pillow_heif

    pillow_heif.register_heif_opener()
    out = io.BytesIO()
    Image.new(mode, size, (200, 80, 40, 128)[: len(mode)]).save(out, fmt)
    return out.getvalue()


def _size(data):
    with Image.open(io.BytesIO(data)) as image:
        return image.format, image.size, image.mode


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "HEIF", "WEBP"])
def test_images_become_webp_up_to_2048(fmt):
    assert _size(image_webp(_picture(fmt))) == ("WEBP", (2048, 1365), "RGB")


def test_small_images_keep_their_size_and_transparency():
    assert _size(image_webp(_picture("PNG", (768, 1024), "RGBA"))) == ("WEBP", (768, 1024), "RGBA")


def test_exif_orientation_applied():
    out = io.BytesIO()
    exif = Image.Exif()
    exif[0x0112] = 6  # rotated 90°: stored landscape, shown portrait
    Image.new("RGB", (400, 300)).save(out, "JPEG", exif=exif)
    assert _size(image_webp(out.getvalue()))[1] == (300, 400)


def test_thumbnails():
    picture = _picture("PNG", (1024, 768))
    assert _size(thumbnail_webp(picture))[1] == (512, 384)
    assert _size(thumbnail_webp(picture, square=True))[1] == (512, 512)
    assert _size(thumbnail_webp(_picture("PNG", (300, 200)), square=True))[1] == (200, 200)


def test_standard_image_names():
    assert standard_image("a/b.HEIC", _picture("HEIF", (10, 10)))[0] == "a/b.webp"
    assert standard_image("a.gif", b"GIF89a") == ("a.gif", b"GIF89a")
    assert standard_image("a.jpg", b"broken") == ("a.jpg", b"broken")
    assert webp_name("Original/T rex.png") == "Original/T rex.webp"
    assert mp4_name("uploads/x.mov") == "uploads/x.mp4"


def test_text_files_gzipped_in_bucket_only(tmp_path):
    s3 = FakeS3()
    store = MediaStore(BUCKET, client=s3)
    gpx = b"<gpx>" + b"<trkpt lat='1' lon='2'/>" * 1000 + b"</gpx>"
    store.put("gpx/1.gpx", gpx)
    assert s3.puts[-1][3]["ContentEncoding"] == "gzip"
    assert gzip.decompress(s3.objects["gpx/1.gpx"]) == gpx and len(s3.objects["gpx/1.gpx"]) < len(gpx) / 5
    assert store.get("gpx/1.gpx") == gpx
    store.put("img/1.webp", b"w")
    assert "ContentEncoding" not in s3.puts[-1][3] and store.get("img/1.webp") == b"w"
    local = MediaStore(MediaConfig(local_dir=str(tmp_path)))
    local.put("gpx/1.gpx", gpx)
    assert (tmp_path / "gpx/1.gpx").read_bytes() == gpx


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_video_720p_mp4(tmp_path):
    src = tmp_path / "in.mov"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=1080x1920:rate=60:duration=1",
         "-f", "lavfi", "-i", "sine=duration=1", "-shortest", "-c:v", "libx264", str(src)],
        check=True,
    )
    out = tmp_path / "out.mp4"
    out.write_bytes(video_mp4(src.read_bytes()))
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,width,height",
         "-of", "csv=p=0", str(out)],
        capture_output=True, text=True, check=True,
    )
    assert probe.stdout.strip() == "h264,720,1280"
