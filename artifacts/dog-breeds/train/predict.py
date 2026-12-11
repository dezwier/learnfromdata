"""Classify one photo with the exported ONNX model and save a heatmap of where it looked.

Needs only numpy, Pillow and onnxruntime. preprocess() repeats data.load_rgb and the eval
transform by hand; tests/test_export_predict.py pins it to the PyTorch version.

    python predict.py photo.jpg [--model ../model/finetuned.onnx] [--breeds ../model/breeds.json]
                                [--top 10] [--cam-out photo_cam.png] [--json [--cams]]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
SIZE = 224
ALPHA = 0.45


def load_rgb(img):
    """EXIF orientation applied, then RGB with any transparency composited on white."""
    img = ImageOps.exif_transpose(img)
    if img.mode in ("I", "I;16", "I;16L", "I;16B"):  # 16-bit greyscale: scale to 8 bits (convert would clip)
        img = Image.fromarray(np.clip(np.round(np.asarray(img, dtype=np.float64) / 257), 0, 255).astype(np.uint8))
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        img = Image.alpha_composite(Image.new("RGBA", img.size, (255, 255, 255, 255)), img)
    return img.convert("RGB")


def preprocess(img):
    """PIL image -> float32 [1,3,224,224]: whole photo resized (bilinear, no crop), normalised."""
    img = load_rgb(img).resize((SIZE, SIZE), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return ((x - MEAN) / STD)[None].astype(np.float32)


def run(model_path, img):
    """Return (probs [K], cams [K,7,7]) for one PIL image."""
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    logits, cams = sess.run(["logits", "cams"], {"image": preprocess(img)})[:2]
    z = logits[0].astype(np.float64)
    e = np.exp(z - z.max())
    return (e / e.sum()).astype(np.float32), cams[0]


def jet(t):
    """Jet-like colour map: t in [0,1] (any shape) -> float RGB in [0,1] with a trailing axis of 3."""
    r = np.clip(1.5 - np.abs(4 * t - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * t - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * t - 1), 0, 1)
    return np.stack([r, g, b], axis=-1)


def heatmap(photo, cam):
    """Blend one breed's 7x7 CAM over the (upright RGB) photo; same size as the photo."""
    cam = cam.astype(np.float32)
    span = cam.max() - cam.min()
    cam = (cam - cam.min()) / span if span > 0 else np.zeros_like(cam)
    big = np.asarray(Image.fromarray(cam, mode="F").resize(photo.size, Image.BILINEAR), dtype=np.float32)
    colour = jet(np.clip(big, 0, 1)) * 255
    blended = (1 - ALPHA) * np.asarray(photo, dtype=np.float32) + ALPHA * colour
    return Image.fromarray(np.clip(np.rint(blended), 0, 255).astype(np.uint8))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image")
    p.add_argument("--model", default=str(HERE / "../model/finetuned.onnx"))
    p.add_argument("--breeds", default=str(HERE / "../model/breeds.json"))
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--cam-out", help="heatmap PNG (default: <image>_cam.png next to the photo)")
    p.add_argument("--cam-breed", help="breed to draw the heatmap for (default: the top-1)")
    p.add_argument("--json", action="store_true", help='print {"probs": [...]} and nothing else')
    p.add_argument("--cams", action="store_true", help='with --json: also print "cams", the top-1 breed\'s raw 7x7 CAM (49 floats)')
    args = p.parse_args()

    breeds = json.loads(Path(args.breeds).read_text())
    img = Image.open(args.image)
    photo = load_rgb(img)
    probs, cams = run(args.model, img)
    k = breeds.index(args.cam_breed) if args.cam_breed else int(probs.argmax())
    cam_out = Path(args.cam_out) if args.cam_out else Path(args.image).with_name(Path(args.image).stem + "_cam.png")
    heatmap(photo, cams[k]).save(cam_out)

    if args.json:
        out = {"probs": [float(v) for v in probs]}
        if args.cams:
            out["cams"] = [float(v) for v in cams[int(probs.argmax())].ravel()]
        print(json.dumps(out))
        return
    for rank, i in enumerate(np.argsort(-probs)[:args.top], 1):
        print(f"{rank:<4d}  {breeds[i]}  {100 * probs[i]:.1f}%")
    print(f"heatmap for {breeds[k]} saved to {cam_out}", file=sys.stderr)


if __name__ == "__main__":
    main()
