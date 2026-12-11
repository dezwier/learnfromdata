"""Collect everything the Dog Breeds page needs into one folder.

Writes OUT/breeds.json, OUT/metrics.json, OUT/{finetuned,scratch}.onnx and OUT/samples/NNN.jpg
(the first Test photo of each breed, upright, long side 300).

    python package.py --data ROOT --runs RUNS --onnx ONNX --out OUT [--placeholder]

RUNS holds <model>/history.json per model; ONNX holds <model>.onnx and <model>.export.json (export.py).
--placeholder marks metrics.json as made-up numbers from a smoke run.
"""
import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from data import load_rgb

MODELS = ["finetuned", "scratch"]
SPLITS = ["Train", "Valid", "Test"]
SAMPLE_SIDE = 300
SAMPLE_QUALITY = 82
PHOTOS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}


def photos(folder):
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in PHOTOS)


def write_sample(src, dst):
    img = load_rgb(src)
    scale = SAMPLE_SIDE / max(img.size)
    size = tuple(max(1, round(s * scale)) for s in img.size)
    img.resize(size).save(dst, "JPEG", quality=SAMPLE_QUALITY)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="folder with Train/, Valid/, Test/")
    p.add_argument("--runs", required=True, help="folder with finetuned/history.json and scratch/history.json")
    p.add_argument("--onnx", required=True, help="folder with <model>.onnx and <model>.export.json")
    p.add_argument("--out", required=True)
    p.add_argument("--placeholder", action="store_true", help='add "placeholder": true to metrics.json')
    args = p.parse_args()
    data, runs, onnx, out = Path(args.data), Path(args.runs), Path(args.onnx), Path(args.out)

    breeds = sorted(d.name for d in (data / "Train").iterdir() if d.is_dir())
    dataset = {s.lower(): [len(photos(data / s / b)) for b in breeds] for s in SPLITS}

    metrics = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    if args.placeholder:
        metrics["placeholder"] = True
    metrics["dataset"] = dataset
    metrics["models"] = {}
    for name in MODELS:
        history = json.loads((runs / name / "history.json").read_text())
        if history["classes"] != breeds:
            raise SystemExit(f"{name}: run was trained on different breeds than {data}")
        export = json.loads((onnx / f"{name}.export.json").read_text())
        entry = {k: v for k, v in history.items() if k != "classes"}
        entry["onnx_bytes"] = (onnx / f"{name}.onnx").stat().st_size
        entry["variant"] = export["variant"]
        # The file the page actually ships: its size and its own Test top-1 (fp32 accuracy is entry["test_top1"]).
        entry["shipped"] = {k: export[k] for k in ("variant", "bytes", "test_top1")}
        metrics["models"][name] = entry

    (out / "samples").mkdir(parents=True, exist_ok=True)
    (out / "breeds.json").write_text(json.dumps(breeds))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    for name in MODELS:
        shutil.copyfile(onnx / f"{name}.onnx", out / f"{name}.onnx")
    for i, breed in enumerate(breeds):
        write_sample(photos(data / "Test" / breed)[0], out / "samples" / f"{i:03d}.jpg")
    print(f"packaged {len(breeds)} breeds into {out}")


if __name__ == "__main__":
    main()
