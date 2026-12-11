"""Export a trained run to ONNX, check it against PyTorch, and keep the smallest copy that stays accurate.

Writes OUT/<model>.onnx (fp32, fp16 or int8 weights) and OUT/<model>.export.json.
"""
import argparse
import json
import shutil
import sys
import tempfile
import warnings
from itertools import islice
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from data import make_loaders
from model import CamExport, ScratchCNN, ScratchExport, build_finetuned

TOLERANCE = 0.01  # a smaller variant may lose at most this much Test top-1
PARITY_IMAGES = 4
PARITY_MAX_DIFF = 1e-3
OPSET = 17


def load_run(run_dir):
    ckpt = torch.load(Path(run_dir) / "best.pt", map_location="cpu")
    K = len(ckpt["classes"])
    net = ScratchCNN(K) if ckpt["model"] == "scratch" else build_finetuned(K, pretrained=False)
    net.load_state_dict(ckpt["state_dict"])
    wrapper = (ScratchExport if ckpt["model"] == "scratch" else CamExport)(net).eval()
    return ckpt["model"], wrapper


def export_fp32(wrapper, name, path):
    outputs = ["logits", "cams"] + ([f"block{i}" for i in range(1, 6)] if name == "scratch" else [])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # legacy exporter; dynamo=False is deliberate
        torch.onnx.export(wrapper, torch.zeros(1, 3, 224, 224), str(path), input_names=["image"],
                          output_names=outputs, opset_version=OPSET, dynamo=False)


def session(path):
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def test_top1(path, loader):
    """Test top-1 of one ONNX file, run through onnxruntime one photo at a time."""
    sess, hits, seen = session(path), 0, 0
    for x, y in loader:
        logits = sess.run(["logits"], {"image": x.numpy()})[0]
        hits += int(logits.argmax(1)[0] == y[0].item())
        seen += 1
    return hits / seen


def make_fp16(src, dst):
    from onnxconverter_common.float16 import DEFAULT_OP_BLOCK_LIST, convert_float_to_float16
    # ReduceMean stays fp32: with keep_io_types the converter otherwise leaves it with a type mismatch.
    block = list(DEFAULT_OP_BLOCK_LIST) + ["ReduceMean"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # tiny weights "truncated to 1e-07"
        model = convert_float_to_float16(onnx.load(str(src)), keep_io_types=True, op_block_list=block)
    onnx.save(model, str(dst))


def make_int8(src, dst):
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.shape_inference import quant_pre_process
    source = src
    try:
        quant_pre_process(str(src), str(dst.with_suffix(".pre.onnx")))
        source = dst.with_suffix(".pre.onnx")
    except Exception as e:  # optional step
        print(f"int8: quant_pre_process skipped ({type(e).__name__}: {e})")
    quantize_dynamic(str(source), str(dst), weight_type=QuantType.QUInt8)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, help="run folder holding best.pt")
    p.add_argument("--data", required=True, help="folder with Train/, Valid/, Test/")
    p.add_argument("--out", required=True, help="folder for <model>.onnx and <model>.export.json")
    args = p.parse_args()

    name, wrapper = load_run(args.run)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _, valid, test, _ = make_loaders(args.data, 1, 0)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        fp32 = tmp / "fp32.onnx"
        export_fp32(wrapper, name, fp32)

        sess, worst = session(fp32), 0.0
        for x, _ in islice(valid, PARITY_IMAGES):
            with torch.no_grad():
                expected = wrapper(x)[0].numpy()
            got = sess.run(["logits"], {"image": x.numpy()})[0]
            worst = max(worst, float(np.abs(got - expected).max()))
        print(f"parity: max abs diff on logits {worst:.2e} over {PARITY_IMAGES} Valid images")
        if worst >= PARITY_MAX_DIFF:
            sys.exit(f"export failed: onnxruntime differs from PyTorch by {worst:.2e} (limit {PARITY_MAX_DIFF})")

        base = test_top1(fp32, test)
        candidates = {"fp32": (fp32, base)}
        for variant, make in [("fp16", make_fp16), ("int8", make_int8)]:
            path = tmp / f"{variant}.onnx"
            try:
                make(fp32, path)
                acc = test_top1(path, test)
            except Exception as e:
                print(f"{variant}: skipped ({type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''})")
                continue
            candidates[variant] = (path, acc)
        for variant, (path, acc) in candidates.items():
            print(f"{variant}: {path.stat().st_size / 1e6:.2f} MB, Test top-1 {acc:.4f}")

        ok = {v: c for v, c in candidates.items() if v == "fp32" or c[1] >= base - TOLERANCE}
        best = min(ok, key=lambda v: ok[v][0].stat().st_size)
        path, acc = ok[best]
        shutil.copyfile(path, out / f"{name}.onnx")
        meta = dict(variant=best, bytes=path.stat().st_size, test_top1=acc)
        (out / f"{name}.export.json").write_text(json.dumps(meta, indent=1))
        print(f"kept {best}: {meta['bytes'] / 1e6:.2f} MB, Test top-1 {acc:.4f}")


if __name__ == "__main__":
    main()
