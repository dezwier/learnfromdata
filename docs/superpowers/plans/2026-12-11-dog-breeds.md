# Dog Breeds Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A new learnfromdata.ai artifact, `dog-breeds`. It classifies a dog photo into the top 10 of 120 breeds in the browser, overlays a class-activation heatmap, and explains how its two conv nets (a fine-tuned EfficientNet-B0 and a from-scratch CNN) were trained, with reproducible code.

**Architecture:**
- **Training:** PyTorch scripts in `artifacts/dog-breeds/train/`, run by the maker in Colab on the Drive Stanford Dogs splits. They export two ONNX models whose outputs include the CAMs, plus `metrics.json`, `breeds.json` and sample photos, into `artifacts/dog-breeds/model/`.
- **Page:** a static `artifacts/dog-breeds/index.html` runs the models with ONNX Runtime Web.
- **URL proxy:** pasted URLs go through a new SSRF-safe `GET /api/image-proxy` on `private-platform`, reached through the website's nginx.

**Tech Stack:** Python 3.12, PyTorch + torchvision, onnx, onnxruntime (+ quantization), Pillow, FastAPI + urllib3 (proxy), vanilla JS + ONNX Runtime Web (wasm, jsDelivr), Node `node:test` + Playwright for page tests, Astro site wiring.

**Spec:** `docs/superpowers/specs/2026-12-11-dog-breeds-design.md`

## Global Constraints

- **Classes:** 120 breeds, ordered as the sorted folder names of `Train/`. That order is the model's class index everywhere (`breeds.json`).
- **Eval preprocessing, identical everywhere** (`data.py`, `predict.py`, page):
  - EXIF orientation applied, then convert to RGB (alpha composited on white).
  - Resize the whole photo to **224×224** with bilinear filtering. No crop.
  - Scale to [0,1], normalise with mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`.
  - Layout NCHW float32.
- **ONNX I/O:**
  - Input `image` `[1,3,224,224]` float32.
  - Outputs `logits` `[1,120]` and `cams` `[1,120,7,7]` (each breed's linear weights applied to the last feature map, no bias).
  - `scratch.onnx` also outputs `block1..block5`: the first 8 channels after each block's pool, shapes `[1,8,112,112]`, `[1,8,56,56]`, `[1,8,28,28]`, `[1,8,14,14]`, `[1,8,7,7]`.
  - Opset 17.
- **Uploads never leave the browser.** Only URL photos pass through the proxy, and the proxy stores nothing and logs only the target host.
- **Proxy limits:**
  - Schemes `http`/`https`, default ports only.
  - Private, loopback, link-local, multicast and reserved IPs refused; the connection goes to the checked IP; at most 3 redirects, each checked.
  - Timeout 10 s, body cap 8 MB.
  - The body must decode with Pillow as JPEG, PNG, WebP or GIF; returned as JPEG, long side at most 1024 px.
  - 20 requests a minute per client.
- **"Not sure" note** when the top probability is under 0.30.
- **The page stays unlisted until the real models are committed.** `dog-breeds` is added to `ARTIFACTS` (`sync-artifacts.mjs`) and to `artifacts.ts` only in Task 10.
- **Model files** go into git, each aimed under about 12 MB. Ship the fp16 or int8 copy if Test top-1 stays within 1 point of fp32, otherwise fp32.
- **Credit line on the page, verbatim:** "Photos: Stanford Dogs dataset (Khosla et al., 2011), from ImageNet, for non-commercial research and education."
- **ImageNet-overlap note** shown wherever the fine-tuned accuracy appears.
- **Commits** go straight to `main` (`git push origin main`), ending with the session's Co-Authored-By and Claude-Session lines.
- **Training tests** (`artifacts/dog-breeds/train/tests/`) run locally with CPU torch and are not added to CI (torch is too heavy for it). Proxy tests run in CI through the existing `private/platform` job.

## Review Focus

1. **A phone photo with EXIF rotation** is shown and classified upright, in `predict.py` and on the page. Tests: Task 3 `test_predict_respects_exif`, Task 7 `exif photo is upright`.
2. **A file the browser can't decode** (HEIC, a PDF, a renamed text file) gives a readable "Couldn't read that image" message, not a stuck spinner. Test: Task 7 `undecodable file shows error`.
3. **A transparent PNG or a greyscale photo** is converted to RGB with alpha on white, so it classifies instead of failing on 1 or 4 channels. Tests: Task 1 `test_load_rgb_alpha_and_grey`, Task 6 `rgba and grey become 3 channels`.
4. **Very wide or tall photos** keep the heatmap aligned with the photo as displayed: the overlay canvas covers exactly the image box. Test: Task 7 `overlay matches image box for panorama`.
5. **A second photo arriving, or the model switching, while one is still running** shows only the latest photo's result. Test: Task 7 `latest input wins`.

---

## File Structure

```
artifacts/dog-breeds/
  index.html            page: markup, styles, sections (Classify, Training, Architecture, Code)
  dogs-core.js          pure functions: preprocess, softmax, topK, camToHeat, colour map (no DOM, no ORT)
  dogs-page.js          UI: inputs, ORT sessions, rendering, charts, feature maps, code tabs
  model/                breeds.json, metrics.json, finetuned.onnx, scratch.onnx, samples/000.jpg..119.jpg
  train/
    requirements.txt    torch, torchvision, onnx, onnxruntime, pillow, numpy, pytest
    data.py             load_rgb, eval_transform, train_transform, make_loaders
    model.py            ScratchCNN, build_finetuned, CamExport, ScratchExport
    train.py            CLI: training loop, history, best checkpoint, test evaluation
    export.py           CLI: ONNX export, PyTorch parity check, smaller copy if it passes
    predict.py          CLI: top-10 + heatmap PNG with onnxruntime only
    package.py          CLI: breeds.json, metrics.json, samples/ into an output folder
    train_dogs.ipynb    Colab: mount Drive, copy data, run the four CLIs, write Dogs/export/
    tests/conftest.py   tiny synthetic ImageFolder dataset fixture
    tests/test_*.py
  tests/
    core.test.mjs       node:test for dogs-core.js
    page.test.mjs       Playwright for the page (served by a static server, proxy mocked)
    parity.test.mjs     browser vs predict.py on identical 224×224 PNGs
private/platform/app/image_proxy.py   fetch_image(), ProxyError
private/platform/app/main.py          GET /api/image-proxy route
private/platform/tests/test_image_proxy.py
website/nginx.conf, website/scripts/sync-artifacts.mjs, website/src/lib/artifacts.ts,
website/Dockerfile, README.md, website/public/work/artifacts/dog-breeds-{light,dark}.jpg
```

---

### Task 1: Data and models

**Files:**
- Create: `artifacts/dog-breeds/train/requirements.txt`, `data.py`, `model.py`, `tests/conftest.py`, `tests/test_model.py`, `tests/test_data.py`

**Interfaces:**
- Produces:
  - `data.load_rgb(path_or_file) -> PIL.Image` (EXIF transposed, RGB, alpha on white)
  - `data.eval_transform() -> Callable[[PIL.Image], Tensor[3,224,224]]`
  - `data.train_transform() -> Callable`: RandomResizedCrop(224, scale=(0.6,1)), horizontal flip, ColorJitter(0.2,0.2,0.2), normalise
  - `data.make_loaders(root: Path, batch_size: int, workers: int) -> (train, valid, test, classes: list[str])`: `ImageFolder(root/"Train"|"Valid"|"Test", loader=load_rgb)`
  - `model.ScratchCNN(num_classes=120)`: `.features` (5 blocks), `.blocks` (list of the 5), `.head` = Linear(512,120); dropout 0.3 before the head
  - `model.build_finetuned(num_classes=120, pretrained=True) -> nn.Module` (efficientnet_b0, classifier = Dropout(0.2) + Linear(1280,120))
  - `model.CamExport(net)`: forward returns `(logits, cams)`
  - `model.ScratchExport(net)`: forward returns `(logits, cams, b1..b5)`, each block sliced `[:, :8]`
- Fixture `tiny_dogs(tmp_path) -> Path`: `Train/Valid/Test`, 3 breed folders each (`Akita`, `Beagle`, `Pug`), 4/2/2 random 64×48 JPEGs per breed

- [ ] **Step 1: Write failing tests**

```python
# test_model.py
def test_scratch_shapes():
    net = ScratchCNN(120).eval()
    logits, cams, *blocks = ScratchExport(net)(torch.randn(1,3,224,224))
    assert logits.shape == (1,120) and cams.shape == (1,120,7,7)
    assert [tuple(b.shape) for b in blocks] == [(1,8,112,112),(1,8,56,56),(1,8,28,28),(1,8,14,14),(1,8,7,7)]

@pytest.mark.parametrize("make", [lambda: ScratchCNN(120), lambda: build_finetuned(120, pretrained=False)])
def test_cam_mean_plus_bias_is_logit(make):
    net = make().eval(); logits, cams = CamExport(net)(torch.randn(2,3,224,224))
    bias = net.head.bias if hasattr(net, "head") else net.classifier[1].bias
    assert torch.allclose(cams.mean((2,3)) + bias, logits, atol=1e-4)

# test_data.py
def test_load_rgb_alpha_and_grey(tmp_path): ...  # RGBA (transparent pixel -> (255,255,255)) and "L" image both -> mode "RGB"
def test_load_rgb_exif_rotation(tmp_path): ...   # 40x20 JPEG with EXIF Orientation=6 -> size (20,40)
def test_eval_transform_shape_and_norm(): ...    # all-white 300x100 image -> shape (3,224,224), channel 0 value == (1-0.485)/0.229
def test_make_loaders(tiny_dogs): ...            # classes == ["Akita","Beagle","Pug"]; len(train.dataset) == 12
```

- [ ] **Step 2:** `cd artifacts/dog-breeds/train && pip install -r requirements.txt && pytest tests -q`. Expected: FAIL (import errors).
- [ ] **Step 3: Implement `data.py` and `model.py`** with the interfaces above. ScratchCNN block i is (Conv3×3 → BN → ReLU) ×2 → MaxPool2, channels 32/64/128/256/512, then global average pooling → dropout → head. `CamExport` gets the last feature map (`net.features(x)`) and computes `cams = einsum("kc,nchw->nkhw", W, f)` and `logits = cams.mean((2,3)) + b`, so logits and cams come from the same weights.
- [ ] **Step 4:** `pytest tests -q`. Expected: PASS.
- [ ] **Step 5:** Commit: `Dog Breeds: data loading and the two conv nets with CAM export`.

### Task 2: Training CLI

**Files:**
- Create: `artifacts/dog-breeds/train/train.py`, `tests/test_train.py`

**Interfaces:**
- Consumes: Task 1.
- Produces: `python train.py --data ROOT --model {scratch,finetuned} --out RUN_DIR [--epochs N] [--frozen-epochs N] [--batch 64] [--workers 4] [--limit-batches N] [--seed 0]`, writing:
  - `RUN_DIR/best.pt`: `{"state_dict", "classes", "model"}`
  - `RUN_DIR/history.json`:
    ```
    {"model", "classes", "epochs": [{"epoch", "train_loss", "train_acc", "valid_loss", "valid_acc", "lr"}],
     "test_top1", "test_top5", "per_breed_acc": [float]*K,
     "confusions": [{"true": i, "pred": j, "count": n}] (top 20, i != j, count desc),
     "params", "train_seconds", "device"}
    ```
- Defaults:
  - **scratch:** 60 epochs, AdamW lr 2e-3, weight decay 0.05.
  - **finetuned:** 3 frozen epochs (backbone frozen, head lr 1e-3), then 12 epochs unfrozen (head 3e-4, backbone 1e-4).
  - **Both:** label smoothing 0.1, OneCycleLR per phase, AMP when CUDA is available. Best Valid accuracy is kept and Test is scored once with it.

- [ ] **Step 1: Write failing test**

```python
@pytest.mark.parametrize("name", ["scratch", "finetuned"])
def test_train_smoke(tiny_dogs, tmp_path, name, monkeypatch):
    # finetuned without downloading weights in tests
    monkeypatch.setenv("DOGS_NO_PRETRAINED", "1")
    run([sys.executable, "train.py", "--data", tiny_dogs, "--model", name, "--out", tmp_path/name,
         "--epochs", "1", "--frozen-epochs", "1", "--batch", "4", "--workers", "0"], check=True, cwd=TRAIN_DIR)
    h = json.loads((tmp_path/name/"history.json").read_text())
    assert h["classes"] == ["Akita","Beagle","Pug"] and len(h["per_breed_acc"]) == 3
    assert 0 <= h["test_top1"] <= h["test_top5"] <= 1 and h["epochs"][-1]["valid_acc"] >= 0
    assert (tmp_path/name/"best.pt").exists()
```

- [ ] **Step 2:** `pytest tests/test_train.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement `train.py`.** `DOGS_NO_PRETRAINED=1` makes `build_finetuned(pretrained=False)`. With `--frozen-epochs 1 --epochs 1`, finetuned runs 1 frozen and 1 unfrozen epoch. Seeds are set for `random`, `numpy` and `torch`.
- [ ] **Step 4:** `pytest tests/test_train.py -q`. Expected: PASS.
- [ ] **Step 5:** Commit: `Dog Breeds: training CLI with history and test scores`.

### Task 3: Export and predict

**Files:**
- Create: `artifacts/dog-breeds/train/export.py`, `predict.py`, `tests/test_export_predict.py`

**Interfaces:**
- Consumes: `best.pt` (Task 2), `CamExport` and `ScratchExport` (Task 1).
- Produces:
  - `python export.py --run RUN_DIR --data ROOT --out OUT_DIR`. It writes `OUT_DIR/<model>.onnx` (input and output names as in Global Constraints) and checks onnxruntime against PyTorch on 4 Valid images (max abs diff on logits < 1e-3, else exit 1).
    - It then tries fp16 (`onnxconverter_common.float16.convert_float_to_float16`, keep_io_types=True) and int8 (`onnxruntime.quantization.quantize_dynamic`, weights only). It keeps the smallest one whose Test top-1 is within 0.01 of fp32's.
    - It writes `OUT_DIR/<model>.export.json` `{"variant", "bytes", "test_top1"}`.
  - `python predict.py IMAGE [--model PATH] [--breeds PATH] [--top 10] [--cam-out PATH] [--json]` prints `rank  breed  percent` lines (with `--json`: `{"probs": [K floats]}` instead). It saves a heatmap overlay PNG the size of the photo (jet-like colour map, alpha 0.45).
    - Defaults: `../model/finetuned.onnx` and `../model/breeds.json`.
    - Importable: `predict.preprocess(img) -> np.ndarray[1,3,224,224]` and `predict.run(model_path, img) -> (probs[K], cams[K,7,7])`.

- [ ] **Step 1: Write failing tests.** Add the fixtures `trained_scratch` (a Task 2 scratch run, 1 epoch, on `tiny_dogs`), `some_jpg` and `breeds_json` to `conftest.py`; Task 4 adds `tiny_runs` (both models trained and exported).

```python
def test_export_and_predict(trained_scratch, tiny_dogs, tmp_path):   # fixture: Task 2 run with 1 epoch
    run([..., "export.py", "--run", trained_scratch, "--data", tiny_dogs, "--out", tmp_path], check=True)
    sess = ort.InferenceSession(str(tmp_path/"scratch.onnx"))
    assert [o.name for o in sess.get_outputs()] == ["logits","cams","block1","block2","block3","block4","block5"]
    meta = json.loads((tmp_path/"scratch.export.json").read_text()); assert meta["variant"] in {"fp32","fp16","int8"}
    out = run([..., "predict.py", some_jpg, "--model", tmp_path/"scratch.onnx", "--breeds", breeds_json,
               "--top", "3", "--cam-out", tmp_path/"cam.png"], capture_output=True, text=True, check=True).stdout
    assert len(out.strip().splitlines()) == 3 and Image.open(tmp_path/"cam.png").size == Image.open(some_jpg).size

def test_predict_preprocess_matches_eval_transform(some_jpg):
    assert np.allclose(predict.preprocess(Image.open(some_jpg))[0], eval_transform()(load_rgb(some_jpg)).numpy(), atol=1e-5)

def test_predict_respects_exif(tmp_path): ...  # EXIF Orientation=6 photo -> cam PNG size is the rotated size
```

- [ ] **Step 2:** `pytest tests/test_export_predict.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement `export.py` and `predict.py`.** `predict.py` imports only numpy, Pillow and onnxruntime, and repeats `load_rgb` and the eval transform in numpy (the test above pins the parity). Add `onnxconverter-common` to requirements.
- [ ] **Step 4:** `pytest tests -q`. Expected: PASS.
- [ ] **Step 5:** Commit: `Dog Breeds: ONNX export with parity check, and predict.py`.

### Task 4: Packaging, Colab notebook and placeholder model files

**Files:**
- Create: `artifacts/dog-breeds/train/package.py`, `train_dogs.ipynb`, `tests/test_package.py`, `artifacts/dog-breeds/model/*` (placeholders)

**Interfaces:**
- Consumes: the `history.json` files (Task 2) and `*.onnx` plus `*.export.json` (Task 3).
- Produces:
  - `python package.py --data ROOT --runs RUNS_DIR --onnx ONNX_DIR --out OUT_DIR`, writing:
    - `OUT_DIR/breeds.json`: list of K names.
    - `OUT_DIR/metrics.json`:
      ```
      {"generated", "dataset": {"train": [K ints], "valid": [...], "test": [...]},
       "models": {"finetuned": {...history fields minus classes..., "onnx_bytes", "variant"}, "scratch": {...}}}
      ```
    - `OUT_DIR/{finetuned,scratch}.onnx` copied.
    - `OUT_DIR/samples/NNN.jpg`: for breed index NNN, the first Test photo by sorted filename, EXIF-transposed, long side 300, JPEG quality 82.
  - `train_dogs.ipynb`: cells, each with a one-line markdown heading:
    1. Settings: `DOGS = "/content/drive/MyDrive/Projects/Databases/Dogs"`.
    2. Mount Drive.
    3. `git clone --depth 1 https://github.com/dezwier/learnfromdata` and `pip install -r requirements.txt`.
    4. Copy `Train`, `Valid` and `Test` to `/content/dogs` (tar on the fly, skipping it when already there).
    5. Train scratch.
    6. Train finetuned.
    7. Export both.
    8. Package into `/content/export`.
    9. Copy to `DOGS + "/export"`.
    10. Quick check: `predict.py` on one sample.

    The GPU runtime is required, and the notebook asserts `torch.cuda.is_available()`.

- [ ] **Step 1: Write failing test.** `test_package(tiny_runs, tiny_dogs, tmp_path)` checks:
  - `breeds.json == ["Akita","Beagle","Pug"]`;
  - `metrics["dataset"]["train"] == [4,4,4]`;
  - `set(metrics["models"]) == {"finetuned","scratch"}`, with `onnx_bytes > 0`;
  - samples `000.jpg..002.jpg` exist, each with long side 300.
- [ ] **Step 2:** `pytest tests/test_package.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement `package.py`** and write the notebook. Validate it with `python -c "import json,nbformat; nbformat.validate(nbformat.read('train_dogs.ipynb', 4))"`.
- [ ] **Step 4:** `pytest tests -q`. Expected: PASS.
- [ ] **Step 5: Placeholder model files.** Generate a synthetic dataset with the **real 120 breed names**, taken from the Drive `Train` folder names (list them with the Drive connector's `search_files`, `parentId = '1F1r1y_sPYnLhCbWsQMWmHGgrSdRnJgvG'`), with 3 random photos each. Run train (1 epoch, `--limit-batches 5`), export and package into `artifacts/dog-breeds/model/`. Mark it as a placeholder: add `"placeholder": true` to `metrics.json` (package flag `--placeholder`). Check that `du -sh artifacts/dog-breeds/model` is under 25 MB.
- [ ] **Step 6:** Commit: `Dog Breeds: packaging, Colab notebook, placeholder model files`.

### Task 5: Image proxy on private-platform

**Files:**
- Create: `private/platform/app/image_proxy.py`, `private/platform/tests/test_image_proxy.py`
- Modify: `private/platform/app/main.py` (route), `private/platform/requirements.txt` (`pillow>=10`, `urllib3>=2`), `website/nginx.conf` (location `= /api/image-proxy`, after `/api/feedback`)

**Interfaces:**
- Produces:
  - `image_proxy.fetch_image(url: str, *, resolve=socket.getaddrinfo, opener=None) -> bytes` returns JPEG bytes. It raises `ProxyError(message: str, status: int)`. `opener(ip, port, scheme, host, path) -> response` (`.status`, `.headers`, `.read(n)`) is injectable for tests; by default it is urllib3 `HTTPSConnectionPool(ip, port, server_hostname=host, assert_hostname=host)` / `HTTPConnectionPool`, with header `Host: host`, no cookies, redirect=False and a 10 s timeout.
  - Route `GET /api/image-proxy?url=…`:
    - success: `200 image/jpeg`, `Cache-Control: no-store`;
    - errors: `{"error": message}` with the ProxyError status (400 bad URL, 403 refused address, 413 too big, 415 not an image, 429 rate limited, 502 site unreachable).
    - Rate limiting uses `lfd_feedback.RateLimit(limit=20, window=60)`, keyed on the first `X-Forwarded-For` address.
- Error messages (copy):
  - 400 "That doesn't look like a web address."
  - 403 "That address can't be fetched."
  - 413 "That image is too big (over 8 MB)."
  - 415 "That link isn't an image."
  - 429 "Too many links at once, try again in a minute."
  - 502 "Couldn't reach that site."

- [ ] **Step 1: Write failing tests** (fake resolver and opener, no network):

```python
@pytest.mark.parametrize("url", ["ftp://x.com/a.jpg", "file:///etc/passwd", "http://x.com:8080/a.jpg", "not a url", "data:image/png;base64,AA"])
def test_refuses_bad_urls(url): with pytest.raises(ProxyError) as e: fetch_image(url, resolve=public, opener=never); assert e.value.status == 400

@pytest.mark.parametrize("ip", ["127.0.0.1", "10.0.0.5", "169.254.169.254", "192.168.1.1", "::1", "fd12::10", "224.0.0.1", "0.0.0.0"])
def test_refuses_private_addresses(ip): ...  # resolve returns ip -> status 403, opener never called

def test_redirect_to_private_is_refused(): ...      # 302 Location http://internal/ resolving to 10.0.0.1 -> 403
def test_more_than_three_redirects(): ...           # -> 502
def test_too_big(): ...                              # body 8*1024*1024+1 bytes -> 413
def test_html_is_not_an_image(): ...                 # b"<html>" -> 415
def test_good_png_becomes_jpeg(): ...                # 2000x1000 RGBA PNG -> JPEG, size (1024,512)
def test_route_rate_limit(client): ...               # 21st request from one X-Forwarded-For within 60 s -> 429
def test_route_error_json(client, monkeypatch): ...  # fetch_image raises ProxyError("Couldn't reach that site.", 502) -> 502 {"error": ...}
```

- [ ] **Step 2:** `sh scripts/test_python_package.sh private/platform`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement `image_proxy.py`** and the route in `main.py`.
  - Refuse an IP when `ipaddress.ip_address(ip)` is `is_private`, `is_loopback`, `is_link_local`, `is_multicast`, `is_reserved` or `is_unspecified`, or is IPv4-mapped to one of those. Every resolved address must pass, and the first is used.
  - Read with `response.read(8*1024*1024 + 1)`.
  - Decode with `Image.open`, check `format in {"JPEG","PNG","WEBP","GIF"}`, take the first frame, apply `exif_transpose`, convert to RGB on white, `thumbnail((1024,1024))`, save JPEG quality 88.
  - Log only `host` and the status.
- [ ] **Step 4:** nginx `location = /api/image-proxy`, the same as `/api/feedback` except:
  - `limit_except GET { deny all; }`;
  - `rewrite ^ /api/image-proxy break;` (args kept);
  - no `client_max_body_size`;
  - `proxy_read_timeout 25s`;
  - `add_header Cache-Control "no-store" always;`.

  Run `docker run --rm -v $PWD/website/nginx.conf:/etc/nginx/conf.d/default.conf nginx:alpine nginx -t` if Docker is available. Otherwise check that the braces balance and the placeholders match the ones `start.sh` substitutes.
- [ ] **Step 5:** `sh scripts/test_python_package.sh private/platform` and `pipx run "ruff==0.16.9" check --config shared/ci/ruff.toml private/platform`. Expected: all pass.
- [ ] **Step 6:** Commit: `Dog Breeds: image proxy for pasted URLs (private-platform, /api/image-proxy)`.

### Task 6: Page core functions

**Files:**
- Create: `artifacts/dog-breeds/dogs-core.js`, `artifacts/dog-breeds/tests/core.test.mjs`

**Interfaces:**
- Produces (ES module; no DOM and no ORT inside):
  - `MEAN`, `STD`, `SIZE = 224`, `UNSURE = 0.30`
  - `toTensor(rgba: Uint8ClampedArray /*224*224*4*/) -> Float32Array /*3*224*224 NCHW, normalised; alpha composited on white*/`
  - `softmax(logits: Float32Array) -> Float32Array`
  - `topK(probs, k=10) -> [{index, p}]` (descending)
  - `camFor(cams: Float32Array, index: number, h=7, w=7) -> Float32Array /*h*w, min-max normalised to [0,1]*/`
  - `colormap(v: number) -> [r,g,b]`: a perceptual map (inferno-like) from 0 to 1
  - `isUnsure(top: [{p}]) -> boolean`
- The browser draws the photo on a 224×224 canvas and reads `getImageData`. That is the browser's bilinear resize, so it is not bit-identical to Pillow; Task 9 sets the tolerance.

- [ ] **Step 1: Write failing tests** (`node --test artifacts/dog-breeds/tests/core.test.mjs`):
  - white RGBA → channel 0 value `(1-0.485)/0.229`, length 150528;
  - **rgba and grey become 3 channels:** a transparent pixel equals white, and a grey pixel gives three channels each normalised by its own mean and std;
  - `softmax` sums to 1 within 1e-6;
  - `topK([.1,.5,.4],2)` gives indices `[1,2]`;
  - `camFor` output min 0, max 1 (a constant map gives all zeros, not NaN);
  - `colormap(0)` is darker than `colormap(1)`;
  - `isUnsure([{p:.29}])` is true, `isUnsure([{p:.30}])` is false.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3: Implement `dogs-core.js`.**
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit: `Dog Breeds: page core (preprocessing, top-k, CAM maps)`.

### Task 7: Page, Classify section

**Files:**
- Create: `artifacts/dog-breeds/index.html`, `artifacts/dog-breeds/dogs-page.js`, `artifacts/dog-breeds/tests/page.test.mjs`

**Interfaces:**
- Consumes: Task 6, and `model/breeds.json`, `model/*.onnx`, `model/samples/NNN.jpg` (Task 4).
- Produces: DOM hooks for tests and later sections:
  - `#drop`, `#file`, `#url-form`, `#url`, `#samples button[data-index]`, `#photo` (img), `#overlay` (canvas), `#strength` (range 0–100, default 55), `#heat-toggle`, `#top10 li[data-index]` (`.name`, `.pct`), `#unsure`, `#error`, `#model-switch` (`finetuned`/`scratch`), `#loading` (progress).
  - `window.dogs = { classify(blobOrUrl): Promise<{top, unsure}>, current: {model, top, cams, blocks} }`.
  - Event `dogs:result` on `document`, whose detail is `current`, so the Architecture feature maps redraw.
- Behaviour:
  - ONNX Runtime Web is pinned (`const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@<exact>/dist/"`) and loaded with the wasm backend.
  - `finetuned.onnx` loads when Classify first enters the viewport. `scratch.onnx` loads only when the switch is set to scratch or Architecture enters the viewport.
  - Photos are decoded with `createImageBitmap(blob, {imageOrientation: "from-image"})`.
  - URLs go through `${PROXY}/api/image-proxy?url=` (`PROXY` defaults to the page origin; set `?proxy=` for local tests). Error JSON is shown in `#error`.
  - Paste (`paste` event) and drag-and-drop are accepted.
  - Clicking a top-10 row redraws that breed's heatmap and marks the row.
  - Every classify call takes a run number; a stale result is dropped.
- Visual style: follow `artifacts/neural-net/index.html`:
  - the design-notes comment block, Spectral and Inter, light-dark variables, `.band > .wrap` sections;
  - photo and overlay left, top-10 bars right at laptop width, stacked on phones.

- [ ] **Step 1: Write failing Playwright tests.** Serve the folder with `python3 -m http.server` on a free port and use the placeholder model files. They cover:
  - sample click → 10 `#top10 li`, percentages summing ≤ 100, the overlay canvas drawn (non-transparent pixels);
  - upload a JPEG through `#file` → result;
  - `#strength` at 0 makes the overlay transparent;
  - clicking the second row marks it and changes the overlay pixels;
  - model switch to scratch → a result from scratch (`window.dogs.current.model === "scratch"`);
  - **undecodable file shows error:** a text file renamed `.jpg` → `#error` contains "Couldn't read that image", and `#loading` is hidden;
  - **exif photo is upright:** a 40×20 photo with EXIF Orientation 6 → `#photo` natural aspect is portrait;
  - **overlay matches image box for panorama:** a 2000×300 photo → `#overlay` bounding box equals `#photo`'s within 1 px;
  - **latest input wins:** start classify(A), then immediately classify(B) → final `#photo` src is B's and `current.top` equals B's result alone;
  - URL form with a `page.route` mock of `/api/image-proxy` → 415 JSON → `#error` shows "That link isn't an image.", and a mock 200 JPEG → result;
  - unsure: force the top p to 0.2 via the scratch placeholder or a stub → `#unsure` visible.
- [ ] **Step 2:** `node --test artifacts/dog-breeds/tests/page.test.mjs`. Expected: FAIL.
- [ ] **Step 3: Implement** `index.html` (Classify section, plus empty `#training`, `#architecture` and `#code` sections with headings) and `dogs-page.js`.
- [ ] **Step 4:** Run. Expected: PASS. Take screenshots (light and dark, 1280 and 390 wide) with deviceScaleFactor 1 and look at them.
- [ ] **Step 5:** Commit: `Dog Breeds: Classify (upload, paste, URL, samples, top 10, heatmap)`.

### Task 8: Page, Training, Architecture and Code sections

**Files:**
- Modify: `artifacts/dog-breeds/index.html`, `artifacts/dog-breeds/dogs-page.js`, `artifacts/dog-breeds/tests/page.test.mjs`

**Interfaces:**
- Consumes: `model/metrics.json` (Task 4 schema), `dogs:result` (Task 7), and `train/model.py`, `train.py` and `predict.py` (copied next to the page in Task 10; tests serve the source folder, where they already are).
- **Training:**
  - a dataset line (120 breeds; photos per split from `dataset`) and a breed gallery (120 sample thumbnails, lazy-loaded, name on hover/tap);
  - two model cards (Test top-1 and top-5, parameters, file size, training time and GPU);
  - learning curves (SVG, train vs valid accuracy and loss per epoch, both models);
  - the paragraph "Why fine-tuning wins" with the ImageNet-overlap note;
  - "Where it goes wrong": the top 8 confusions of the fine-tuned model, as pairs of sample photos with counts, and per-breed accuracy (best 5 and worst 5);
  - when `metrics.placeholder` is true, a visible banner: "Placeholder model: real training results coming".
- **Architecture:**
  - the ScratchCNN drawn as blocks (input 3×224×224 → 32×112×112 → 64×56×56 → 128×28×28 → 256×14×14 → 512×7×7 → GAP 512 → 120), with parameter counts computed in JS from the shapes;
  - under each block, 8 feature-map tiles of the current photo from `current.blocks`, drawn grey-scale and normalised per tile;
  - then EfficientNet-B0 as a strip of its stages (stem, MBConv1 ×1, MBConv6 ×2, ×2, ×3, ×3, ×4, ×1, head 1280×7×7);
  - and a small figure of how CAM is made (feature maps × breed weights → heatmap).
- **Code:** tabs `model.py`, `train.py`, `predict.py` and "In the browser" (the core of `dogs-page.js`'s run function, as a fixed snippet).
  - Text is fetched from `train/*.py` and shown in `<pre><code>` with a copy button.
  - Each tab links to `https://github.com/dezwier/learnfromdata/blob/main/artifacts/dog-breeds/train/<file>`.
  - A "Reproduce it" list: get Stanford Dogs, open `train_dogs.ipynb` in Colab (link: `https://colab.research.google.com/github/dezwier/learnfromdata/blob/main/artifacts/dog-breeds/train/train_dogs.ipynb`), run all, then `python predict.py your-dog.jpg`.
- The credit line (Global Constraints) sits in the footer.

- [ ] **Step 1: Write failing tests:**
  - the Training cards show `test_top1` from `metrics.json` as a percentage;
  - the curves have one path per model per metric;
  - the placeholder banner is visible with the placeholder metrics;
  - after classifying a sample, Architecture has 40 drawn feature tiles;
  - the Code tab `predict.py` text starts with the file's first line, and the copy button writes it to the clipboard (grant permissions);
  - the credit text is present verbatim.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3: Implement.** Charts follow the site's dataviz conventions; read the `dataviz` skill before drawing them.
- [ ] **Step 4:** Run all page tests. Expected: PASS. Take screenshots (light and dark, 1280 and 390) and look at them.
- [ ] **Step 5:** Commit: `Dog Breeds: Training, Architecture and Code sections`.

### Task 9: Browser vs Python parity

**Files:**
- Create: `artifacts/dog-breeds/tests/parity.test.mjs`, `artifacts/dog-breeds/tests/fixtures/{a,b,c}.png` (3 sample photos resized to 224×224 with Pillow)

- [ ] **Step 1: Write the test.** It runs `python3 train/predict.py fixtures/x.png --model model/finetuned.onnx --top 120 --json` (flag from Task 3) and the same PNG through `window.dogs.classify` in Playwright.
  - On the PNGs: the largest absolute difference in probabilities is < 1e-3.
  - On the JPEG samples `000`, `001` and `002`: the same top-1 breed.
- [ ] **Step 2:** Run. If it fails on the PNGs, the cause is a preprocessing mismatch (colour space, alpha, normalisation order): fix `dogs-core.js` or `predict.py` until it passes, without loosening the tolerance.
- [ ] **Step 3:** Commit: `Dog Breeds: parity test between predict.py and the page`.

### Task 10: Site wiring (unlisted) and, after the real training run, going live

**Files:**
- Modify: `website/scripts/sync-artifacts.mjs`, `website/nginx.conf`, `website/Dockerfile`, `website/src/lib/artifacts.ts`, `README.md`
- Create: `website/public/work/artifacts/dog-breeds-{light,dark}.jpg`

**Part A (now, unlisted)**
- [ ] **Step 1: `sync-artifacts.mjs`.**
  - Copy subfolders recursively, skipping `tests`, `__pycache__` and dotfiles. Add `.onnx`, `.py` and `.ipynb` to `ASSETS` (`.ipynb` is harmless and keeps the folder complete).
  - Allow a slug to be synced without being listed: `const UNLISTED = ["dog-breeds"]`, synced like the others.
  - The site page `/artifacts/<slug>/` comes only from `artifacts.ts`, so the embed at `/artifacts/dog-breeds/embed/` works while no card or page exists.
- [ ] **Step 2: nginx.** Add `onnx` to the static-asset extension regex (7-day cache).
- [ ] **Step 3: Build check.** `cd website && npm ci && npm run build && test -f dist/artifacts/dog-breeds/embed/model/finetuned.onnx && test -f dist/artifacts/dog-breeds/embed/train/predict.py && ! test -e dist/artifacts/dog-breeds/index.html`. Expected: exit 0. Add the first two `test -f` checks to the Dockerfile's build line.
- [ ] **Step 4:** Commit and push: `Dog Breeds: synced unlisted at /artifacts/dog-breeds/embed/`.

**Part B (after the maker has run the Colab notebook)**
- [ ] **Step 5: Ask the maker to run the notebook:** [open in Colab](https://colab.research.google.com/github/dezwier/learnfromdata/blob/main/artifacts/dog-breeds/train/train_dogs.ipynb), Runtime → Change runtime type → T4 GPU, Run all. It writes to [Dogs](https://drive.google.com/drive/folders/1REdBjukKzWP7TuJjbj0riuYgfLomnUD1)`/export/`. Wait for the maker to say it's done.
- [ ] **Step 6: Fetch `Dogs/export/`** with the Drive connector (`search_files` `parentId = '<export id>'`, then `download_file_content` per file, samples included) into `artifacts/dog-breeds/model/`, replacing the placeholders. If a file is too big for the connector, ask the maker to drop it into the session. Check that `metrics.json` has no `placeholder`, that the test accuracy is plausible (finetuned top-1 > 0.7, scratch > 0.2), and that each ONNX file is ≤ 12 MB (otherwise report the size to the maker before committing).
- [ ] **Step 7:** Run all tests (train, core, page, parity). Expected: PASS with the real models.
- [ ] **Step 8: Register.**
  - Move `dog-breeds` from `UNLISTED` to `ARTIFACTS`.
  - Add the card to `artifacts.ts`:
    - topic "Machine learning", title "Dog Breeds";
    - blurb "Show it a dog and a conv net names the breed, then shows you what gave it away. See how two networks were trained on 20,000 photos, one from scratch and one standing on ImageNet's shoulders, and get the code to train your own.";
    - thumbs `/work/artifacts/dog-breeds-{light,dark}.jpg`.
  - Add it to the "Artificial intelligence" group after `neural-net`, and change the note to "How machines learn, see and write".
  - Add a `README.md` row.
- [ ] **Step 9: Thumbnails.** `npm run build && npm run preview`, then `python3 website/scripts/shoot-artifact-thumbs.py dog-breeds` (after classifying a sample if the script allows a hash; otherwise the default view). Look at both images.
- [ ] **Step 10:** `npm run build` passes. Commit and push: `Dog Breeds: trained models and the page live in Artificial intelligence`. Then check `https://learnfromdata.ai/artifacts/dog-breeds/` after the Railway deploy, and try a URL through the proxy.
