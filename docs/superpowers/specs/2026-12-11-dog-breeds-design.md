# Dog Breeds: a conv net you train yourself, explained on one page

## Why

The site's "Artificial intelligence" group explains how machines learn (Neural Networks, Large Language Models). A dog breed classifier adds **seeing**: a convolutional network trained by the maker on his own copy of the Stanford Dogs photos, shown working on your photo, with everything needed to understand and reproduce it. The point is both a fun, useful tool (what breed is this dog?) and an honest explainer of how such a model is made.

## Goals

- **Classify:** give a dog photo, by upload, drag-and-drop, paste, a URL or one of the sample dogs, and see the **top 10 of 120 breeds** with their scores, plus a **heatmap over the photo** showing what gave the breed away.
- **Training:** how the model was trained: the data, the learning curves, the test accuracy, and where it goes wrong.
- **Architecture:** the conv net drawn layer by layer with its shapes, and what your photo looks like inside it.
- **Code:** the training and inference code shown on the page, linked to GitHub, enough to reproduce a minimal but solid model.
- Two models, trained by the maker on the Drive data:
  - **Fine-tuned:** an ImageNet-pretrained EfficientNet-B0, fine-tuned on the 120 breeds. It powers the app (expected about 80–88% top-1).
  - **From scratch:** a small CNN with every weight learned from these photos alone. It is shown in Training as the comparison that explains why transfer learning wins (expected about 30–45% top-1).

## Non-goals

- Detecting dogs, several dogs in one photo, or saying "this is not a dog". The model always names a breed; when the top score is low the page says it isn't sure.
- Mixed breeds as their own answer.
- Training in the browser, or retraining from the page.
- Using the Annotation folder (bounding boxes). Training uses the whole photos.
- A phone app.

## Anti-goals

- Uploaded photos leaving the browser. Uploads are classified on the device and never sent anywhere.
- The URL proxy becoming an open proxy: fetching anything but public images, or reaching private network addresses (SSRF).
- Claiming the fine-tuned model's accuracy without saying that Stanford Dogs was cut from ImageNet, so the pretrained backbone has seen some of these photos before.
- A page that stays blank while the model downloads.

## Constraints and context

- **Data:** Google Drive folder **Dogs** (`1REdBjukKzWP7TuJjbj0riuYgfLomnUD1`) holds `Train/`, `Valid/` and `Test/`, each with one folder per breed under a readable name ("Bernese Mountain Dog"), made in 2019. It also holds `Images/` (the original Stanford layout, `n02107683-Bernese_mountain_dog`) and `Annotation/`. Train, Valid and Test are used as they are; the breed list and its order come from `Train/`'s folder names, sorted.
- **Site:** artifacts are standalone HTML pages in `artifacts/<slug>/`, copied by `website/scripts/sync-artifacts.mjs` into `public/artifacts/<slug>/embed/` and shown at `learnfromdata.ai/artifacts/<slug>/`. The sync copies only listed slugs and asset extensions (`ASSETS`); `.onnx` and `.py` need to be added. They are registered in `website/src/lib/artifacts.ts` (card, blurb, thumbnails, homepage group).
- **Hosting:** the website is an nginx image on Railway. Public API calls go through nginx to `private-platform` (FastAPI, `private/platform/`) over private networking, like `/api/feedback` does today.
- The repo is public, so the page can link to the code on GitHub.
- No GPU in the build container. Training runs in **Google Colab** with Drive mounted.
- Per the maker's preference, work is committed and pushed straight to `main`.

## Approaches considered

1. **From scratch only.** Fully "your own" weights, but only about 30–45% top-1, so the app would often be wrong. Rejected as the app's model.
2. **Fine-tuned pretrained network only.** Accurate and small, but hides what a conv net learns by itself. Rejected as the only model.
3. **Both (picked by the maker).** The fine-tuned model runs the app; the from-scratch CNN sits beside it in Training and Architecture as the comparison and the network that gets explained layer by layer.

Where the model runs:

1. **In the browser with ONNX Runtime Web (picked).** No server, uploads never leave the device, and it matches how the other artifacts work.
2. **A server endpoint (PyTorch or ONNX on Railway).** Needs a running service, costs money while idle, and sends every photo to a server. Rejected.

Heatmap:

1. **Class activation map (CAM), computed inside the model (picked).** Both networks end in a last conv layer, global average pooling and one linear layer, so the map for a breed is that breed's weights times the last feature maps. The exported ONNX model returns it directly, with no gradients needed in the browser.
2. **Grad-CAM.** Needs gradients, which ONNX Runtime Web doesn't do. Rejected.

URL input:

1. **A small proxy endpoint on `private-platform` (picked by the maker).** Browsers can't read most images on other sites because of CORS.
2. **Fetch directly from the browser.** Fails for most sites. Rejected.

## How it works

### 1. Training (`artifacts/dog-breeds/train/`)

- `model.py`: both networks, plus the export wrapper.
  - **ScratchCNN:** 5 blocks of (conv 3×3 → BatchNorm → ReLU) ×2 → max pool 2×2, channels 32 → 64 → 128 → 256 → 512, then global average pooling → dropout 0.3 → linear 512 → 120. Input 224×224, last feature map 512×7×7. Roughly 4–5M parameters.
  - **Fine-tuned:** `torchvision.models.efficientnet_b0` with ImageNet weights, its classifier replaced by dropout → linear 1280 → 120. Last feature map 1280×7×7.
  - **Export wrapper:** returns `logits [1,120]` and `cams [1,120,7,7]` (each breed's linear weights applied to the last feature map, before the bias). The ScratchCNN wrapper also returns each block's output (`block1..block5`) for the Architecture section.
- `data.py`: an `ImageFolder` per split.
  - Training transform: RandomResizedCrop 224 (scale 0.6–1), horizontal flip, light colour jitter, normalised with ImageNet mean and std.
  - Eval transform: **resize the whole photo to 224×224** (no centre crop, so the heatmap covers the whole photo), then normalise. This must be the same in `predict.py` and on the page.
- `train.py`: command-line training for either model.
  - AdamW, label smoothing 0.1, OneCycle learning-rate schedule, mixed precision on GPU.
  - Fine-tuned: 3 epochs with the backbone frozen (head only, lr 1e-3), then about 12 epochs with everything unfrozen (lr 3e-4 head, 1e-4 backbone).
  - Scratch: about 60 epochs, lr 2e-3.
  - Keeps the checkpoint with the best Valid accuracy, scores it once on Test, and writes the metrics.
  - Seeds fixed for reproducibility.
- `export.py`: writes `<model>.onnx` (opset 17), checks the ONNX outputs match PyTorch on a few images (max absolute difference small), and makes a smaller copy (fp16 or int8 weights) if it keeps Test top-1 within 1 point. It ships whichever is smaller and passes.
- `predict.py`: `python predict.py photo.jpg [--model finetuned.onnx]` prints the top 10 breeds and saves `photo_cam.png` with the heatmap overlaid. It uses `onnxruntime`, Pillow and numpy only.
- `train_dogs.ipynb`: the Colab notebook.
  1. Mounts Drive.
  2. Copies `Dogs/Train|Valid|Test` to the local disk (Drive reads are too slow to train from).
  3. Runs `train.py` for both models.
  4. Runs `export.py`.
  5. Builds the metrics and sample files.
  6. Writes everything to `Dogs/export/` on Drive.

  It pulls the `train/` scripts from GitHub, so the notebook and the repo can't drift apart.
- `requirements.txt` for training and inference.

### 2. What training produces (`artifacts/dog-breeds/model/`, committed)

- `finetuned.onnx`, `scratch.onnx`.
- `breeds.json`: the 120 breed names in model order.
- `metrics.json`:
  - per model: epoch-by-epoch train/valid loss and accuracy, Test top-1 and top-5, accuracy per breed, the 20 most confused breed pairs, parameter count, file size, training time and GPU;
  - per split: the number of photos per breed.
- `samples/`: one Test photo per breed (about 300 px, JPEG), used as the sample dogs and as the breed gallery. Using Test photos keeps the samples honest.
  The maker decided (2026-12-11) to show these Stanford Dogs Test photos publicly, as an educational page, with a credit line on the page: "Photos: Stanford Dogs dataset (Khosla et al., 2011), from ImageNet, for non-commercial research and education."

The maker runs the notebook; then I fetch `Dogs/export/` from Drive with the Drive connector and commit it (if a file is too big for the connector, the maker downloads the folder and drops it in the session). Before the real run, a tiny smoke run in this container (a few photos, 1 epoch, CPU) produces valid placeholder files so the page can be built and tested.

*Builder's call:* the page stays **unlisted** until the real models are committed: `dog-breeds` is left out of `ARTIFACTS` in `sync-artifacts.mjs` and out of `artifacts.ts`, so pushes to `main` never put a near-random classifier on the site. Registering it is the last step, after the real models are in.

*Builder's call:* the model files go straight into git (no LFS). Each is aimed at under about 12 MB; a retrain replaces them and is rare, so the repo's growth is acceptable.

### 3. URL proxy (`GET /api/image-proxy?url=…`)

- **Route:** an nginx location on `learnfromdata.ai` (GET only) forwards to `private-platform`, the same way `/api/feedback` does, with the browser's cookies and auth stripped.
- **Endpoint on `private-platform`:**
  - Allows only `http`/`https` on the default ports.
  - Resolves the host and refuses private, loopback, link-local, multicast and reserved addresses, then connects to the checked IP so DNS rebinding can't get around the check. Each redirect is checked the same way, with at most 3.
  - Times out after 10 s and stops at 8 MB.
  - The body must decode with Pillow as an image (JPEG, PNG, WebP or GIF); it is returned re-encoded as JPEG, at most 1024 px on the long side.
  - No cookies are sent, nothing is stored, and only the target host is logged.
  - Limited to about 20 requests a minute per client, like feedback.
- **Errors:** short, readable messages for the page ("That link isn't an image", "Couldn't reach that site").

### 4. The page (`artifacts/dog-breeds/index.html`)

A full HTML document in the style of the other AI artifacts (Spectral and Inter, light and dark, the embed bridge), with a design-notes comment block at the top like `neural-net`'s. Its sections:

1. **Classify.**
   - Input: drop zone and file picker, paste from the clipboard, a URL field, and a row of sample dogs.
   - Output: the photo with the heatmap overlaid, with a strength slider and an on/off switch; beside it, the top 10 breeds as horizontal bars with percentages. Clicking a breed shows its heatmap, so you can see why it was second.
   - A "not sure" note when the top score is under about 30%.
   - Model switch: Fine-tuned (default) or From scratch, so you can watch the weaker model's guesses and heatmaps.
   - The model loads lazily with a progress bar; the page around it is readable meanwhile. Only the fine-tuned model loads at first; `scratch.onnx` loads when you switch to it or scroll to Architecture (*builder's call*, so a phone fetches one model by default).
2. **Training.**
   - The data: 120 breeds and photos per split, with a gallery of the sample photos.
   - The two models side by side: learning curves (loss and accuracy, train vs valid), Test top-1 and top-5, size and training time.
   - Why fine-tuning wins: pretrained features, with the ImageNet-overlap note.
   - Where it goes wrong: the most confused breed pairs with a sample photo of each, and accuracy per breed (best and worst).
3. **Architecture.**
   - The ScratchCNN drawn block by block (shapes, parameter counts), with **your photo's feature maps** at each block: the first 8 channels of `block1..block5`, from the current photo.
   - Then EfficientNet-B0 at the level of its stages, and how CAM falls out of global average pooling plus one linear layer.
4. **Code.** Tabs for `model.py`, `train.py`, `predict.py` and the browser inference snippet, loaded from the copied `.py` files (so they never differ from the repo), with copy buttons and links to the files on GitHub. Plus a short "Reproduce it" list: get Stanford Dogs, open the notebook in Colab, run, then `predict.py`.

The page's runtime is ONNX Runtime Web (wasm), pinned to one version and loaded from jsDelivr. Preprocessing runs on a canvas: resize to 224×224, then ImageNet normalisation. The heatmap is upsampled from 7×7 with bilinear smoothing and drawn with a perceptual colour map.

### 5. Site wiring

- `sync-artifacts.mjs`: add `dog-breeds` to `ARTIFACTS`, and `.onnx` and `.py` to `ASSETS` (including subfolders `model/`, `model/samples/` and `train/` if the sync doesn't recurse today).
- nginx: MIME type for `.onnx` (`application/octet-stream`), long cache headers for the model files, and the `/api/image-proxy` location.
- `artifacts.ts`: a card (topic "Machine learning", title "Dog Breeds", blurb), added to the "Artificial intelligence" group, with the group note updated to "How machines learn, see and write".
- Thumbnails via `website/scripts/shoot-artifact-thumbs.py`.
- `README.md`: a row for `artifacts/dog-breeds/`.
- Website `Dockerfile` check: `test -f dist/artifacts/dog-breeds/embed/model/finetuned.onnx`.

## Testing

- **Training code:** a CPU smoke test (a handful of images, 1 epoch) that runs `train.py` → `export.py` → `predict.py` end to end and checks shapes and output files.
- **Parity** (*builder's call*): canvas resizing and JPEG decoding differ slightly from Pillow's, so exact parity is tested on identical inputs. On 3 photos already resized to 224×224 PNG, `predict.py` and the browser agree within 1e-3 on probabilities. On the original JPEG samples they agree on the top-1 breed.
- **Proxy:** unit tests for refused schemes, private and loopback IPs, redirects to private IPs, oversize bodies, non-images, and a good image.
- **Page:** Playwright in light and dark at laptop and phone widths: upload a sample, check the top 10 and heatmap appear, switch models, URL errors shown.

## Left to the builder

- Exact epoch counts and learning rates, within the shape above, if Valid accuracy says so.
- Whether fp16 or int8 makes the smaller model that passes, or fp32 if neither does.
- Colour map choice, chart details and copy, following the site's existing artifacts.
- The rate limit's exact number.
