# AI image generation spec

How the apps make images with AI: Mesozoica's curated card images (dinosaurs, fossils, tools, site types), Encyclopia's topic and pack images. The shared code is [`lfd-images`](python/) for the FastAPI backends and workers. It sits between two other shared packages:

- [`lfd-llm`](../llm/) makes the call (OpenAI images, one key per app), records its cost per feature and user, and enforces the daily limits.
- [`lfd-media`](../media/) stores the bytes in the app's R2 bucket.

Each app keeps its prompts, what it generates and when (batch scripts, jobs), and where the result is stored.

## What lfd-images does

| Function | What |
| --- | --- |
| `generate_image(llm, prompt, feature=..., shape=..., user_id=..., attempts=..., heartbeat=...)` | One image through `llm.image`. `LLMUnavailable` (no key, no credit, rate or spend limit) is raised at once; other failures, an image that will not decode included, are retried with a growing pause. `heartbeat` runs before each attempt (renew a job lease). Returns the bytes, shaped if a `shape` is given, and the `lfd_llm.Usage`. |
| `Shape(aspect, max_width, max_height, format, quality)` | One stored variant: centre crop to the aspect ratio, scale down (never up), PNG or JPEG. |
| `render(raw, shape)`, `render_all(raw, {"full": ..., "thumb": ...})` | Shape existing bytes, for instance a full image and its thumbnail from one decode. EXIF rotation applied, RGB. |
| `short_error(message)` | One line for logs and batch summaries ("quota exceeded", "service unavailable", ...). |
| `FAKE_PNG` | A 1×1 PNG for fakes in tests: tests never call OpenAI. |

## Model and size

Set on the app's `LLM` (`image_model`, `image_size`, `image_quality`, from Railway variables `OPENAI_IMAGE_MODEL`, `OPENAI_IMAGE_SIZE`, `OPENAI_IMAGE_QUALITY` where the app has them). The model's size is the raw size; the app's `Shape` is what gets stored.

| App | Generated | Stored |
| --- | --- | --- |
| Mesozoica | 1024×1536, low quality | 3:4 PNG, at most 768×1024 (curated card images, versioned by the batch scripts) |
| Encyclopia | 1024×1024 | square PNG, at most 1024, and a 512 JPEG thumb (topic and pack images, made by worker jobs) |

## Cost and limits

All in `lfd-llm`: every image is a row in `lfd_llm_usage` with its feature (`dinosaur_image`, `image`, `pack_image`, ...), so the platform's usage charts show image spend per app and feature. A batch stops on `LLMUnavailable` instead of burning through retries.
