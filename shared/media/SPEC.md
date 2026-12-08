# Media storage spec

Where the apps keep files: card images, user photos, audio, GPX tracks. The shared code is [`lfd-media`](python/) for the FastAPI backends. Each app keeps its own keys (folder layout), what it stores, and when.

## Cloudflare R2, free tier

One R2 bucket per app in the Cloudflare account, so storage and requests show per app (and the platform's usage page can split them):

| App | Bucket | Public origin |
| --- | --- | --- |
| Talivo | `talivo-media` | `https://media.talivo.org` |
| Mesozoica | `mesozoica-media` | `https://media-mesozoica.learnfromdata.ai` |
| Cycle Travels | `cycletravels-media` | none: private (ride photos and GPX are the user's own) |
| Encyclopia | `encyclopia-media` | `https://media-encyclopia.learnfromdata.ai` (topic and pack images; the API's image routes redirect there) |

Free tier for the whole account: 10 GB stored, 1M writes and 10M reads a month, no charge for downloads. Location hint: Western Europe. No Railway volumes or Railway buckets for media: they cost per GB and every download is Railway egress.

Each bucket has its own R2 API token (Object Read & Write, that bucket only). Public media goes through the bucket's custom domain on Cloudflare (cached), never through the API. A private bucket has no domain: the API checks access, then redirects to `media.signed_url(key)` (valid one hour), so downloads still skip Railway.

## Backend

Railway variables on the API (and on any worker that writes media):

| Variable | Example |
| --- | --- |
| `MEDIA_BUCKET` | `mesozoica-media` |
| `MEDIA_ENDPOINT_URL` | `https://<account>.r2.cloudflarestorage.com` |
| `MEDIA_ACCESS_KEY_ID`, `MEDIA_SECRET_ACCESS_KEY` | the bucket's token |
| `MEDIA_PUBLIC_URL` | `https://media-mesozoica.learnfromdata.ai` |

Without them (local runs, tests) files go to `MEDIA_LOCAL_DIR` (default `media/`).

```python
from lfd_media import MediaConfig, MediaStore
media = MediaStore(MediaConfig.from_env())
media.put("users/42.jpg", data)          # overwrite; raises on failure
media.url("users/42.jpg", version=mtime) # https://media-.../users/42.jpg?v=...
media.signed_url(key)                     # private bucket: temporary link
media.get(key), media.exists(key), media.delete(key), media.list(prefix)
```

## Formats

Every app stores the same formats, made by `lfd_media.optimize` (extra `lfd-media[images]`;
videos need ffmpeg: `railpack.json` `{"deploy": {"aptPackages": ["ffmpeg"]}}`):

| Kind | Stored as | Size | Made with |
| --- | --- | --- | --- |
| Image (photo, generated art, avatar) | WebP, quality 85, no EXIF, turned upright | as made, at most 2048 px on the long side | `image_webp(data)`, or `standard_image(name, data)` for uploads |
| Thumbnail (lists, grids, albums) | WebP, quality 85 | at most 512 px, or a 512 px centre square | `thumbnail_webp(data, square=...)` |
| Video | H.264/AAC MP4, no metadata | at most 720 px on the short side, 30 fps | `video_mp4(data)`, on a worker (seconds to a minute) |
| Text file (GPX, JSON, YAML, XML, CSV, SVG) | gzipped, `Content-Encoding: gzip` | | `media.put` does it for these extensions; `media.get` unpacks |
| Audio, GIF, PDF, other | as made | | |

Quality 85 WebP looks the same as the PNG or JPEG it came from on a phone (36-42 dB PSNR on
the apps' art), at a tenth (PNG) to a third (JPEG) of the bytes. A converted file keeps its
name and takes the new extension (`abc.png` -> `abc.webp`, `webp_name`), so the app can map an
old link to it. Uploads are converted as they arrive (videos in a queued job); what was stored
before is converted once by the app's backfill, then staging is refreshed from production.

## Serving and caching

Pick the policy by how a key's content can change, and pass the same one when writing and serving:

| Policy | Cache-Control | For |
| --- | --- | --- |
| `Cache.PERMANENT` (default) | `public, max-age=31536000` | content that never changes at its URL: a new key, or `?v=` on an overwritten one |
| `Cache.DAY` | `public, max-age=86400` | rewritten in place under the same URL (regenerated images) |
| `Cache.PRIVATE` | `private, max-age=86400` | a user's own file, served after an access check |

```python
from lfd_media import Cache
from lfd_media.fastapi import media_router, serve

media.put(key, data, cache_control=Cache.DAY)
serve(media, key, cache=Cache.DAY)     # public: redirect to the origin, or the bytes; None if missing
serve(media, key, private=True)        # private: redirect to a signed link, or the bytes
app.include_router(media_router(media, "/media/users", "users/"))  # GET /media/users/<name>
```

A redirect is permanent (301) only for `Cache.PERMANENT`, 302 otherwise; a signed link's
redirect carries no cache header, so nobody keeps it past its hour. `redirect=False` serves
the bytes, for keys a migration may not have copied to the bucket yet. `media_router` keeps
URLs already stored in the database working.

Account deletion deletes the user's objects (`media.delete`) in the same request.
