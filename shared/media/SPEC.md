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

URLs already stored in the database keep working: `app.include_router(media_router(media, "/media/users", "users/"))` redirects (301) to the public origin, or serves from local disk without one.

Objects are written with `Cache-Control: public, max-age=31536000`; an overwritten key is busted with `?v=`.

Account deletion deletes the user's objects (`media.delete`) in the same request.
