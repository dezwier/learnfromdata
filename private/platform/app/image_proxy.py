"""Image proxy for pasted photo URLs (`GET /api/image-proxy?url=...`).

Browsers cannot read most cross-origin images, so a pasted URL is fetched here. This faces the
public internet, so every hop is checked: http/https on the default ports only, every resolved
address must be public, the connection goes to the checked address (no second DNS lookup), at most
3 redirects (each checked again), 10 s timeout, 8 MB cap. The body must decode as JPEG, PNG, WebP or
GIF and is returned as a JPEG of at most 1024 px. Nothing is stored; errors carry no detail.
"""
import ipaddress
import socket
import warnings
from io import BytesIO
from urllib.parse import urljoin, urlsplit

import urllib3
from PIL import Image, ImageOps

MAX_BYTES = 8 * 1024 * 1024
MAX_REDIRECTS = 3
TIMEOUT = 10.0
MAX_PIXELS = 40_000_000
MAX_SIDE = 1024
FORMATS = {"JPEG", "PNG", "WEBP", "GIF"}
REDIRECTS = {301, 302, 303, 307, 308}
DEFAULT_PORTS = {"http": 80, "https": 443}

# Decompression bombs: Pillow raises above 2x this and warns above 1x; the warning is an error too.
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
warnings.filterwarnings("error", category=Image.DecompressionBombWarning)

BAD_URL = "That doesn't look like a web address."
REFUSED = "That address can't be fetched."
TOO_BIG = "That image is too big (over 8 MB)."
NOT_IMAGE = "That link isn't an image."
UNREACHABLE = "Couldn't reach that site."


class ProxyError(Exception):
    def __init__(self, message: str, status: int):
        super().__init__(message)
        self.message = message
        self.status = status


def _blocked(ip) -> bool:
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None and _blocked(mapped):
        return True
    return (
        ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast
        or ip.is_reserved or ip.is_unspecified or ip.is_global is False
    )


def _public_ips(host: str, port: int, resolve) -> list[str]:
    try:
        infos = resolve(host, port)
    except (OSError, UnicodeError) as e:  # socket.gaierror is an OSError
        raise ProxyError(UNREACHABLE, 502) from e
    ips = []
    for info in infos:
        try:
            ip = ipaddress.ip_address(str(info[4][0]).split("%")[0])
        except ValueError as e:
            raise ProxyError(REFUSED, 403) from e
        if _blocked(ip):
            raise ProxyError(REFUSED, 403)
        ips.append(str(ip))
    if not ips:
        raise ProxyError(UNREACHABLE, 502)
    return ips


def _parse(url: str) -> tuple[str, str, int, str]:
    """(scheme, host, port, path-with-query) of an http(s) URL on its default port."""
    try:
        parts = urlsplit(url.strip())
        scheme, host, port = parts.scheme.lower(), parts.hostname, parts.port
    except ValueError as e:
        raise ProxyError(BAD_URL, 400) from e
    if scheme not in DEFAULT_PORTS or not host or parts.username is not None or parts.password is not None:
        raise ProxyError(BAD_URL, 400)
    if port not in (None, DEFAULT_PORTS[scheme]):
        raise ProxyError(BAD_URL, 400)
    path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
    return scheme, host, DEFAULT_PORTS[scheme], path


def default_opener(ip: str, port: int, scheme: str, host: str, path: str):
    """One GET to the checked `ip`; TLS and the Host header use the real host name."""
    if scheme == "https":
        pool = urllib3.HTTPSConnectionPool(ip, port, server_hostname=host, assert_hostname=host, cert_reqs="CERT_REQUIRED")
    else:
        pool = urllib3.HTTPConnectionPool(ip, port)
    shown = f"[{host}]" if ":" in host else host
    return pool.urlopen(
        "GET", path, headers={"Host": shown, "Accept": "image/*", "User-Agent": "learnfromdata-image-proxy"},
        redirect=False, retries=False, preload_content=False, timeout=urllib3.Timeout(total=TIMEOUT),
    )


def _release(response) -> None:
    for name in ("drain_conn", "release_conn"):
        try:
            getattr(response, name)()
        except Exception:  # noqa: BLE001 - best effort; fakes may not have these
            pass
    try:
        response.close()
    except Exception:  # noqa: BLE001
        pass


def _download(url: str, resolve, opener) -> bytes:
    for hop in range(MAX_REDIRECTS + 1):
        scheme, host, port, path = _parse(url)
        ip = _public_ips(host, port, resolve)[0]
        try:
            response = opener(ip, port, scheme, host, path)
        except Exception as e:  # noqa: BLE001 - connection, timeout, TLS: never shown to the client
            raise ProxyError(UNREACHABLE, 502) from e
        try:
            status = response.status
            if status in REDIRECTS:
                location = response.headers.get("Location")
                if not location or hop == MAX_REDIRECTS:
                    raise ProxyError(UNREACHABLE, 502)
                url = urljoin(f"{scheme}://{host if ':' not in host else f'[{host}]'}{path}", location)
                continue
            if not 200 <= status < 300:
                raise ProxyError(UNREACHABLE, 502)
            try:
                if int(response.headers.get("Content-Length") or 0) > MAX_BYTES:
                    raise ProxyError(TOO_BIG, 413)
            except ValueError:
                pass
            try:
                body = response.read(MAX_BYTES + 1)
            except Exception as e:  # noqa: BLE001
                raise ProxyError(UNREACHABLE, 502) from e
            if len(body) > MAX_BYTES:
                raise ProxyError(TOO_BIG, 413)
            return body
        finally:
            _release(response)
    raise ProxyError(UNREACHABLE, 502)  # unreachable: the loop returns or raises


def _to_jpeg(body: bytes) -> bytes:
    try:
        im = Image.open(BytesIO(body))
        if im.format not in FORMATS or im.width * im.height > MAX_PIXELS:
            raise ProxyError(NOT_IMAGE, 415)
        im.seek(0)  # the first frame of a GIF
        im.load()
        im = ImageOps.exif_transpose(im)
        rgba = im.convert("RGBA")
        out = Image.new("RGB", rgba.size, (255, 255, 255))
        out.paste(rgba, mask=rgba.getchannel("A"))
        out.thumbnail((MAX_SIDE, MAX_SIDE))
        buf = BytesIO()
        out.save(buf, "JPEG", quality=88)
        return buf.getvalue()
    except ProxyError:
        raise
    except Exception as e:  # noqa: BLE001 - decode errors and decompression bombs alike
        raise ProxyError(NOT_IMAGE, 415) from e


def fetch_image(url: str, *, resolve=socket.getaddrinfo, opener=None) -> bytes:
    """The image at `url` as JPEG bytes; raises ProxyError(message, status)."""
    return _to_jpeg(_download(url, resolve, opener or default_opener))


def host_of(url: str) -> str:
    """Host for the log line only ('-' when there is none)."""
    try:
        return urlsplit(url.strip()).hostname or "-"
    except ValueError:
        return "-"
