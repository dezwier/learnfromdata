import logging
import socket
import threading
import time
from functools import partial
from io import BytesIO

import pytest
from app import image_proxy, main
from app.image_proxy import ProxyError, fetch_image
from fastapi.testclient import TestClient
from PIL import Image


def addr(ip):
    return lambda host, port, *a, **k: [(2, 1, 6, "", (ip, port))]


public = addr("93.184.216.34")


def never(*a):
    raise AssertionError("opener must not be called")


class Resp:
    def __init__(self, body=b"", status=200, headers=None):
        self.status, self.headers, self._body = status, headers or {}, BytesIO(body)

    def read(self, n=None):
        return self._body.read(n)


def serving(*responses):
    """An opener answering with each response in turn, recording its calls."""
    calls, queue = [], list(responses)

    def opener(ip, port, scheme, host, path):
        calls.append((ip, port, scheme, host, path))
        return queue.pop(0)

    opener.calls = calls
    return opener


def image_bytes(size=(20, 10), mode="RGB", fmt="PNG", **kw):
    buf = BytesIO()
    Image.new(mode, size, (200, 30, 30, 255) if mode == "RGBA" else (200, 30, 30)).save(buf, fmt, **kw)
    return buf.getvalue()


@pytest.mark.parametrize("url", ["ftp://x.com/a.jpg", "file:///etc/passwd", "http://x.com:8080/a.jpg", "not a url",
                                 "data:image/png;base64,AA", "http://user:pw@x.com/a.jpg", "https://x.com:80/a.jpg", ""])
def test_refuses_bad_urls(url):
    with pytest.raises(ProxyError) as e:
        fetch_image(url, resolve=public, opener=never)
    assert (e.value.status, e.value.message) == (400, "That doesn't look like a web address.")


@pytest.mark.parametrize("ip", ["127.0.0.1", "10.0.0.5", "169.254.169.254", "192.168.1.1", "::1", "fd12::10", "224.0.0.1",
                                "0.0.0.0", "100.64.0.1", "::ffff:10.0.0.1", "::ffff:127.0.0.1", "192.0.2.1", "64:ff9b::a00:1",
                                "2002:a00:1::1", "fe80::1"])
def test_refuses_private_addresses(ip):
    with pytest.raises(ProxyError) as e:
        fetch_image("http://x.com/a.jpg", resolve=addr(ip), opener=never)
    assert (e.value.status, e.value.message) == (403, "That address can't be fetched.")


def test_every_resolved_address_must_be_public():
    mixed = lambda host, port: [(2, 1, 6, "", ("93.184.216.34", port)), (2, 1, 6, "", ("10.0.0.1", port))]  # noqa: E731
    with pytest.raises(ProxyError) as e:
        fetch_image("http://x.com/a.jpg", resolve=mixed, opener=never)
    assert e.value.status == 403


@pytest.mark.parametrize("url", ["http://[::1]/a.jpg", "http://127.0.0.1/a.jpg", "http://[::ffff:10.0.0.1]/a.jpg"])
def test_ip_literals_use_the_same_checks(url):
    with pytest.raises(ProxyError) as e:
        fetch_image(url, opener=never)  # the real resolver: literals need no network
    assert e.value.status == 403


def test_unresolvable_host_is_502():
    def broken(host, port):
        raise OSError("no such host")

    with pytest.raises(ProxyError) as e:
        fetch_image("http://x.com/a.jpg", resolve=broken, opener=never)
    assert (e.value.status, e.value.message) == (502, "Couldn't reach that site.")


def test_connects_to_the_checked_ip_with_the_host_name():
    opener = serving(Resp(image_bytes()))
    fetch_image("https://photos.example.com/a/b.png?x=1", resolve=public, opener=opener)
    assert opener.calls == [("93.184.216.34", 443, "https", "photos.example.com", "/a/b.png?x=1")]


def test_redirect_to_private_is_refused():
    def resolve(host, port):
        return [(2, 1, 6, "", ("10.0.0.1" if host == "internal" else "93.184.216.34", port))]

    opener = serving(Resp(status=302, headers={"Location": "http://internal/"}))
    with pytest.raises(ProxyError) as e:
        fetch_image("http://x.com/a.jpg", resolve=resolve, opener=opener)
    assert e.value.status == 403
    assert len(opener.calls) == 1


def test_relative_redirect_is_followed():
    opener = serving(Resp(status=301, headers={"Location": "/b.png"}), Resp(image_bytes()))
    fetch_image("http://x.com/dir/a.png", resolve=public, opener=opener)
    assert opener.calls[1][3:] == ("x.com", "/b.png")


def test_three_redirects_are_allowed_but_not_four():
    hop = lambda: Resp(status=307, headers={"Location": "http://x.com/n"})  # noqa: E731
    ok = serving(hop(), hop(), hop(), Resp(image_bytes()))
    fetch_image("http://x.com/a", resolve=public, opener=ok)
    with pytest.raises(ProxyError) as e:
        fetch_image("http://x.com/a", resolve=public, opener=serving(hop(), hop(), hop(), hop(), Resp(image_bytes())))
    assert (e.value.status, e.value.message) == (502, "Couldn't reach that site.")


def test_redirect_without_location_is_502():
    with pytest.raises(ProxyError) as e:
        fetch_image("http://x.com/a", resolve=public, opener=serving(Resp(status=302)))
    assert e.value.status == 502


@pytest.mark.parametrize("status", [404, 500, 304])
def test_non_2xx_is_502(status):
    with pytest.raises(ProxyError) as e:
        fetch_image("http://x.com/a", resolve=public, opener=serving(Resp(b"x", status=status)))
    assert e.value.status == 502


def test_opener_errors_are_502_without_detail():
    def boom(*a):
        raise RuntimeError("secret internal detail")

    with pytest.raises(ProxyError) as e:
        fetch_image("http://x.com/a", resolve=public, opener=boom)
    assert (e.value.status, e.value.message) == (502, "Couldn't reach that site.")


def test_too_big():
    with pytest.raises(ProxyError) as e:
        fetch_image("http://x.com/a", resolve=public, opener=serving(Resp(b"0" * (8 * 1024 * 1024 + 1))))
    assert (e.value.status, e.value.message) == (413, "That image is too big (over 8 MB).")


def test_content_length_over_cap_is_rejected_early():
    resp = Resp(b"0", headers={"Content-Length": str(9 * 1024 * 1024)})
    with pytest.raises(ProxyError) as e:
        fetch_image("http://x.com/a", resolve=public, opener=serving(resp))
    assert e.value.status == 413


def test_html_is_not_an_image():
    with pytest.raises(ProxyError) as e:
        fetch_image("http://x.com/a", resolve=public, opener=serving(Resp(b"<html>")))
    assert (e.value.status, e.value.message) == (415, "That link isn't an image.")


def test_other_image_formats_are_refused():
    with pytest.raises(ProxyError) as e:
        fetch_image("http://x.com/a", resolve=public, opener=serving(Resp(image_bytes(fmt="BMP"))))
    assert e.value.status == 415


def test_decompression_bomb_is_415(monkeypatch):
    monkeypatch.setattr(image_proxy, "MAX_PIXELS", 100)
    with pytest.raises(ProxyError) as e:
        fetch_image("http://x.com/a", resolve=public, opener=serving(Resp(image_bytes((50, 50)))))
    assert e.value.status == 415


def test_good_png_becomes_jpeg():
    body = image_bytes((2000, 1000), "RGBA")
    out = Image.open(BytesIO(fetch_image("http://x.com/a", resolve=public, opener=serving(Resp(body)))))
    assert out.format == "JPEG" and out.size == (1024, 512)


def test_transparency_goes_on_white():
    buf = BytesIO()
    Image.new("RGBA", (8, 8), (0, 0, 0, 0)).save(buf, "PNG")
    out = Image.open(BytesIO(fetch_image("http://x.com/a", resolve=public, opener=serving(Resp(buf.getvalue())))))
    assert min(out.getpixel((4, 4))) > 250


def test_exif_orientation_is_applied():
    im = Image.new("RGB", (40, 20), (10, 200, 10))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 clockwise to display
    buf = BytesIO()
    im.save(buf, "JPEG", exif=exif)
    out = Image.open(BytesIO(fetch_image("http://x.com/a", resolve=public, opener=serving(Resp(buf.getvalue())))))
    assert out.size == (20, 40)


def test_animated_gif_uses_first_frame():
    a, b = Image.new("RGB", (12, 12), (255, 0, 0)), Image.new("RGB", (12, 12), (0, 0, 255))
    buf = BytesIO()
    a.save(buf, "GIF", save_all=True, append_images=[b])
    out = Image.open(BytesIO(fetch_image("http://x.com/a", resolve=public, opener=serving(Resp(buf.getvalue())))))
    r, _, bl = out.convert("RGB").getpixel((6, 6))
    assert r > 200 and bl < 60


# ---- the route ----

@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "GATE_SECRET", "")
    monkeypatch.setattr(main, "_image_rate", main.RateLimit(limit=20, window=60))
    return TestClient(main.app)


def test_route_returns_jpeg_no_store(client, monkeypatch):
    monkeypatch.setattr(main, "fetch_image", lambda url: b"\xff\xd8jpeg")
    r = client.get("/api/image-proxy", params={"url": "http://x.com/a.png"})
    assert (r.status_code, r.headers["content-type"], r.headers["cache-control"]) == (200, "image/jpeg", "no-store")
    assert r.content == b"\xff\xd8jpeg"


def test_route_error_json(client, monkeypatch):
    def fail(url):
        raise ProxyError("Couldn't reach that site.", 502)

    monkeypatch.setattr(main, "fetch_image", fail)
    r = client.get("/api/image-proxy", params={"url": "http://x.com/a.png"})
    assert r.status_code == 502 and r.json() == {"error": "Couldn't reach that site."}
    assert r.headers["cache-control"] == "no-store"


def test_route_missing_url_is_400(client):
    r = client.get("/api/image-proxy")
    assert r.status_code == 400 and r.json() == {"error": "That doesn't look like a web address."}


def test_route_rate_limit(client, monkeypatch):
    monkeypatch.setattr(main, "fetch_image", lambda url: b"j")
    headers = {"X-Forwarded-For": "1.2.3.4, 10.0.0.1"}
    for _ in range(20):
        assert client.get("/api/image-proxy", params={"url": "http://x.com/a"}, headers=headers).status_code == 200
    r = client.get("/api/image-proxy", params={"url": "http://x.com/a"}, headers=headers)
    assert (r.status_code, r.json()) == (429, {"error": "Too many links at once, try again in a minute."})
    other = client.get("/api/image-proxy", params={"url": "http://x.com/a"}, headers={"X-Forwarded-For": "5.6.7.8"})
    assert other.status_code == 200


def test_route_logs_only_host_and_status(client, monkeypatch, caplog):
    monkeypatch.setattr(main, "fetch_image", lambda url: b"j")
    with caplog.at_level(logging.INFO, logger="uvicorn.error"):
        client.get("/api/image-proxy", params={"url": "https://pics.example.com/secret/path.png?token=abc"})
    assert [r.getMessage() for r in caplog.records] == ["image-proxy host=pics.example.com status=200"]


def test_busy_proxy_answers_429(client, monkeypatch):
    monkeypatch.setattr(main, "fetch_image", lambda url: b"j")
    monkeypatch.setattr(main, "_image_slots", threading.BoundedSemaphore(0))
    r = client.get("/api/image-proxy", params={"url": "http://x.com/a"})
    assert (r.status_code, r.json()) == (429, {"error": "Too many links at once, try again in a minute."})


def test_slot_is_released_after_each_fetch(client, monkeypatch):
    def fail(url):
        raise ProxyError("Couldn't reach that site.", 502)

    monkeypatch.setattr(main, "fetch_image", fail)
    monkeypatch.setattr(main, "_image_slots", threading.BoundedSemaphore(1))
    for _ in range(3):
        assert client.get("/api/image-proxy", params={"url": "http://x.com/a"}).status_code == 502


def test_rate_limit_keys_on_x_client_ip(client, monkeypatch):
    monkeypatch.setattr(main, "fetch_image", lambda url: b"j")
    forged = lambda n: {"X-Client-IP": "9.9.9.9", "X-Forwarded-For": f"10.0.0.{n}"}  # noqa: E731
    codes = [client.get("/api/image-proxy", params={"url": "http://x.com/a"}, headers=forged(n)).status_code
             for n in range(21)]
    assert codes[-1] == 429  # a forged X-Forwarded-For does not get a fresh allowance


def test_uvicorn_access_log_drops_the_proxy_url():
    f = next(f for f in logging.getLogger("uvicorn.access").filters if isinstance(f, main._HideImageProxy))

    def record(path):
        return logging.LogRecord("uvicorn.access", logging.INFO, "", 0, '%s - "%s %s HTTP/%s" %d',
                                 ("1.2.3.4:1", "GET", path, "1.1", 200), None)

    assert not f.filter(record("/api/image-proxy?url=http%3A%2F%2Fx.com%2Fa.png"))
    assert f.filter(record("/api/usage?range=7d"))


# ---- the real opener against local sockets (the proxy's own checks are bypassed: it is the
# time and size limits and the request itself that are tested) ----

def local_server(handler):
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(5)
    srv.settimeout(0.2)
    stop = threading.Event()

    def loop():
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except OSError:
                continue
            threading.Thread(target=handler, args=(conn,), daemon=True).start()

    threading.Thread(target=loop, daemon=True).start()
    return srv.getsockname()[1], lambda: (stop.set(), srv.close())


def real_fetch(port, deadline_s):
    deadline = time.monotonic() + deadline_s
    opener = lambda ip, p, scheme, host, path: image_proxy.default_opener(  # noqa: E731
        "127.0.0.1", port, scheme, host, path, deadline=deadline)
    return fetch_image("http://pics.example.com/a.png", resolve=public, opener=opener, deadline_s=deadline_s)


def read_request(conn):
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = conn.recv(4096)
        if not chunk:
            break
        data += chunk
    return data


def test_default_opener_sends_real_host_and_no_credentials():
    seen = []

    def handler(conn):
        seen.append(read_request(conn).decode().lower())
        body = image_bytes()
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\nConnection: close\r\n\r\n" % len(body) + body)
        conn.close()

    port, stop = local_server(handler)
    try:
        assert Image.open(BytesIO(real_fetch(port, 5))).format == "JPEG"
    finally:
        stop()
    head = seen[0]
    assert "host: pics.example.com\r\n" in head
    assert "cookie" not in head and "authorization" not in head
    assert "accept-encoding: identity" in head


def timed(port, deadline_s, limit):
    start = time.monotonic()
    with pytest.raises(ProxyError) as e:
        real_fetch(port, deadline_s)
    assert time.monotonic() - start < limit
    return e.value


def test_endless_404_body_does_not_hold_the_proxy():
    def handler(conn):
        read_request(conn)
        try:
            conn.sendall(b"HTTP/1.1 404 Not Found\r\n\r\n")
            while True:
                conn.sendall(b"x" * 65536)
        except OSError:
            pass

    port, stop = local_server(handler)
    try:
        assert timed(port, 5, 3).status == 502
    finally:
        stop()


def test_huge_content_length_streaming_is_413_at_once():
    def handler(conn):
        read_request(conn)
        try:
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 999999999\r\n\r\n")
            while True:
                conn.sendall(b"x" * 65536)
        except OSError:
            pass

    port, stop = local_server(handler)
    try:
        assert timed(port, 5, 3).status == 413
    finally:
        stop()


def test_slow_drip_hits_the_deadline():
    def handler(conn):
        read_request(conn)
        try:
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\n")
            while True:
                conn.sendall(b"x")
                time.sleep(0.2)
        except OSError:
            pass

    port, stop = local_server(handler)
    try:
        err = timed(port, 1, 3)
        assert (err.status, err.message) == (502, "Couldn't reach that site.")
    finally:
        stop()


def drip(prefix):
    def handler(conn):
        read_request(conn)
        try:
            for byte in prefix:
                conn.sendall(bytes([byte]))
                time.sleep(0.2)
            while True:
                conn.sendall(b"x")
                time.sleep(0.2)
        except OSError:
            pass

    return handler


@pytest.mark.parametrize("prefix", [b"HTTP/1.1 200 OK\r\nX-A: ", b"HTTP/1.1 200"])
def test_dripped_status_line_or_header_hits_the_deadline(prefix):
    port, stop = local_server(drip(prefix))
    try:
        err = timed(port, 1, 2)  # deadline_s + 1
        assert (err.status, err.message) == (502, "Couldn't reach that site.")
    finally:
        stop()


def test_slow_resolver_hits_the_deadline():
    def slow(host, port):
        time.sleep(3)
        return [(2, 1, 6, "", ("93.184.216.34", port))]

    start = time.monotonic()
    with pytest.raises(ProxyError) as e:
        fetch_image("http://x.com/a", resolve=slow, opener=never, deadline_s=0.5)
    assert e.value.status == 502 and time.monotonic() - start < 1.5
