import http.server
import json
import socket
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from inkflow import RoastCanvas, WebpageCanvas, ingest_html, ingest_url
from inkflow.cli import main as cli_main
from inkflow.ingest import _DNS_CACHE_TTL_S, _DNS_VALIDATION_CACHE, _render_via_playwright, validate_url


def _playwright_chromium_available() -> bool:
    try:
        import playwright.sync_api  # noqa: F401
    except Exception:
        return False
    return any(
        Path(exe).exists()
        for exe in ("/usr/bin/chromium", "/usr/bin/google-chrome", "/usr/bin/chromium-browser")
    )


class TestValidateUrl(unittest.TestCase):
    def test_rejects_disallowed_schemes_and_missing_hosts(self):
        bad_urls = [
            "",
            "   ",
            "file:///etc/passwd",
            "FILE:///etc/passwd",
            "data:text/html,<h1>hi</h1>",
            "javascript:alert(1)",
            "ftp://example.com/file.txt",
            "gopher://127.0.0.1:70/",
            "http://",
            "https:///only-a-path",
            "example.com/no-scheme",
        ]
        for url in bad_urls:
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    validate_url(url)

    def test_rejects_non_global_ip_literals(self):
        blocked_ips = [
            "http://127.0.0.1/",
            "http://127.0.0.1:8080/secret",
            "http://127.255.255.254/",
            "http://[::1]/",
            "http://[::1]:8000/",
            "http://10.0.0.1/",
            "http://172.16.0.1/",
            "http://192.168.1.10/",
            "http://169.254.169.254/latest/meta-data/",
            "http://[fe80::1]/",
            "http://[::ffff:127.0.0.1]/",
            "http://[::ffff:169.254.169.254]/",
            "http://[::ffff:10.0.0.1]/",
            "http://224.0.0.1/",
            "http://[ff02::1]/",
            "http://0.0.0.0/",
            "http://[::]/",
            "http://100.64.0.1/",
        ]
        for url in blocked_ips:
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    validate_url(url)

    def test_rejects_hostnames_resolving_to_non_global_ips(self):
        cases = [
            [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 80))],
            [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 80))],
            [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", 80, 0, 0))],
            [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 80)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", 80)),
            ],
        ]
        for fake_addrs in cases:
            with mock.patch("inkflow.ingest.socket.getaddrinfo", return_value=fake_addrs):
                with self.assertRaises(ValueError):
                    validate_url("http://internal.example.test/")

    def test_rejects_unresolvable_hostname(self):
        with mock.patch("inkflow.ingest.socket.getaddrinfo", side_effect=socket.gaierror("NXDOMAIN")):
            with self.assertRaises(ValueError):
                validate_url("https://nonexistent.invalid/")

    def test_allows_global_public_ip_and_hostname(self):
        self.assertEqual(validate_url("https://93.184.216.34/page"), "https://93.184.216.34/page")
        fake_public = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
            (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("2606:2800:220:1:248:1893:25c8:1946", 443, 0, 0)),
        ]
        with mock.patch("inkflow.ingest.socket.getaddrinfo", return_value=fake_public):
            self.assertEqual(validate_url("https://example.com/"), "https://example.com/")

    def test_ingest_url_rejects_before_launching_playwright(self):
        fake_sync_pw = mock.MagicMock()
        fake_pw_mod = types.ModuleType("playwright")
        fake_sync_mod = types.ModuleType("playwright.sync_api")
        fake_sync_mod.sync_playwright = fake_sync_pw
        fake_pw_mod.sync_api = fake_sync_mod

        with mock.patch.dict(
            sys.modules,
            {"playwright": fake_pw_mod, "playwright.sync_api": fake_sync_mod},
        ):
            with self.assertRaises(ValueError):
                ingest_url("file:///tmp/canary.txt")
            with self.assertRaises(ValueError):
                ingest_url("http://127.0.0.1:8080/")
            with self.assertRaises(ValueError):
                ingest_url("javascript:alert(1)")
            with self.assertRaises(ValueError):
                WebpageCanvas.from_url("file:///etc/passwd")
            with self.assertRaises(ValueError):
                RoastCanvas.from_url("http://169.254.169.254/latest/meta-data/")
            fake_sync_pw.assert_not_called()

    def test_cli_rejects_disallowed_schemes_and_loopback(self):
        with tempfile.TemporaryDirectory() as td:
            script_path = Path(td) / "script.json"
            script_path.write_text(json.dumps([]), encoding="utf-8")
            out_path = str(Path(td) / "out.png")

            with self.assertRaises(ValueError):
                cli_main(["roast", "file:///etc/passwd", "--script", str(script_path), "-o", out_path])
            with self.assertRaises(ValueError):
                cli_main(["annotate", "http://127.0.0.1:8080/", "--script", str(script_path), "-o", out_path])
            with self.assertRaises(ValueError):
                cli_main(["annotate", "data:text/html,hi", "--script", str(script_path), "-o", out_path])


class TestRouteHandlerUnit(unittest.TestCase):
    """Pure-unit tests for _render_via_playwright route interception (runs even without Playwright installed)."""

    def _run_with_fake_playwright(self, *, url=None, html=None, allow_network=True, allow_javascript=True, routes_to_simulate=()):
        import cv2
        import numpy as np

        ok, png_buf = cv2.imencode(".png", np.full((64, 64, 3), 255, dtype=np.uint8))
        assert ok
        png_bytes = png_buf.tobytes()

        captured = {"new_page_kwargs": None, "route_pattern": None, "aborted": [], "continued": [], "fulfilled": []}
        main_frame = object()

        class _FakePage:
            def __init__(self):
                self.main_frame = main_frame
                self._handler = None

            def route(self, pattern, handler):
                captured["route_pattern"] = pattern
                self._handler = handler

            def goto(self, target_url, **kwargs):
                for sim_route in routes_to_simulate:
                    self._handler(sim_route)
                if any(r.request.is_navigation_request() and r.request.frame == main_frame for r in captured["aborted"]):
                    raise RuntimeError("net::ERR_BLOCKED_BY_CLIENT")

            def set_content(self, content, **kwargs):
                for sim_route in routes_to_simulate:
                    self._handler(sim_route)

            def wait_for_timeout(self, ms):
                pass

            def evaluate(self, js):
                return [{"text": "Hello", "x0": 1.0, "y0": 1.0, "x1": 20.0, "y1": 15.0}]

            def screenshot(self, **kwargs):
                return png_bytes

        class _FakeBrowser:
            def new_page(self, **kwargs):
                captured["new_page_kwargs"] = kwargs
                return _FakePage()

            def close(self):
                pass

        class _FakePW:
            class chromium:
                @staticmethod
                def launch(**kwargs):
                    return _FakeBrowser()

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

        fake_pw_mod = types.ModuleType("playwright")
        fake_sync_mod = types.ModuleType("playwright.sync_api")
        fake_sync_mod.sync_playwright = lambda: _FakePW()
        fake_pw_mod.sync_api = fake_sync_mod

        with mock.patch.dict(sys.modules, {"playwright": fake_pw_mod, "playwright.sync_api": fake_sync_mod}):
            result = _render_via_playwright(
                url=url,
                html=html,
                allow_network=allow_network,
                allow_javascript=allow_javascript,
            )
        return result, captured

    def _make_fake_route(self, req_url, *, is_nav=False, frame=None, fetch_responses=None, captured=None):
        fetch_responses = list(fetch_responses or [])

        class _FakeReq:
            url = req_url
            method = "GET"

            def __init__(self):
                self.frame = frame

            def is_navigation_request(self):
                return is_nav

        class _FakeRoute:
            def __init__(self):
                self.request = _FakeReq()

            def abort(self, code="failed"):
                if captured is not None:
                    captured["aborted"].append(self)

            def continue_(self):
                if captured is not None:
                    captured["continued"].append(self)

            def fetch(self, **kwargs):
                return fetch_responses.pop(0)

            def fulfill(self, **kwargs):
                if captured is not None:
                    captured["fulfilled"].append(self)

        return _FakeRoute()

    def test_offline_html_disables_js_and_aborts_outbound_requests(self):
        probe_route = self._make_fake_route("http://93.184.216.34/tracker.png", is_nav=False)
        blank_route = self._make_fake_route("about:blank", is_nav=True)
        # Attach captured list via subclassing or inspect abort/continue via mock
        probe_route.abort = mock.MagicMock()
        blank_route.continue_ = mock.MagicMock()

        _, captured = self._run_with_fake_playwright(
            html="<html><body>Hi</body></html>",
            allow_network=False,
            allow_javascript=False,
            routes_to_simulate=[blank_route, probe_route],
        )
        self.assertEqual(captured["route_pattern"], "**/*")
        self.assertFalse(captured["new_page_kwargs"]["java_script_enabled"])
        blank_route.continue_.assert_called_once()
        probe_route.abort.assert_called_once_with("blockedbyclient")

    def test_redirect_to_private_ip_is_aborted(self):
        fake_resp = mock.MagicMock()
        fake_resp.status = 302
        fake_resp.headers = {"location": "http://169.254.169.254/latest/meta-data/"}

        nav_route = self._make_fake_route(
            "https://93.184.216.34/start",
            is_nav=True,
            fetch_responses=[fake_resp],
        )
        nav_route.abort = mock.MagicMock()
        nav_route.fulfill = mock.MagicMock()

        # Run with fake main_frame match by setting frame inside goto
        _, _ = self._run_with_fake_playwright(
            url="https://93.184.216.34/start",
            allow_network=True,
            allow_javascript=True,
            routes_to_simulate=[nav_route],
        )
        nav_route.abort.assert_called_once_with("blockedbyclient")
        nav_route.fulfill.assert_not_called()
        fake_resp.dispose.assert_called_once()


@unittest.skipUnless(_playwright_chromium_available(), "Playwright Chromium not available")
class TestPlaywrightRequestInterception(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hits: list[str] = []

        class _TestHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                cls.hits.append(self.path)
                port = self.server.server_address[1]
                if self.path == "/redir-loopback":
                    self.send_response(302)
                    self.send_header("Location", f"http://127.0.0.1:{port}/secret")
                    self.end_headers()
                elif self.path == "/redir-chain":
                    self.send_response(302)
                    self.send_header("Location", "/redir-loopback")
                    self.end_headers()
                elif self.path == "/redir-metadata":
                    self.send_response(302)
                    self.send_header("Location", "http://169.254.169.254/latest/meta-data/")
                    self.end_headers()
                elif self.path == "/redir-file":
                    self.send_response(302)
                    self.send_header("Location", "file:///etc/passwd")
                    self.end_headers()
                elif self.path == "/secret":
                    body = b"<html><body><h1>INKFLOW_SSRF_MARKER</h1></body></html>"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/subresource-page":
                    body = (
                        f"<html><body><h1>Public Page</h1>"
                        f'<img src="http://127.0.0.1:{port}/subresource-probe" />'
                        f"</body></html>"
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    body = b"<html><body><h1>INKFLOW_SSRF_MARKER</h1></body></html>"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            def log_message(self, *args):
                pass

        cls.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _TestHandler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.hits.clear()

    def test_ingest_url_blocks_loopback_and_file_uri(self):
        with self.assertRaises(ValueError):
            ingest_url(f"http://127.0.0.1:{self.port}/", timeout_ms=10000)
        self.assertEqual(self.hits, [])

        with tempfile.TemporaryDirectory() as td:
            canary = Path(td) / "canary.txt"
            canary.write_text("INKFLOW_FILE_MARKER", encoding="utf-8")
            with self.assertRaises(ValueError):
                ingest_url(canary.as_uri(), timeout_ms=10000)

    def test_ingest_url_blocks_redirects_to_internal_and_disallowed_targets(self):
        allowed_entry_urls = {
            f"http://127.0.0.1:{self.port}/redir-loopback",
            f"http://127.0.0.1:{self.port}/redir-chain",
            f"http://127.0.0.1:{self.port}/redir-metadata",
            f"http://127.0.0.1:{self.port}/redir-file",
        }
        real_validate = validate_url

        def _selective_validate(url: str, *, allow_private_network: bool = False) -> str:
            if url in allowed_entry_urls:
                return url
            return real_validate(url, allow_private_network=allow_private_network)

        with mock.patch("inkflow.ingest.validate_url", side_effect=_selective_validate):
            for path in ("/redir-loopback", "/redir-chain", "/redir-metadata", "/redir-file"):
                self.hits.clear()
                with self.subTest(path=path):
                    with self.assertRaises(ValueError):
                        ingest_url(f"http://127.0.0.1:{self.port}{path}", timeout_ms=10000)
                    self.assertNotIn("/secret", self.hits)

    def test_ingest_url_blocks_internal_subresources_on_allowed_page(self):
        allowed_page = f"http://127.0.0.1:{self.port}/subresource-page"
        real_validate = validate_url

        def _selective_validate(url: str, *, allow_private_network: bool = False) -> str:
            if url == allowed_page:
                return url
            return real_validate(url, allow_private_network=allow_private_network)

        with mock.patch("inkflow.ingest.validate_url", side_effect=_selective_validate):
            bgra, spans = ingest_url(allowed_page, timeout_ms=10000)
            self.assertEqual(bgra.shape[2], 4)
            texts = [s.text for s in spans.spans]
            self.assertIn("Public", texts)
            self.assertIn("Page", texts)
            self.assertNotIn("/subresource-probe", self.hits)

    def test_ingest_html_offline_blocks_network_and_javascript_by_default(self):
        html = (
            f"<html><body>"
            f"<h1>Offline Document</h1>"
            f'<p id="status">static</p>'
            f'<img src="http://127.0.0.1:{self.port}/html-probe" />'
            f'<script>'
            f'document.getElementById("status").textContent = "mutated";'
            f'fetch("http://127.0.0.1:{self.port}/js-probe");'
            f"</script>"
            f"</body></html>"
        )
        bgra, spans = ingest_html(html, use_browser=True)
        self.assertEqual(bgra.shape[2], 4)
        self.assertEqual(self.hits, [])
        texts = [s.text for s in spans.spans]
        self.assertIn("Offline", texts)
        self.assertIn("static", texts)
        self.assertNotIn("mutated", texts)

    def test_canvases_and_cli_inherit_protections_by_default(self):
        with self.assertRaises(ValueError):
            WebpageCanvas.from_url("file:///etc/passwd")
        with self.assertRaises(ValueError):
            WebpageCanvas.from_url(f"http://127.0.0.1:{self.port}/")
        with self.assertRaises(ValueError):
            RoastCanvas.from_url("http://169.254.169.254/latest/meta-data/")

        canvas = WebpageCanvas.from_html(
            f'<html><body><p>Canvas OK</p><img src="http://127.0.0.1:{self.port}/canvas-probe" /></body></html>',
            use_browser=True,
        )
        self.assertIsNotNone(canvas)
        self.assertEqual(self.hits, [])

        with tempfile.TemporaryDirectory() as td:
            script_path = Path(td) / "script.json"
            script_path.write_text(json.dumps([]), encoding="utf-8")
            out_path = str(Path(td) / "out.png")

            with self.assertRaises(ValueError):
                cli_main(["roast", "file:///etc/passwd", "--script", str(script_path), "-o", out_path])
            with self.assertRaises(ValueError):
                cli_main(["annotate", f"http://127.0.0.1:{self.port}/", "--script", str(script_path), "-o", out_path])
            self.assertEqual(self.hits, [])


class TestDnsValidationCacheUnit(unittest.TestCase):
    """Unit and security regression tests for the per-session short-TTL DNS validation cache."""

    _PUBLIC_ADDRS = [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
    ]

    def _run_ingest_url_with_fake_playwright(self, entry_url, route_specs):
        import cv2
        import numpy as np

        ok, png_buf = cv2.imencode(".png", np.full((32, 32, 3), 255, dtype=np.uint8))
        assert ok
        png_bytes = png_buf.tobytes()

        main_frame = object()
        aborted = []
        fulfilled = []

        class _FakeReq:
            def __init__(self, req_url, is_nav):
                self.url = req_url
                self.method = "GET"
                self.frame = main_frame if is_nav else object()
                self._is_nav = is_nav

            def is_navigation_request(self):
                return self._is_nav

        class _FakeRoute:
            def __init__(self, req_url, is_nav, responses):
                self.request = _FakeReq(req_url, is_nav)
                self._responses = list(responses)

            def abort(self, code="failed"):
                aborted.append((self.request.url, code))

            def continue_(self):
                pass

            def fetch(self, **kwargs):
                return self._responses.pop(0)

            def fulfill(self, **kwargs):
                fulfilled.append(self.request.url)

        class _FakePage:
            def __init__(self):
                self.main_frame = main_frame
                self._handler = None

            def route(self, pattern, handler):
                self._handler = handler

            def goto(self, target_url, **kwargs):
                for req_url, is_nav, responses in route_specs:
                    self._handler(_FakeRoute(req_url, is_nav, responses))
                if any(
                    req_url == entry_url and code == "blockedbyclient"
                    for req_url, code in aborted
                ):
                    raise RuntimeError("net::ERR_BLOCKED_BY_CLIENT")

            def wait_for_timeout(self, ms):
                pass

            def evaluate(self, js):
                return [{"text": "Cached", "x0": 1.0, "y0": 1.0, "x1": 20.0, "y1": 15.0}]

            def screenshot(self, **kwargs):
                return png_bytes

        class _FakeBrowser:
            def new_page(self, **kwargs):
                return _FakePage()

            def close(self):
                pass

        class _FakePW:
            class chromium:
                @staticmethod
                def launch(**kwargs):
                    return _FakeBrowser()

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

        fake_pw_mod = types.ModuleType("playwright")
        fake_sync_mod = types.ModuleType("playwright.sync_api")
        fake_sync_mod.sync_playwright = lambda: _FakePW()
        fake_pw_mod.sync_api = fake_sync_mod

        with mock.patch.dict(sys.modules, {"playwright": fake_pw_mod, "playwright.sync_api": fake_sync_mod}):
            result = ingest_url(entry_url)
        return result, aborted, fulfilled

    @staticmethod
    def _ok_resp():
        resp = mock.MagicMock()
        resp.status = 200
        resp.headers = {}
        return resp

    def test_same_origin_assets_resolve_dns_once_per_unique_host_and_reset_between_sessions(self):
        n_assets = 25
        entry_url = "https://Docs.Example.COM/guide"
        route_specs = [(entry_url, True, [self._ok_resp()])] + [
            (f"https://docs.example.com/static/asset-{i}.png", False, [self._ok_resp()])
            for i in range(n_assets)
        ]

        with mock.patch("inkflow.ingest.socket.getaddrinfo", return_value=self._PUBLIC_ADDRS) as mock_dns:
            _, aborted, fulfilled = self._run_ingest_url_with_fake_playwright(entry_url, route_specs)
            self.assertEqual(aborted, [])
            self.assertEqual(len(fulfilled), n_assets + 1)
            # 1 lookup for the unique host instead of N + 3
            self.assertEqual(mock_dns.call_count, 1)
            # Session cache must be cleared after ingest_url returns
            self.assertIsNone(_DNS_VALIDATION_CACHE.get())

            # A second sequential ingest_url session starts with an empty cache
            _, aborted2, fulfilled2 = self._run_ingest_url_with_fake_playwright(entry_url, route_specs)
            self.assertEqual(aborted2, [])
            self.assertEqual(len(fulfilled2), n_assets + 1)
            self.assertEqual(mock_dns.call_count, 2)
            self.assertIsNone(_DNS_VALIDATION_CACHE.get())

    def test_distinct_hosts_and_ports_resolve_once_each(self):
        entry_url = "https://example.com/page"
        route_specs = [
            (entry_url, True, [self._ok_resp()]),
            ("https://example.com/a.css", False, [self._ok_resp()]),
            ("https://cdn.example.com/b.js", False, [self._ok_resp()]),
            ("https://cdn.example.com/c.js", False, [self._ok_resp()]),
            ("http://example.com:8080/d.png", False, [self._ok_resp()]),
            ("http://example.com:8080/e.png", False, [self._ok_resp()]),
        ]

        with mock.patch("inkflow.ingest.socket.getaddrinfo", return_value=self._PUBLIC_ADDRS) as mock_dns:
            _, aborted, fulfilled = self._run_ingest_url_with_fake_playwright(entry_url, route_specs)
            self.assertEqual(aborted, [])
            self.assertEqual(len(fulfilled), len(route_specs))
            # 3 unique (host, port) pairs: (example.com, 443), (cdn.example.com, 443), (example.com, 8080)
            self.assertEqual(mock_dns.call_count, 3)

    def test_expired_ttl_reruns_dns_and_blocks_rebinding(self):
        now = [100.0]
        dns_results = [
            [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))],
            [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))],
        ]

        cache: dict = {}
        token = _DNS_VALIDATION_CACHE.set(cache)
        try:
            with (
                mock.patch("inkflow.ingest.time.monotonic", side_effect=lambda: now[0]),
                mock.patch("inkflow.ingest.socket.getaddrinfo", side_effect=dns_results) as mock_dns,
            ):
                # First call resolves and populates cache
                self.assertEqual(validate_url("https://rebind.example.test/a"), "https://rebind.example.test/a")
                self.assertEqual(mock_dns.call_count, 1)

                # Within TTL: served from cache without calling getaddrinfo
                now[0] += _DNS_CACHE_TTL_S - 1.0
                self.assertEqual(validate_url("https://rebind.example.test/b"), "https://rebind.example.test/b")
                self.assertEqual(mock_dns.call_count, 1)

                # Past TTL: re-runs getaddrinfo and blocks newly returned private IP
                now[0] += 2.0
                with self.assertRaises(ValueError):
                    validate_url("https://rebind.example.test/c")
                self.assertEqual(mock_dns.call_count, 2)
                self.assertNotIn(("rebind.example.test", 443), cache)
        finally:
            cache.clear()
            _DNS_VALIDATION_CACHE.reset(token)

    def test_failed_and_non_global_dns_results_never_cache(self):
        cache: dict = {}
        token = _DNS_VALIDATION_CACHE.set(cache)
        try:
            # Non-global IP must never be cached
            private_addrs = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", 443))]
            with mock.patch("inkflow.ingest.socket.getaddrinfo", return_value=private_addrs) as mock_dns:
                for _ in range(2):
                    with self.assertRaises(ValueError):
                        validate_url("https://private.example.test/")
                self.assertEqual(mock_dns.call_count, 2)
                self.assertEqual(cache, {})

            # DNS resolution error must never be cached
            with mock.patch("inkflow.ingest.socket.getaddrinfo", side_effect=socket.gaierror("NXDOMAIN")) as mock_dns:
                for _ in range(2):
                    with self.assertRaises(ValueError):
                        validate_url("https://missing.example.test/")
                self.assertEqual(mock_dns.call_count, 2)
                self.assertEqual(cache, {})
        finally:
            cache.clear()
            _DNS_VALIDATION_CACHE.reset(token)

    def test_standalone_validate_url_does_not_cache_across_calls(self):
        self.assertIsNone(_DNS_VALIDATION_CACHE.get())
        with mock.patch("inkflow.ingest.socket.getaddrinfo", return_value=self._PUBLIC_ADDRS) as mock_dns:
            validate_url("https://example.com/one")
            validate_url("https://example.com/two")
            self.assertEqual(mock_dns.call_count, 2)

    def test_cached_host_still_blocks_redirects_to_private_ips_and_disallowed_schemes(self):
        entry_url = "https://public.example.test/start"
        for target in (
            "http://169.254.169.254/latest/meta-data/",
            "http://127.0.0.1:8080/admin",
            "file:///etc/passwd",
            "javascript:alert(1)",
        ):
            with self.subTest(redirect_target=target):
                redir_resp = mock.MagicMock()
                redir_resp.status = 302
                redir_resp.headers = {"location": target}
                route_specs = [(entry_url, True, [redir_resp])]

                with mock.patch("inkflow.ingest.socket.getaddrinfo", return_value=self._PUBLIC_ADDRS) as mock_dns:
                    with self.assertRaises(ValueError):
                        self._run_ingest_url_with_fake_playwright(entry_url, route_specs)
                    self.assertEqual(mock_dns.call_count, 1)
                    redir_resp.dispose.assert_called_once()
                    self.assertIsNone(_DNS_VALIDATION_CACHE.get())


@unittest.skipUnless(_playwright_chromium_available(), "Playwright Chromium not available")
class TestPlaywrightDnsCacheConcurrency(unittest.TestCase):
    """Concurrency regression test verifying parallel same-origin fetches overlap under DNS latency."""

    def test_same_origin_subresources_overlap_under_simulated_dns_latency(self):
        n_assets = 20
        dns_latency_s = 0.025
        asset_delay_s = 0.060

        lock = threading.Lock()
        in_flight = 0
        peak_concurrency = 0
        assets_served = 0
        dns_calls = 0

        class _ConcurrencyHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self):
                nonlocal in_flight, peak_concurrency, assets_served
                if self.path == "/page":
                    imgs = "".join(
                        f'<img src="/asset/{i}.png" width="4" height="4" />'
                        for i in range(n_assets)
                    )
                    body = f"<html><body><h1>Parallel</h1>{imgs}</body></html>".encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if self.path.startswith("/asset/"):
                    with lock:
                        in_flight += 1
                        if in_flight > peak_concurrency:
                            peak_concurrency = in_flight
                    try:
                        time.sleep(asset_delay_s)
                        body = (
                            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
                            b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
                            b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
                        )
                        self.send_response(200)
                        self.send_header("Content-Type", "image/png")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                    finally:
                        with lock:
                            in_flight -= 1
                            assets_served += 1
                    return

                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args):
                pass

        class _HighBacklogServer(http.server.ThreadingHTTPServer):
            request_queue_size = 128

        httpd = _HighBacklogServer(("127.0.0.1", 0), _ConcurrencyHandler)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()

        real_getaddrinfo = socket.getaddrinfo

        def _slow_dns(host, port_arg, *args, **kwargs):
            nonlocal dns_calls
            if host == "localhost":
                with lock:
                    dns_calls += 1
                time.sleep(dns_latency_s)
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", int(port_arg or 80)))]
            return real_getaddrinfo(host, port_arg, *args, **kwargs)

        try:
            with mock.patch("inkflow.ingest.socket.getaddrinfo", side_effect=_slow_dns):
                bgra, spans = ingest_url(f"http://localhost:{port}/page", timeout_ms=15000)
        finally:
            httpd.shutdown()
            httpd.server_close()

        self.assertEqual(bgra.shape[2], 4)
        self.assertIn("Parallel", [s.text for s in spans.spans])
        self.assertEqual(assets_served, n_assets)
        # With per-session DNS caching, localhost is resolved once; without caching it is N + 3 (23)
        self.assertEqual(dns_calls, 1)
        # Without caching, 25ms blocking DNS serializes fetches to ~2-3 in-flight; with caching, >=10 overlap
        self.assertGreaterEqual(peak_concurrency, 10)
        self.assertIsNone(_DNS_VALIDATION_CACHE.get())


if __name__ == "__main__":
    unittest.main()
