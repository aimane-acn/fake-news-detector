import asyncio
import gzip
import os
import socket
import unittest
import zlib
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpcore
import httpx
from fastapi.testclient import TestClient

import main_onnx


class TestSSRFAndIPValidation(unittest.TestCase):
    def setUp(self):
        self.scraper = main_onnx.NewsScraper()

    def test_is_public_ip_blocks_non_public_addresses(self):
        blocked_ips = [
            "127.0.0.1",
            "10.0.0.1",
            "172.16.0.1",
            "192.168.1.1",
            "169.254.169.254",
            "100.64.0.1",
            "0.0.0.0",
            "224.0.0.1",
            "::1",
            "fe80::1",
            "fe80::1%eth0",
            "fc00::1",
            "::ffff:127.0.0.1",
            "::ffff:169.254.169.254",
            "not-an-ip",
        ]
        for ip in blocked_ips:
            with self.subTest(ip=ip):
                self.assertFalse(main_onnx.is_public_ip(ip))

    def test_is_public_ip_allows_public_addresses(self):
        allowed_ips = [
            "8.8.8.8",
            "151.101.0.81",
            "93.184.216.34",
            "2606:4700:4700::1111",
        ]
        for ip in allowed_ips:
            with self.subTest(ip=ip):
                self.assertTrue(main_onnx.is_public_ip(ip))

    def test_validate_url_allows_whitelisted_domains(self):
        self.assertEqual(
            self.scraper.validate_url("https://www.bbc.com/news/world-123"),
            "https://www.bbc.com/news/world-123",
        )
        self.assertEqual(
            self.scraper.validate_url("http://reuters.com/article/test"),
            "http://reuters.com/article/test",
        )

    def test_validate_url_blocks_ssrf_and_invalid_inputs(self):
        bad_urls = [
            "file:///etc/passwd",
            "ftp://bbc.com/file",
            "http://localhost/admin",
            "http://127.0.0.1/admin",
            "http://[::1]/admin",
            "http://169.254.169.254/latest/meta-data/",
            "https://8.8.8.8/news",
            "https://user:pass@www.bbc.com/news",
            "https://www.bbc.com:8443/news",
            "https://evilbbc.com/news",
            "https://example.com/news",
        ]
        for url in bad_urls:
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    self.scraper.validate_url(url)


class TestDNSRebindingProtection(unittest.TestCase):
    def test_connect_tcp_pins_validated_public_ip(self):
        async def run():
            inner = MagicMock(spec=httpcore.AsyncNetworkBackend)
            fake_stream = MagicMock(spec=httpcore.AsyncNetworkStream)
            inner.connect_tcp = AsyncMock(return_value=fake_stream)

            backend = main_onnx.SSRFProtectedNetworkBackend(inner=inner)

            fake_addrinfo = [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("151.101.0.81", 443))
            ]

            with patch.object(
                asyncio.get_running_loop(),
                "getaddrinfo",
                new=AsyncMock(return_value=fake_addrinfo),
            ):
                stream = await backend.connect_tcp("www.bbc.com", 443, timeout=5.0)

            self.assertIs(stream, fake_stream)
            inner.connect_tcp.assert_awaited_once_with(
                host="151.101.0.81",
                port=443,
                timeout=5.0,
                local_address=None,
                socket_options=None,
            )

        asyncio.run(run())

    def test_connect_tcp_blocks_dns_rebinding_to_private_ip(self):
        async def run():
            inner = MagicMock(spec=httpcore.AsyncNetworkBackend)
            inner.connect_tcp = AsyncMock()
            backend = main_onnx.SSRFProtectedNetworkBackend(inner=inner)

            # Simulate DNS rebinding returning loopback or metadata IP
            for evil_ip in ("127.0.0.1", "169.254.169.254", "::1"):
                fake_addrinfo = [
                    (socket.AF_INET, socket.SOCK_STREAM, 6, "", (evil_ip, 443))
                ]
                with patch.object(
                    asyncio.get_running_loop(),
                    "getaddrinfo",
                    new=AsyncMock(return_value=fake_addrinfo),
                ):
                    with self.assertRaises(ValueError):
                        await backend.connect_tcp("www.bbc.com", 443)

            inner.connect_tcp.assert_not_awaited()

        asyncio.run(run())

    def test_connect_tcp_blocks_mixed_public_and_private_dns_records(self):
        async def run():
            inner = MagicMock(spec=httpcore.AsyncNetworkBackend)
            inner.connect_tcp = AsyncMock()
            backend = main_onnx.SSRFProtectedNetworkBackend(inner=inner)

            fake_addrinfo = [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("151.101.0.81", 443)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", 443)),
            ]
            with patch.object(
                asyncio.get_running_loop(),
                "getaddrinfo",
                new=AsyncMock(return_value=fake_addrinfo),
            ):
                with self.assertRaises(ValueError):
                    await backend.connect_tcp("www.bbc.com", 443)

            inner.connect_tcp.assert_not_awaited()

        asyncio.run(run())


class TestScraperRedirectsAndLimits(unittest.TestCase):
    def setUp(self):
        self.scraper = main_onnx.NewsScraper()

    def test_redirect_to_disallowed_domain_is_blocked(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                302,
                headers={"Location": "http://127.0.0.1/secret"},
                request=request,
            )

        client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            follow_redirects=False,
        )

        with patch.object(self.scraper, "_build_client", return_value=client):
            with self.assertRaises(ValueError) as ctx:
                asyncio.run(self.scraper.scrape_async("https://www.bbc.com/news/test"))

        self.assertIn("not allowed", str(ctx.exception).lower())

    def test_valid_redirect_within_whitelist_succeeds(self):
        html = (
            "<html><head><title>World News</title></head>"
            "<body><article><h1>Headline</h1>"
            "<p>This is a sufficiently long article paragraph with real news content "
            "exceeding fifty characters easily.</p></article></body></html>"
        )

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/old":
                return httpx.Response(
                    301,
                    headers={"Location": "https://www.bbc.com/new"},
                    request=request,
                )
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html; charset=utf-8"},
                stream=httpx.ByteStream(html.encode("utf-8")),
                request=request,
            )

        client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            follow_redirects=False,
        )

        with patch.object(self.scraper, "_build_client", return_value=client):
            article = asyncio.run(
                self.scraper.scrape_async("https://www.bbc.com/old")
            )

        self.assertEqual(article.title, "Headline")
        self.assertEqual(article.url, "https://www.bbc.com/new")
        self.assertIn("sufficiently long article paragraph", article.content)

    def test_too_many_redirects_raises_value_error(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                302,
                headers={"Location": "https://www.bbc.com/loop"},
                request=request,
            )

        client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            follow_redirects=False,
        )

        with patch.object(self.scraper, "_build_client", return_value=client):
            with self.assertRaises(ValueError) as ctx:
                asyncio.run(self.scraper.scrape_async("https://www.bbc.com/loop"))

        self.assertIn("Too many redirects", str(ctx.exception))

    def test_content_length_exceeding_limit_is_rejected_before_streaming(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={
                    "Content-Type": "text/html",
                    "Content-Length": str(main_onnx.NewsScraper.MAX_RESPONSE_SIZE + 100),
                },
                content=b"small",
                request=request,
            )

        client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            follow_redirects=False,
        )

        with patch.object(self.scraper, "_build_client", return_value=client):
            with self.assertRaises(ValueError) as ctx:
                asyncio.run(self.scraper.scrape_async("https://www.bbc.com/huge"))

        self.assertIn("too large", str(ctx.exception).lower())

    def test_streaming_body_exceeding_limit_is_rejected(self):
        oversized = b"a" * (main_onnx.NewsScraper.MAX_RESPONSE_SIZE + 1024)

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                content=oversized,
                request=request,
            )

        client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            follow_redirects=False,
        )

        with patch.object(self.scraper, "_build_client", return_value=client):
            with self.assertRaises(ValueError) as ctx:
                asyncio.run(self.scraper.scrape_async("https://www.bbc.com/stream-huge"))

        self.assertIn("too large", str(ctx.exception).lower())

    def test_decompressed_gzip_exceeding_limit_is_rejected(self):
        # Compressed gzip payload is tiny (< 20 KB), but decompressed > MAX_RESPONSE_SIZE
        raw_html = b"<html><body><p>" + (b"x" * (main_onnx.NewsScraper.MAX_RESPONSE_SIZE + 4096)) + b"</p></body></html>"
        compressed = gzip.compress(raw_html)
        self.assertLess(len(compressed), main_onnx.NewsScraper.MAX_RESPONSE_SIZE)

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={
                    "Content-Type": "text/html",
                    "Content-Encoding": "gzip",
                    "Content-Length": str(len(compressed)),
                },
                stream=httpx.ByteStream(compressed),
                request=request,
            )

        client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            follow_redirects=False,
        )

        with patch.object(self.scraper, "_build_client", return_value=client):
            with self.assertRaises(ValueError) as ctx:
                asyncio.run(self.scraper.scrape_async("https://www.cnn.com/gzip-bomb"))

        self.assertIn("too large", str(ctx.exception).lower())

    def test_large_page_under_5mib_with_heavy_scripts_succeeds(self):
        heavy_script = "<script>window.__DATA__='" + ("a" * (3 * 1024 * 1024)) + "';</script>"
        html = (
            "<html><head><title>CNN Article</title>"
            + heavy_script
            + "</head><body><article><h1>Breaking News</h1>"
            "<p>Officials announced new economic measures on Monday after a lengthy "
            "review of inflation and trade data.</p></article></body></html>"
        )

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html; charset=utf-8"},
                stream=httpx.ByteStream(html.encode("utf-8")),
                request=request,
            )

        client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            follow_redirects=False,
        )

        with patch.object(self.scraper, "_build_client", return_value=client):
            article = asyncio.run(self.scraper.scrape_async("https://www.cnn.com/2026/11/30/news"))

        self.assertEqual(article.title, "Breaking News")
        self.assertIn("new economic measures", article.content)
        self.assertNotIn("__DATA__", article.content)


class TestResponseSizeConfig(unittest.TestCase):
    def test_max_response_size_mb_env_and_ceiling(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MAX_RESPONSE_SIZE_MB", None)
            self.assertEqual(main_onnx.resolve_max_response_size_bytes(), 5 * 1024 * 1024)

        with patch.dict(os.environ, {"MAX_RESPONSE_SIZE_MB": "3"}):
            self.assertEqual(main_onnx.resolve_max_response_size_bytes(), 3 * 1024 * 1024)

        with patch.dict(os.environ, {"MAX_RESPONSE_SIZE_MB": "50"}):
            self.assertEqual(
                main_onnx.resolve_max_response_size_bytes(),
                int(main_onnx.MAX_RESPONSE_SIZE_MB_CAP * 1024 * 1024),
            )

        with patch.dict(os.environ, {"MAX_RESPONSE_SIZE_MB": "0"}):
            self.assertEqual(
                main_onnx.resolve_max_response_size_bytes(),
                int(main_onnx.MIN_RESPONSE_SIZE_MB * 1024 * 1024),
            )

        with patch.dict(os.environ, {"MAX_RESPONSE_SIZE_MB": "invalid"}):
            self.assertEqual(main_onnx.resolve_max_response_size_bytes(), 5 * 1024 * 1024)


class TestAPIEndpointsAndTextAnalysisPreservation(unittest.TestCase):
    def test_text_analysis_works_when_scraping_disabled_and_enabled(self):
        with TestClient(main_onnx.app) as client:
            # 1. Text Analysis must work normally
            resp = client.post(
                "/predict",
                json={
                    "text": (
                        "The central bank published its latest monetary policy report "
                        "on Wednesday discussing inflation and economic growth."
                    )
                },
            )
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertIn(body["label"], {"FAKE", "RELIABLE"})
            self.assertEqual(body["runtime"], "ONNX Runtime")

            # 2. When ENABLE_URL_SCRAPING is False, /predict-url returns 503 with detail
            with patch.object(main_onnx, "ENABLE_URL_SCRAPING", False):
                resp_disabled = client.post(
                    "/predict-url",
                    json={"url": "https://www.bbc.com/news/world-123"},
                )
                self.assertEqual(resp_disabled.status_code, 503)
                self.assertIn("temporarily disabled", resp_disabled.json()["detail"])

            # 3. When ENABLE_URL_SCRAPING is True and site blocks (403), return 400 + guidance
            with patch.object(main_onnx, "ENABLE_URL_SCRAPING", True):
                req = httpx.Request("GET", "https://www.bbc.com/news/blocked")
                err_resp = httpx.Response(403, request=req)
                with patch.object(
                    main_onnx.scraper,
                    "scrape_async",
                    new=AsyncMock(
                        side_effect=httpx.HTTPStatusError(
                            "Forbidden", request=req, response=err_resp
                        )
                    ),
                ):
                    resp_blocked = client.post(
                        "/predict-url",
                        json={"url": "https://www.bbc.com/news/blocked"},
                    )
                    self.assertEqual(resp_blocked.status_code, 400)
                    self.assertIn("Text Analysis", resp_blocked.json()["detail"])

            # 4. When ENABLE_URL_SCRAPING is True and scraping succeeds, return 200
            with patch.object(main_onnx, "ENABLE_URL_SCRAPING", True):
                fake_article = main_onnx.Article(
                    title="Central Bank Report",
                    content=(
                        "The central bank published its latest monetary policy report "
                        "on Wednesday discussing inflation and growth projections."
                    ),
                    url="https://www.bbc.com/news/world-123",
                    source="www.bbc.com",
                )
                with patch.object(
                    main_onnx.scraper,
                    "scrape_async",
                    new=AsyncMock(return_value=fake_article),
                ):
                    resp_ok = client.post(
                        "/predict-url",
                        json={"url": "https://www.bbc.com/news/world-123"},
                    )
                    self.assertEqual(resp_ok.status_code, 200)
                    data = resp_ok.json()
                    self.assertIn(data["label"], {"FAKE", "RELIABLE"})
                    self.assertEqual(data["source"], "www.bbc.com")

    def test_frontend_checks_health_and_scraping_flag(self):
        html = Path("templates/index.html").read_text(encoding="utf-8")
        self.assertIn("/health", html)
        self.assertIn("url_scraping_enabled", html)
        self.assertIn("Text Analysis", html)
        self.assertIn("128 tokens", html)
        self.assertIn("Retry-After", html)


class TestRateLimitingAndProxyHeaders(unittest.TestCase):
    def test_sliding_window_quota_reset_cleanup_and_max_clients(self):
        now = [1000.0]
        limiter = main_onnx.SlidingWindowRateLimiter(
            global_limit=100,
            max_clients=3,
            clock=lambda: now[0],
        )

        # Fill 3 distinct clients
        limiter.check("predict", "1.1.1.1", 2)
        limiter.check("predict", "1.1.1.1", 2)
        with self.assertRaises(main_onnx.HTTPException) as ctx:
            limiter.check("predict", "1.1.1.1", 2)
        self.assertEqual(ctx.exception.status_code, 429)
        self.assertIn("Retry-After", ctx.exception.headers)

        limiter.check("predict", "2.2.2.2", 2)
        limiter.check("predict", "3.3.3.3", 2)
        # Adding a 4th client must keep bucket count bounded to max_clients=3
        limiter.check("predict", "4.4.4.4", 2)
        self.assertLessEqual(len(limiter._client_buckets), 3)

        # Advance clock past 60s window -> quota resets & expired entries clean up
        now[0] += 61.0
        limiter.check("predict", "1.1.1.1", 2)

    def test_spoofed_x_forwarded_for_ignored_when_untrusted(self):
        scope = {
            "type": "http",
            "headers": [
                (b"x-forwarded-for", b"203.0.113.9, 198.51.100.2"),
                (b"x-real-ip", b"203.0.113.9"),
            ],
            "client": ("10.0.0.2", 12345),
        }
        req = main_onnx.Request(scope)
        with patch.object(main_onnx, "TRUST_PROXY_HEADERS", False):
            self.assertEqual(main_onnx.get_client_identifier(req), "10.0.0.2")

        with patch.object(main_onnx, "TRUST_PROXY_HEADERS", True):
            # Rightmost valid IP is used (proxy-appended), resisting leftmost spoof
            self.assertEqual(main_onnx.get_client_identifier(req), "198.51.100.2")

    def test_endpoints_rate_limiting_and_exempt_routes(self):
        fresh_limiter = main_onnx.SlidingWindowRateLimiter(
            global_limit=50, max_clients=100
        )
        with (
            patch.object(main_onnx, "rate_limiter", fresh_limiter),
            patch.object(main_onnx, "RATE_LIMIT_PREDICT_PER_MIN", 2),
            patch.object(main_onnx, "RATE_LIMIT_URL_PER_MIN", 1),
            patch.object(main_onnx, "ENABLE_URL_SCRAPING", True),
            TestClient(main_onnx.app) as client,
        ):
            payload = {
                "text": "The central bank published its quarterly monetary report today."
            }
            self.assertEqual(client.post("/predict", json=payload).status_code, 200)
            self.assertEqual(client.post("/predict", json=payload).status_code, 200)
            r429 = client.post("/predict", json=payload)
            self.assertEqual(r429.status_code, 429)
            self.assertIn("Retry-After", r429.headers)

            # /health and /metrics must remain accessible
            h = client.get("/health")
            self.assertEqual(h.status_code, 200)
            self.assertEqual(h.json()["status"], "ok")
            self.assertEqual(client.get("/metrics").status_code, 200)

            # /predict-url has its own limit (1/min)
            fake_art = main_onnx.Article(
                title="Report",
                content="The central bank published its quarterly monetary report today with full details.",
                url="https://www.bbc.com/news/test",
                source="www.bbc.com",
            )
            with patch.object(
                main_onnx.scraper, "scrape_async", new=AsyncMock(return_value=fake_art)
            ):
                self.assertEqual(
                    client.post(
                        "/predict-url", json={"url": "https://www.bbc.com/news/test"}
                    ).status_code,
                    200,
                )
                r_url_429 = client.post(
                    "/predict-url", json={"url": "https://www.bbc.com/news/test"}
                )
                self.assertEqual(r_url_429.status_code, 429)


class TestRequestSizeAndCompressionHardening(unittest.TestCase):
    def test_oversized_request_with_content_length_returns_413(self):
        with TestClient(main_onnx.app) as client:
            big_text = "a" * (main_onnx.MAX_REQUEST_BODY_BYTES + 1024)
            resp = client.post("/predict", json={"text": big_text})
            self.assertEqual(resp.status_code, 413)
            self.assertIn("too large", resp.json()["detail"].lower())

    def test_oversized_streaming_request_without_content_length_returns_413(self):
        async def run():
            called = False

            async def dummy_app(scope, receive, send):
                nonlocal called
                called = True
                while True:
                    msg = await receive()
                    if not msg.get("more_body", False):
                        break

            mw = main_onnx.RequestSizeLimitMiddleware(dummy_app, max_bytes=100)
            chunks = [
                {"type": "http.request", "body": b"a" * 60, "more_body": True},
                {"type": "http.request", "body": b"b" * 60, "more_body": False},
            ]

            async def receive():
                return chunks.pop(0)

            sent = []

            async def send(msg):
                sent.append(msg)

            scope = {"type": "http", "method": "POST", "headers": []}
            await mw(scope, receive, send)
            self.assertTrue(called)
            self.assertEqual(sent[0]["status"], 413)

        asyncio.run(run())

    def test_unsupported_content_encoding_is_rejected(self):
        scraper = main_onnx.NewsScraper()

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html", "Content-Encoding": "br"},
                content=b"compressed-brotli-bytes",
                request=request,
            )

        client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler), follow_redirects=False
        )
        with patch.object(scraper, "_build_client", return_value=client):
            with self.assertRaises(ValueError) as ctx:
                asyncio.run(scraper.scrape_async("https://www.bbc.com/news/br"))
        self.assertIn("unsupported content encoding", str(ctx.exception).lower())

    def test_deflate_compression_is_supported_and_bounded(self):
        scraper = main_onnx.NewsScraper()
        html = (
            b"<html><head><title>Deflate Test</title></head><body><article>"
            b"<p>This is a valid deflate compressed news article with enough words to pass validation.</p>"
            b"</article></body></html>"
        )
        compressed = zlib.compress(html)

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html", "Content-Encoding": "deflate"},
                stream=httpx.ByteStream(compressed),
                request=request,
            )

        client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler), follow_redirects=False
        )
        with patch.object(scraper, "_build_client", return_value=client):
            art = asyncio.run(scraper.scrape_async("https://www.bbc.com/news/deflate"))
        self.assertEqual(art.title, "Deflate Test")


class TestConcurrencyTimeoutsAndModelMapping(unittest.TestCase):
    def test_timeout_on_predict_url_returns_504(self):
        with (
            patch.object(main_onnx, "ENABLE_URL_SCRAPING", True),
            patch.object(
                main_onnx.scraper,
                "scrape_async",
                new=AsyncMock(side_effect=asyncio.TimeoutError()),
            ),
            TestClient(main_onnx.app) as client,
        ):
            resp = client.post(
                "/predict-url", json={"url": "https://www.bbc.com/news/slow"}
            )
            self.assertEqual(resp.status_code, 504)

    def test_shielded_threadpool_holds_semaphore_until_thread_completes(self):
        async def run():
            sem = asyncio.Semaphore(1)
            finished = False

            def slow_work():
                nonlocal finished
                import time as _t

                _t.sleep(0.15)
                finished = True
                return "done"

            async def cancelled_caller():
                async with main_onnx.acquire_slot(sem, timeout=1.0):
                    return await main_onnx.run_in_threadpool_shielded(slow_work)

            task = asyncio.create_task(cancelled_caller())
            await asyncio.sleep(0.03)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            # Semaphore must NOT be released before slow_work actually finishes
            self.assertTrue(finished)
            self.assertFalse(sem.locked())

        asyncio.run(run())

    def test_busy_semaphore_fails_fast_with_503(self):
        async def run():
            sem = asyncio.Semaphore(1)
            await sem.acquire()
            try:
                with self.assertRaises(main_onnx.HTTPException) as ctx:
                    async with main_onnx.acquire_slot(sem, timeout=0.05):
                        pass
                self.assertEqual(ctx.exception.status_code, 503)
            finally:
                sem.release()

        asyncio.run(run())

    def test_class_mapping_and_prediction_consistency(self):
        with TestClient(main_onnx.app):
            self.assertTrue(main_onnx.classifier.is_trained)
            fake_like = "BREAKING: Aliens secretly control all governments! Wake up sheeple!!!"
            real_like = "The central bank published its quarterly monetary policy report on Wednesday."
            l1, c1 = main_onnx.classifier.predict(fake_like)
            l2, c2 = main_onnx.classifier.predict(fake_like)
            self.assertEqual(l1, l2)
            self.assertAlmostEqual(c1, c2, places=6)
            self.assertIn(l1, {"FAKE", "RELIABLE"})
            l3, c3 = main_onnx.classifier.predict(real_like)
            self.assertIn(l3, {"FAKE", "RELIABLE"})
            self.assertGreaterEqual(c3, 0.0)
            self.assertLessEqual(c3, 1.0)


if __name__ == "__main__":
    unittest.main()
