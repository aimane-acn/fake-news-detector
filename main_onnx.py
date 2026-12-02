
"""
FakeScan - Optimized ONNX Inference API
======================================

Production backend for SnapDeploy, Render and Docker.

Model: aimane-acn/fake-news-distilbert-onnx
Runtime: ONNX Runtime CPU
Architecture: DistilBERT
Quantization: Dynamic INT8

Labels:
    0 = RELIABLE
    1 = FAKE

No PyTorch, Transformers, Pandas or Scikit-learn required.
"""

import os
import re
import math
import json
import time
import zlib
import socket
import asyncio
import logging
import ipaddress
import threading

from collections import OrderedDict, deque
from pathlib import Path
from datetime import datetime, timezone
from dataclasses import dataclass
from contextlib import asynccontextmanager, suppress
from urllib.parse import urlsplit

import numpy as np
import onnxruntime as ort
import httpx
import httpcore
import uvicorn

from bs4 import BeautifulSoup
from huggingface_hub import hf_hub_download
from tokenizers import BertWordPieceTokenizer

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.concurrency import run_in_threadpool
from starlette.types import ASGIApp, Receive, Scope, Send

from pydantic import BaseModel, Field


# ============================================================
# Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

APP_VERSION = "3.1.0"

HF_MODEL_ID = os.getenv(
    "HF_MODEL_ID",
    "aimane-acn/fake-news-distilbert-onnx"
)

HF_TOKEN = os.getenv("HF_TOKEN") or None

MODEL_SOURCE = os.getenv(
    "MODEL_SOURCE", "auto"
).strip().lower()

LOCAL_MODEL_DIR = BASE_DIR / "onnx_model"

MODEL_FILENAME = "model_quantized.onnx"

MAX_LENGTH = 128

MAX_TEXT_LENGTH = 100000

DEFAULT_MAX_RESPONSE_SIZE_MB = 5.0
MIN_RESPONSE_SIZE_MB = 1.0
MAX_RESPONSE_SIZE_MB_CAP = 8.0

DEFAULT_MAX_REQUEST_BODY_BYTES = 512 * 1024
MIN_REQUEST_BODY_BYTES = 16 * 1024
MAX_REQUEST_BODY_BYTES_CAP = 2 * 1024 * 1024

SEMAPHORE_ACQUIRE_TIMEOUT_SEC = 1.5

PORT = int(os.getenv("PORT", "8000"))

ENABLE_URL_SCRAPING = os.getenv(
    "ENABLE_URL_SCRAPING", "false"
).strip().lower() == "true"

TRUST_PROXY_HEADERS = os.getenv(
    "TRUST_PROXY_HEADERS", "false"
).strip().lower() == "true"

ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "ALLOWED_ORIGINS", "*"
    ).split(",")
    if origin.strip()
]

ALLOWED_NEWS_DOMAINS = {
    domain.strip().lower()
    for domain in os.getenv(
        "ALLOWED_NEWS_DOMAINS",
        "cnn.com,bbc.com,bbc.co.uk,reuters.com,"
        "apnews.com,nytimes.com,theguardian.com,"
        "aljazeera.com,cnbc.com,nbcnews.com,"
        "abcnews.go.com,foxnews.com,"
        "washingtonpost.com,usatoday.com,"
        "independent.co.uk,forbes.com"
    ).split(",")
    if domain.strip()
}


# ============================================================
# Logging
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

logger = logging.getLogger(__name__)


def resolve_max_response_size_bytes() -> int:
    """Resolve MAX_RESPONSE_SIZE_MB with a strict [1, 8] MiB security ceiling."""
    raw = os.getenv("MAX_RESPONSE_SIZE_MB")
    if raw is None or not raw.strip():
        mb = DEFAULT_MAX_RESPONSE_SIZE_MB
    else:
        try:
            mb = float(raw.strip())
        except ValueError:
            logger.warning(
                "[CONFIG] Invalid MAX_RESPONSE_SIZE_MB=%r; "
                "falling back to %.1f MiB.",
                raw,
                DEFAULT_MAX_RESPONSE_SIZE_MB,
            )
            mb = DEFAULT_MAX_RESPONSE_SIZE_MB

    if mb < MIN_RESPONSE_SIZE_MB:
        logger.warning(
            "[CONFIG] MAX_RESPONSE_SIZE_MB=%.2f below minimum; "
            "clamping to %.1f MiB.",
            mb,
            MIN_RESPONSE_SIZE_MB,
        )
        mb = MIN_RESPONSE_SIZE_MB
    elif mb > MAX_RESPONSE_SIZE_MB_CAP:
        logger.warning(
            "[CONFIG] MAX_RESPONSE_SIZE_MB=%.2f exceeds ceiling; "
            "clamping to %.1f MiB.",
            mb,
            MAX_RESPONSE_SIZE_MB_CAP,
        )
        mb = MAX_RESPONSE_SIZE_MB_CAP

    return int(mb * 1024 * 1024)


MAX_RESPONSE_SIZE = resolve_max_response_size_bytes()


def resolve_int_env(
    name: str,
    default: int,
    minimum: int,
    maximum: int,
) -> int:
    """Parse an integer environment variable and clamp it to [minimum, maximum]."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        logger.warning(
            "[CONFIG] Invalid %s=%r; falling back to %d.",
            name,
            raw,
            default,
        )
        return default

    if value < minimum:
        logger.warning(
            "[CONFIG] %s=%d below minimum; clamping to %d.",
            name,
            value,
            minimum,
        )
        return minimum
    if value > maximum:
        logger.warning(
            "[CONFIG] %s=%d exceeds ceiling; clamping to %d.",
            name,
            value,
            maximum,
        )
        return maximum
    return value


MAX_REQUEST_BODY_BYTES = resolve_int_env(
    "MAX_REQUEST_BODY_BYTES",
    DEFAULT_MAX_REQUEST_BODY_BYTES,
    MIN_REQUEST_BODY_BYTES,
    MAX_REQUEST_BODY_BYTES_CAP,
)

RATE_LIMIT_PREDICT_PER_MIN = resolve_int_env(
    "RATE_LIMIT_PREDICT_PER_MIN", 20, 1, 1000
)

RATE_LIMIT_URL_PER_MIN = resolve_int_env(
    "RATE_LIMIT_URL_PER_MIN", 5, 1, 1000
)

RATE_LIMIT_GLOBAL_PER_MIN = resolve_int_env(
    "RATE_LIMIT_GLOBAL_PER_MIN", 60, 1, 5000
)

RATE_LIMIT_MAX_CLIENTS = resolve_int_env(
    "RATE_LIMIT_MAX_CLIENTS", 2000, 50, 50000
)


# ============================================================
# Rate Limiting & Request Size Protection
# ============================================================

def get_client_identifier(request: Request) -> str:
    """
    Determine client IP safely.
    Only honors proxy headers when TRUST_PROXY_HEADERS=true, reading the
    rightmost valid IP from X-Forwarded-For to resist client header spoofing.
    """
    if TRUST_PROXY_HEADERS:
        xff = request.headers.get("x-forwarded-for", "")
        if xff:
            parts = [part.strip() for part in xff.split(",") if part.strip()]
            for candidate in reversed(parts):
                try:
                    return str(ipaddress.ip_address(candidate))
                except ValueError:
                    continue

        x_real_ip = request.headers.get("x-real-ip", "").strip()
        if x_real_ip:
            try:
                return str(ipaddress.ip_address(x_real_ip))
            except ValueError:
                pass

    if request.client and request.client.host:
        return request.client.host

    return "unknown"


class SlidingWindowRateLimiter:
    """Thread-safe, memory-bounded sliding-window rate limiter."""

    WINDOW_SECONDS = 60.0

    def __init__(
        self,
        global_limit: int,
        max_clients: int = 2000,
        clock=time.monotonic,
    ):
        self.global_limit = global_limit
        self.max_clients = max_clients
        self.clock = clock
        self._lock = threading.Lock()
        self._client_buckets: OrderedDict[str, deque[float]] = OrderedDict()
        self._global_bucket: deque[float] = deque()

    def _prune_deque(self, dq: deque[float], cutoff: float) -> None:
        while dq and dq[0] <= cutoff:
            dq.popleft()

    def _cleanup_expired_buckets(self, cutoff: float) -> None:
        expired_keys = [
            key
            for key, dq in self._client_buckets.items()
            if not dq or dq[-1] <= cutoff
        ]
        for key in expired_keys:
            del self._client_buckets[key]

        while len(self._client_buckets) >= self.max_clients:
            self._client_buckets.popitem(last=False)

    def check(self, scope_key: str, client_id: str, limit: int) -> None:
        now = self.clock()
        cutoff = now - self.WINDOW_SECONDS
        bucket_key = f"{scope_key}:{client_id}"

        with self._lock:
            self._prune_deque(self._global_bucket, cutoff)

            if len(self._global_bucket) >= self.global_limit:
                retry_after = max(
                    1,
                    math.ceil(self._global_bucket[0] + self.WINDOW_SECONDS - now),
                )
                raise HTTPException(
                    status_code=429,
                    detail=(
                        "Server rate limit exceeded. "
                        f"Please try again in {retry_after} seconds."
                    ),
                    headers={"Retry-After": str(retry_after)},
                )

            bucket = self._client_buckets.get(bucket_key)
            if bucket is None:
                if len(self._client_buckets) >= self.max_clients:
                    self._cleanup_expired_buckets(cutoff)
                bucket = deque()
                self._client_buckets[bucket_key] = bucket
            else:
                self._prune_deque(bucket, cutoff)
                self._client_buckets.move_to_end(bucket_key)

            if len(bucket) >= limit:
                retry_after = max(
                    1,
                    math.ceil(bucket[0] + self.WINDOW_SECONDS - now),
                )
                raise HTTPException(
                    status_code=429,
                    detail=(
                        "Too many requests. "
                        f"Please try again in {retry_after} seconds."
                    ),
                    headers={"Retry-After": str(retry_after)},
                )

            bucket.append(now)
            self._global_bucket.append(now)


class _BodyTooLargeError(Exception):
    pass


class RequestSizeLimitMiddleware:
    """Pure ASGI middleware enforcing MAX_REQUEST_BODY_BYTES before JSON parsing."""

    def __init__(self, app: ASGIApp, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def _send_json_error(
        self, send: Send, status_code: int, detail: str
    ) -> None:
        payload = json.dumps({"detail": detail}).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": status_code,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(payload)).encode("ascii")),
                ],
            }
        )
        await send(
            {
                "type": "http.response.body",
                "body": payload,
                "more_body": False,
            }
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        method = scope.get("method", "GET").upper()
        if method not in {"POST", "PUT", "PATCH"}:
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        raw_cl = headers.get(b"content-length")
        if raw_cl is not None:
            try:
                content_length = int(raw_cl.decode("ascii").strip())
                if content_length < 0:
                    raise ValueError("Negative Content-Length")
            except (UnicodeDecodeError, ValueError):
                await self._send_json_error(
                    send, 400, "Invalid Content-Length header."
                )
                return

            if content_length > self.max_bytes:
                await self._send_json_error(
                    send,
                    413,
                    (
                        f"Request body is too large "
                        f"(limit: {self.max_bytes} bytes)."
                    ),
                )
                return

        received_bytes = 0
        response_started = False

        async def wrapped_send(message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        async def limited_receive():
            nonlocal received_bytes
            message = await receive()
            if message["type"] == "http.request":
                body = message.get("body", b"")
                received_bytes += len(body)
                if received_bytes > self.max_bytes:
                    raise _BodyTooLargeError()
            return message

        try:
            await self.app(scope, limited_receive, wrapped_send)
        except _BodyTooLargeError:
            if not response_started:
                await self._send_json_error(
                    send,
                    413,
                    (
                        f"Request body is too large "
                        f"(limit: {self.max_bytes} bytes)."
                    ),
                )


# ============================================================
# Text Preprocessor
# ============================================================

class TextPreprocessor:

    def clean(self, text: str) -> str:

        text = str(text)

        text = re.sub(
            r"http\S+|www\S+", " ", text
        )

        text = re.sub(
            r"\(reuters\)",
            " ",
            text,
            flags=re.IGNORECASE
        )

        text = re.sub(
            r"\s+", " ", text
        ).strip()

        return text

    def extract_features_manual(self, text: str) -> dict:

        return {
            "exclamations": text.count("!"),

            "caps_ratio": round(
                sum(c.isupper() for c in text)
                / max(len(text), 1),
                4
            ),

            "word_count": len(text.split())
        }


# ============================================================
# Article Data Class
# ============================================================

@dataclass
class Article:

    title: str
    content: str
    url: str
    source: str

    def full_text(self) -> str:

        return f"{self.title}. {self.content}"

    def word_count(self) -> int:

        return len(self.content.split())


# ============================================================
# SSRF & DNS Rebinding Protection
# ============================================================

def is_public_ip(ip_str: str) -> bool:
    """Return True only if ip_str is a globally routable public IP."""
    if "%" in ip_str:
        return False

    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return False

    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped

    if (
        not ip.is_global
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    ):
        return False

    return True


async def resolve_public_ips(host: str, port: int) -> list[str]:
    """
    Resolve host once and verify that every returned IP is public.
    Prevents SSRF and DNS rebinding when paired with pinned IP connections.
    """
    clean_host = host.strip("[]")

    try:
        ipaddress.ip_address(clean_host)
        if not is_public_ip(clean_host):
            raise ValueError(
                "Access to private or non-public IP addresses is blocked."
            )
        return [clean_host]
    except ValueError as err:
        if "blocked" in str(err):
            raise

    loop = asyncio.get_running_loop()

    try:
        addr_info = await loop.getaddrinfo(
            clean_host,
            port,
            type=socket.SOCK_STREAM
        )
    except socket.gaierror as err:
        raise ValueError(
            "Could not resolve the website hostname."
        ) from err

    if not addr_info:
        raise ValueError("Could not resolve the website hostname.")

    public_ips: list[str] = []

    for _, _, _, _, sockaddr in addr_info:
        ip_str = sockaddr[0]
        if not is_public_ip(ip_str):
            raise ValueError(
                "Access to private or non-public IP addresses is blocked."
            )
        if ip_str not in public_ips:
            public_ips.append(ip_str)

    if not public_ips:
        raise ValueError("Could not resolve a public IP address.")

    return public_ips


class SSRFProtectedNetworkBackend(httpcore.AsyncNetworkBackend):
    """
    Network backend that resolves DNS once, blocks non-public IPs, and
    connects directly to the validated IP so TLS SNI, certificate
    verification, and Host headers still use the original hostname.
    """

    def __init__(self, inner: httpcore.AsyncNetworkBackend | None = None):
        if inner is None:
            from httpcore._backends.auto import AutoBackend
            inner = AutoBackend()
        self._inner = inner

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options=None,
    ) -> httpcore.AsyncNetworkStream:
        public_ips = await resolve_public_ips(host, port)

        last_error: Exception | None = None
        for ip in public_ips:
            try:
                return await self._inner.connect_tcp(
                    host=ip,
                    port=port,
                    timeout=timeout,
                    local_address=local_address,
                    socket_options=socket_options,
                )
            except (httpcore.ConnectError, OSError) as err:
                last_error = err
                continue

        if last_error is not None:
            raise last_error

        raise httpcore.ConnectError("Failed to connect to resolved public IP.")

    async def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,
        socket_options=None,
    ) -> httpcore.AsyncNetworkStream:
        raise ValueError("Unix domain sockets are not allowed.")

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)


class SSRFProtectedTransport(httpx.AsyncHTTPTransport):
    """httpx AsyncHTTPTransport backed by SSRFProtectedNetworkBackend."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._pool._network_backend = SSRFProtectedNetworkBackend(
            self._pool._network_backend
        )


async def run_in_threadpool_shielded(func, *args):
    """
    Execute func in threadpool and wait for completion even if the caller
    is cancelled/timed out, preventing premature semaphore release while
    CPU work is still running in a background thread.
    """
    task = asyncio.ensure_future(run_in_threadpool(func, *args))
    try:
        return await asyncio.shield(task)
    except BaseException:
        if not task.done():
            with suppress(Exception):
                await task
        raise


@asynccontextmanager
async def acquire_slot(semaphore: asyncio.Semaphore, timeout: float = SEMAPHORE_ACQUIRE_TIMEOUT_SEC):
    """Acquire a concurrency slot with bounded wait, failing fast with 503."""
    try:
        await asyncio.wait_for(semaphore.acquire(), timeout=timeout)
    except asyncio.TimeoutError as err:
        raise HTTPException(
            status_code=503,
            detail="The server is currently busy. Please try again in a few seconds.",
        ) from err
    try:
        yield
    finally:
        semaphore.release()


# ============================================================
# Web Scraper
# ============================================================

class NewsScraper:

    HEADERS = {
        "User-Agent": "Mozilla/5.0 (FakeScan/3.1)",
        "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
        "Accept-Encoding": "gzip, deflate, identity",
    }

    TIMEOUT = 12

    MAX_RESPONSE_SIZE = MAX_RESPONSE_SIZE

    _STRIP_HEAVY_TAGS_RE = re.compile(
        r"<(script|style|svg|noscript)\b[^>]*>.*?</\1>",
        flags=re.IGNORECASE | re.DOTALL,
    )

    def validate_url(self, url: str) -> str:

        url = url.strip()

        if len(url) > 4096:
            raise ValueError("URL is too long.")

        try:
            parsed = urlsplit(url)
            port = parsed.port

        except ValueError:
            raise ValueError("Invalid URL.")

        if parsed.scheme not in {"http", "https"}:
            raise ValueError(
                "Only HTTP and HTTPS URLs are allowed."
            )

        if not parsed.hostname:
            raise ValueError("Invalid hostname.")

        if (
            parsed.username is not None
            or parsed.password is not None
        ):
            raise ValueError(
                "URLs containing credentials are not allowed."
            )

        if port not in {None, 80, 443}:
            raise ValueError("URL port is not allowed.")

        hostname = parsed.hostname.lower().rstrip(".")

        try:
            ipaddress.ip_address(hostname.strip("[]"))
            raise ValueError(
                "Direct IP addresses are not allowed. "
                "Please use a supported news domain or Text Analysis."
            )
        except ValueError as err:
            if "Direct IP addresses are not allowed" in str(err):
                raise

        allowed = any(
            hostname == domain
            or hostname.endswith("." + domain)
            for domain in ALLOWED_NEWS_DOMAINS
        )

        if not allowed:
            raise ValueError(
                "Unsupported news domain. "
                "Please copy the article text and use Text Analysis instead."
            )

        return url

    def parse_article(
        self,
        html: str,
        url: str
    ) -> Article:

        # Pre-strip heavy non-content tags before building the DOM tree
        # to reduce RAM and CPU usage on constrained containers.
        cleaned_html = self._STRIP_HEAVY_TAGS_RE.sub(" ", html)
        soup = BeautifulSoup(cleaned_html, "html.parser")
        del cleaned_html

        try:
            for element in soup([
                "script",
                "style",
                "nav",
                "footer",
                "header",
                "aside",
                "noscript",
                "svg"
            ]):
                element.decompose()

            title_tag = soup.find("h1") or soup.find("title")

            title = (
                title_tag.get_text(" ", strip=True)
                if title_tag
                else "Untitled article"
            )

            article_tag = (
                soup.find("article")
                or soup.find("main")
                or soup
            )

            paragraphs = article_tag.find_all("p")

            content = " ".join(
                paragraph.get_text(" ", strip=True)
                for paragraph in paragraphs
                if paragraph.get_text(strip=True)
            )
        finally:
            soup.decompose()

        if len(content.strip()) < 50:
            logger.warning(
                "[SCRAPER] Rejected %s: extracted content too short (%d chars)",
                url,
                len(content.strip()),
            )
            raise ValueError(
                "Not enough article content could be extracted. "
                "The website may block scraping or require JavaScript. "
                "Please copy the article text and use Text Analysis instead."
            )

        return Article(
            title=title,
            content=content[:MAX_TEXT_LENGTH],
            url=url,
            source=urlsplit(url).hostname or ""
        )

    def _build_client(self) -> httpx.AsyncClient:
        transport = SSRFProtectedTransport(trust_env=False)
        return httpx.AsyncClient(
            headers=self.HEADERS,
            timeout=self.TIMEOUT,
            follow_redirects=False,
            trust_env=False,
            transport=transport
        )

    async def scrape_async(self, url: str) -> Article:

        return await asyncio.wait_for(
            self._download_article(url),
            timeout=25
        )

    async def _download_article(self, url: str) -> Article:

        current_url = self.validate_url(url)

        async with self._build_client() as client:

            for _ in range(5):

                current_url = self.validate_url(current_url)

                async with client.stream(
                    "GET",
                    current_url
                ) as response:

                    if response.is_redirect:

                        location = response.headers.get(
                            "location"
                        )

                        if not location:
                            raise ValueError("Invalid redirect.")

                        current_url = str(
                            response.url.join(location)
                        )

                        continue

                    response.raise_for_status()

                    content_type = response.headers.get(
                        "content-type", ""
                    ).lower()

                    if (
                        "text/html" not in content_type
                        and "application/xhtml+xml"
                        not in content_type
                    ):
                        raise ValueError(
                            "The URL does not contain HTML."
                        )

                    content_length_header = response.headers.get(
                        "content-length"
                    )
                    raw_encoding = response.headers.get(
                        "content-encoding", "identity"
                    )
                    content_encoding = raw_encoding.strip().lower()

                    if content_encoding not in {
                        "",
                        "identity",
                        "gzip",
                        "x-gzip",
                        "deflate",
                    }:
                        logger.warning(
                            "[SCRAPER] Rejected %s: unsupported Content-Encoding %r",
                            current_url,
                            raw_encoding,
                        )
                        raise ValueError(
                            f"Unsupported content encoding: {raw_encoding}."
                        )

                    if content_length_header is not None:
                        try:
                            content_length = int(
                                content_length_header.strip()
                            )
                        except ValueError:
                            content_length = None

                        if (
                            content_length is not None
                            and content_length > self.MAX_RESPONSE_SIZE
                        ):
                            logger.warning(
                                "[SCRAPER] Rejected %s: Content-Length %d bytes "
                                "exceeds limit %d bytes (Content-Encoding: %s)",
                                current_url,
                                content_length,
                                self.MAX_RESPONSE_SIZE,
                                raw_encoding,
                            )
                            raise ValueError(
                                "The webpage is too large."
                            )

                    buffer = bytearray()
                    compressed_size = 0
                    decompressed_size = 0
                    decompressor = None
                    first_deflate_chunk = True

                    if content_encoding in {"gzip", "x-gzip"}:
                        decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
                    elif content_encoding == "deflate":
                        decompressor = zlib.decompressobj(zlib.MAX_WBITS)

                    async for raw_chunk in response.aiter_raw():

                        compressed_size += len(raw_chunk)

                        if compressed_size > self.MAX_RESPONSE_SIZE:
                            logger.warning(
                                "[SCRAPER] Rejected %s: compressed size %d bytes "
                                "exceeds limit %d bytes (Content-Length: %s, "
                                "Content-Encoding: %s)",
                                current_url,
                                compressed_size,
                                self.MAX_RESPONSE_SIZE,
                                content_length_header or "unknown",
                                raw_encoding,
                            )
                            raise ValueError(
                                "The webpage is too large."
                            )

                        if decompressor is None:
                            decompressed_size += len(raw_chunk)
                            if decompressed_size > self.MAX_RESPONSE_SIZE:
                                logger.warning(
                                    "[SCRAPER] Rejected %s: size %d bytes "
                                    "exceeds limit %d bytes (Content-Length: %s, "
                                    "Content-Encoding: %s)",
                                    current_url,
                                    decompressed_size,
                                    self.MAX_RESPONSE_SIZE,
                                    content_length_header or "unknown",
                                    raw_encoding,
                                )
                                raise ValueError(
                                    "The webpage is too large."
                                )
                            buffer.extend(raw_chunk)
                            continue

                        pending = raw_chunk
                        while pending:
                            remaining = self.MAX_RESPONSE_SIZE - decompressed_size
                            if remaining <= 0:
                                logger.warning(
                                    "[SCRAPER] Rejected %s: decompressed size "
                                    "exceeds limit %d bytes (compressed: %d bytes, "
                                    "Content-Encoding: %s)",
                                    current_url,
                                    self.MAX_RESPONSE_SIZE,
                                    compressed_size,
                                    raw_encoding,
                                )
                                raise ValueError(
                                    "The webpage is too large."
                                )

                            try:
                                out = decompressor.decompress(
                                    pending, max_length=remaining
                                )
                                first_deflate_chunk = False
                            except zlib.error as err:
                                if (
                                    content_encoding == "deflate"
                                    and first_deflate_chunk
                                ):
                                    first_deflate_chunk = False
                                    decompressor = zlib.decompressobj(
                                        -zlib.MAX_WBITS
                                    )
                                    out = decompressor.decompress(
                                        pending, max_length=remaining
                                    )
                                else:
                                    raise ValueError(
                                        "Could not decompress the webpage response."
                                    ) from err

                            if out:
                                decompressed_size += len(out)
                                buffer.extend(out)

                            pending = decompressor.unconsumed_tail
                            if pending and decompressed_size >= self.MAX_RESPONSE_SIZE:
                                logger.warning(
                                    "[SCRAPER] Rejected %s: decompressed size "
                                    "exceeds limit %d bytes (compressed: %d bytes, "
                                    "Content-Encoding: %s)",
                                    current_url,
                                    self.MAX_RESPONSE_SIZE,
                                    compressed_size,
                                    raw_encoding,
                                )
                                raise ValueError(
                                    "The webpage is too large."
                                )

                    if decompressor is not None:
                        remaining = self.MAX_RESPONSE_SIZE - decompressed_size
                        if remaining <= 0 and decompressor.unconsumed_tail:
                            raise ValueError("The webpage is too large.")
                        try:
                            flushed = decompressor.flush(max(remaining, 1))
                        except zlib.error as err:
                            raise ValueError(
                                "Could not decompress the webpage response."
                            ) from err
                        if flushed:
                            if decompressed_size + len(flushed) > self.MAX_RESPONSE_SIZE:
                                logger.warning(
                                    "[SCRAPER] Rejected %s: flushed decompressed size "
                                    "exceeds limit %d bytes",
                                    current_url,
                                    self.MAX_RESPONSE_SIZE,
                                )
                                raise ValueError("The webpage is too large.")
                            decompressed_size += len(flushed)
                            buffer.extend(flushed)

                    logger.info(
                        "[SCRAPER] Downloaded %s: %d bytes decompressed "
                        "(%d bytes compressed, Content-Length: %s, Content-Encoding: %s)",
                        current_url,
                        decompressed_size,
                        compressed_size,
                        content_length_header or "unknown",
                        raw_encoding,
                    )

                    html = buffer.decode(
                        response.encoding or "utf-8",
                        errors="replace"
                    )
                    del buffer

                    return await run_in_threadpool_shielded(
                        self.parse_article,
                        html,
                        current_url
                    )

            raise ValueError("Too many redirects.")


# ============================================================
# ONNX DistilBERT Classifier
# ============================================================

class ONNXFakeNewsClassifier:

    def __init__(self, preprocessor):

        self.preprocessor = preprocessor
        self.session = None
        self.tokenizer = None
        self.is_trained = False
        self.loaded_from = None
        self.lock = threading.RLock()

    # --------------------------------------------------------
    # Resolve model files
    # --------------------------------------------------------

    def resolve_model_files(self):

        local_model = LOCAL_MODEL_DIR / MODEL_FILENAME

        local_vocab = LOCAL_MODEL_DIR / "vocab.txt"

        local_exists = (
            local_model.is_file()
            and local_vocab.is_file()
        )

        if MODEL_SOURCE not in {
            "auto", "local", "huggingface"
        }:
            raise ValueError(
                "Invalid MODEL_SOURCE configuration."
            )

        if MODEL_SOURCE == "local" and not local_exists:
            raise FileNotFoundError(
                "Local ONNX model not found."
            )

        use_local = (
            MODEL_SOURCE == "local"
            or (
                MODEL_SOURCE == "auto"
                and local_exists
            )
        )

        if use_local:

            logger.info("[ONNX] Using local model.")

            self.loaded_from = "local"

            return str(local_model), str(local_vocab)

        logger.info(
            f"[ONNX] Downloading model from {HF_MODEL_ID}"
        )

        model_path = hf_hub_download(
            repo_id=HF_MODEL_ID,
            filename=MODEL_FILENAME,
            token=HF_TOKEN
        )

        vocab_path = hf_hub_download(
            repo_id=HF_MODEL_ID,
            filename="vocab.txt",
            token=HF_TOKEN
        )

        self.loaded_from = HF_MODEL_ID

        return model_path, vocab_path

    # --------------------------------------------------------
    # Load ONNX model
    # --------------------------------------------------------

    def load(self):

        with self.lock:

            if self.is_trained:
                return

            start = time.perf_counter()

            model_path, vocab_path = (
                self.resolve_model_files()
            )

            logger.info("[ONNX] Loading tokenizer...")

            self.tokenizer = BertWordPieceTokenizer(
                vocab_path,
                lowercase=True,
                strip_accents=True,
                clean_text=True,
                handle_chinese_chars=True
            )

            self.tokenizer.enable_truncation(
                max_length=MAX_LENGTH
            )

            self.tokenizer.enable_padding(
                length=MAX_LENGTH,
                pad_id=0,
                pad_token="[PAD]"
            )

            logger.info(
                "[ONNX] Initializing CPU session..."
            )

            options = ort.SessionOptions()

            options.intra_op_num_threads = 1

            options.inter_op_num_threads = 1

            options.execution_mode = (
                ort.ExecutionMode.ORT_SEQUENTIAL
            )

            options.graph_optimization_level = (
                ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
            )

            options.enable_cpu_mem_arena = False

            options.enable_mem_pattern = False

            self.session = ort.InferenceSession(
                model_path,
                sess_options=options,
                providers=["CPUExecutionProvider"]
            )

            input_names = {
                item.name
                for item in self.session.get_inputs()
            }

            output_names = {
                item.name
                for item in self.session.get_outputs()
            }

            if input_names != {
                "input_ids",
                "attention_mask"
            }:
                raise RuntimeError(
                    "Unexpected ONNX model inputs."
                )

            if "logits" not in output_names:
                raise RuntimeError(
                    "Unexpected ONNX model outputs."
                )

            self.is_trained = True

            elapsed = time.perf_counter() - start

            logger.info(
                f"[ONNX] Model loaded in {elapsed:.2f}s"
            )

            logger.info("[ONNX] CPU inference ready.")

    # --------------------------------------------------------
    # Softmax
    # --------------------------------------------------------

    @staticmethod
    def softmax(logits):

        shifted = logits - np.max(
            logits,
            axis=-1,
            keepdims=True
        )

        exp = np.exp(shifted)

        return exp / np.sum(
            exp,
            axis=-1,
            keepdims=True
        )

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    def predict(self, text: str):

        with self.lock:

            if not self.is_trained:
                raise RuntimeError(
                    "ONNX model is not loaded."
                )

            cleaned = self.preprocessor.clean(text)

            if not cleaned:
                raise ValueError(
                    "Text cannot be empty after preprocessing."
                )

            encoded = self.tokenizer.encode(cleaned)

            input_ids = np.array(
                [encoded.ids],
                dtype=np.int64
            )

            attention_mask = np.array(
                [encoded.attention_mask],
                dtype=np.int64
            )

            logits = self.session.run(
                ["logits"],
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask
                }
            )[0]

            probabilities = self.softmax(logits)[0]

            prediction = int(np.argmax(probabilities))

            confidence = float(probabilities[prediction])

            label = (
                "FAKE"
                if prediction == 1
                else "RELIABLE"
            )

            return label, confidence


# ============================================================
# Application Components
# ============================================================

preprocessor = TextPreprocessor()

classifier = ONNXFakeNewsClassifier(preprocessor)

scraper = NewsScraper()

prediction_slots = asyncio.Semaphore(1)

scraping_slots = asyncio.Semaphore(1)

rate_limiter = SlidingWindowRateLimiter(
    global_limit=RATE_LIMIT_GLOBAL_PER_MIN,
    max_clients=RATE_LIMIT_MAX_CLIENTS,
)


# ============================================================
# Application Lifespan
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("[APP] Starting FakeScan ONNX API...")

    logger.info(f"[APP] Version: {APP_VERSION}")

    logger.info(f"[APP] Model source: {MODEL_SOURCE}")

    logger.info(
        "[APP] URL scraping: %s",
        "ENABLED" if ENABLE_URL_SCRAPING else "DISABLED"
    )

    logger.info(
        "[APP] Max scraper response size: %.2f MiB (%d bytes)",
        MAX_RESPONSE_SIZE / (1024 * 1024),
        MAX_RESPONSE_SIZE,
    )

    await run_in_threadpool(classifier.load)

    logger.info("[APP] Application ready.")

    try:
        yield

    finally:
        logger.info("[APP] Application stopped.")


# ============================================================
# FastAPI Application
# ============================================================

app = FastAPI(
    title="FakeScan - Optimized ONNX API",

    description=(
        "Fake news classification using "
        "quantized DistilBERT and ONNX Runtime."
    ),

    version=APP_VERSION,

    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,

    allow_origins=ALLOWED_ORIGINS,

    allow_methods=[
        "GET",
        "POST",
        "OPTIONS"
    ],

    allow_headers=["Content-Type"],

    allow_credentials=False
)

app.add_middleware(
    RequestSizeLimitMiddleware,
    max_bytes=MAX_REQUEST_BODY_BYTES,
)


# ============================================================
# Pydantic Schemas
# ============================================================

class TextInput(BaseModel):

    text: str = Field(
        ...,
        min_length=1,
        max_length=MAX_TEXT_LENGTH
    )


class URLInput(BaseModel):

    url: str = Field(
        ...,
        min_length=1,
        max_length=4096
    )


# ============================================================
# Helper Functions
# ============================================================

def ensure_model_ready():

    if not classifier.is_trained:
        raise HTTPException(
            status_code=503,
            detail="The AI model is not ready."
        )


async def classify_text(text: str):

    try:

        async with acquire_slot(prediction_slots):

            return await run_in_threadpool_shielded(
                classifier.predict,
                text
            )

    except HTTPException:

        raise

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:

        logger.exception("[API] Prediction failed.")

        raise HTTPException(
            status_code=500,
            detail="Prediction failed."
        )


# ============================================================
# Home Page
# ============================================================

@app.get("/", response_class=HTMLResponse)
async def root():

    file_path = BASE_DIR / "templates" / "index.html"

    if file_path.is_file():

        return HTMLResponse(
            content=file_path.read_text(
                encoding="utf-8"
            )
        )

    return HTMLResponse(
        content=(
            "<h1>FakeScan ONNX API</h1>"
            "<p>The backend is running.</p>"
            '<a href="/docs">API Documentation</a>'
        )
    )


# ============================================================
# Health Check
# ============================================================

@app.get("/health")
async def health():

    return {
        "status": (
            "ok"
            if classifier.is_trained
            else "loading"
        ),

        "model": HF_MODEL_ID,

        "architecture": "DistilBERT",

        "runtime": "ONNX Runtime",

        "quantization": "Dynamic INT8",

        "device": "cpu",

        "model_trained": classifier.is_trained,

        "loaded_from": classifier.loaded_from,

        "url_scraping_enabled": ENABLE_URL_SCRAPING,

        "version": APP_VERSION,

        "timestamp": datetime.now(
            timezone.utc
        ).isoformat()
    }


# ============================================================
# Text Prediction
# ============================================================

@app.post("/predict")
async def predict(body: TextInput, request: Request):

    rate_limiter.check(
        "predict",
        get_client_identifier(request),
        RATE_LIMIT_PREDICT_PER_MIN,
    )

    ensure_model_ready()

    text = body.text.strip()

    if not text:
        raise HTTPException(
            status_code=400,
            detail="Text cannot be empty."
        )

    start = time.perf_counter()

    label, confidence = await classify_text(text)

    elapsed_ms = (
        time.perf_counter() - start
    ) * 1000

    features = (
        preprocessor.extract_features_manual(text)
    )

    return {
        "label": label,

        "confidence": round(confidence, 4),

        "processing_time_ms": round(elapsed_ms, 2),

        "features": features,

        "model": "DistilBERT",

        "runtime": "ONNX Runtime",

        "max_tokens": MAX_LENGTH,

        "disclaimer": (
            "AI classification is not "
            "independent fact-checking."
        )
    }


# ============================================================
# URL Prediction
# ============================================================

@app.post("/predict-url")
async def predict_url(body: URLInput, request: Request):

    # Disabled by default for public deployments.
    if not ENABLE_URL_SCRAPING:

        raise HTTPException(
            status_code=503,
            detail=(
                "URL analysis is temporarily disabled. "
                "Please use text analysis instead."
            )
        )

    rate_limiter.check(
        "predict-url",
        get_client_identifier(request),
        RATE_LIMIT_URL_PER_MIN,
    )

    ensure_model_ready()

    total_start = time.perf_counter()

    try:

        async with acquire_slot(scraping_slots):

            article = await scraper.scrape_async(
                body.url
            )

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except (httpx.TimeoutException, asyncio.TimeoutError):

        raise HTTPException(
            status_code=504,
            detail=(
                "The news website took too long to respond."
            )
        )

    except httpx.HTTPStatusError as error:

        status_code = error.response.status_code

        if status_code in {401, 403, 429, 451}:
            detail = (
                f"This website blocked automated scraping (HTTP {status_code}). "
                "Please copy the article text and use Text Analysis instead."
            )
        else:
            detail = (
                f"Could not retrieve the article (HTTP {status_code}). "
                "The website may block scraping. "
                "Please copy the article text and use Text Analysis instead."
            )

        raise HTTPException(
            status_code=400,
            detail=detail
        )

    except httpx.HTTPError:

        raise HTTPException(
            status_code=400,
            detail=(
                "Could not retrieve the article. "
                "The website may block scraping. "
                "Please copy the article text and use Text Analysis instead."
            )
        )

    text = article.full_text()

    prediction_start = time.perf_counter()

    label, confidence = await classify_text(text)

    elapsed_ms = (
        time.perf_counter() - prediction_start
    ) * 1000

    total_ms = (
        time.perf_counter() - total_start
    ) * 1000

    features = (
        preprocessor.extract_features_manual(text)
    )

    return {
        "url": article.url,

        "title": article.title,

        "source": article.source,

        "word_count": article.word_count(),

        "label": label,

        "confidence": round(confidence, 4),

        "processing_time_ms": round(elapsed_ms, 2),

        "total_time_ms": round(total_ms, 2),

        "features": features,

        "model": "DistilBERT",

        "runtime": "ONNX Runtime",

        "max_tokens": MAX_LENGTH,

        "disclaimer": (
            "AI classification is not "
            "independent fact-checking."
        )
    }


# ============================================================
# Model Information
# ============================================================

@app.get("/metrics")
async def metrics():

    return {
        "model": HF_MODEL_ID,

        "architecture": "DistilBERT",

        "runtime": "ONNX Runtime",

        "quantization": "Dynamic INT8",

        "original_model_test_accuracy": 0.955,

        "onnx_validation": {
            "samples": 5,
            "matching_predictions": 5,
            "prediction_agreement": 1.0
        },

        "onnx_test_accuracy": None,

        "url_scraping_enabled": ENABLE_URL_SCRAPING,

        "note": (
            "The original PyTorch model achieved "
            "95.5% test accuracy. "
            "The quantized model has not yet been "
            "evaluated on the full test dataset."
        )
    }


# ============================================================
# Application Entry Point
# ============================================================

if __name__ == "__main__":

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=PORT,
        workers=1
    )
