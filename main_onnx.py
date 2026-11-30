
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
import time
import asyncio
import logging
import threading

from pathlib import Path
from datetime import datetime, timezone
from dataclasses import dataclass
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

import numpy as np
import onnxruntime as ort
import httpx
import uvicorn

from bs4 import BeautifulSoup
from huggingface_hub import hf_hub_download
from tokenizers import BertWordPieceTokenizer

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.concurrency import run_in_threadpool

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

PORT = int(os.getenv("PORT", "8000"))

ENABLE_URL_SCRAPING = os.getenv(
    "ENABLE_URL_SCRAPING", "false"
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
# Web Scraper
# ============================================================

class NewsScraper:

    HEADERS = {
        "User-Agent": "Mozilla/5.0 (FakeScan/3.1)"
    }

    TIMEOUT = 12

    MAX_RESPONSE_SIZE = 2 * 1024 * 1024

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

        allowed = any(
            hostname == domain
            or hostname.endswith("." + domain)
            for domain in ALLOWED_NEWS_DOMAINS
        )

        if not allowed:
            raise ValueError(
                "Unsupported news domain. "
                "Please use text analysis instead."
            )

        return url

    def parse_article(
        self,
        html: str,
        url: str
    ) -> Article:

        soup = BeautifulSoup(html, "html.parser")

        title_tag = soup.find("h1") or soup.find("title")

        title = (
            title_tag.get_text(" ", strip=True)
            if title_tag
            else "Untitled article"
        )

        for element in soup([
            "script",
            "style",
            "nav",
            "footer",
            "header",
            "aside",
            "noscript"
        ]):
            element.decompose()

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

        if len(content.strip()) < 50:
            raise ValueError(
                "Not enough article content was found. "
                "The website may block scraping."
            )

        return Article(
            title=title,
            content=content[:MAX_TEXT_LENGTH],
            url=url,
            source=urlsplit(url).hostname or ""
        )

    async def scrape_async(self, url: str) -> Article:

        return await asyncio.wait_for(
            self._download_article(url),
            timeout=25
        )

    async def _download_article(self, url: str) -> Article:

        current_url = self.validate_url(url)

        async with httpx.AsyncClient(
            headers=self.HEADERS,
            timeout=self.TIMEOUT,
            follow_redirects=False,
            trust_env=False
        ) as client:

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

                    chunks = []
                    total_size = 0

                    async for chunk in response.aiter_bytes():

                        total_size += len(chunk)

                        if total_size > self.MAX_RESPONSE_SIZE:
                            raise ValueError(
                                "The webpage is too large."
                            )

                        chunks.append(chunk)

                    html = b"".join(chunks).decode(
                        response.encoding or "utf-8",
                        errors="replace"
                    )

                    return await run_in_threadpool(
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

scraping_slots = asyncio.Semaphore(2)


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

        async with prediction_slots:

            return await run_in_threadpool(
                classifier.predict,
                text
            )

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
async def predict(body: TextInput):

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
async def predict_url(body: URLInput):

    # Disabled by default for public deployments.
    if not ENABLE_URL_SCRAPING:

        raise HTTPException(
            status_code=503,
            detail=(
                "URL analysis is temporarily disabled. "
                "Please use text analysis instead."
            )
        )

    ensure_model_ready()

    total_start = time.perf_counter()

    try:

        async with scraping_slots:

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

    except httpx.HTTPError:

        raise HTTPException(
            status_code=400,
            detail=(
                "Could not retrieve the article. "
                "The website may block scraping."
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
