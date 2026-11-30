"""
Fake News Detection API - DistilBERT
====================================
OOP, NLP, Deep Learning, FastAPI, Web Scraping and MLOps.

Model: aimane-acn/fake-news-distilbert
Dataset: ISOT Fake News Dataset
Labels: 0 = RELIABLE, 1 = FAKE

Local training:
    python train.py

Run application:
    python -m uvicorn main:app --host 0.0.0.0 --port 8000
"""

import os
import re
import time
import json
import hmac
import logging
import functools
import threading

from pathlib import Path
from datetime import datetime, timezone
from typing import Optional
from dataclasses import dataclass, field
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

import httpx
import uvicorn
import torch
import numpy as np
import pandas as pd

from bs4 import BeautifulSoup

from fastapi import FastAPI, HTTPException, Header, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.concurrency import run_in_threadpool

from pydantic import BaseModel, Field

from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW

from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    get_linear_schedule_with_warmup,
)

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


# ============================================================
# Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

HF_MODEL_ID = os.getenv(
    "HF_MODEL_ID",
    "aimane-acn/fake-news-distilbert"
)

HF_TOKEN = os.getenv("HF_TOKEN") or None

ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "")

MODEL_SOURCE = os.getenv("MODEL_SOURCE", "auto").lower()

PORT = int(os.getenv("PORT", "8000"))

MAX_TEXT_LENGTH = 100000

ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "ALLOWED_ORIGINS",
        "*"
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

torch.set_num_threads(
    max(1, int(os.getenv("TORCH_NUM_THREADS", "1")))
)


# ============================================================
# Logging
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

logger = logging.getLogger(__name__)


# ============================================================
# Device
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

logger.info(f"[DEVICE] Using: {DEVICE}")


# ============================================================
# Decorators
# ============================================================

def timing(func):

    @functools.wraps(func)
    def wrapper(*args, **kwargs):

        start = time.perf_counter()

        try:
            return func(*args, **kwargs)

        finally:
            elapsed = time.perf_counter() - start

            logger.info(
                f"[TIMING] {func.__name__} "
                f"took {elapsed:.4f}s"
            )

    return wrapper


def retry(max_attempts=3, delay=1.0):

    def decorator(func):

        @functools.wraps(func)
        def wrapper(*args, **kwargs):

            for attempt in range(1, max_attempts + 1):

                try:
                    return func(*args, **kwargs)

                except Exception as e:

                    logger.warning(
                        f"[RETRY] {func.__name__} "
                        f"attempt {attempt}/{max_attempts}: {e}"
                    )

                    if attempt == max_attempts:
                        raise

                    time.sleep(delay)

        return wrapper

    return decorator


def cache_result(func):

    return functools.lru_cache(maxsize=128)(func)


# ============================================================
# Data Classes
# ============================================================

@dataclass
class Article:

    title: str
    content: str

    url: Optional[str] = None
    source: Optional[str] = None

    scraped_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    def full_text(self) -> str:

        return f"{self.title}. {self.content}"

    def word_count(self) -> int:

        return len(self.content.split())


@dataclass
class PredictionResult:

    label: str
    confidence: float
    processing_time_ms: float
    article_word_count: int


# ============================================================
# NLP Preprocessor
# ============================================================

class TextPreprocessor:

    """Light text cleaning for DistilBERT."""

    def clean(self, text: str) -> str:

        text = str(text)

        text = re.sub(
            r"http\S+|www\S+",
            " ",
            text
        )

        text = re.sub(
            r"\(reuters\)",
            " ",
            text,
            flags=re.IGNORECASE
        )

        text = re.sub(
            r"\s+",
            " ",
            text
        ).strip()

        return text

    def extract_features_manual(self, text: str) -> dict:

        exclamations = text.count("!")

        caps_ratio = (
            sum(1 for c in text if c.isupper())
            / max(len(text), 1)
        )

        word_count = len(text.split())

        return {
            "exclamations": exclamations,
            "caps_ratio": round(caps_ratio, 4),
            "word_count": word_count,
        }


# ============================================================
# PyTorch Dataset
# ============================================================

class NewsDataset(Dataset):

    def __init__(
        self,
        texts: list[str],
        labels: list[int],
        tokenizer: DistilBertTokenizer,
        max_len: int = 128
    ):

        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:

        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:

        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),

            "attention_mask":
                encoding["attention_mask"].squeeze(0),

            "label": torch.tensor(
                self.labels[idx],
                dtype=torch.long
            ),
        }


# ============================================================
# Web Scraper
# ============================================================

class NewsScraper:

    HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 "
            "(compatible; FakeScan/2.0)"
        )
    }

    TIMEOUT = 15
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

            raise ValueError("Invalid URL hostname.")

        if parsed.username or parsed.password:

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
                "This news domain is not supported. "
                "Please use text analysis instead."
            )

        return url

    def parse_article(
        self,
        html: str,
        url: str
    ) -> Article:

        soup = BeautifulSoup(
            html,
            "html.parser"
        )

        for element in soup(
            [
                "script",
                "style",
                "nav",
                "footer",
                "header",
                "aside",
                "noscript"
            ]
        ):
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
            p.get_text(" ", strip=True)
            for p in paragraphs
            if p.get_text(strip=True)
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
            source=urlsplit(url).hostname,
        )

    async def scrape_async(self, url: str) -> Article:

        current_url = self.validate_url(url)

        async with httpx.AsyncClient(
            headers=self.HEADERS,
            timeout=self.TIMEOUT,
            follow_redirects=False,
            trust_env=False,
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
                            "The URL does not contain an HTML article."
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

                    return self.parse_article(
                        html,
                        current_url
                    )

            raise ValueError("Too many URL redirects.")

    def scrape(self, url: str) -> Article:

        import asyncio

        return asyncio.run(
            self.scrape_async(url)
        )


# ============================================================
# DistilBERT Classifier
# ============================================================

class BERTFakeNewsClassifier:

    """
    Binary classification using fine-tuned DistilBERT.

    0 = RELIABLE
    1 = FAKE
    """

    MODEL_DIR = str(BASE_DIR / "bert_model")

    BERT_NAME = "distilbert-base-uncased"

    MAX_LEN = 128
    BATCH_SIZE = 8
    EPOCHS = 1
    LR = 2e-5

    def __init__(self, preprocessor: TextPreprocessor):

        self.preprocessor = preprocessor

        self.tokenizer: Optional[
            DistilBertTokenizer
        ] = None

        self.model: Optional[
            DistilBertForSequenceClassification
        ] = None

        self.is_trained = False
        self.metrics = {}

        self.loaded_from = None

        self.lock = threading.RLock()

    # --------------------------------------------------------
    # Load base tokenizer
    # --------------------------------------------------------

    def _load_tokenizer(self):

        logger.info("[BERT] Loading base tokenizer...")

        self.tokenizer = (
            DistilBertTokenizer.from_pretrained(
                self.BERT_NAME
            )
        )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    @timing
    def train(
        self,
        texts: list[str],
        labels: list[int]
    ) -> dict:

        if len(texts) != len(labels):

            raise ValueError(
                "Texts and labels must have the same length."
            )

        if set(labels) != {0, 1}:

            raise ValueError(
                "Both classes 0 and 1 are required."
            )

        if min(labels.count(0), labels.count(1)) < 2:

            raise ValueError(
                "Not enough samples for each class."
            )

        with self.lock:

            self.is_trained = False

            self._load_tokenizer()

            logger.info(
                f"[BERT] Cleaning {len(texts)} texts..."
            )

            cleaned = [
                self.preprocessor.clean(text)
                for text in texts
            ]

            X_train, X_test, y_train, y_test = (
                train_test_split(
                    cleaned,
                    labels,
                    test_size=0.2,
                    random_state=42,
                    stratify=labels,
                )
            )

            train_dataset = NewsDataset(
                X_train,
                y_train,
                self.tokenizer,
                self.MAX_LEN
            )

            test_dataset = NewsDataset(
                X_test,
                y_test,
                self.tokenizer,
                self.MAX_LEN
            )

            train_loader = DataLoader(
                train_dataset,
                batch_size=self.BATCH_SIZE,
                shuffle=True
            )

            test_loader = DataLoader(
                test_dataset,
                batch_size=self.BATCH_SIZE
            )

            logger.info(
                "[BERT] Loading base DistilBERT model..."
            )

            self.model = (
                DistilBertForSequenceClassification
                .from_pretrained(
                    self.BERT_NAME,
                    num_labels=2,
                    id2label={
                        0: "RELIABLE",
                        1: "FAKE"
                    },
                    label2id={
                        "RELIABLE": 0,
                        "FAKE": 1
                    }
                )
                .to(DEVICE)
            )

            optimizer = AdamW(
                self.model.parameters(),
                lr=self.LR,
                weight_decay=0.01
            )

            total_steps = (
                len(train_loader) * self.EPOCHS
            )

            scheduler = get_linear_schedule_with_warmup(
                optimizer,
                num_warmup_steps=int(0.1 * total_steps),
                num_training_steps=total_steps,
            )

            for epoch in range(1, self.EPOCHS + 1):

                self.model.train()

                total_loss = 0.0

                for batch_idx, batch in enumerate(
                    train_loader
                ):

                    optimizer.zero_grad()

                    input_ids = batch[
                        "input_ids"
                    ].to(DEVICE)

                    attention_mask = batch[
                        "attention_mask"
                    ].to(DEVICE)

                    labels_tensor = batch[
                        "label"
                    ].to(DEVICE)

                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels_tensor,
                    )

                    loss = outputs.loss

                    loss.backward()

                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        1.0
                    )

                    optimizer.step()
                    scheduler.step()

                    total_loss += loss.item()

                    if (batch_idx + 1) % 50 == 0:

                        logger.info(
                            f"[BERT] Epoch "
                            f"{epoch}/{self.EPOCHS} "
                            f"Step "
                            f"{batch_idx + 1}/{len(train_loader)} "
                            f"Loss: {loss.item():.4f}"
                        )

                avg_loss = (
                    total_loss / len(train_loader)
                )

                logger.info(
                    f"[BERT] Epoch {epoch} "
                    f"avg loss: {avg_loss:.4f}"
                )

            # Evaluation

            self.model.eval()

            all_preds = []
            all_labels = []

            with torch.inference_mode():

                for batch in test_loader:

                    input_ids = batch[
                        "input_ids"
                    ].to(DEVICE)

                    attention_mask = batch[
                        "attention_mask"
                    ].to(DEVICE)

                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask
                    )

                    preds = torch.argmax(
                        outputs.logits,
                        dim=1
                    ).cpu().tolist()

                    all_preds.extend(preds)

                    all_labels.extend(
                        batch["label"].tolist()
                    )

            accuracy = accuracy_score(
                all_labels,
                all_preds
            )

            report = classification_report(
                all_labels,
                all_preds,
                labels=[0, 1],
                target_names=["Reliable", "Fake"],
                output_dict=True,
                zero_division=0,
            )

            self.metrics = {
                "accuracy": round(float(accuracy), 4),
                "train_size": len(X_train),
                "test_size": len(X_test),
                "report": report,
            }

            self.is_trained = True
            self.loaded_from = "local_training"

            logger.info(
                f"[BERT] Test accuracy: {accuracy:.4f}"
            )

            return self.metrics

    # --------------------------------------------------------
    # Save model locally
    # --------------------------------------------------------

    def save(self):

        with self.lock:

            if not self.is_trained:

                raise RuntimeError(
                    "Model not trained yet."
                )

            os.makedirs(
                self.MODEL_DIR,
                exist_ok=True
            )

            self.model.save_pretrained(
                self.MODEL_DIR
            )

            self.tokenizer.save_pretrained(
                self.MODEL_DIR
            )

            metrics_path = (
                Path(self.MODEL_DIR) / "metrics.json"
            )

            with open(
                metrics_path,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    self.metrics,
                    file,
                    indent=4
                )

            logger.info(
                f"[BERT] Saved to {self.MODEL_DIR}"
            )

    # --------------------------------------------------------
    # Load model: Local or Hugging Face
    # --------------------------------------------------------

    def load(self):

        with self.lock:

            if self.is_trained:
                return

            local_path = Path(self.MODEL_DIR)

            local_exists = (
                (local_path / "config.json").is_file()
                and (
                    (local_path / "model.safetensors").is_file()
                    or
                    (local_path / "pytorch_model.bin").is_file()
                )
            )

            if MODEL_SOURCE not in {
                "auto", "local", "huggingface"
            }:

                raise ValueError(
                    "Invalid MODEL_SOURCE configuration."
                )

            if MODEL_SOURCE == "local" and not local_exists:

                raise FileNotFoundError(
                    "Local model was not found."
                )

            use_local = (
                MODEL_SOURCE == "local"
                or (
                    MODEL_SOURCE == "auto"
                    and local_exists
                )
            )

            if use_local:

                model_path = self.MODEL_DIR

                options = {
                    "local_files_only": True
                }

                logger.info(
                    "[BERT] Loading local model..."
                )

            else:

                model_path = HF_MODEL_ID

                options = {}

                if HF_TOKEN:
                    options["token"] = HF_TOKEN

                logger.info(
                    f"[BERT] Loading Hugging Face model: "
                    f"{HF_MODEL_ID}"
                )

            self.tokenizer = (
                DistilBertTokenizer.from_pretrained(
                    model_path,
                    **options
                )
            )

            self.model = (
                DistilBertForSequenceClassification
                .from_pretrained(
                    model_path,
                    **options
                )
                .to(DEVICE)
            )

            self.model.eval()

            self.loaded_from = (
                "local" if use_local else HF_MODEL_ID
            )

            self.metrics = {}

            if use_local:

                metrics_path = (
                    local_path / "metrics.json"
                )

                if metrics_path.is_file():

                    with open(
                        metrics_path,
                        "r",
                        encoding="utf-8"
                    ) as file:

                        self.metrics = json.load(file)

            self.is_trained = True

            logger.info(
                "[BERT] Model loaded successfully."
            )

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    @timing
    def predict(
        self,
        text: str
    ) -> tuple[str, float]:

        with self.lock:

            if not self.is_trained:

                raise RuntimeError(
                    "Model is not loaded."
                )

            cleaned = self.preprocessor.clean(text)

            if not cleaned:

                raise ValueError(
                    "Text cannot be empty after preprocessing."
                )

            self.model.eval()

            encoding = self.tokenizer(
                cleaned,
                max_length=self.MAX_LEN,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )

            input_ids = encoding[
                "input_ids"
            ].to(DEVICE)

            attention_mask = encoding[
                "attention_mask"
            ].to(DEVICE)

            with torch.inference_mode():

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )

                probs = torch.softmax(
                    outputs.logits,
                    dim=1
                ).cpu().numpy()[0]

            prediction = int(np.argmax(probs))

            confidence = float(np.max(probs))

            label = (
                "FAKE"
                if prediction == 1
                else "RELIABLE"
            )

            return label, confidence


# ============================================================
# Dataset Loader
# ============================================================

class DatasetBuilder:

    def load_kaggle_dataset(
        self,
        fake_path: str = str(
            BASE_DIR / "dataset" / "Fake.csv"
        ),
        true_path: str = str(
            BASE_DIR / "dataset" / "True.csv"
        ),
        sample_size: Optional[int] = None,
    ) -> tuple[list[str], list[int]]:

        if not os.path.isfile(fake_path):

            raise FileNotFoundError(
                "Fake.csv was not found."
            )

        if not os.path.isfile(true_path):

            raise FileNotFoundError(
                "True.csv was not found."
            )

        fake = pd.read_csv(fake_path)

        real = pd.read_csv(true_path)

        fake = fake.dropna(
            subset=["title", "text"]
        )

        real = real.dropna(
            subset=["title", "text"]
        )

        fake["label"] = 1

        real["label"] = 0

        if sample_size is not None:

            if sample_size <= 0:

                raise ValueError(
                    "Sample size must be positive."
                )

            fake = fake.sample(
                min(sample_size, len(fake)),
                random_state=42
            )

            real = real.sample(
                min(sample_size, len(real)),
                random_state=42
            )

        df = pd.concat(
            [fake, real],
            ignore_index=True
        )

        df["content"] = (
            df["title"].astype(str)
            + ". "
            + df["text"].astype(str)
        )

        df = df.sample(
            frac=1,
            random_state=42
        ).reset_index(drop=True)

        logger.info(
            f"[DATASET] {len(df)} articles - "
            f"fake={df['label'].sum()}, "
            f"real={(df['label'] == 0).sum()}"
        )

        return (
            df["content"].tolist(),
            df["label"].tolist()
        )


# ============================================================
# Application Components
# ============================================================

preprocessor = TextPreprocessor()

classifier = BERTFakeNewsClassifier(
    preprocessor
)

scraper = NewsScraper()

dataset_builder = DatasetBuilder()

training_lock = threading.Lock()


# ============================================================
# Application Lifespan
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("[APP] Starting FakeScan API...")

    await run_in_threadpool(
        classifier.load
    )

    logger.info("[APP] API is ready.")

    yield

    logger.info("[APP] Shutting down...")


# ============================================================
# FastAPI Application
# ============================================================

app = FastAPI(
    title="FakeScan - Fake News Detection API",
    description=(
        "AI-powered news classification using "
        "a fine-tuned DistilBERT model."
    ),
    version="2.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key"],
    allow_credentials=False,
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


class TrainInput(BaseModel):

    texts: list[str]

    labels: list[int]


# ============================================================
# Security
# ============================================================

def require_admin(
    x_api_key: Optional[str] = Header(default=None)
):

    if not ADMIN_API_KEY:

        raise HTTPException(
            status_code=403,
            detail="Administrative endpoints are disabled."
        )

    if not x_api_key or not hmac.compare_digest(
        x_api_key.encode("utf-8"),
        ADMIN_API_KEY.encode("utf-8")
    ):

        raise HTTPException(
            status_code=401,
            detail="Invalid administrator API key."
        )


def ensure_model_ready():

    if not classifier.is_trained:

        raise HTTPException(
            status_code=503,
            detail="The AI model is not ready."
        )


def train_and_save(
    texts: list[str],
    labels: list[int]
):

    if not training_lock.acquire(blocking=False):

        raise HTTPException(
            status_code=409,
            detail="Training is already running."
        )

    try:

        with classifier.lock:

            metrics = classifier.train(
                texts,
                labels
            )

            classifier.save()

            return metrics

    finally:

        training_lock.release()


# ============================================================
# Home Page
# ============================================================

@app.get("/", response_class=HTMLResponse)
async def root():

    file_path = (
        BASE_DIR / "templates" / "index.html"
    )

    if not file_path.is_file():

        return HTMLResponse(
            content=(
                "<h1>FakeScan API is running</h1>"
                "<p>Frontend file not found.</p>"
                '<a href="/docs">API Documentation</a>'
            )
        )

    return HTMLResponse(
        content=file_path.read_text(
            encoding="utf-8"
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

        "device": str(DEVICE),

        "model_trained": classifier.is_trained,

        "loaded_from": classifier.loaded_from,

        "version": "2.1.0",

        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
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

    try:

        label, confidence = await run_in_threadpool(
            classifier.predict,
            text
        )

    except ValueError as e:

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception:

        logger.exception("[API] Prediction failed.")

        raise HTTPException(
            status_code=500,
            detail="Prediction failed."
        )

    elapsed_ms = (
        time.perf_counter() - start
    ) * 1000

    features = (
        preprocessor.extract_features_manual(text)
    )

    return {
        "label": label,

        "confidence": round(confidence, 4),

        "processing_time_ms": round(
            elapsed_ms, 2
        ),

        "features": features,

        "model": "DistilBERT",

        "max_tokens": classifier.MAX_LEN,

        "disclaimer": (
            "AI classification is not independent fact-checking."
        ),
    }


# ============================================================
# URL Prediction
# ============================================================

@app.post("/predict-url")
async def predict_url(body: URLInput):

    ensure_model_ready()

    total_start = time.perf_counter()

    try:

        article = await scraper.scrape_async(
            body.url
        )

    except ValueError as e:

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except httpx.TimeoutException:

        raise HTTPException(
            status_code=504,
            detail="The news website took too long to respond."
        )

    except httpx.HTTPError:

        raise HTTPException(
            status_code=400,
            detail=(
                "Could not retrieve the article. "
                "The website may block automated requests."
            )
        )

    text = article.full_text()

    prediction_start = time.perf_counter()

    try:

        label, confidence = await run_in_threadpool(
            classifier.predict,
            text
        )

    except Exception:

        logger.exception("[API] URL prediction failed.")

        raise HTTPException(
            status_code=500,
            detail="Article prediction failed."
        )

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

        "processing_time_ms": round(
            elapsed_ms, 2
        ),

        "total_time_ms": round(
            total_ms, 2
        ),

        "features": features,

        "model": "DistilBERT",

        "max_tokens": classifier.MAX_LEN,

        "disclaimer": (
            "AI classification is not independent fact-checking."
        ),
    }


# ============================================================
# Training Endpoint - Protected
# ============================================================

@app.post(
    "/train",
    dependencies=[Depends(require_admin)]
)
async def train_endpoint(body: TrainInput):

    if len(body.texts) != len(body.labels):

        raise HTTPException(
            status_code=400,
            detail="Texts and labels must have the same length."
        )

    if len(body.texts) < 10:

        raise HTTPException(
            status_code=400,
            detail="Provide at least 10 samples."
        )

    if len(body.texts) > 10000:

        raise HTTPException(
            status_code=400,
            detail="Too many training samples."
        )

    if set(body.labels) != {0, 1}:

        raise HTTPException(
            status_code=400,
            detail="Both labels 0 and 1 are required."
        )

    if any(
        not text.strip()
        or len(text) > MAX_TEXT_LENGTH
        for text in body.texts
    ):

        raise HTTPException(
            status_code=400,
            detail="Invalid training text."
        )

    try:

        metrics = await run_in_threadpool(
            train_and_save,
            body.texts,
            body.labels
        )

    except ValueError as e:

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    return {
        "status": "trained",
        "metrics": metrics,
    }


# ============================================================
# Model Metrics
# ============================================================

@app.get("/metrics")
async def metrics():

    if not classifier.metrics:

        return {
            "status": "unavailable",
            "model": HF_MODEL_ID,
            "message": (
                "Training metrics are not stored "
                "with the currently loaded model."
            ),
        }

    return classifier.metrics


# ============================================================
# Demo Dataset - Protected
# ============================================================

@app.get(
    "/demo-data",
    dependencies=[Depends(require_admin)]
)
async def demo_data():

    try:

        texts, labels = await run_in_threadpool(
            dataset_builder.load_kaggle_dataset,
            sample_size=3
        )

    except FileNotFoundError:

        raise HTTPException(
            status_code=404,
            detail="Local training dataset is unavailable."
        )

    return {
        "count": len(texts),
        "texts": texts[:4],
        "labels": labels[:4],
    }


# ============================================================
# Retraining Endpoint - Protected
# ============================================================

@app.post(
    "/retrain",
    dependencies=[Depends(require_admin)]
)
async def retrain(sample_size: int = 500):

    if sample_size < 5 or sample_size > 10000:

        raise HTTPException(
            status_code=400,
            detail="Sample size must be between 5 and 10000."
        )

    try:

        texts, labels = await run_in_threadpool(
            dataset_builder.load_kaggle_dataset,
            sample_size=sample_size
        )

        metrics = await run_in_threadpool(
            train_and_save,
            texts,
            labels
        )

    except FileNotFoundError:

        raise HTTPException(
            status_code=404,
            detail="Local training dataset is unavailable."
        )

    except ValueError as e:

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    return {
        "status": "retrained",
        "metrics": metrics,
    }


# ============================================================
# Application Entry Point
# ============================================================

if __name__ == "__main__":

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=PORT,
    )