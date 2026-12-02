# 🧠 FakeScan — Fake News Detection API (DistilBERT + ONNX INT8)

FakeScan is an academic AI prototype that classifies news text and online articles as **RELIABLE** or **FAKE** using a fine-tuned DistilBERT model optimized with ONNX and dynamic INT8 quantization for lightweight CPU inference.

> **Disclaimer:** FakeScan is an AI classification prototype, not an independent fact-checking service. Predictions may be inaccurate, even for articles from reputable news outlets.

---

## 🌐 Live Demo

🚀 [Try FakeScan Online](https://aimane-fakescan-2290e.containers.snapdeploy.app/)

> The first request may take up to 90 seconds due to cold start. Please be patient.

---

## 🚀 Features

* **Text Analysis**: Classifies pasted headlines and news articles.
* **URL Analysis**: Extracts and classifies content from supported news websites.
* **ONNX INT8 Inference**: Optimized CPU inference without heavy training dependencies.
* **Secure API**: SSRF protection, DNS rebinding protection, rate limiting, request size limits, and bounded decompression.
* **Interactive API Documentation**: Swagger UI available at `/docs`.
* **Responsive Web Interface**: Simple interface for text and URL analysis.

### Supported News Websites

CNN, BBC, Reuters, AP News, The New York Times, The Guardian, Al Jazeera, CNBC, NBC News, ABC News, Fox News, The Washington Post, USA Today, The Independent, and Forbes.

---

## 🏗️ Architecture & Tech Stack

* **Backend**: Python 3.12.10, FastAPI, Uvicorn
* **Deep Learning**: DistilBERT, PyTorch, Hugging Face
* **Inference**: ONNX Runtime, Dynamic INT8, Tokenizers, NumPy
* **Web Scraping**: HTTPX, HTTPCore, BeautifulSoup4
* **Frontend**: HTML, CSS, JavaScript
* **Deployment**: Docker ARM64, SnapDeploy

---

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| Base model | DistilBERT (`distilbert-base-uncased`) |
| Dataset | ISOT Fake News Dataset |
| Dataset size | 1,000 balanced articles |
| Training / Testing | 800 / 200 articles |
| Training epochs | 1 |
| Original PyTorch test accuracy | **95.5%** |
| ONNX INT8 validation | 5/5 matching predictions |
| Full ONNX INT8 test accuracy | Not yet evaluated |
| Original model size (FP32) | 255.53 MiB |
| Quantized model size (INT8) | 132.64 MiB |
| Model size reduction | **48.09%** |

### Model Limitations

* Only the first 128 tokens of each article are analyzed.
* The model was primarily trained on English news.
* Predictions may be affected by dataset bias and changes in news content over time.
* Model confidence does not guarantee factual accuracy.

---

## 📦 Local Installation & Startup

```bash
git clone https://github.com/aimane-acn/fake-news-detector.git
cd fake-news-detector

python -m venv venv_render
```

Activate the virtual environment:

```powershell
# Windows PowerShell
.\venv_render\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source venv_render/bin/activate
```

Install dependencies and start the application:

```bash
pip install -r requirements-render.txt
python -m uvicorn main_onnx:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser.

---

## ⚙️ Environment Variables

| Variable | Default |
|----------|---------|
| `PORT` | `8000` |
| `MODEL_SOURCE` | `auto` |
| `HF_MODEL_ID` | `aimane-acn/fake-news-distilbert-onnx` |
| `ENABLE_URL_SCRAPING` | `false` (`true` in Docker) |
| `MAX_RESPONSE_SIZE_MB` | `5` |
| `MAX_REQUEST_BODY_BYTES` | `524288` |
| `RATE_LIMIT_PREDICT_PER_MIN` | `20` |
| `RATE_LIMIT_URL_PER_MIN` | `5` |
| `RATE_LIMIT_GLOBAL_PER_MIN` | `60` |
| `TRUST_PROXY_HEADERS` | `false` |

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Web interface |
| GET | `/health` | Application and model status |
| POST | `/predict` | Text classification |
| POST | `/predict-url` | URL extraction and classification |
| GET | `/metrics` | Model performance metrics |
| GET | `/docs` | Interactive API documentation |

---

## 🔒 Security & Testing

* SSRF and DNS rebinding protection with validated IP pinning.
* Strict domain allowlist and redirect validation.
* HTTP request size limits (`413`).
* Sliding-window rate limiting (`429`).
* Bounded gzip/deflate decompression.
* Controlled concurrency and request timeouts.
* Non-root Docker container.
* **28/28 automated tests passed.**
* **Production dependencies audited using pip-audit.**

Run the automated tests:

```bash
python -m unittest discover -s tests -v
```

---

## 🐳 Docker & Deployment

FakeScan is deployed on SnapDeploy using an optimized Linux ARM64 Docker image.

### Production Configuration

| Resource | Configuration |
|----------|---------------|
| Architecture | `linux/arm64` |
| RAM | 512 MiB |
| CPU | 0.25 vCPU |
| Runtime | ONNX Runtime CPU |
| Quantization | Dynamic INT8 |
| Port | 8000 |

Build the Docker image:

```bash
docker buildx build --platform linux/arm64 -t fakescan-onnx:arm64 --load .
```

Run the container:

```bash
docker run -d --name fakescan --memory=512m --cpus=0.25 -p 8000:8000 fakescan-onnx:arm64
```

---

## 🤗 Hugging Face Models

* [Original DistilBERT Model](https://huggingface.co/aimane-acn/fake-news-distilbert)
* [Optimized ONNX INT8 Model](https://huggingface.co/aimane-acn/fake-news-distilbert-onnx)

---

## 📌 Future Improvements

* Expand the training dataset with recent and diverse news articles.
* Improve model generalization and confidence calibration.
* Evaluate ONNX INT8 on the complete test dataset.
* Support longer articles through segment-based analysis.
* Update and validate historical training dependencies.
* Integrate multilingual support and external fact-checking APIs.

---

## 👨‍💻 Author

**ACHIBANE Aimane**