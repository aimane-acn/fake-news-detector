
# 🧠 FakeScan — Fake News Detection API (DistilBERT)

A full-stack AI project that detects potentially fake or reliable news using NLP and Deep Learning with a fine-tuned DistilBERT model, optimized with ONNX INT8 quantization for efficient CPU inference.

---

## 🌐 Live Demo

🚀 [Try FakeScan Online](https://fake-news-detector-2290e.containers.snapdeploy.app/)

> The application is hosted on SnapDeploy. The first request may take a few moments due to free-tier cold starts.

---

## 🚀 Features

* 🔍 Fake vs reliable news classification
* 📊 Prediction confidence scores
* 🧠 Fine-tuned DistilBERT model
* ⚡ Optimized ONNX INT8 inference
* 🎨 Interactive web interface
* 🐳 Docker containerization
* ☁️ Cloud deployment on SnapDeploy

---

## 🏗️ Tech Stack

* Python, FastAPI
* PyTorch, Hugging Face Transformers
* ONNX Runtime, INT8 Quantization
* HTML / CSS / JavaScript
* Docker, SnapDeploy

---

## 📊 Model Performance

| Metric | Result |
|--------|--------|
| Training samples | 800 |
| Testing samples | 200 |
| Original model accuracy | 95.5% |
| ONNX prediction agreement | 5/5 samples |
| Original ONNX model size | 255.53 MiB |
| Quantized model size | 132.64 MiB |
| Model size reduction | 48.09% |

> The 95.5% accuracy was measured on the original PyTorch model. Full evaluation of the quantized model is still pending.

---

## 📦 Installation

```bash
git clone https://github.com/aimane-acn/fake-news-detector.git
cd fake-news-detector

python -m venv venv_render

# Windows PowerShell
.\venv_render\Scripts\Activate.ps1

# Linux / macOS
source venv_render/bin/activate

pip install -r requirements-render.txt
```

---

## 🚀 Run the API

```bash
python -m uvicorn main_onnx:app --host 127.0.0.1 --port 8000
```

Open in your browser:

```text
http://127.0.0.1:8000
```

The pretrained ONNX model is automatically downloaded from Hugging Face if it is not available locally.

No manual training is required.

---

## 🐳 Run with Docker

```bash
docker build -t fakescan-onnx .
docker run -d --name fakescan -p 8000:8000 fakescan-onnx
```

---

## 📡 API Endpoints

* GET `/` → Web interface
* POST `/predict` → Classify news text
* POST `/predict-url` → Classify article from URL (disabled in production)
* GET `/health` → System status
* GET `/metrics` → Model performance
* GET `/docs` → Interactive API documentation

---

## 📚 Dataset and Training

This project uses a balanced subset of the **ISOT Fake News Dataset**.

The original model can be retrained by installing the training dependencies in a separate Python environment:

```bash
pip install -r requirements.txt
python train.py
```

To export and quantize the trained model:

```bash
python export_onnx.py
```

---

## ⚠️ Important Notes

* The model primarily supports English-language news.
* URL scraping is disabled in production for security reasons.
* Predictions are based on learned patterns, not independent fact-checking.
* Cloud deployment uses CPU inference without requiring a GPU.

---

## 📌 Future Improvements

* Multilingual support (Arabic / French)
* Training on a larger dataset
* Full evaluation of the quantized model
* Secure URL scraping
* External fact-checking integration

---

## 👨‍💻 Author

**ACHIBANE Aimane**

Master's Student in Data Analytics & Artificial Intelligence.

---

⭐ If you like this project, consider giving it a star on GitHub!
