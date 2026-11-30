"""
FakeScan - DistilBERT ONNX Export and Quantization
================================================
Converts the trained PyTorch model to ONNX FP32,
then applies dynamic INT8 quantization.

No retraining required.

Run:
    python export_onnx.py
"""

import time
import shutil
from pathlib import Path

import torch
import numpy as np
import onnx
import onnxruntime as ort

from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
)

from onnxruntime.quantization import (
    quantize_dynamic,
    QuantType,
)


# ============================================================
# Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "bert_model"

HF_MODEL_ID = "aimane-acn/fake-news-distilbert"

OUTPUT_DIR = BASE_DIR / "onnx_model"

ONNX_PATH = OUTPUT_DIR / "model.onnx"

QUANTIZED_PATH = OUTPUT_DIR / "model_quantized.onnx"

MAX_LENGTH = 128

OPSET_VERSION = 17

torch.set_num_threads(1)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Utility Functions
# ============================================================

def file_size_mb(path):

    return path.stat().st_size / 1_000_000


def softmax(logits):

    exp = np.exp(
        logits - np.max(logits, axis=-1, keepdims=True)
    )

    return exp / np.sum(
        exp,
        axis=-1,
        keepdims=True
    )


# ============================================================
# ONNX Model Wrapper
# ============================================================

class ONNXModelWrapper(torch.nn.Module):

    def __init__(self, model):

        super().__init__()

        self.model = model

    def forward(self, input_ids, attention_mask):

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        return outputs.logits


# ============================================================
# Step 1 - Load trained DistilBERT
# ============================================================

print("\n" + "=" * 60)
print("STEP 1 - Loading trained DistilBERT")
print("=" * 60)

if (MODEL_DIR / "model.safetensors").is_file():

    model_source = str(MODEL_DIR)

else:

    model_source = HF_MODEL_ID

print(f"Model source: {model_source}")

tokenizer = DistilBertTokenizer.from_pretrained(
    model_source
)

model = DistilBertForSequenceClassification.from_pretrained(
    model_source
)

model.to("cpu")
model.eval()

wrapper = ONNXModelWrapper(model)
wrapper.eval()

print("Model loaded successfully.")


# ============================================================
# Step 2 - Prepare sample input
# ============================================================

print("\n" + "=" * 60)
print("STEP 2 - Preparing sample input")
print("=" * 60)

sample_text = (
    "Scientists published a new research study "
    "about climate change and global temperatures."
)

inputs = tokenizer(
    sample_text,
    max_length=MAX_LENGTH,
    padding="max_length",
    truncation=True,
    return_tensors="pt",
)

input_ids = inputs["input_ids"]

attention_mask = inputs["attention_mask"]

print("Input IDs shape:", input_ids.shape)

print("Attention mask shape:", attention_mask.shape)


# ============================================================
# Step 3 - Export model to ONNX
# ============================================================

print("\n" + "=" * 60)
print("STEP 3 - Exporting model to ONNX")
print("=" * 60)

start = time.perf_counter()

with torch.no_grad():

    torch.onnx.export(
        wrapper,
        (input_ids, attention_mask),
        str(ONNX_PATH),

        export_params=True,

        opset_version=OPSET_VERSION,

        do_constant_folding=True,

        input_names=[
            "input_ids",
            "attention_mask"
        ],

        output_names=[
            "logits"
        ],

        dynamic_axes={
            "input_ids": {
                0: "batch_size",
                1: "sequence_length"
            },

            "attention_mask": {
                0: "batch_size",
                1: "sequence_length"
            },

            "logits": {
                0: "batch_size"
            }
        }
    )

elapsed = time.perf_counter() - start

print(f"ONNX export completed in {elapsed:.2f}s")

print(f"ONNX size: {file_size_mb(ONNX_PATH):.2f} MB")


# ============================================================
# Step 4 - Validate ONNX model
# ============================================================

print("\n" + "=" * 60)
print("STEP 4 - Validating ONNX model")
print("=" * 60)

onnx.checker.check_model(str(ONNX_PATH))

print("ONNX model validation successful.")


# ============================================================
# Step 5 - INT8 Quantization
# ============================================================

print("\n" + "=" * 60)
print("STEP 5 - Applying INT8 quantization")
print("=" * 60)

start = time.perf_counter()

quantize_dynamic(
    model_input=str(ONNX_PATH),

    model_output=str(QUANTIZED_PATH),

    weight_type=QuantType.QInt8,

    op_types_to_quantize=[
        "MatMul",
        "Gemm"
    ],

    per_channel=True,
)

elapsed = time.perf_counter() - start

onnx.checker.check_model(str(QUANTIZED_PATH))

print(f"Quantization completed in {elapsed:.2f}s")

print(
    f"Quantized size: "
    f"{file_size_mb(QUANTIZED_PATH):.2f} MB"
)


# ============================================================
# Step 6 - Save tokenizer and configuration
# ============================================================

print("\n" + "=" * 60)
print("STEP 6 - Saving tokenizer and configuration")
print("=" * 60)

tokenizer.save_pretrained(str(OUTPUT_DIR))

model.config.save_pretrained(str(OUTPUT_DIR))

print("Tokenizer and configuration saved.")


# ============================================================
# Step 7 - Compare predictions
# ============================================================

print("\n" + "=" * 60)
print("STEP 7 - Comparing PyTorch and ONNX predictions")
print("=" * 60)

session_options = ort.SessionOptions()

session_options.intra_op_num_threads = 1

session_options.inter_op_num_threads = 1

session = ort.InferenceSession(
    str(QUANTIZED_PATH),

    sess_options=session_options,

    providers=["CPUExecutionProvider"]
)

test_texts = [

    (
        "Scientists published a peer-reviewed study "
        "about global climate change."
    ),

    (
        "Breaking news! Aliens secretly control "
        "all governments around the world!"
    ),

    (
        "The central bank announced its latest "
        "interest rate decision on Monday."
    ),

    (
        "Doctors are hiding a secret miracle cure "
        "that can eliminate every disease overnight."
    ),

    (
        "The government released its annual "
        "economic report on employment and inflation."
    )
]

matches = 0

for index, text in enumerate(test_texts, start=1):

    encoded = tokenizer(
        text,

        max_length=MAX_LENGTH,

        padding="max_length",

        truncation=True,

        return_tensors="pt",
    )

    # PyTorch prediction

    with torch.inference_mode():

        torch_logits = model(
            input_ids=encoded["input_ids"],

            attention_mask=encoded["attention_mask"]
        ).logits.cpu().numpy()

    torch_probs = softmax(torch_logits)[0]

    torch_pred = int(np.argmax(torch_probs))

    torch_conf = float(np.max(torch_probs))

    # ONNX prediction

    onnx_inputs = {

        "input_ids":
            encoded["input_ids"].cpu().numpy(),

        "attention_mask":
            encoded["attention_mask"].cpu().numpy()
    }

    start = time.perf_counter()

    onnx_logits = session.run(
        ["logits"],
        onnx_inputs
    )[0]

    inference_ms = (
        time.perf_counter() - start
    ) * 1000

    onnx_probs = softmax(onnx_logits)[0]

    onnx_pred = int(np.argmax(onnx_probs))

    onnx_conf = float(np.max(onnx_probs))

    torch_label = (
        "FAKE" if torch_pred == 1 else "RELIABLE"
    )

    onnx_label = (
        "FAKE" if onnx_pred == 1 else "RELIABLE"
    )

    match = torch_pred == onnx_pred

    matches += int(match)

    print(f"\nTest {index}")

    print(f"Text: {text}")

    print(
        f"PyTorch: {torch_label} "
        f"({torch_conf * 100:.2f}%)"
    )

    print(
        f"ONNX:    {onnx_label} "
        f"({onnx_conf * 100:.2f}%)"
    )

    print(f"Inference: {inference_ms:.2f} ms")

    print(f"Match: {'YES' if match else 'NO'}")


# ============================================================
# Step 8 - Final report
# ============================================================

original_size = file_size_mb(ONNX_PATH)

quantized_size = file_size_mb(QUANTIZED_PATH)

reduction = (
    1 - quantized_size / original_size
) * 100

agreement = (
    matches / len(test_texts)
) * 100

print("\n" + "=" * 60)
print("FINAL REPORT")
print("=" * 60)

print(f"ONNX FP32 size:      {original_size:.2f} MB")

print(f"ONNX INT8 size:      {quantized_size:.2f} MB")

print(f"Size reduction:      {reduction:.2f}%")

print(f"Prediction matches:  {matches}/{len(test_texts)}")

print(f"Prediction agreement: {agreement:.2f}%")

print(f"Output directory:    {OUTPUT_DIR}")

print("\nGenerated files:")

for path in sorted(OUTPUT_DIR.iterdir()):

    if path.is_file():

        print(
            f"  {path.name:<35}"
            f"{file_size_mb(path):.2f} MB"
        )

print("\nSUCCESS: ONNX export and quantization completed.")