# OCR & Text Redaction Utility

A modular, CPU-optimized **Optical Character Recognition (OCR) & Inpainting-Based Text Redaction** system trained and evaluated on the **IIIT5K-Words** dataset.

The architecture strictly separates the reusable core inference engine (`ocr_engine`) from the training pipeline (`training`), the command-line wrapper (`cli`), and the web service (`api`).

---

## 1. Architecture Overview

```text
├── ocr_engine/             # Reusable CPU inference library (zero CLI/FastAPI deps)
│   ├── config.py           # Engine, detector, recognizer, preprocessor, redactor configs
│   ├── preprocessing.py    # Extensible pipeline: scale, denoise, grayscale, CLAHE, sharpen
│   ├── detector.py         # CPU ONNX DBNet word detector + reading-order sorting
│   ├── recognizer.py       # CPU ONNX CRNN word recognizer + pure-NumPy CTC decoding
│   ├── redactor.py         # Dilated mask + OpenCV inpainting (Telea / Navier-Stokes)
│   └── pipeline.py         # OCREngine orchestrator (`process_image`, `process_bytes`, `process_file`)
├── training/               # Training, ONNX export, INT8 quantization, evaluation
│   ├── dataset.py          # IIIT5K PyTorch Dataset + data augmentation
│   ├── metrics.py          # Word accuracy, char precision/recall/F1, Levenshtein edit distance, IoU
│   ├── train_recognizer.py # Fine-tunes CRNN MobileNetV3 on IIIT5K with val checkpointing
│   ├── export_cpu.py       # Exports ONNX FP32, applies INT8 dynamic quantization, benchmarks CPU
│   └── evaluate.py         # Evaluates on 3,000 IIIT5K test words + synthetic multi-word pages
├── cli/
│   └── main.py             # CLI wrapper (`./textrecognizer image.png`)
├── api/
│   └── app.py              # FastAPI service (`/health`, `/ocr`, `/redact`, `/redact-ocr`)
├── models/                 # Exported ONNX models (`detector.onnx`, `recognizer_fp32.onnx`, `recognizer_int8.onnx`)
├── reports/                # Saved JSON training history, evaluation metrics, CPU benchmarks
└── tests/                  # Unit and end-to-end integration tests
```

### Design Rationale (IIIT5K → Full-Image OCR & Redaction)
* **IIIT5K-Words** provides **2,000 training** and **3,000 test** cropped *single-word* images (`GroundTruth` uppercase labels in `traindata.csv`/`testdata.csv`, plus case-sensitive `chars` and `charBB` in `trainCharBound.csv`/`testCharBound.csv`).
* To handle arbitrary multi-word PNG images (`image.png`) and output word-level `[top, left, bottom, right]` bounding boxes + redacted images, the engine uses a two-stage CPU pipeline:
  1. **Text Detection:** Lightweight `db_mobilenet_v3_large` (exported to `models/detector.onnx`) localizes words in `[top, left, bottom, right]` pixel coordinates.
  2. **Text Recognition:** Fine-tuned `crnn_mobilenet_v3_large` (exported to `models/recognizer_fp32.onnx` and INT8-quantized to `models/recognizer_int8.onnx`) transcribes word crops in batches on CPU via ONNX Runtime.
  3. **Inpainting Redaction:** Detected boxes are expanded into a dilated binary mask and removed using OpenCV inpainting (`INPAINT_TELEA` or `INPAINT_NS`).

---

## 2. Environment Setup

Tested on **Python 3.11.18** inside the `legality` Conda environment on Windows:

```bash
conda create -n legality python=3.11 -y
conda activate legality
pip install -r requirements.txt
pip install -e . --no-deps
```

---

## 3. CLI Usage

Run on any PNG image (outputs `<stem>_text.json` and `<stem>_redacted.png`):

```bash
# POSIX / Git Bash / Linux / macOS
./textrecognizer image.png

# Windows CMD / PowerShell
.\textrecognizer.bat image.png

# Or via Python module / installed console script
textrecognizer image.png
python -m cli.main image.png --scale 1.25 --grayscale --sharpen
```

### CLI Options
* `-o, --output-dir`: Output directory (defaults to input image's directory)
* `--scale <float>`: Uniform scaling factor (default `1.0`)
* `--grayscale`: Convert image to grayscale before OCR
* `--sharpen` / `--sharpen-strength <float>`: Unsharp-mask sharpening
* `--denoise` / `--clahe`: Optional denoising and CLAHE contrast enhancement
* `--inpaint-method {telea,ns}`: OpenCV inpainting algorithm (default `telea`)
* `--inpaint-radius <int>` / `--dilate-pixels <int>`: Mask dilation and inpainting radius
* `--no-quantized`: Use FP32 ONNX recognizer instead of INT8 quantized ONNX

### Sample JSON Output (`image_text.json`)
Bounding boxes use `[top, left, bottom, right]` integer pixel coordinates:
```json
[
  {
    "word": "INVOICE",
    "bounding_box": [48, 38, 102, 224]
  },
  {
    "word": "TOTAL",
    "bounding_box": [132, 38, 181, 175]
  }
]
```

---

## 4. FastAPI Web Service

Start the server:
```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

### Endpoints
* `GET /health` — Health check (`{"status": "ok", "models_loaded": true}`)
* `POST /ocr` — Accepts `file` (`multipart/form-data`) + optional preprocessing query params (`scale`, `grayscale`, `sharpen`, `sharpen_strength`, `denoise`, `clahe`); returns JSON word list + timings.
* `POST /redact` — Accepts `file` + optional preprocessing & `method` (`telea`/`ns`); returns redacted `image/png`.
* `POST /redact-ocr` — Accepts `file` + optional preprocessing & `method`; returns JSON containing `words`, `redacted_image_base64`, and `timings_ms`.

Example request:
```bash
curl -X POST "http://127.0.0.1:8000/redact-ocr?sharpen=true" -F "file=@sample.png"
```

---

## 5. Training, CPU Optimization & Evaluation

### Reproduce Training, Export & Evaluation
```bash
# 1. Fine-tune CRNN recognizer on IIIT5K (90/10 train/val split)
python -m training.train_recognizer --epochs 6 --batch-size 64

# 2. Export ONNX models, apply INT8 dynamic quantization, and benchmark CPU latency
python -m training.export_cpu

# 3. Evaluate on all 3,000 IIIT5K test words + 25 synthetic multi-word pages
python -m training.evaluate
```

### IIIT5K Test Set Evaluation (3,000 Words, Case-Insensitive)
Saved in `reports/evaluation_results.json`:

| Model Variant | Word Accuracy | Char Precision | Char Recall | Char F1 | Mean Edit Distance | CER |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pretrained Baseline (PyTorch FP32) | 0.7373 | 0.9167 | 0.9243 | 0.9205 | 0.5283 | 0.1038 |
| Fine-Tuned (PyTorch FP32) | 0.7390 | 0.9392 | 0.9039 | 0.9212 | 0.5810 | 0.1142 |
| Fine-Tuned (ONNX FP32) | 0.7390 | 0.9392 | 0.9039 | 0.9212 | 0.5810 | 0.1142 |
| Fine-Tuned (ONNX INT8 Quantized) | 0.7367 | 0.9370 | 0.9043 | 0.9203 | 0.5800 | 0.1140 |

### Synthetic Multi-Word Page Evaluation (25 Pages)
* **Detection Precision / Recall / F1 (IoU ≥ 0.5):** `0.8185` / `0.8840` / `0.8500`
* **End-to-End Word Accuracy (on matched boxes):** `0.7225` (`0.6400` overall)
* **End-to-End Mean Edit Distance (on matched boxes):** `0.5528`

### CPU Optimization Benchmark (Batch Size = 16 Word Crops)
Saved in `reports/cpu_benchmark.json`:

| Runtime | Median Latency (ms) | Speedup vs PyTorch | Model Size (MB) |
| :--- | :---: | :---: | :---: |
| PyTorch FP32 (CPU) | 58.79 ms | 1.00× | — |
| ONNX Runtime FP32 (CPU) | 23.98 ms | **2.45×** | 17.23 MB |
| ONNX Runtime INT8 (CPU) | 25.52 ms | **2.30×** | **12.84 MB** (-25.5%) |

*(Detector `models/detector.onnx` size: `15.33 MB`)*

---

## 6. Running Tests

```bash
pytest tests/ -v
```
