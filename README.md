# Depth Anything V2 — ONNX & TensorRT Benchmark

## Overview

This project benchmarks **Depth Anything V2 (Small)** monocular depth estimation across three inference runtimes:

| Format | Framework | File |
|--------|-----------|------|
| **PyTorch** | HuggingFace Transformers | `models/depth_anything_v2/` |
| **ONNX** | ONNX Runtime (GPU) | `models/depth_anything_v2.onnx` |
| **TensorRT** | NVIDIA TensorRT | `models/depth_anything_v2.engine` |

It includes a FastAPI server that exposes a unified `/api/v1/depth/predict` endpoint for all formats, and a benchmark script that measures inference time and throughput (FPS) on COCO val2014 images.

## Benchmark Results

> Tested on 50 COCO val2014 images × 10 iterations = 500 total inferences per format.

| Metric | PyTorch | ONNX | TensorRT |
|--------|---------|------|----------|
| **Mean Inference Time** | 13.21 ms ± 0.19 ms | 11.98 ms ± 0.12 ms | **9.31 ms ± 0.10 ms** |
| **Throughput** | 75.7 FPS | 83.5 FPS | **107.4 FPS** |
| **Median** | 13.20 ms | 12.00 ms | **9.30 ms** |
| **P95 / P99** | 13.40 / 14.20 ms | 12.20 / 12.40 ms | **9.40 / 9.60 ms** |
| **Speedup vs PyTorch** | 1.00× | 1.10× | **1.42×** |

![Benchmark Results](benchmark_results/benchmark_plot.png)

## Setup

### Device Information

- **OS:** Ubuntu 20.04.6 LTS x86_64
- **CPU:** 11th Gen Intel Core i7-11700 @ 2.50 GHz (8 cores / 16 threads)
- **RAM:** 64 GB
- **GPU:** 2× NVIDIA GeForce RTX 3090 24 GB
- **NVIDIA Driver:** 575.51.03
- **CUDA:** 11.4

### Environment

```bash
conda create -n onnx_tensorrt python=3.11.9 -y
conda activate onnx_tensorrt
```

### Dependencies

```bash
pip install -r requirements.txt
pip install onnxscript   # Required for ONNX export
```

### Download & Convert Models

```bash
# 1. Download Depth Anything V2 Small from HuggingFace (~95 MB)
python download_model.py

# 2. Export to ONNX format
python convert_2_onnx.py

# 3. Convert to TensorRT engine (requires NVIDIA GPU)
python convert_2_tensorrt.py
```

### Prepare Test Images

Download the COCO val2014 dataset for benchmarking:

```bash
wget http://images.cocodataset.org/zips/val2014.zip
unzip val2014.zip -d ./images/
```

This provides 40,504 validation images for comprehensive benchmarking.

## Usage

### Start API Server

```bash
./run_app.sh
```

The server starts at `http://localhost:8000` with auto-reload enabled.

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/depth/predict` | Run depth estimation on an uploaded image |
| `GET` | `/api/v1/depth/models` | List available model formats and their status |
| `GET` | `/api/v1/depth/health` | Health check |
| `GET` | `/api/v1/info` | API information |
| `GET` | `/docs` | Interactive Swagger UI |

#### Example: Depth Estimation

```bash
curl -X POST "http://localhost:8000/api/v1/depth/predict" \
  -F "file=@test_image.jpg" \
  -F "model_format=tensorrt" \
  -F "img_size=518"
```

Response:
```json
{
  "success": true,
  "model_format": "tensorrt",
  "inference_time": 0.0093,
  "depth_info": {
    "depth_map_size": {"width": 518, "height": 518},
    "original_size": {"width": 640, "height": 480},
    "depth_min": 0.15,
    "depth_max": 38.72
  }
}
```

### Benchmarking

```bash
# Run on all val2014 images (default: 10 iterations each)
python benchmark.py

# Test with specific number of images
python benchmark.py --max-images 50

# Test specific model formats only
python benchmark.py --models onnx tensorrt --max-images 20

# Custom iterations and warmup
python benchmark.py --iterations 20 --warmup 5

# Skip plot generation
python benchmark.py --max-images 100 --no-plot
```

#### Benchmark Options

| Option | Default | Description |
|--------|---------|-------------|
| `--image` | `images/val2014` | Path to test image or directory |
| `--max-images` | all | Maximum number of images to test |
| `--models` | all | Formats to benchmark: `pytorch`, `onnx`, `tensorrt` |
| `--iterations` | 10 | Benchmark iterations per image |
| `--warmup` | 3 | Warmup iterations (first image only) |
| `--output-dir` | `benchmark_results` | Output directory for results |
| `--url` | `http://localhost:8000` | API server URL |
| `--no-plot` | — | Skip generating performance plots |

#### Output

Results are saved to `benchmark_results/`:
- `benchmark.json` — Raw metrics in JSON format
- `benchmark_plot.png` — 6-panel performance visualization

## Project Structure

```
.
├── download_model.py        # Download Depth Anything V2 from HuggingFace
├── convert_2_onnx.py        # PyTorch → ONNX conversion
├── convert_2_tensorrt.py    # ONNX → TensorRT conversion
├── benchmark.py             # Performance benchmark script
├── run_app.sh               # Start API server
├── requirements.txt         # Python dependencies
├── app/
│   ├── main.py              # FastAPI application entry point
│   ├── api/
│   │   ├── routes.py        # API router configuration
│   │   └── endpoints/
│   │       └── depth.py     # Depth estimation endpoint
│   └── utils/
│       ├── load_model.py    # Model loader (PyTorch/ONNX/TRT)
│       └── process.py       # Image preprocessing & postprocessing
├── models/                  # Model files (generated)
│   ├── depth_anything_v2/   # HuggingFace PyTorch model
│   ├── depth_anything_v2.onnx
│   └── depth_anything_v2.engine
├── images/
│   └── val2014/             # COCO validation images
└── benchmark_results/       # Benchmark outputs
    ├── benchmark.json
    └── benchmark_plot.png
```
