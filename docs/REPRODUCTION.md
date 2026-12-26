# Reproduction notes

Do not run historical scripts on a production server. Review source and use an isolated workspace. Model weights and source data are not included.

## Computer vision core (offline only)

Use a Python environment with NumPy, SciPy, OpenCV-headless and ONNX Runtime. FFmpeg and FFprobe are required for the offline video-processing CLI. An appropriate pretrained YOLOX-Tiny ONNX model and a video you have permission to process must be obtained separately. The original detector expects a raw-head ONNX model with 416×416 inputs; arbitrary YOLO ONNX files may not be compatible.

```bash
cd computer-vision
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p outputs
python -m unittest discover -s tests -v
python -m cloudvision --help
```

The archived CLI takes explicit `--model` and `--video` arguments. Inspect `--help`, configure the counting lines for the specific camera and use permitted local input. The tests are retained from the recorded project; this public package was not runtime-tested in a fully provisioned environment.

## Big Data source

The original processing workflow uses an ARM64 Linux environment, Java, PySpark and a dedicated storage mount with an explicitly verified UUID. The storage root is now configurable with `CLOUDPULSE_ROOT` and the separate expected mount identifier with `CLOUDPULSE_DISK_UUID`. Do not weaken the disk guard or point it at a live deployment. The original setup script is not included. The verified pipeline used Spark local execution, NYC TLC January–April 2025 data, time-aware feature generation, March validation and a held-out April test period. The Power BI packaging script expects prior versioned pipeline and forecast outputs. Read the module source and docstrings before running any stage.

## Benchmark source

The detector-comparison script is provided for inspection of the evaluated protocol, not a self-contained runner. The corresponding pinned reference-preparation script, model files, dataset and historical environment are absent and must be separately authorized and acquired. No fresh benchmark has been run here.
