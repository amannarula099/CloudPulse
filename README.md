# CloudPulse
### Integrated Big Data and Computer Vision Platform

**Aman Narula** · Individual MCA academic project · Thapar Institute of Engineering & Technology  
[Live CloudPulse application](https://cloudpulse.amannarula.com)

CloudPulse combines historical NYC yellow-taxi pickup-demand analytics with experimental recorded-video vehicle analytics. The applications were implemented on a Raspberry Pi 5 (8 GB RAM, ARM64 Linux, NVMe storage). This repository is a curated source portfolio, not a full production server export.

## Highlights

| Module | Documented result |
|---|---:|
| Taxi trips processed (January–April 2025) | 15,168,579 |
| Trips retained after cleaning | 14,029,403 |
| Random Forest, held-out April zone-hours | 185,040 |
| Random Forest test accuracy | 71.88% |
| Random Forest macro-F1 | 0.7132 |
| Vehicle detection evaluation | 900 frames, 5,661 eligible car/bus reference boxes |
| YOLOX-Tiny precision / recall / F1 | 88.53% / 79.08% / 83.54% |
| RT-DETR-R18 precision / recall / F1 | 72.69% / 90.32% / 80.55% |

The numerical results are from the documented November 2026 project runs, not new runs on this published source bundle. They do not establish road-congestion measurement, vehicle-counting accuracy, universal model accuracy, or real-time operation.

## System overview

```mermaid
flowchart TD
  A["NYC TLC trip archives"] --> B["PySpark cleaning and aggregation"]
  B --> C["Parquet and temporal features"]
  C --> D["Random Forest demand-tier evaluation"]
  D --> E["Power BI and historical prediction explorer"]
  F["Recorded traffic video"] --> G["YOLOX-Tiny ONNX inference"]
  G --> H["Kalman tracking and association"]
  H --> I["Crossing predictions and annotated output"]
  J["UA-DETRAC annotated subset"] --> K["YOLOX-Tiny vs RT-DETR benchmark"]
  I --> L["CloudPulse web presentation"]
  E --> L
  K --> L
```

## Repository navigation

- [Big Data processing and modelling](big-data/): original archived Python scripts for input profiling, preprocessing, retrospective forecasting and Power BI report packaging.
- [Computer Vision core](computer-vision/): archived detection, tracking, finite-line crossing and offline processing code, plus original unit-test source.
- [Benchmark reference](benchmarks/): historical evaluation source and documented numerical results.
- [Scope, provenance and limitations](docs/SOURCE_AND_SCOPE.md): exactly what is included, excluded and sanitized.
- [Reproduction and setup notes](docs/REPRODUCTION.md): dependencies, instructions and limits.

## Stack

Python · PySpark · Apache Spark · Parquet · Power BI · Random Forest · OpenCV · ONNX Runtime · SciPy · Linux · Raspberry Pi 5

The deployed application also uses FastAPI and Cloudflare Tunnel. Production web routes, authentication implementation, deployment configuration, credentials, user data, model weights, datasets and binaries are intentionally not included in this portfolio.

## External data and models

- [NYC Taxi & Limousine Commission trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
- [UA-DETRAC project](https://sites.google.com/view/daweidu/projects/ua-detrac)
- [YOLOX upstream project](https://github.com/Megvii-BaseDetection/YOLOX)
- [RT-DETR-R18 model](https://huggingface.co/PekingU/rtdetr_r18vd)

Use source datasets, pretrained models and software under their respective terms. No third-party dataset or model checkpoint is redistributed here. No open-source license is assigned to the original portfolio code in this repository pending author review.

## Live demonstration

[Open CloudPulse](https://cloudpulse.amannarula.com). The public application is hosted separately and may require sign-in for selected features. This repository is not a production installation guide.
