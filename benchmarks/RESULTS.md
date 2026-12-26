# Documented November 2026 project results

## Big Data

- Input: official January–April 2025 NYC yellow-taxi trip records.
- Raw records: 15,168,579; retained after cleaning: 14,029,403.
- Task: predict low/medium/high future zone-hour pickup-demand tier from delayed historical and temporal features.
- March validation selected the Random Forest candidate; 185,040 held-out April zone-hours yielded 71.88% accuracy and 0.7132 macro-F1.
- Pickup-demand proxy is not direct measurement of road congestion. Execution used local Spark on one Pi, not a multi-node cluster.

## Computer vision

The fixed comparison used 900 annotated frames from three UA-DETRAC sequences and 5,661 eligible car/bus boxes. At confidence 0.30 and IoU 0.50:

| Detector | Precision | Recall | F1 | AP50 | AP50:95 |
|---|---:|---:|---:|---:|---:|
| YOLOX-Tiny | 88.53% | 79.08% | 83.54% | 85.20% | 55.42% |
| RT-DETR-R18 | 72.69% | 90.32% | 80.55% | 88.46% | 61.44% |

These values reflect a restricted car/bus detection subset. They do not establish identity tracking accuracy, crossing-event accuracy or performance on all traffic categories. See the original evaluation source for the documented custom matching protocol and limitations.
