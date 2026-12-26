"""YOLOX raw-head decoding; BGR byte-scale preprocessing."""
from dataclasses import dataclass
import hashlib
import cv2
import numpy as np

VEHICLES = {1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}
EXPECTED_HASH = '427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7'

@dataclass
class Detection:
    box: np.ndarray
    score: float
    class_id: int

def preprocess(frame):
    h, w = frame.shape[:2]
    scale = min(416 / h, 416 / w)
    canvas = np.full((416, 416, 3), 114, np.uint8)
    resized = cv2.resize(frame, (int(w * scale), int(h * scale)))
    canvas[:resized.shape[0], :resized.shape[1]] = resized
    return np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32), scale

def iou(a, b):
    lo = np.maximum(a[:2], b[:2]); hi = np.minimum(a[2:], b[2:])
    intersection = np.prod(np.maximum(0, hi - lo))
    return float(intersection / max(1e-12, np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - intersection))

def nms(detections, threshold):
    remaining = sorted(detections, key=lambda d: d.score, reverse=True); kept = []
    while remaining:
        d = remaining.pop(0); kept.append(d)
        remaining = [x for x in remaining if x.class_id != d.class_id or iou(x.box, d.box) <= threshold]
    return kept

def decode(raw, scale, shape, confidence=.30, nms_iou=.45):
    raw = np.asarray(raw)
    if raw.shape != (1, 3549, 85):
        raise ValueError(f'Unexpected output shape: {raw.shape}')
    grids, strides = [], []
    for stride in (8, 16, 32):
        y, x = np.meshgrid(np.arange(416 // stride), np.arange(416 // stride), indexing='ij')
        grids.append(np.stack([x, y], -1).reshape(-1, 2)); strides.extend([stride] * x.size)
    p = raw[0]; stride = np.asarray(strides)[:, None]
    with np.errstate(over='ignore', invalid='ignore'):
        centers = (p[:, :2] + np.concatenate(grids)) * stride
        sizes = np.exp(p[:, 2:4]) * stride
        boxes = np.concatenate([centers - sizes / 2, centers + sizes / 2], 1) / scale
    classes = p[:, 5:].argmax(1)
    scores = p[:, 4] * p[np.arange(len(p)), classes + 5]
    h, w = shape[:2]; result = []
    for box, score, cls in zip(boxes, scores, classes):
        if cls not in VEHICLES or not np.isfinite(score) or score < confidence or not np.isfinite(box).all():
            continue
        box = np.clip(box, [0, 0, 0, 0], [w, h, w, h])
        if np.all(box[2:] > box[:2]): result.append(Detection(box, float(score), int(cls)))
    return nms(result, nms_iou)

class Detector:
    def __init__(self, model, confidence=.30, nms_iou=.45, crops=None):
        import onnxruntime as ort
        with open(model, 'rb') as f: self.model_hash = hashlib.file_digest(f, 'sha256').hexdigest()
        if self.model_hash != EXPECTED_HASH: raise ValueError('Model SHA256 mismatch')
        options = ort.SessionOptions(); options.intra_op_num_threads = 2; options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model), sess_options=options, providers=['CPUExecutionProvider'])
        if self.session.get_inputs()[0].shape != [1, 3, 416, 416]: raise ValueError('Unexpected model input')
        self.confidence = confidence; self.nms_iou = nms_iou; self.crops = crops

    def __call__(self, frame):
        h, w = frame.shape[:2]; detections = []
        for region in self.crops or [(0, 0, 1, 1)]:
            x1, y1, x2, y2 = [int(v * size) for v, size in zip(region, [w, h, w, h])]
            crop = frame[y1:y2, x1:x2]
            if not crop.size: raise ValueError('Empty crop')
            tensor, scale = preprocess(crop)
            raw = self.session.run(None, {self.session.get_inputs()[0].name: tensor})[0]
            for d in decode(raw, scale, crop.shape, self.confidence, self.nms_iou):
                d.box += [x1, y1, x1, y1]; detections.append(d)
        return nms(detections, self.nms_iou)
