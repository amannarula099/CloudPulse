"""Versioned post-NMS detections with strict input/settings provenance."""
import hashlib
import json
from pathlib import Path
import numpy as np
from .detector import Detection

def sha256(path):
    with open(path, 'rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def metadata(args, timestamps, width, height):
    return dict(version=1, model_sha256=sha256(args.model), source_sha256=sha256(args.video),
                confidence=args.confidence, nms_iou=args.nms_iou, crops=args.crops,
                preprocessing='BGR float32 CHW 416 top-left letterbox pad114 byte-scale; YOLOX strides8/16/32; strongest80-class; vehicle filter; class-aware NMS',
                coordinates='source pixels xyxy', width=width, height=height, timestamps=timestamps)

def load(path, expected):
    data = json.loads(Path(path).read_text())
    if data['metadata'] != expected: raise ValueError('Detection cache provenance/settings mismatch')
    if len(data['frames']) != len(expected['timestamps']): raise ValueError('Incomplete detection cache')
    frames = []
    for row in data['frames']:
        result = []
        for d in row:
            box = np.array(d['box'], dtype=float)
            if box.shape != (4,) or not np.isfinite(box).all() or not np.all(box[2:] > box[:2]): raise ValueError('Invalid cached box')
            result.append(Detection(box, float(d['score']), int(d['class_id'])))
        frames.append(result)
    return frames

def save(path, meta, frames):
    Path(path).write_text(json.dumps(dict(metadata=meta, frames=[[dict(box=d.box.tolist(),score=d.score,class_id=d.class_id) for d in row] for row in frames])))
