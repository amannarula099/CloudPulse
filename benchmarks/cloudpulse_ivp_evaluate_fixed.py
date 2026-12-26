#!/usr/bin/env python3
"""Resumable CloudPulse car/bus detection benchmark, executed only on the Pi.

Use --start to detach from SSH; --status prints progress and the log tail.
The already installed reference-preparation script is checksum-pinned and reused
for disk guards and annotation parsing. No packages, services, or models change.
"""
from __future__ import annotations
import argparse
from collections import Counter
import contextlib
import csv
import fcntl
import hashlib
import html
import importlib.metadata as md
import importlib.util
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import zipfile

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_name] = '2'
import numpy as np

CORE = Path(os.environ.get('CLOUDPULSE_IVP_CORE', '/mnt/cloudpulse-data/app/core')).resolve()
BASE = CORE / 'outputs/ivp_benchmark'
HELPER_SHA = 'e53b1016ea966616667c3e04b3baeeb2e83d16b4f7277fdb12efabc16f3b4bce'
DETECTOR_SHA = '9911e097c3cd1cee3048015b594ff8a5ddc50f46f8587c8070e542071d8bf8e2'
PREVIOUS_SCRIPT_SHA = 'faadb4c6c5d40c229d15793c13fe89a42c48c97f2711741bf685e92998b5dfda'
CLASSES = {2: 'car', 5: 'bus'}
VEHICLES = {1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}
PACKAGE_NAMES = ('numpy','opencv-python-headless','onnxruntime','scipy','torch',
                 'torchvision','transformers','Pillow','pycocotools')
PROTOCOL = {
    'version': 'cloudpulse_car_bus_detection_v1',
    'scope': 'Car and bus bounding-box detection on a fixed UA-DETRAC mirrored subset',
    'sequences': ['MVI_39361','MVI_39501','MVI_40701'], 'frames_per_sequence': 300,
    'source_frame_interval_inclusive': [1,300], 'training_or_tuning': False,
    'classes': {'2':'car','5':'bus'},
    'inference_score_floor': 0.001, 'operating_confidence': 0.30,
    'operating_iou': 0.50, 'ap_iou_thresholds': [0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95],
    'recall_points': 101, 'max_detections_per_image_per_class': 100,
    'aggregation': 'Precision/recall/F1 are micro-pooled over car and bus; AP averages eligible classes, and AP50:95 also averages the ten IoU thresholds. Undefined metrics are null/N/A, never fabricated as 100%.',
    'boxes': 'Continuous xyxy/xywh coordinates clipped to the 960x540 image; no one-pixel offset.',
    'positive_reference_rule': 'car/bus, truncation_ratio <= 0.5, and less than 50% of its clipped area in each individual ignored-region rectangle. Occluded eligible targets are retained.',
    'ignore_rule': 'Dataset ignored rectangles plus excluded target boxes (van/others, truncation > 0.5, or target largely in an ignored rectangle). Unmatched predictions with >= 50% of their own area inside any one ignore box are ignored, at every AP IoU threshold. Eligible positive matches have priority.',
    'ignore_ioa': 0.50, 'max_truncation_ratio': 0.50,
    'matching': 'COCO confidence-ordered, same-class one-to-one matching; custom fixed-IoA ignore boxes allow many ignored predictions.',
    'yolox': 'Existing application raw-head decoder/preprocessor; full frame 416x416 BGR byte scale; class-aware NMS IoU 0.45; equivalent vectorized NMS checked against application code.',
    'rtdetr': 'Pinned RT-DETR-R18 safetensors and saved processor, 640x640 RGB; native postprocessing; no extra NMS.',
    'runtime': 'Two CPU inference threads, one frame at a time. Timer includes preprocessing, inference, and postprocessing; excludes JPEG decode, warm-up and file writes. Score floor is 0.001, not the production 0.30 setting.',
    'not_measured': ['original demo-clip accuracy','vehicle crossing/counting accuracy',
                     'motorcycle/bicycle/truck/van classification accuracy','live road congestion'],
    'limitations': ['Availability-based 900-frame subset, not the full official benchmark or an unbiased population estimate.',
                    'No independent byte comparison against unavailable author archive; mirror files are hash-pinned.',
                    'MVI_39361 is labelled camera_state=unstable; only detection is scored.',
                    'AP is score-floor/max-detection limited and uses the explicitly documented custom ignore policy.',
                    'Runtime comes from one pass on a shared Pi, not a controlled speed study.'],
}


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def atomic_json(path, value):
    path = Path(path)
    for p in (path, path.with_suffix(path.suffix+'.partial')):
        if p.is_symlink():
            raise RuntimeError(f'Refusing symlink: {p}')
    temp = path.with_suffix(path.suffix+'.partial')
    with temp.open('w', encoding='utf-8') as f:
        json.dump(value, f, indent=2, allow_nan=False); f.write('\n')
        f.flush(); os.fsync(f.fileno())
    temp.replace(path)


def import_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def bootstrap():
    helper_path = CORE / 'cloudpulse_ivp_reference_prepare.py'
    if helper_path.is_symlink() or digest(helper_path) != HELPER_SHA:
        raise RuntimeError('Reference-preparation script differs from the validated version; preserving all data.')
    helper = import_path('cloudpulse_reference_helper', helper_path)
    helper.preflight(); helper.configure_environment()
    detector_path = CORE / 'cloudvision/detector.py'
    helper.no_symlinks(detector_path)
    if digest(detector_path) != DETECTOR_SHA:
        raise RuntimeError('Application detector.py has changed. Share this message before evaluating a different decoder.')
    versions = {n: md.version(n) for n in PACKAGE_NAMES}
    contract = {'protocol': PROTOCOL, 'script_sha256': digest(__file__),
                'reference_helper_sha256': HELPER_SHA, 'application_detector_sha256': DETECTOR_SHA,
                'yolox_model_sha256': helper.BASELINE_SHA,
                'rtdetr_repo': helper.MODEL_REPO, 'rtdetr_revision': helper.MODEL_REV,
                'dataset_mirror_repo': helper.DATA_REPO, 'dataset_mirror_revision': helper.DATA_REV,
                'asset_manifest_sha256': hashlib.sha256(canonical(helper.ASSETS).encode()).hexdigest(),
                'packages': versions, 'python': sys.version.split()[0], 'architecture': platform.machine()}
    fingerprint = hashlib.sha256(canonical(contract).encode()).hexdigest()
    folder = 'runs/detection_eval_v1_' + fingerprint[:16]
    out = helper.safe_destination(folder+'/.location').parent
    return helper, contract, fingerprint, folder, out


def clip_xywh(box, width=960, height=540):
    x,y,w,h = map(float,box)
    x1,y1 = max(0.,x),max(0.,y)
    x2,y2 = min(float(width),x+w),min(float(height),y+h)
    if not np.isfinite([x1,y1,x2,y2]).all() or x2<=x1 or y2<=y1:
        return None
    return [x1,y1,x2-x1,y2-y1]


def ioa(box, region):
    x,y,w,h = box; a,b,c,d = region
    area = max(0.,min(x+w,a+c)-max(x,a))*max(0.,min(y+h,b+d)-max(y,b))
    return area / max(w*h,1e-12)


def reference_dataset(helper):
    images, annotations, rows = [], [], []
    audit = Counter(); per_sequence = {}
    ann_id = 1
    name_to_id = {name: cid for cid,name in CLASSES.items()}
    for seq in PROTOCOL['sequences']:
        seqrows, summary = helper.parse_annotation(helper.DATA_DIR/'annotations'/(seq+'.xml'),seq)
        per_sequence[seq] = summary
        regions = [clip_xywh(b) for b in summary['ignored_regions_xywh']]
        regions = [b for b in regions if b is not None]
        for row in seqrows:
            image_id = len(rows)+1
            row['image_id'] = image_id; rows.append(row)
            images.append({'id':image_id,'width':960,'height':540,'file_name':row['image'],
                           'sequence':seq,'source_frame':row['source_frame']})
            ignore_boxes = list(regions)
            for target in row['targets']:
                audit['raw_reference_boxes'] += 1
                box = clip_xywh(target['bbox_xywh'])
                if box is None:
                    audit['excluded_outside_image'] += 1; continue
                category = target['category']
                if category not in name_to_id:
                    audit['excluded_incompatible_class'] += 1; ignore_boxes.append(box); continue
                if float(target['attributes'].get('truncation_ratio',0)) > PROTOCOL['max_truncation_ratio']:
                    audit['excluded_heavy_truncation'] += 1; ignore_boxes.append(box); continue
                if any(ioa(box,r) >= PROTOCOL['ignore_ioa'] for r in regions):
                    audit['excluded_inside_ignore_region'] += 1; ignore_boxes.append(box); continue
                audit['eligible_'+category] += 1
                annotations.append({'id':ann_id,'image_id':image_id,'category_id':name_to_id[category],
                                    'bbox':box,'area':box[2]*box[3],'iscrowd':0,
                                    'source_track_id':target['track_id']})
                ann_id += 1
            for cid in CLASSES:
                for box in ignore_boxes:
                    annotations.append({'id':ann_id,'image_id':image_id,'category_id':cid,
                                        'bbox':box,'area':box[2]*box[3],'iscrowd':1,
                                        'custom_ignore':True})
                    ann_id += 1
    audit['eligible_total'] = sum(audit['eligible_'+name] for name in CLASSES.values())
    excluded = sum(v for k,v in audit.items() if k.startswith('excluded_'))
    if audit['raw_reference_boxes'] != audit['eligible_total'] + excluded:
        raise RuntimeError('Reference accounting did not reconcile.')
    data = {'info':{'description':PROTOCOL['scope']},'images':images,'annotations':annotations,
            'categories':[{'id':cid,'name':name} for cid,name in CLASSES.items()]}
    return data, rows, {'counts':dict(audit),'sequence_metadata':per_sequence}


def fast_nms(detections, threshold):
    ordered = sorted(detections,key=lambda d:d.score,reverse=True)
    if not ordered: return []
    boxes = np.asarray([d.box for d in ordered], dtype=np.float64)
    classes = np.asarray([d.class_id for d in ordered])
    areas = np.prod(boxes[:,2:]-boxes[:,:2],axis=1)
    remaining = np.arange(len(ordered)); keep=[]
    while len(remaining):
        i=int(remaining[0]); keep.append(ordered[i]); rest=remaining[1:]
        inter=np.prod(np.maximum(0,np.minimum(boxes[i,2:],boxes[rest,2:])-
                                 np.maximum(boxes[i,:2],boxes[rest,:2])),axis=1)
        overlaps=inter/np.maximum(1e-12,areas[i]+areas[rest]-inter)
        remaining=rest[(classes[rest]!=classes[i]) | (overlaps<=threshold)]
    return keep


def serialize_detections(detections):
    return [{'box_xyxy':[float(x) for x in d.box],'score':float(d.score),
             'class_id':int(d.class_id)} for d in detections]


class YoloPredictor:
    def __init__(self, helper, module):
        self.module=module; self.original_nms=module.nms; module.nms=fast_nms
        self.detector=module.Detector(helper.BASELINE,confidence=PROTOCOL['inference_score_floor'],nms_iou=.45,crops=None)

    def __call__(self, frame):
        return serialize_detections(self.detector(frame))

    def validate_native(self, frame):
        optimized=[d for d in self(frame) if d['score']>=PROTOCOL['operating_confidence']]
        try:
            self.module.nms=self.original_nms
            self.detector.confidence=PROTOCOL['operating_confidence']
            original=serialize_detections(self.detector(frame))
        finally:
            self.module.nms=fast_nms
            self.detector.confidence=PROTOCOL['inference_score_floor']
        if canonical(optimized)!=canonical(original):
            raise RuntimeError('Optimized YOLOX postprocessing differs from the production decoder at confidence 0.30.')


def validate_rtdetr_labels(id2label):
    """Check fixed numeric IDs; accept the checkpoint's documented spelling."""
    checked = {}
    for cid, name in VEHICLES.items():
        actual = id2label.get(cid, id2label.get(str(cid)))
        allowed = {'motorbike', 'motorcycle'} if cid == 3 else {name}
        if actual not in allowed:
            raise RuntimeError(f'Unexpected RT-DETR class {cid}: {actual!r}; expected {sorted(allowed)}.')
        checked[str(cid)] = {'checkpoint_label': actual, 'canonical_label': name}
    return checked


class RTDetrPredictor:
    def __init__(self, helper):
        import torch
        from transformers import RTDetrForObjectDetection, RTDetrImageProcessor
        self.torch=torch
        torch.set_num_threads(2); torch.set_num_interop_threads(1)
        if torch.version.cuda is not None or torch.version.hip is not None:
            raise RuntimeError('Expected CPU-only PyTorch.')
        self.processor=RTDetrImageProcessor.from_pretrained(str(helper.MODEL_DIR),local_files_only=True)
        self.model,info=RTDetrForObjectDetection.from_pretrained(str(helper.MODEL_DIR),local_files_only=True,
                       use_safetensors=True,output_loading_info=True,ignore_mismatched_sizes=False)
        missing=[k for k in info.get('missing_keys',[]) if not k.endswith('num_batches_tracked')]
        if missing or info.get('unexpected_keys') or info.get('mismatched_keys') or info.get('error_msgs'):
            raise RuntimeError('RT-DETR weights did not load cleanly: '+json.dumps(info,default=str))
        self.model.to('cpu').eval()
        self.label_mapping = validate_rtdetr_labels(self.model.config.id2label)

    def __call__(self, frame):
        import cv2
        rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        inputs=self.processor(images=rgb,return_tensors='pt')
        with self.torch.inference_mode():
            output=self.model(**inputs)
            if not self.torch.isfinite(output.logits).all() or not self.torch.isfinite(output.pred_boxes).all():
                raise RuntimeError('RT-DETR produced non-finite outputs.')
            decoded=self.processor.post_process_object_detection(output,
                       target_sizes=self.torch.tensor([[frame.shape[0],frame.shape[1]]]),
                       threshold=PROTOCOL['inference_score_floor'])[0]
        result=[]
        for b,c,s in zip(decoded['boxes'],decoded['labels'],decoded['scores']):
            cid=int(c.item())
            if cid not in VEHICLES: continue
            box=np.clip(b.cpu().numpy(),[0,0,0,0],[frame.shape[1],frame.shape[0]]*2)
            if not np.isfinite(box).all(): raise RuntimeError('Non-finite decoded detection.')
            if np.all(box[2:]>box[:2]):
                result.append({'box_xyxy':box.tolist(),'score':float(s.item()),'class_id':cid})
        return sorted(result,key=lambda d:d['score'],reverse=True)


def validate_cached(record, row, fingerprint, image_sha, model):
    if record.get('fingerprint')!=fingerprint or record.get('image_id')!=row['image_id'] or record.get('image_sha256')!=image_sha or record.get('model')!=model:
        raise RuntimeError('Prediction cache provenance mismatch; preserving cache.')
    elapsed=record['elapsed_seconds']
    if not np.isfinite(elapsed) or elapsed<0: raise RuntimeError('Invalid cached timing.')
    for d in record['detections']:
        b=np.asarray(d['box_xyxy'],dtype=float);s=float(d['score'])
        if b.shape!=(4,) or not np.isfinite(b).all() or not np.all(b[2:]>b[:2]) or not 0<=s<=1 or d['class_id'] not in VEHICLES:
            raise RuntimeError('Invalid cached detection.')


def reuse_previous_yolox(helper, contract, fingerprint, folder, out, rows):
    """Copy verified YOLOX caches from exactly the previous evaluator version.

    The old run remains untouched. All contract fields except the evaluator's
    source hash must match, so changing data, weights, dependencies or scoring
    rules cannot silently reuse incompatible predictions.
    """
    previous_contract = dict(contract, script_sha256=PREVIOUS_SCRIPT_SHA)
    previous_fp = hashlib.sha256(canonical(previous_contract).encode()).hexdigest()
    previous = BASE / ('runs/detection_eval_v1_' + previous_fp[:16])
    helper.no_symlinks(previous)
    if not previous.exists():
        return None
    helper.check_filesystem(previous)
    def read_old(relative):
        path = previous / relative
        helper.no_symlinks(path)
        helper.check_filesystem(path)
        return path.read_bytes()
    if json.loads(read_old('contract.json')) != previous_contract:
        raise RuntimeError('Previous run contract mismatch; original caches preserved.')
    old_source = read_old('sources/cloudpulse_ivp_evaluate.py')
    if hashlib.sha256(old_source).hexdigest() != PREVIOUS_SCRIPT_SHA:
        raise RuntimeError('Previous evaluator source mismatch; original caches preserved.')
    warmup = json.loads(read_old('yolox_tiny_warmup.json'))
    if warmup != {'status':'passed','frames':3,'yolox_native_equivalence_checked':True}:
        raise RuntimeError('Previous YOLOX warm-up evidence mismatch; original caches preserved.')
    assets = {a['local_path']:a for a in helper.ASSETS if a['kind']=='image'}
    verified = []
    for row in rows:
        name = f'{row["sequence"]}_{row["source_frame"]:05d}.json'
        old_path = previous / 'cache/yolox_tiny' / name
        helper.no_symlinks(old_path)
        if not old_path.exists():
            continue
        raw = read_old('cache/yolox_tiny/' + name)
        record = json.loads(raw)
        validate_cached(record,row,previous_fp,assets[row['image']]['sha256'],'yolox_tiny')
        if record.get('sequence') != row['sequence'] or record.get('source_frame') != row['source_frame']:
            raise RuntimeError('Previous cached frame identity mismatch; original caches preserved.')
        origin = {'fingerprint':previous_fp,'record_sha256':hashlib.sha256(raw).hexdigest()}
        destination = helper.safe_destination(folder+'/cache/yolox_tiny/'+name)
        new_record = dict(record,fingerprint=fingerprint,reused_from=origin)
        if destination.exists():
            if json.loads(destination.read_text()) != new_record:
                raise RuntimeError('Imported YOLOX cache differs; refusing to overwrite it.')
        verified.append((destination,new_record,origin))
    newly_imported = 0
    for destination,record,_ in verified:
        if not destination.exists():
            atomic_json(destination,record); newly_imported += 1
    if verified:
        atomic_json(out/'yolox_tiny_warmup.json',dict(warmup,reused_from=previous_fp))
        (out/'sources/previous_evaluator.py').write_bytes(old_source)
    audit = {'source_fingerprint':previous_fp,'source_script_sha256':PREVIOUS_SCRIPT_SHA,
             'source_run':str(previous),'source_unchanged':True,'model':'yolox_tiny',
             'frames_reused':len(verified),'newly_imported_this_invocation':newly_imported,
             'compatibility':'Exact prior contract except evaluator source hash; YOLOX inference and scoring unchanged.',
             'records':[dict(image_id=record['image_id'],**origin) for _,record,origin in verified]}
    atomic_json(out/'cache_reuse.json',audit)
    print(f'Reused {len(verified)}/{len(rows)} verified YOLOX frame caches; original run preserved.',flush=True)
    return audit


def infer_all(helper, out, folder, rows, fingerprint, model_name, module, progress):
    import cv2
    cv2.setNumThreads(1)
    assets={a['local_path']:a for a in helper.ASSETS if a['kind']=='image'}
    records=[]; predictor=None; new_count=0
    for i,row in enumerate(rows,1):
        path=helper.safe_destination(f'{folder}/cache/{model_name}/{row["sequence"]}_{row["source_frame"]:05d}.json')
        sha=assets[row['image']]['sha256']
        if path.exists():
            record=json.loads(path.read_text()); validate_cached(record,row,fingerprint,sha,model_name)
        else:
            if predictor is None:
                print(f'Loading {model_name}; completed frame caches will be reused.',flush=True)
                predictor=YoloPredictor(helper,module) if model_name=='yolox_tiny' else RTDetrPredictor(helper)
                # Three unmeasured warm-up/equivalence frames; none are used to choose settings.
                for seq in helper.SEQUENCES:
                    frame=cv2.imread(str(helper.DATA_DIR/'images'/seq/'img00001.jpg'))
                    if frame is None: raise RuntimeError('Warm-up image decode failed.')
                    if model_name=='yolox_tiny': predictor.validate_native(frame)
                    else: predictor(frame)
                warmup={'status':'passed','frames':3,
                        'yolox_native_equivalence_checked':model_name=='yolox_tiny'}
                if model_name=='rtdetr_r18': warmup['label_mapping']=predictor.label_mapping
                atomic_json(out/(model_name+'_warmup.json'),warmup)
            frame=cv2.imread(str(BASE/row['image']))
            if frame is None or frame.shape[:2]!=(540,960): raise RuntimeError('Evaluation image decode/size error.')
            start=time.perf_counter(); detections=predictor(frame);elapsed=time.perf_counter()-start
            record={'fingerprint':fingerprint,'model':model_name,'image_id':row['image_id'],
                    'sequence':row['sequence'],'source_frame':row['source_frame'],
                    'image_sha256':sha,'elapsed_seconds':elapsed,'detections':detections}
            validate_cached(record,row,fingerprint,sha,model_name);atomic_json(path,record);new_count+=1
        records.append(record)
        if i%25==0 or i==len(rows):
            progress(stage=model_name,frames=i,total_frames=len(rows),new_frames=new_count)
            print(f'{model_name}: {i}/{len(rows)} frames ready ({new_count} newly inferred).',flush=True)
    with (out/(model_name+'_predictions.jsonl')).open('w') as f:
        for r in records: f.write(canonical(r)+'\n')
    times=np.asarray([r['elapsed_seconds'] for r in records])
    return records,{'frames':len(rows),'new_frames_this_invocation':new_count,
                    'total_inference_seconds':float(times.sum()),'mean_seconds_per_frame':float(times.mean()),
                    'median_seconds_per_frame':float(np.median(times)),
                    'p95_seconds_per_frame':float(np.percentile(times,95)),
                    'effective_fps_excluding_decode_io':float(len(times)/times.sum())}


def build_predictions(records):
    predictions=[]
    for r in records:
        for d in r['detections']:
            if d['class_id'] not in CLASSES or d['score']<PROTOCOL['inference_score_floor']: continue
            x,y,x2,y2=d['box_xyxy']
            box=clip_xywh([x,y,x2-x,y2-y])
            if box is not None:
                predictions.append({'image_id':r['image_id'],'category_id':d['class_id'],
                                    'bbox':box,'score':d['score']})
    return predictions


def count_metrics(tp,fp,fn,ignored=0):
    precision=tp/(tp+fp) if tp+fp else None
    recall=tp/(tp+fn) if tp+fn else None
    f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None
    return {'tp':tp,'fp':fp,'fn':fn,'ignored_predictions':ignored,
            'precision':precision,'recall':recall,'f1':f1}


def evaluate_predictions(dataset, predictions, image_ids=None):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    class FixedIgnoreCOCOeval(COCOeval):
        def computeIoU(self,imgId,catId):
            values=super().computeIoU(imgId,catId)
            if len(values):
                for column,g in enumerate(self._gts[imgId,catId]):
                    if g.get('custom_ignore'):
                        # iscrowd bbox overlap from COCO is intersection / detection area.
                        # Encode the fixed 0.50 ignore decision independently of AP IoU.
                        values[:,column]=(values[:,column]>=PROTOCOL['ignore_ioa']).astype(float)
            return values
    gt=COCO();gt.dataset=json.loads(json.dumps(dataset));gt.createIndex()
    if predictions:
        dt=gt.loadRes(predictions)
    else:
        dt=COCO();dt.dataset={'images':dataset['images'],'categories':dataset['categories'],'annotations':[]};dt.createIndex()
    ev=FixedIgnoreCOCOeval(gt,dt,'bbox')
    ev.params.imgIds=list(image_ids) if image_ids is not None else [im['id'] for im in dataset['images']]
    ev.params.catIds=list(CLASSES)
    ev.params.iouThrs=np.asarray(PROTOCOL['ap_iou_thresholds'])
    ev.params.recThrs=np.linspace(0,1,101)
    ev.params.maxDets=[100]
    ev.params.areaRng=[[0,1e10]];ev.params.areaRngLbl=['all']
    ev.evaluate();ev.accumulate()
    precision=ev.eval['precision'][:,:,:,0,0]
    def valid_mean(values):
        valid=values[values>=0]
        return float(valid.mean()) if valid.size else None
    result={'ap50':valid_mean(precision[0]),'ap50_95':valid_mean(precision),'per_class':{}}
    totals=Counter(); frame_rows=[]
    for cat_idx,(cid,name) in enumerate(CLASSES.items()):
        counts=Counter()
        for e in ev.evalImgs:
            if e is None or e['category_id']!=cid: continue
            scores=np.asarray(e['dtScores']); mask=scores>=PROTOCOL['operating_confidence']
            ignored=np.asarray(e['dtIgnore'][0],dtype=bool)
            matched=np.asarray(e['dtMatches'][0])>0
            tp=int(np.count_nonzero(mask & ~ignored & matched))
            fp=int(np.count_nonzero(mask & ~ignored & ~matched))
            support=int(np.count_nonzero(~np.asarray(e['gtIgnore'],dtype=bool)))
            fn=support-tp; ign=int(np.count_nonzero(mask & ignored))
            if fn<0:raise RuntimeError('Invalid one-to-one matching count.')
            counts.update(tp=tp,fp=fp,fn=fn,ignored=ign)
            frame_rows.append({'image_id':e['image_id'],'class':name,'tp':tp,'fp':fp,'fn':fn,'ignored':ign})
        totals.update(counts)
        result['per_class'][name]={**count_metrics(counts['tp'],counts['fp'],counts['fn'],counts['ignored']),
                                  'ap50':valid_mean(precision[0,:,cat_idx]),
                                  'ap50_95':valid_mean(precision[:,:,cat_idx])}
    result.update(count_metrics(totals['tp'],totals['fp'],totals['fn'],totals['ignored']))
    return result,frame_rows


def format_metric(value):
    return 'N/A' if value is None else f'{100*value:.2f}%'


def write_reports(out,report):
    columns=['model','precision','recall','f1','ap50','ap50_95','tp','fp','fn','ignored_predictions','mean_seconds_per_frame','effective_fps_excluding_decode_io']
    with (out/'model_comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader()
        for name,r in report['models'].items():
            writer.writerow({'model':name,**{k:r['overall'][k] for k in columns[1:10]},
                             **{k:r['runtime'][k] for k in columns[10:]}})
    rows=''
    for name,r in report['models'].items():
        m=r['overall']; runtime=r['runtime']
        vals=[name]+[format_metric(m[k]) for k in ['precision','recall','f1','ap50','ap50_95']]+[f'{runtime["mean_seconds_per_frame"]:.3f} s']
        rows+='<tr>'+''.join('<td>'+html.escape(v)+'</td>' for v in vals)+'</tr>'
    audit=report['reference_audit']['counts']
    limitations=''.join('<li>'+html.escape(s)+'</li>' for s in PROTOCOL['limitations'])
    details=''
    for name,r in report['models'].items():
        details+='<h2>'+html.escape(name)+'</h2><pre>'+html.escape(json.dumps(r,indent=2))+'</pre>'
    document='''<!doctype html><html lang="en"><meta charset="utf-8"><title>CloudPulse detection benchmark</title>
<style>body{font:16px system-ui;line-height:1.6;max-width:1100px;margin:40px auto;padding:0 24px;color:#182437}table{border-collapse:collapse;width:100%}th,td{padding:12px;text-align:left;border-bottom:1px solid #ccc}th{background:#e8f3f1}pre{white-space:pre-wrap;background:#f2f5f8;padding:18px;font-size:13px}.note{background:#fff3d7;padding:18px}h1{line-height:1.2}</style>
<h1>CloudPulse: car and bus detection benchmark</h1><p>900 frames from three UA-DETRAC sequences. Both frozen detectors are evaluated against the same dataset annotations.</p>
<p class="note"><strong>Scope:</strong> This is a small, mirrored-subset detection evaluation. It does not measure accuracy on the original demo video, crossing/counting accuracy, or road congestion. No single overall IVP accuracy percentage is asserted.</p>
<table><thead><tr><th>Model</th><th>Precision</th><th>Recall</th><th>F1</th><th>AP50</th><th>AP50:95</th><th>Mean/frame</th></tr></thead><tbody>'''+rows+'''</tbody></table>
<p>Precision, recall and F1 use confidence ≥ 0.30 and IoU ≥ 0.50, with same-class one-to-one matches. AP uses scores ≥ 0.001 and at most 100 detections per image per class. Both use the fixed ignored-region policy below. Timings include preprocessing and postprocessing, excluding JPEG decode and disk writes.</p>
<h2>Reference accounting</h2><pre>'''+html.escape(json.dumps(audit,indent=2))+'''</pre><p>Repeated boxes across successive frames are separate detection instances, not unique vehicles.</p>
<h2>Frozen evaluation rules</h2><pre>'''+html.escape(json.dumps(PROTOCOL,indent=2))+'''</pre><h2>Limitations</h2><ul>'''+limitations+'''</ul>
<h2>Sources</h2><p><a href="https://sites.google.com/view/daweidu/projects/ua-detrac">UA-DETRAC authors</a> · <a href="https://huggingface.co/datasets/kalyan1729/trafficmanagementdataset">Dataset mirror</a> · <a href="https://huggingface.co/PekingU/rtdetr_r18vd">RT-DETR model</a> · <a href="https://github.com/cocodataset/cocoapi">COCO evaluator</a></p>
<p>Original dataset citation: Wen et al., “UA-DETRAC: A New Benchmark and Protocol for Multi-Object Detection and Tracking”, Computer Vision and Image Understanding, 2020.</p>'''+details+'</html>'
    (out/'benchmark_report.html').write_text(document,encoding='utf-8')


def run_evaluation(helper,contract,fingerprint,folder,out):
    state_path=out/'status.json'
    def progress(**kwargs):atomic_json(state_path,{'pid':os.getpid(),'fingerprint':fingerprint,'updated_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kwargs})
    print(f'Evaluation directory: {out}',flush=True)
    if (out/'comparison.json').exists() and (out/'CloudPulse_IVP_Benchmark.zip').exists():
        done=json.loads((out/'comparison.json').read_text())
        if done.get('status')=='passed' and done.get('fingerprint')==fingerprint:
            progress(stage='completed',frames=900,total_frames=900)
            print('EVALUATION ALREADY COMPLETE: '+str(out/'comparison.json'),flush=True);return
    progress(stage='validating_inputs',frames=0,total_frames=900)
    if (out/'contract.json').exists() and json.loads((out/'contract.json').read_text())!=contract:
        raise RuntimeError('Existing run contract differs; refusing to mix results.')
    atomic_json(out/'contract.json',contract);atomic_json(out/'protocol.json',PROTOCOL)
    helper.safe_destination(folder+'/sources/.location')
    (out/'sources/detector.py').write_bytes((CORE/'cloudvision/detector.py').read_bytes())
    (out/'sources/cloudpulse_ivp_evaluate.py').write_bytes(Path(__file__).read_bytes())
    atomic_json(out/'asset_manifest.json',helper.ASSETS)
    for i,asset in enumerate(helper.ASSETS,1):
        path=helper.safe_destination(asset['local_path']);helper.verify_asset(asset,path)
        if i%200==0:print(f'Input hashes checked: {i}/{len(helper.ASSETS)}',flush=True)
    if digest(helper.BASELINE)!=helper.BASELINE_SHA:raise RuntimeError('Baseline model changed.')
    dataset,rows,audit=reference_dataset(helper)
    if len(rows)!=900:raise RuntimeError('Expected exactly 900 reference frames.')
    atomic_json(out/'reference_coco.json',dataset);atomic_json(out/'reference_audit.json',audit)
    print('Reference accounting: '+json.dumps(audit['counts']),flush=True)
    progress(stage='reusing_compatible_yolox',frames=0,total_frames=900)
    reuse=reuse_previous_yolox(helper,contract,fingerprint,folder,out,rows)
    module=import_path('cloudpulse_frozen_detector',out/'sources/detector.py')
    models={}
    for model in ['yolox_tiny','rtdetr_r18']:
        records,runtime=infer_all(helper,out,folder,rows,fingerprint,model,module,progress)
        predictions=build_predictions(records)
        progress(stage='scoring_'+model,frames=900,total_frames=900)
        with (out/(model+'_coco_evaluator.log')).open('w') as eval_log, contextlib.redirect_stdout(eval_log):
            overall,frame_rows=evaluate_predictions(dataset,predictions)
            by_sequence={}
            for seq in helper.SEQUENCES:
                ids=[im['id'] for im in dataset['images'] if im['sequence']==seq]
                by_sequence[seq],_=evaluate_predictions(dataset,predictions,ids)
        models[model]={'overall':overall,'by_sequence':by_sequence,'runtime':runtime}
        atomic_json(out/(model+'_metrics.json'),models[model])
        with (out/(model+'_frame_metrics.csv')).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['image_id','class','tp','fp','fn','ignored']);writer.writeheader();writer.writerows(frame_rows)
        print(f'{model}: precision={format_metric(overall["precision"])} recall={format_metric(overall["recall"])} F1={format_metric(overall["f1"])} AP50={format_metric(overall["ap50"])}',flush=True)
    if digest(helper.BASELINE)!=helper.BASELINE_SHA or digest(CORE/'cloudvision/detector.py')!=DETECTOR_SHA:
        raise RuntimeError('Baseline model or application decoder changed during evaluation.')
    report={'status':'passed','fingerprint':fingerprint,'scope':PROTOCOL['scope'],
            'frames':900,'protocol':PROTOCOL,'reference_audit':audit,'models':models,
            'provenance':contract,'cache_reuse':reuse,
            'original_demo_accuracy_measured':False,'counting_accuracy_measured':False,
            'model_vs_model_agreement_used_as_ground_truth':False}
    write_reports(out,report)
    atomic_json(out/'comparison.json',report)
    names=['comparison.json','benchmark_report.html','model_comparison.csv','protocol.json','contract.json',
           'reference_audit.json','reference_coco.json','asset_manifest.json']
    if reuse is not None: names.append('cache_reuse.json')
    names += [m+s for m in models for s in ['_metrics.json','_frame_metrics.csv','_predictions.jsonl','_warmup.json','_coco_evaluator.log']]
    with zipfile.ZipFile(out/'CloudPulse_IVP_Benchmark.zip.partial','w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as archive:
        for name in names:archive.write(out/name,name)
        for source in (out/'sources').iterdir():archive.write(source,'sources/'+source.name)
    (out/'CloudPulse_IVP_Benchmark.zip.partial').replace(out/'CloudPulse_IVP_Benchmark.zip')
    progress(stage='completed',frames=900,total_frames=900)
    print('\nIVP DETECTION BENCHMARK COMPLETE',flush=True)
    for model,r in models.items():
        m=r['overall'];print(f'{model}: precision {format_metric(m["precision"])} | recall {format_metric(m["recall"])} | F1 {format_metric(m["f1"])} | AP50 {format_metric(m["ap50"])} | AP50:95 {format_metric(m["ap50_95"])}',flush=True)
    print(f'Report: {out/"comparison.json"}\nViewable report: {out/"benchmark_report.html"}\nDownload bundle: {out/"CloudPulse_IVP_Benchmark.zip"}',flush=True)
    print('These are car/bus detection results on this subset, not original-video or counting accuracy.',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--start',action='store_true');mode.add_argument('--status',action='store_true');mode.add_argument('--run',action='store_true')
    parser.add_argument('--lock-fd',type=int,default=None,help=argparse.SUPPRESS)
    args=parser.parse_args();os.umask(0o077)
    helper,contract,fingerprint,folder,out=bootstrap()
    log_path=helper.safe_destination(folder+'/console.log')
    lock_path=helper.safe_destination('detection_evaluation.lock')
    if args.status:
        print(f'Run: {out}')
        if (out/'status.json').exists():print((out/'status.json').read_text())
        with lock_path.open('a') as probe:
            try:
                fcntl.flock(probe,fcntl.LOCK_EX|fcntl.LOCK_NB)
                print('Process lock: idle. Use --start to resume if incomplete.')
            except BlockingIOError:print('Process lock: evaluation is running.')
        if log_path.exists():print('\n'.join(log_path.read_text(errors='replace').splitlines()[-20:]))
        return
    lock=os.fdopen(args.lock_fd,'a') if args.lock_fd is not None else lock_path.open('a')
    with lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print('Evaluation is already running. Use --status.');return
        if args.start:
            if (out/'comparison.json').exists() and (out/'CloudPulse_IVP_Benchmark.zip').exists():
                print(f'Evaluation is already complete: {out/"comparison.json"}');return
            with log_path.open('ab') as log:
                child_env=dict(os.environ)
                for key in ('PYTHONPATH','PYTHONHOME'): child_env.pop(key,None)
                proc=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'--run','--lock-fd',str(lock.fileno())],
                       stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,cwd=out,
                       start_new_session=True,pass_fds=(lock.fileno(),),env=child_env)
            print(f'Evaluation started in background. PID: {proc.pid}\nLog: {log_path}')
            print('SSH may be disconnected safely. Use the same command with --status to check progress.')
            return
        try:run_evaluation(helper,contract,fingerprint,folder,out)
        except BaseException as exc:
            atomic_json(out/'status.json',{'stage':'stopped','error':f'{type(exc).__name__}: {exc}','fingerprint':fingerprint})
            print(f'EVALUATION STOPPED: {type(exc).__name__}: {exc}',file=sys.stderr,flush=True)
            print('Completed frame caches are preserved. Rerun --start after resolving the error.',file=sys.stderr,flush=True)
            raise


if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:sys.exit(130)
    except Exception as exc:
        print(f'ERROR: {type(exc).__name__}: {exc}',file=sys.stderr,flush=True);sys.exit(1)
