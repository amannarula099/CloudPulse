"""Offline frame-complete video processing and audited output artifacts."""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import time
import uuid
import cv2
import numpy as np
from .detector import Detector, VEHICLES
from .tracker import Tracker
from .legacy_tracker import Tracker as LegacyTracker
from . import cache
from .counting import CounterLines, Line
from .geometry import occupancy

ROOT = Path(__file__).resolve().parent.parent

def probe(path):
    result = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-show_streams', '-show_format', '-of', 'json', str(path)], capture_output=True, text=True, check=True,timeout=60)
    return json.loads(result.stdout)

def label(frame, text, x, y, color):
    h,w = frame.shape[:2]; font = cv2.FONT_HERSHEY_SIMPLEX
    (tw,th),baseline = cv2.getTextSize(text,font,.65,2)
    x = max(0,min(int(x),w-tw-2)); y = max(th+2,min(int(y),h-baseline-2))
    cv2.rectangle(frame,(x,y-th-2),(min(w-1,x+tw+2),y+baseline), (0,0,0),-1)
    cv2.putText(frame,text,(x,y),font,.65,color,2,cv2.LINE_AA)

def run(args):
    started = time.perf_counter()
    out = ROOT / 'outputs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8])
    out.mkdir(parents=True)
    source = probe(args.video); stream = next(s for s in source['streams'] if s['codec_type']=='video')
    rate = stream['avg_frame_rate']; num,den = map(int,rate.split('/')); fps = num/den
    if fps <= 0: raise ValueError('Invalid source frame rate')
    # Frame timestamps preserve the source timeline; refuse VFR instead of silently retiming it.
    timestamps_run = subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_frames','-show_entries','frame=best_effort_timestamp_time','-of','json',args.video],capture_output=True,text=True,check=True,timeout=60)
    timestamps = [float(f['best_effort_timestamp_time']) for f in json.loads(timestamps_run.stdout)['frames']]
    if len(timestamps)>1 and not np.allclose(np.diff(timestamps),1/fps,atol=.001): raise ValueError('VFR source requires a timestamp-aware encoder; refusing retiming')
    lines = [Line(**l) for l in args.resolved_config['lines']]
    crops = args.crops
    meta = cache.metadata(args, timestamps, int(stream['width']), int(stream['height']))
    (out/'resolved_config.json').write_text(json.dumps(dict(configuration=args.resolved_config,model_sha256=meta['model_sha256'],source_sha256=meta['source_sha256']),indent=2))
    if getattr(args,'job_result',None):
        (Path(args.job_result).parent/'resolved_config.json').write_text((out/'resolved_config.json').read_text())
    cached = cache.load(args.detection_cache, meta) if args.detection_cache else None
    detector = Detector(args.model,args.confidence,args.nms_iou,crops) if cached is None else None
    cv2.setNumThreads(2)
    polygon = args.resolved_config['polygon']
    timeline = []
    cached_frames = []
    baseline = LegacyTracker(args.min_hits,args.max_age)
    baseline_counter = CounterLines(lines,args.band,args.max_gap)
    tracker = Tracker(args.min_hits,args.max_age); counter = CounterLines(lines,args.band,args.max_gap)
    cap = cv2.VideoCapture(args.video); writer = None; frames = 0
    intermediate = out/'annotated_intermediate.avi'
    try:
        if not cap.isOpened(): raise RuntimeError('Cannot open source')
        w,h = int(stream['width']),int(stream['height'])
        writer = cv2.VideoWriter(str(intermediate),cv2.VideoWriter_fourcc(*'MJPG'),fps,(w,h))
        if not writer.isOpened(): raise RuntimeError('Cannot open intermediate writer')
        while True:
            ok,frame = cap.read()
            if not ok: break
            if frames >= len(timestamps): raise RuntimeError('Decoded frames exceed source timestamps')
            timestamp = timestamps[frames]-timestamps[0]
            detections = detector(frame) if cached is None else cached[frames]
            if args.save_detection_cache: cached_frames.append(detections)
            baseline_tracks = baseline.update(detections,timestamp)
            baseline_counter.update(baseline_tracks,timestamp,w,h)
            tracks = tracker.update(detections,timestamp); counter.update(tracks,timestamp,w,h)
            occupied = occupancy(tracks,polygon,w,h)
            timeline.append(dict(timestamp=timestamp,observed_vehicle_tracks=int(occupied),crossings=len(counter.events)))
            cv2.polylines(frame,[(np.array(polygon)*[w,h]).astype(np.int32)],True,(140,180,140),2)
            if getattr(args,'job_progress',None):
                progress_path=Path(args.job_progress); temporary=progress_path.with_suffix('.tmp')
                temporary.write_text(json.dumps({'progress':.95*frames/max(1,len(timestamps))})); temporary.replace(progress_path)
            for t in tracks:
                if not args.debug_tracks and not (t.confirmed and t.observed): continue
                b = np.clip(t.observed_box if t.observed else t.box,[0,0,0,0],[w-1,h-1,w-1,h-1]).astype(int)
                color = {1:(255,180,40),2:(70,240,80),3:(255,80,220),5:(40,210,255),7:(255,160,80)}[t.class_id]
                cv2.rectangle(frame,tuple(b[:2]),tuple(b[2:]),color,2 if t.observed else 1)
                label(frame,f'#{t.id} {VEHICLES[t.class_id]}'+(' predicted-only' if not t.observed else ' tentative' if not t.confirmed else ''),b[0],b[1]-4,color)
            for line in counter.lines:
                a = tuple((np.array(line.start)*[w,h]).astype(int)); b = tuple((np.array(line.end)*[w,h]).astype(int))
                cv2.line(frame,a,b,(255,200,0),2)
                label(frame,f'{line.name} expected {line.expected}',a[0],a[1]-10,(255,200,0))
            cv2.rectangle(frame,(5,5),(min(w-5,600),100),(20,20,20),-1)
            label(frame,'EXPERIMENTAL COUNTS',14,30,(255,255,255))
            totals = ' | '.join(f'{l.name} up {counter.totals[l.name+":up"]} down {counter.totals[l.name+":down"]}' for l in counter.lines)
            label(frame,totals,14,65,(255,255,255))
            writer.write(frame); frames += 1
            if frames % 30 == 0: print(f'Processed {frames}/{len(timestamps)} frames; video time {timestamp:.2f}s',flush=True)
        if frames != len(timestamps): raise RuntimeError(f'Incomplete decode: {frames}/{len(timestamps)}')
    finally:
        cap.release()
        if writer is not None: writer.release()
    if args.save_detection_cache: cache.save(out/'detections.json',meta,cached_frames)
    diagnostics = dict(baseline=baseline.diagnostics.summary(), repaired=tracker.diagnostics.summary(),
                       baseline_counts=dict(baseline_counter.totals), repaired_counts=dict(counter.totals),
                       cache_metadata=meta, comparison='Same post-NMS detections in the same frame order; baseline equations preserved in legacy_tracker.py')
    (out/'tracking_diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
    with (out/'events.csv').open('w',newline='') as f:
        fields = ['timestamp','track_id','line','direction','class_id','expected']
        writer_csv = csv.DictWriter(f,fieldnames=fields); writer_csv.writeheader(); writer_csv.writerows(counter.events)
    encoding = {'status':'unavailable','output':None}
    if shutil.which('ffmpeg'):
        target = out/'annotated.mp4'
        try:
            result = subprocess.run(['ffmpeg','-y','-i',str(intermediate),'-an','-vf','scale=in_range=full:out_range=limited,format=yuv420p','-color_range','tv','-c:v','libx264','-threads','2','-preset','fast','-crf','23','-pix_fmt','yuv420p','-movflags','+faststart',str(target)],capture_output=True,text=True,timeout=300)
        except subprocess.TimeoutExpired as exc:
            (out/'ffmpeg.log').write_text(str(exc.stderr or 'Encoding timeout'))
            raise RuntimeError('Encoding timeout; intermediate and encoder log retained') from exc
        (out/'ffmpeg.log').write_text(result.stderr)
        encoding = {'status':'failed','returncode':result.returncode,'output':str(target)}
        if result.returncode == 0:
            try:
                validation = probe(target); (out/'ffprobe.json').write_text(json.dumps(validation,indent=2))
                vs = next(s for s in validation['streams'] if s['codec_type']=='video')
                valid = vs['codec_name']=='h264' and vs['pix_fmt']=='yuv420p' and int(vs['nb_read_frames'])==frames and abs(float(vs['duration'])-frames/fps)<1/fps
                encoding['status'] = 'validated' if valid else 'validation_failed'
            except Exception as exc: encoding['validation_error'] = str(exc)
    elapsed = time.perf_counter()-started
    summary = dict(settings=vars(args),lines=[asdict(l) for l in counter.lines],line_notice='Provisional for this clip; not universal road settings',
                   model_sha256=meta['model_sha256'],source_sha256=meta['source_sha256'],processed_frames=frames,source_duration=float(stream.get('duration',source['format']['duration'])),
                   source_fps=fps,wall_time_seconds=elapsed,processing_fps=frames/elapsed,
                   counts={f'{l.name}:{d}':counter.totals[f'{l.name}:{d}'] for l in counter.lines for d in ['up','down']},
                   count_notice='Experimental predictions requiring manual validation; no verified ground truth',encoding=encoding,
                   intermediate=str(intermediate),audio='Not retained',output_directory=str(out))
    summary['density_proxy'] = {'definition':'Confirmed currently observed vehicle tracks with bottom centers in road polygon; not calibrated physical density','polygon':polygon,'timeline':timeline}
    summary['detection_notice'] = 'Model-predicted COCO labels; auto-rickshaw has no dedicated class. Small motorcycles, class confusion and stationary-sign false positives require manual review.'
    summary['predicted_class_breakdown'] = {name:sum(e['class_id']==cid for e in counter.events) for cid,name in VEHICLES.items()}
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    if getattr(args,'job_result',None): Path(args.job_result).write_text(json.dumps(summary))
    print(json.dumps(summary,indent=2),flush=True)
    return 0 if encoding['status']=='validated' else 2

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',help='Shared web/CLI analysis JSON')
    p.add_argument('--preset',choices=['traffic_test_two_carriageways'],help='Opt-in traffic_test.mp4 sample lines')
    p.add_argument('--model', required=True); p.add_argument('--video', required=True)
    p.add_argument('--confidence',type=float,default=.30); p.add_argument('--nms-iou',type=float,default=.45)
    p.add_argument('--min-hits',type=int,default=3); p.add_argument('--max-age',type=float,default=.7)
    p.add_argument('--band',type=float,default=.008); p.add_argument('--max-gap',type=float,default=.5); p.add_argument('--lines')
    p.add_argument('--crops',type=json.loads,help='Two normalized road rectangles as JSON; omit for full-frame')
    p.add_argument('--save-detection-cache',action='store_true',help='Save post-NMS detections to this run directory')
    p.add_argument('--detection-cache',help='Replay a strictly provenance-checked detection cache without inference')
    p.add_argument('--polygon'); p.add_argument('--job-progress'); p.add_argument('--job-result')
    p.add_argument('--debug-tracks',action='store_true',help='Also render tentative and predicted-only tracks')
    args = p.parse_args()
    from .jobs import config
    import sys
    values=json.loads(Path(args.config).read_text()) if args.config else {}
    if args.preset: values['preset']=args.preset
    for key in ('confidence','nms_iou','min_hits','max_age','band','max_gap','crops'):
        if '--'+key.replace('_','-') in {v.split('=',1)[0] for v in sys.argv[1:]}: values[key]=getattr(args,key)
    if args.lines: values['lines']=json.loads(Path(args.lines).read_text())
    if args.polygon: values['polygon']=json.loads(Path(args.polygon).read_text())
    try: args.resolved_config=config(values)
    except (ValueError,TypeError) as exc: p.error(str(exc))
    for key in ('confidence','nms_iou','min_hits','max_age','band','max_gap','crops'): setattr(args,key,args.resolved_config[key])
    if args.detection_cache and not Path(args.detection_cache).is_file(): p.error('Cache does not exist')
    # All generated files are confined to ROOT; input caches may be read-only.
    if not 0<=args.confidence<=1 or not 0<=args.nms_iou<=1 or args.min_hits<1 or args.max_age<=0: p.error('Invalid thresholds')
    if args.crops is not None:
        if len(args.crops)!=2 or any(len(c)!=4 or not all(np.isfinite(c)) or not (0<=c[0]<c[2]<=1 and 0<=c[1]<c[3]<=1) for c in args.crops): p.error('Provide two valid normalized rectangles')
    return run(args)
