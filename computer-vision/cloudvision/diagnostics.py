"""Association diagnostics; these are not accuracy measurements."""
import numpy as np

class Diagnostics:
    def __init__(self):
        self.frames = 0; self.detections = 0; self.unmatched = 0
        self.pairs = 0; self.rejected = 0; self.records = {}; self.frame_records = []

    def record(self, tracks, timestamp, detections, unmatched, pairs, rejected):
        self.frames += 1; self.detections += detections; self.unmatched += unmatched
        self.pairs += pairs; self.rejected += rejected
        for t in tracks:
            r = self.records.setdefault(t.id, dict(first=timestamp, last=timestamp, hits=0, confirmed=False))
            if t.observed: r['last'] = timestamp; r['hits'] += 1
            r['confirmed'] |= t.confirmed
        self.frame_records.append(dict(timestamp=timestamp, detections=detections, unmatched_detections=unmatched,
                                       active=len(tracks), observed=sum(t.observed for t in tracks),
                                       confirmed_observed=sum(t.confirmed and t.observed for t in tracks),
                                       candidate_pairs=pairs, gate_rejections=rejected))

    def summary(self):
        lifetimes = [dict(track_id=k, observed_span_seconds=v['last']-v['first'], observations=v['hits'], confirmed=v['confirmed']) for k,v in self.records.items()]
        spans = [r['observed_span_seconds'] for r in lifetimes]
        return dict(frames=self.frames, detections=self.detections, tracks_created=len(lifetimes),
                    confirmed_tracks=sum(r['confirmed'] for r in lifetimes), unmatched_detections=self.unmatched,
                    unmatched_detection_rate=self.unmatched/max(1,self.detections), candidate_pairs=self.pairs,
                    gate_rejections=self.rejected, gate_rejection_rate=self.rejected/max(1,self.pairs),
                    observed_lifetime_seconds=dict(mean=float(np.mean(spans)) if spans else 0,
                        median=float(np.median(spans)) if spans else 0, maximum=max(spans,default=0)),
                    tracks=lifetimes, per_frame=self.frame_records,
                    notice='Diagnostics only. All-pair gate rejection includes unrelated vehicles; lifetime ends at last observation, not expiry.')
