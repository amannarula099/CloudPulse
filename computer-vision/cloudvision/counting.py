"""Finite-segment counts from confirmed observations only."""
from dataclasses import dataclass
from collections import Counter
import numpy as np

@dataclass
class Line:
    name: str
    start: tuple
    end: tuple
    expected: str

    def __post_init__(self):
        a = np.asarray(self.start); b = np.asarray(self.end)
        if not np.isfinite([a, b]).all() or np.any(a < 0) or np.any(a > 1) or np.any(b < 0) or np.any(b > 1) or np.linalg.norm(b-a) == 0:
            raise ValueError('Line must be a finite nonzero normalized segment')
        if self.expected not in ('up', 'down'): raise ValueError('Expected direction must be up/down')

DEFAULT_LINES = [Line('road', (.1, .65), (.9, .65), 'down')]

class CounterLines:
    def __init__(self, lines=None, band=.008, max_gap=.5):
        self.lines = DEFAULT_LINES if lines is None else lines
        if band < 0 or max_gap <= 0: raise ValueError('Invalid counting settings')
        if len({l.name for l in self.lines}) != len(self.lines): raise ValueError('Duplicate line names')
        self.band = band; self.max_gap = max_gap; self.states = {}; self.counted = set(); self.totals = Counter(); self.events = []

    def update(self, tracks, timestamp, width, height):
        emitted = []
        active = {t.id for t in tracks}
        self.states = {k:v for k,v in self.states.items() if k[0] in active}
        for t in tracks:
            if not t.confirmed or not t.observed: continue
            p = np.array([(t.observed_box[0]+t.observed_box[2])/2/width, t.observed_box[3]/height])
            for line in self.lines:
                key = (t.id, line.name)
                if key in self.counted: continue
                a = np.array(line.start); v = np.array(line.end)-a
                distance = (v[0]*(p-a)[1] - v[1]*(p-a)[0]) / np.linalg.norm(v)
                side = 1 if distance > self.band else -1 if distance < -self.band else 0
                previous = self.states.get(key)
                if previous and timestamp - previous[2] > self.max_gap: previous = None
                if side == 0:
                    # Keep the stable-side anchor, but never bridge a long gap via band samples.
                    continue
                if previous and previous[0] != side:
                    q = previous[1]; movement = p-q
                    denominator = v[0]*movement[1]-v[1]*movement[0]
                    fraction = ((q-a)[0]*movement[1]-(q-a)[1]*movement[0])/denominator if abs(denominator)>1e-12 else -1
                    direction = 'down' if p[1] > q[1] else 'up'
                    if 0 <= fraction <= 1:
                        event = dict(timestamp=timestamp, track_id=t.id, line=line.name, direction=direction,
                                     class_id=t.class_id, expected=direction == line.expected)
                        self.counted.add(key); self.totals[f'{line.name}:{direction}'] += 1
                        self.events.append(event); emitted.append(event)
                self.states[key] = (side, p, timestamp)
        return emitted
