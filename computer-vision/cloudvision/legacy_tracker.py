"""Timestamp-driven constant-velocity Kalman tracker with gated Hungarian matching."""
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import linear_sum_assignment
from .detector import iou
from .diagnostics import Diagnostics

def measurement(box):
    return np.r_[(box[:2] + box[2:]) / 2, box[2:] - box[:2]]

@dataclass
class Track:
    id: int
    state: np.ndarray
    covariance: np.ndarray
    last_seen: float
    class_id: int
    score: float
    hits: int = 1
    confirmed: bool = False
    observed: bool = True
    observed_box: np.ndarray = field(default_factory=lambda: np.zeros(4))

    @property
    def box(self):
        center = self.state[:2]; size = np.maximum(1, self.state[2:4])
        return np.r_[center - size / 2, center + size / 2]

class Tracker:
    def __init__(self, min_hits=3, max_age=.7, gate=18.47):
        self.min_hits = min_hits; self.max_age = max_age; self.gate = gate
        self.diagnostics = Diagnostics()
        self.tracks = []; self.next_id = 1; self.time = None
        self.H = np.eye(4, 8); self.R = np.diag([16., 16., 25., 25.])

    def update(self, detections, timestamp):
        if not np.isfinite(timestamp) or (self.time is not None and timestamp < self.time): raise ValueError('Nonmonotonic timestamp')
        dt = 0 if self.time is None else timestamp - self.time; self.time = timestamp
        self.tracks = [t for t in self.tracks if timestamp - t.last_seen <= self.max_age]
        F = np.eye(8); F[:4, 4:] = np.eye(4) * dt
        G = np.vstack([np.eye(4) * dt * dt / 2, np.eye(4) * dt])
        Q = G @ np.diag([400., 400., 100., 100.]) @ G.T
        for t in self.tracks:
            t.state = F @ t.state; t.covariance = F @ t.covariance @ F.T + Q; t.observed = False
        cost = np.full((len(self.tracks), len(detections)), 1e6)
        for i, t in enumerate(self.tracks):
            S = self.H @ t.covariance @ self.H.T + self.R
            for j, d in enumerate(detections):
                residual = measurement(d.box) - self.H @ t.state
                distance = residual @ np.linalg.solve(S, residual)
                ratio = measurement(d.box)[2:] / np.maximum(t.state[2:4], 1)
                if distance <= self.gate and np.all((ratio > .3) & (ratio < 3.3)):
                    cost[i, j] = distance / self.gate + 1 - iou(t.box, d.box)
        pairs = cost.size; rejected = int(np.sum(cost >= 1e6))
        matched = set()
        if cost.size:
            rows, cols = linear_sum_assignment(cost)
            for i, j in zip(rows, cols):
                if cost[i, j] >= 1e6: continue
                t = self.tracks[i]; d = detections[j]; matched.add(j)
                S = self.H @ t.covariance @ self.H.T + self.R
                K = np.linalg.solve(S, self.H @ t.covariance).T
                t.state += K @ (measurement(d.box) - self.H @ t.state)
                A = np.eye(8) - K @ self.H
                t.covariance = A @ t.covariance @ A.T + K @ self.R @ K.T
                t.last_seen = timestamp; t.hits += 1; t.confirmed = t.hits >= self.min_hits
                t.observed = True; t.observed_box = d.box.copy(); t.class_id = d.class_id; t.score = d.score
        for j, d in enumerate(detections):
            if j in matched: continue
            self.tracks.append(Track(self.next_id, np.r_[measurement(d.box), np.zeros(4)],
                                     np.diag([25.] * 4 + [400.] * 4), timestamp, d.class_id, d.score,
                                     confirmed=self.min_hits <= 1, observed_box=d.box.copy()))
            self.next_id += 1
        self.diagnostics.record(self.tracks, timestamp, len(detections), len(detections)-len(matched), pairs, rejected)
        return self.tracks
