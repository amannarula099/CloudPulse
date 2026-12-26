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

    class_evidence: dict = field(default_factory=dict)

    @property
    def box(self):
        center = self.state[:2]; size = np.maximum(1, self.state[2:4])
        return np.r_[center - size / 2, center + size / 2]

class Tracker:
    def __init__(self, min_hits=3, max_age=.7, gate=18.47):
        self.min_hits = min_hits; self.max_age = max_age; self.gate = gate
        self.diagnostics = Diagnostics()
        self.tracks = []; self.next_id = 1; self.time = None
        self.H = np.eye(4, 8)

    @staticmethod
    def scales(t):
        # Pixel measurements; velocities are pixels/second. Box-relative noise
        # permits equivalent motion at different image resolutions.
        w, h = np.maximum(t.state[2:4], 10.)
        return np.array([w, h, w, h])

    def noise(self, t):
        return np.diag(np.maximum(2., self.scales(t) * .05) ** 2)

    def update(self, detections, timestamp):
        if not np.isfinite(timestamp) or (self.time is not None and timestamp < self.time): raise ValueError('Nonmonotonic timestamp')
        dt = 0 if self.time is None else timestamp - self.time; self.time = timestamp
        self.tracks = [t for t in self.tracks if timestamp - t.last_seen <= (self.max_age if t.confirmed else min(self.max_age, .15))]
        F = np.eye(8); F[:4, 4:] = np.eye(4) * dt
        G = np.vstack([np.eye(4) * dt * dt / 2, np.eye(4) * dt])
        for t in self.tracks:
            # Acceleration std is two box lengths/second squared. Initial
            # velocity uncertainty below is three box lengths/second.
            Q = G @ np.diag((2 * self.scales(t)) ** 2) @ G.T
            t.state = F @ t.state; t.covariance = F @ t.covariance @ F.T + Q; t.observed = False
        cost = np.full((len(self.tracks), len(detections)), 1e6)
        for i, t in enumerate(self.tracks):
            R = self.noise(t)
            S = self.H @ t.covariance @ self.H.T + R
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
                R = self.noise(t)
                S = self.H @ t.covariance @ self.H.T + R
                K = np.linalg.solve(S, self.H @ t.covariance).T
                t.state += K @ (measurement(d.box) - self.H @ t.state)
                A = np.eye(8) - K @ self.H
                t.covariance = A @ t.covariance @ A.T + K @ R @ K.T
                t.last_seen = timestamp; t.hits += 1; t.confirmed = t.hits >= self.min_hits
                t.observed = True; t.observed_box = d.box.copy(); t.score = d.score
                t.class_evidence[d.class_id] = t.class_evidence.get(d.class_id, 0.) + d.score
                t.class_id = max(t.class_evidence, key=t.class_evidence.get)
        for j, d in enumerate(detections):
            if j in matched: continue
            self.tracks.append(Track(self.next_id, np.r_[measurement(d.box), np.zeros(4)],
                                     np.diag(np.r_[np.maximum(2., np.tile(measurement(d.box)[2:], 2) * .05) ** 2,
                                                       (3 * np.tile(np.maximum(measurement(d.box)[2:], 10.), 2)) ** 2]), timestamp, d.class_id, d.score,
                                     confirmed=self.min_hits <= 1, observed_box=d.box.copy(), class_evidence={d.class_id: d.score}))
            self.next_id += 1
        self.diagnostics.record(self.tracks, timestamp, len(detections), len(detections)-len(matched), pairs, rejected)
        return self.tracks
