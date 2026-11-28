"""Estimate common XY object motion from timestamped camera detections."""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment


MOTION_SAMPLE_INTERVAL = 0.25   # simulated seconds between initial head-camera samples
MOTION_NOISE_SPEED = 0.008      # m/s: smaller motion is treated as depth noise


@dataclass
class BeltVelocityEstimator:
    """Match head-camera object centers in world axes; no scene speed or object IDs."""

    velocity_xy: np.ndarray = field(default_factory=lambda: np.zeros(2))
    previous: list = field(default_factory=list)
    observed_at: float | None = None
    samples: list = field(default_factory=list)

    @property
    def ready(self):
        return len(self.samples) >= 3

    @property
    def moving(self):
        return self.ready and np.linalg.norm(self.velocity_xy) >= MOTION_NOISE_SPEED

    def update(self, objects, now):
        """Use one-to-one matches, then a rolling median to reduce depth/occlusion noise."""
        if self.observed_at is not None:
            dt = now - self.observed_at
            if dt < 0.1:   # repeated depth frames at the same sim.time contain no velocity information
                return
            if self.previous and objects and dt <= 5.0:
                before = np.array([obj["center"] for obj in self.previous])
                after = np.array([obj["center"] for obj in objects])
                predicted = before + self.velocity_xy * dt
                distance = np.linalg.norm(predicted[:, None] - after[None], axis=2)
                # Generous motion gate (m/s), with shape checks to avoid swapping nearby objects.
                compatible = np.array([
                    [abs(a["height"] - b["height"]) < 0.03
                     and np.linalg.norm(np.sort(a["size"]) - np.sort(b["size"])) < 0.03
                     for b in objects] for a in self.previous
                ])
                valid = compatible & (distance < 0.25 * dt + 0.015)
                rows, cols = linear_sum_assignment(np.where(valid, distance, 1e6))
                velocities = [(after[j] - before[i]) / dt for i, j in zip(rows, cols) if valid[i, j]]
                if velocities:
                    velocities = np.asarray(velocities)
                    median = np.median(velocities, axis=0)
                    consistent = velocities[np.linalg.norm(velocities - median, axis=1) < 0.03]
                    self.samples.extend(consistent)
                    self.samples = self.samples[-12:]
                    if self.ready:
                        estimate = np.median(self.samples, axis=0)
                        self.velocity_xy = estimate if np.linalg.norm(estimate) >= MOTION_NOISE_SPEED else np.zeros(2)
        self.previous = [{**obj, "center": np.asarray(obj["center"]).copy()} for obj in objects]
        self.observed_at = now


def predict_xy(position, velocity_xy, observed_at, contact_at):
    """Translate XY only: p(contact) = p(observed) + v * elapsed simulated seconds."""
    predicted = np.asarray(position, dtype=float).copy()
    predicted[:2] += np.asarray(velocity_xy) * max(0.0, contact_at - observed_at)
    return predicted
