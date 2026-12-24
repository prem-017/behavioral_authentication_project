from collections import deque
import math


class PageHinkley:
    """Lightweight drift detector; does not mutate or retrain models by itself."""
    def __init__(self, delta=0.005, threshold=50.0, alpha=0.999):
        self.delta = delta
        self.threshold = threshold
        self.alpha = alpha
        self.mean = 0.0
        self.cumulative = 0.0
        self.minimum = 0.0
        self.seen = 0

    def update(self, value):
        if not math.isfinite(value):
            raise ValueError("Drift observations must be finite")
        self.seen += 1
        self.mean = self.alpha * self.mean + (1 - self.alpha) * value
        self.cumulative += value - self.mean - self.delta
        self.minimum = min(self.minimum, self.cumulative)
        return self.seen > 30 and (self.cumulative - self.minimum) > self.threshold


def profile_update_allowed(model, new_genuine_samples, recent_genuine_samples,
                          pending_impersonator_scores=(), drifts=None):
    """Conservative guard: drift updates require human approval when drift alarms fire."""
    if drifts is None:
        drifts = []
    if drifts:
        return False, "drift_alarm"
    if pending_impersonator_scores and max(pending_impersonator_scores) > model.score_scale:
        return False, "impersonator_signal"
    if len(new_genuine_samples) < max(20, len(recent_genuine_samples) // 2):
        return False, "insufficient_samples"
    return True, "approved"
