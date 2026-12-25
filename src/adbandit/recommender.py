"""Reusable selection component: load a saved policy, pick an ad, learn from feedback."""
import json
from pathlib import Path

import numpy as np

from .policies import ThompsonSampling


class AdRecommender:
    """Thompson sampling over named ads, saved as readable JSON."""

    def __init__(self, ads, shown=None, clicks=None, seed=None):
        self.ads = list(ads)
        if len(set(self.ads)) != len(self.ads):
            raise ValueError("Ad names must be unique.")
        self.policy = ThompsonSampling(len(self.ads), seed=seed)
        if shown is not None:
            shown, clicks = np.asarray(shown, np.int64), np.asarray(clicks, np.int64)
            if shown.shape != (len(self.ads),) or clicks.shape != shown.shape or \
                    (clicks < 0).any() or (clicks > shown).any():
                raise ValueError("shown/clicks do not match the ads.")
            self.policy.counts[0], self.policy.clicks[0] = shown, clicks

    def recommend(self):
        return self.ads[int(self.policy.select()[0])]

    def feedback(self, ad, clicked):
        self.policy.update(np.array([self.ads.index(ad)]), [int(bool(clicked))])

    def summary(self):
        return [{"ad": a, "shown": int(n), "clicks": int(c), "estimated_ctr": float(e)}
                for a, n, c, e in zip(self.ads, self.policy.counts[0], self.policy.clicks[0],
                                      self.policy.estimates[0])]

    def save(self, path):
        Path(path).write_text(json.dumps({
            "notice": "SIMULATED interactions only; not real campaign results.",
            "algorithm": "Thompson sampling, Beta(1, 1) prior",
            "ads": self.ads,
            "shown": self.policy.counts[0].tolist(),
            "clicks": self.policy.clicks[0].tolist(),
        }, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path, seed=None):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d["ads"], d["shown"], d["clicks"], seed=seed)
