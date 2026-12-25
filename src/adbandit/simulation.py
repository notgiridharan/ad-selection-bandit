"""Simulated click environment and experiment runner."""
from dataclasses import dataclass

import numpy as np

from .policies import make_policy


class AdEnvironment:
    """Ads with fixed, simulated click probabilities (hidden from the policy)."""

    def __init__(self, ctrs):
        self.ctrs = np.asarray(ctrs, dtype=float)
        if self.ctrs.ndim != 1 or len(self.ctrs) < 2:
            raise ValueError("Provide a CTR for at least two ads.")
        if not np.all((self.ctrs >= 0) & (self.ctrs <= 1)):
            raise ValueError("CTRs must be between 0 and 1.")

    @property
    def n_ads(self):
        return len(self.ctrs)

    @property
    def best_ctr(self):
        return float(self.ctrs.max())

    def click(self, ads, uniforms):
        """Simulated outcome: 1 (click) when the uniform draw falls below the ad's CTR."""
        return (uniforms < self.ctrs[ads]).astype(np.int8)


@dataclass
class Result:
    name: str
    ctrs: np.ndarray
    ads: np.ndarray       # (runs, rounds) chosen ad
    rewards: np.ndarray   # (runs, rounds) 0/1
    estimates: np.ndarray # (runs, n_ads) final estimated CTR
    counts: np.ndarray    # (runs, n_ads) times shown
    explored: np.ndarray  # (runs, rounds) True when the shown ad was not the current leader

    @property
    def cumulative_reward(self):
        return self.rewards.cumsum(axis=1, dtype=np.int64)

    @property
    def average_reward(self):
        return self.cumulative_reward / np.arange(1, self.rewards.shape[1] + 1)

    @property
    def cumulative_regret(self):
        """Expected clicks lost against always showing the best ad (pseudo-regret)."""
        return (self.ctrs.max() - self.ctrs[self.ads]).cumsum(axis=1)

    @property
    def is_best(self):
        return self.ctrs[self.ads] == self.ctrs.max()

    @property
    def found_best(self):
        """Per run: does the ad with the highest final estimate have the highest true CTR?"""
        return self.ctrs[self.estimates.argmax(axis=1)] == self.ctrs.max()


def simulate(name, ctrs, rounds, seeds, **params):
    """Run one strategy once per seed.

    The click draws depend only on the seed, so strategies given the same seeds
    face the same luck. That makes their differences paired comparisons.
    """
    env = AdEnvironment(ctrs)
    seeds = [int(s) for s in seeds]
    if rounds < 1 or not seeds:
        raise ValueError("Need at least one round and one seed.")
    uniforms = np.stack([np.random.default_rng([s, 1]).random(rounds) for s in seeds])
    policy = make_policy(name, env.n_ads, runs=len(seeds), seed=[2, *seeds], **params)
    ads = np.empty((len(seeds), rounds), dtype=np.int16)
    rewards = np.empty((len(seeds), rounds), dtype=np.int8)
    explored = np.empty((len(seeds), rounds), dtype=bool)
    rows = np.arange(len(seeds))
    for t in range(rounds):
        chosen = policy.select()
        estimates = policy.estimates
        explored[:, t] = estimates[rows, chosen] < estimates.max(axis=1)
        reward = env.click(chosen, uniforms[:, t])
        policy.update(chosen, reward)
        ads[:, t], rewards[:, t] = chosen, reward
    return Result(name, env.ctrs, ads, rewards, policy.estimates, policy.counts, explored)


def mean_ci(values):
    """Mean and 95% half-width (normal approximation) across runs."""
    values = np.asarray(values, dtype=float)
    half = 1.96 * values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else float("nan")
    return float(values.mean()), float(half)


def summarise(result, label=None):
    regret, regret_ci = mean_ci(result.cumulative_regret[:, -1])
    clicks, clicks_ci = mean_ci(result.rewards.sum(axis=1))
    return {
        "strategy": label or result.name,
        "rounds": result.ads.shape[1],
        "runs": result.ads.shape[0],
        "clicks": clicks,
        "clicks_ci95": clicks_ci,
        "average_reward": clicks / result.ads.shape[1],
        "regret": regret,
        "regret_ci95": regret_ci,
        "best_ad_share": float(result.is_best.mean()),
        "explore_share": float(result.explored.mean()),
        "found_best_rate": float(result.found_best.mean()),
    }
