"""Ad selection strategies.

Each policy tracks `runs` independent experiments at once, so counts and clicks
have shape (runs, n_ads). A live, single experiment is simply runs=1.
Ties are always broken at random, so no ad is favoured by its position.
"""
import numpy as np


def random_argmax(values, rng):
    """Row-wise argmax with ties broken uniformly at random."""
    is_max = values == values.max(axis=1, keepdims=True)
    return np.where(is_max, rng.random(values.shape), -1.0).argmax(axis=1)


class Policy:
    name = "policy"

    def __init__(self, n_ads, runs=1, seed=0):
        if n_ads < 2:
            raise ValueError("At least two ads are needed.")
        self.n_ads, self.runs = n_ads, runs
        self.rng = np.random.default_rng(seed)
        self.counts = np.zeros((runs, n_ads), dtype=np.int64)
        self.clicks = np.zeros((runs, n_ads), dtype=np.int64)
        self._rows = np.arange(runs)

    @property
    def estimates(self):
        """Estimated CTR per ad; 0 for an ad that has not been shown."""
        return self.clicks / np.maximum(self.counts, 1)

    @property
    def rounds_seen(self):
        return int(self.counts[0].sum())

    def select(self):
        raise NotImplementedError

    def update(self, ads, rewards):
        self.counts[self._rows, ads] += 1
        self.clicks[self._rows, ads] += np.asarray(rewards, dtype=np.int64)


class RandomPolicy(Policy):
    """Baseline: every ad is equally likely in every round."""
    name = "Random"

    def select(self):
        return self.rng.integers(self.n_ads, size=self.runs)


class ExploreThenCommit(Policy):
    """Rule-based baseline: show each ad `trials` times, then keep the leader forever."""
    name = "Test-then-commit"

    def __init__(self, n_ads, runs=1, seed=0, trials=50):
        super().__init__(n_ads, runs, seed)
        if trials < 1:
            raise ValueError("trials must be at least 1.")
        self.trials = trials
        self._committed = None

    def select(self):
        step = self.rounds_seen
        if step < self.trials * self.n_ads:
            return np.full(self.runs, step % self.n_ads)
        if self._committed is None:
            self._committed = random_argmax(self.estimates, self.rng)
        return self._committed


class EpsilonGreedy(Policy):
    """Explore a random ad with probability epsilon, otherwise show the current leader."""
    name = "Epsilon-greedy"

    def __init__(self, n_ads, runs=1, seed=0, epsilon=0.1):
        super().__init__(n_ads, runs, seed)
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be between 0 and 1.")
        self.epsilon = epsilon

    def select(self):
        greedy = random_argmax(self.estimates, self.rng)
        explore = self.rng.random(self.runs) < self.epsilon
        return np.where(explore, self.rng.integers(self.n_ads, size=self.runs), greedy)


class UCB(Policy):
    """Show the ad with the highest estimate + c * sqrt(ln(t) / times shown).

    c = sqrt(2) is the textbook UCB1 value.
    """
    name = "UCB"

    def __init__(self, n_ads, runs=1, seed=0, c=2 ** 0.5):
        super().__init__(n_ads, runs, seed)
        if c < 0:
            raise ValueError("c cannot be negative.")
        self.c = c

    def scores(self):
        t = max(self.rounds_seen, 1)
        bonus = self.c * np.sqrt(np.log(t) / np.maximum(self.counts, 1))
        return np.where(self.counts == 0, np.inf, self.estimates + bonus)

    def select(self):
        return random_argmax(self.scores(), self.rng)


class ThompsonSampling(Policy):
    """Draw a plausible CTR per ad from its Beta(1 + clicks, 1 + misses) posterior; show the top draw."""
    name = "Thompson sampling"

    def select(self):
        return self.rng.beta(1 + self.clicks, 1 + self.counts - self.clicks).argmax(axis=1)


POLICIES = {p.name: p for p in (EpsilonGreedy, UCB, ThompsonSampling, ExploreThenCommit, RandomPolicy)}


def make_policy(name, n_ads, runs=1, seed=0, **params):
    return POLICIES[name](n_ads, runs=runs, seed=seed, **params)
