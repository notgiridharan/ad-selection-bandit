import numpy as np
import pytest

from adbandit.data import dataset_ctrs, load_log, recompute_estimates
from adbandit.policies import POLICIES, UCB, EpsilonGreedy, make_policy, random_argmax
from adbandit.recommender import AdRecommender
from adbandit.simulation import AdEnvironment, Result, simulate

CTRS = [0.1, 0.5, 0.3]


def test_dataset_matches_brief_and_estimates():
    df = load_log()
    assert len(df) == 5000
    np.testing.assert_allclose(dataset_ctrs(df), [0.025, 0.04, 0.065, 0.08, 0.055])
    np.testing.assert_allclose(recompute_estimates(df), df["estimated_ctr_after_choice"])


def test_reward_and_regret_by_hand():
    r = Result("x", np.array(CTRS), np.array([[0, 1, 2]]), np.array([[0, 1, 1]]),
               np.array([[0, 1, 1]]), np.array([[1, 1, 1]]), np.zeros((1, 3), bool))
    np.testing.assert_allclose(r.cumulative_regret, [[0.4, 0.4, 0.6]])
    assert r.cumulative_reward.tolist() == [[0, 1, 2]]
    np.testing.assert_allclose(r.average_reward, [[0, 1 / 2, 2 / 3]])


def test_environment_click_rate_and_validation():
    u = np.random.default_rng(0).random(200_000)
    assert AdEnvironment([0.08, 0.02]).click(np.zeros(200_000, int), u).mean() == pytest.approx(0.08, abs=0.003)
    for bad in ([0.1], [0.1, 1.2], [-0.1, 0.2], [0.1, np.nan]):
        with pytest.raises(ValueError):
            AdEnvironment(bad)


def test_update_tracks_estimates():
    p = make_policy("Random", 2)
    for reward in (1, 0, 0, 1):
        p.update(np.array([1]), [reward])
    assert p.counts.tolist() == [[0, 4]]
    assert p.estimates.tolist() == [[0, 0.5]]


def test_ties_are_broken_evenly():
    picks = random_argmax(np.zeros((30_000, 3)), np.random.default_rng(0))
    np.testing.assert_allclose(np.bincount(picks) / 30_000, 1 / 3, atol=0.015)


def test_epsilon_extremes():
    greedy = EpsilonGreedy(3, runs=500, epsilon=0)
    greedy.counts[:], greedy.clicks[:] = 10, [1, 5, 3]
    assert (greedy.select() == 1).all()
    greedy.epsilon = 1
    assert set(greedy.select()) == {0, 1, 2}


def test_ucb_formula_and_first_plays():
    p = UCB(3, c=2)
    first = []
    for _ in range(3):
        a = p.select(); first.append(int(a[0])); p.update(a, [0])
    assert sorted(first) == [0, 1, 2]
    p.counts[:], p.clicks[:] = [[10, 20, 70]], [[1, 5, 7]]
    np.testing.assert_allclose(p.scores()[0],
        np.array([0.1, 0.25, 0.1]) + 2 * np.sqrt(np.log(100) / np.array([10, 20, 70])))


def test_explore_then_commit_never_switches():
    r = simulate("Test-then-commit", CTRS, 200, range(4), trials=5)
    assert (np.sort(r.ads[:, :15], axis=1) == np.repeat([0, 1, 2], 5)).all()
    assert (r.ads[:, 15:] == r.ads[:, 15:16]).all()


@pytest.mark.parametrize("name", POLICIES)
def test_reproducible_and_consistent(name):
    a, b = (simulate(name, CTRS, 300, [7, 8]) for _ in range(2))
    assert (a.ads == b.ads).all() and (a.rewards == b.rewards).all()
    assert (a.counts.sum(axis=1) == 300).all()
    assert (np.diff(a.cumulative_regret, axis=1) >= -1e-12).all()
    assert not (simulate(name, CTRS, 300, [9, 10]).rewards == a.rewards).all()


@pytest.mark.parametrize("name", ["Epsilon-greedy", "UCB", "Thompson sampling"])
def test_learners_beat_random_on_an_easy_problem(name):
    regret = lambda n: simulate(n, CTRS, 2000, range(30)).cumulative_regret[:, -1].mean()
    assert regret(name) < 0.6 * regret("Random")


def test_exploration_flag():
    """Pure greedy never explores; epsilon=1 explores about (n-1)/n of the time once there is a leader."""
    assert not simulate("Epsilon-greedy", CTRS, 500, range(5), epsilon=0).explored.any()
    share = simulate("Epsilon-greedy", CTRS, 2000, range(20), epsilon=1).explored[:, 200:].mean()
    assert share == pytest.approx(2 / 3, abs=0.02)


def test_recommender_round_trip(tmp_path):
    rec = AdRecommender(["A", "B"], [1000, 1000], [10, 200], seed=1)
    assert rec.recommend() == "B"
    rec.feedback("A", True)
    rec.save(tmp_path / "p.json")
    again = AdRecommender.load(tmp_path / "p.json")
    assert again.summary() == rec.summary() and again.summary()[0]["clicks"] == 11
    with pytest.raises(ValueError):
        AdRecommender(["A", "B"], [1, 1], [2, 0])
