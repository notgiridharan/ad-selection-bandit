"""Tune on one set of seeds, evaluate on fresh seeds, save tables, charts and the policy.

Run from the project folder:  python scripts/run_experiments.py
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from adbandit.experiments import (ARTIFACTS, COLORS, GRID, SCENARIOS, TEST_SEEDS,
                                  TUNING_ROUNDS, TUNING_SEEDS)
from adbandit.recommender import AdRecommender
from adbandit.simulation import mean_ci, simulate, summarise

CHARTS = ARTIFACTS / "charts"
INK, MUTED, GRIDC = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK,
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRIDC, "grid.linewidth": 0.8, "axes.titlelocation": "left",
    "axes.titlesize": 12, "axes.titleweight": "bold", "legend.frameon": False,
})


def save(fig, name):
    fig.get_layout_engine().set(rect=(0, 0.05, 1, 0.95))  # room for the notice
    fig.text(0.995, 0.005, "Simulated data, not real campaign results", ha="right", fontsize=8, color=MUTED)
    fig.savefig(CHARTS / name, dpi=150)
    plt.close(fig)


def tune_one(job):
    name, param, v = job
    r = simulate(name, SCENARIOS["Dataset ads"], TUNING_ROUNDS, TUNING_SEEDS, **{param: v})
    regret, ci = mean_ci(r.cumulative_regret[:, -1])
    return {"strategy": name, "parameter": param, "value": v, "regret": regret, "regret_ci95": ci}


def evaluate_one(job):
    ctrs, rounds, name, params = job
    return simulate(name, ctrs, rounds, TEST_SEEDS, **params)


def tune(pool):
    jobs = [(name, param, v) for name, (param, values) in GRID.items() for v in values]
    rows, best = list(pool.map(tune_one, jobs)), {}
    for name, (param, _) in GRID.items():
        top = min((x for x in rows if x["strategy"] == name), key=lambda x: x["regret"])
        best[name] = {param: top["value"]}
    best["Thompson sampling"], best["Random"] = {}, {}
    table = pd.DataFrame(rows)
    table.to_csv(ARTIFACTS / "tuning_results.csv", index=False)
    (ARTIFACTS / "tuned_parameters.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True, layout="constrained")
    for ax, (name, g) in zip(axes, table.groupby("strategy", sort=False)):
        x = np.arange(len(g))
        ax.errorbar(x, g["regret"], yerr=g["regret_ci95"], color=COLORS[name], lw=2, marker="o", ms=7,
                    mec="white", mew=1.5, elinewidth=1)
        ax.set_xticks(x, [f"{v:.3g}" for v in g["value"]])
        ax.set(title=name, xlabel=g["parameter"].iloc[0])
    axes[0].set_ylabel("Regret after 2,000 rounds")
    axes[0].set_ylim(0)
    save(fig, "tuning.png")
    return best


def evaluate(best, pool):
    rows, pairs, curves = [], [], {}
    configs = [(n, n, best[n]) for n in COLORS]
    configs.append(("UCB (textbook c=1.41)", "UCB", {"c": 2 ** 0.5}))
    # Every run is seeded, so spreading them over processes cannot change the numbers.
    pending = {(s, t, label): pool.submit(evaluate_one, (ctrs, t, n, p))
               for t in (10_000, 2_000) for s, ctrs in SCENARIOS.items() for label, n, p in configs}
    for scenario in SCENARIOS:
        for rounds in (2_000, 10_000):
            results = {label: pending.pop((scenario, rounds, label)).result() for label, _, _ in configs}
            regrets = {k: r.cumulative_regret[:, -1] for k, r in results.items()}
            for label, r in results.items():
                rows.append({"scenario": scenario, **summarise(r, label)})
                if label != "Thompson sampling":
                    d, ci = mean_ci(regrets[label] - regrets["Thompson sampling"])
                    pairs.append({"scenario": scenario, "rounds": rounds, "strategy": label,
                                  "extra_regret_vs_thompson": d, "ci95": ci})
            if scenario == "Dataset ads":
                curves[rounds] = results
    pd.DataFrame(rows).to_csv(ARTIFACTS / "evaluation_results.csv", index=False)
    pd.DataFrame(pairs).to_csv(ARTIFACTS / "paired_differences.csv", index=False)
    return pd.DataFrame(rows), curves


def charts(table, curves):
    long = curves[10_000]
    x = np.arange(1, 10_001)
    for attr, fname, title, ylabel in (
            ("cumulative_regret", "regret.png", "Cumulative regret", "Expected clicks lost vs best ad"),
            ("cumulative_reward", "reward.png", "Cumulative simulated clicks", "Simulated clicks")):
        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        for n, c in COLORS.items():
            m = getattr(long[n], attr)
            mean, half = m.mean(axis=0), 1.96 * m.std(axis=0, ddof=1) / np.sqrt(len(m))
            ax.plot(x, mean, color=c, lw=2, label=n)
            ax.fill_between(x, mean - half, mean + half, color=c, alpha=0.12, lw=0)
        ax.axvline(2_000, color=MUTED, lw=1.5, ls=(0, (6, 4)))
        ax.annotate("2,000 rounds", (2_000, 1), xycoords=("data", "axes fraction"), xytext=(5, -12),
                    textcoords="offset points", color=MUTED, fontsize=9)
        ax.set(title=f"{title}, dataset ads (mean of {len(TEST_SEEDS)} fresh seeds, 95% CI)",
               xlabel="Round", ylabel=ylabel, xlim=(0, 10_000), ylim=(0, None))
        ax.xaxis.set_major_formatter("{x:,.0f}")
        fig.legend(loc="outside upper left", ncols=5)
        save(fig, fname)

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    edges = np.arange(0, 10_001, 250)
    for n, c in COLORS.items():
        share = long[n].is_best.mean(axis=0).reshape(-1, 250).mean(axis=1)
        ax.plot(edges[1:], share, color=c, lw=2, label=n)
    ax.set(title="Learning: how often the best ad is shown (250-round blocks)", xlabel="Round",
           ylabel="Share of rounds", ylim=(0, 1), xlim=(0, 10_000))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.xaxis.set_major_formatter("{x:,.0f}")
    fig.legend(loc="outside upper left", ncols=5)
    save(fig, "best_ad_share.png")

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for n, c in COLORS.items():
        share = long[n].explored.mean(axis=0).reshape(-1, 250).mean(axis=1)
        ax.plot(edges[1:], share, color=c, lw=2, label=n)
    ax.set(title="Exploration vs exploitation: rounds not showing the current leader",
           xlabel="Round", ylabel="Share of rounds", ylim=(0, 1), xlim=(0, 10_000))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.xaxis.set_major_formatter("{x:,.0f}")
    fig.legend(loc="outside upper left", ncols=5)
    save(fig, "exploration.png")

    fig, axes = plt.subplots(1, 5, figsize=(12, 3.8), sharey=True, layout="constrained")
    ctrs = SCENARIOS["Dataset ads"]
    for ax, (n, c) in zip(axes, COLORS.items()):
        share = curves[2_000][n].counts.mean(axis=0) / 2_000
        bars = ax.bar(range(5), share, width=0.6, color=c)
        ax.bar_label(bars, [f"{s:.0%}" for s in share], color=INK, fontsize=9, padding=2)
        ax.set_xticks(range(5), [f"Ad {i}\n{p:.1%}" for i, p in enumerate(ctrs)], fontsize=8)
        ax.set_title(n, fontsize=11)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Share of 2,000 rounds")
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    save(fig, "selection_share.png")

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.8), sharey=True, layout="constrained")
    t = table[table["rounds"] == 2_000]
    for ax, scenario in zip(axes, SCENARIOS):
        g = t[t["scenario"] == scenario].set_index("strategy").loc[list(COLORS)[::-1]]
        ax.barh(g.index, g["regret"], xerr=g["regret_ci95"], height=0.55, color=[COLORS[n] for n in g.index],
                error_kw={"ecolor": INK, "elinewidth": 1})
        for i, (v, ci) in enumerate(zip(g["regret"], g["regret_ci95"])):
            ax.annotate(f"{v:.0f}", (v + ci, i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9)
        ax.set(title=scenario, xlabel="Regret (lower is better)")
        ax.margins(x=0.15)
        ax.grid(axis="y", visible=False)
    save(fig, "scenarios.png")


def save_policy():
    """One Thompson sampling agent trained for 10,000 simulated rounds."""
    ctrs = SCENARIOS["Dataset ads"]
    r = simulate("Thompson sampling", ctrs, 10_000, [42])
    clicks = [int(r.rewards[0][r.ads[0] == a].sum()) for a in range(len(ctrs))]
    rec = AdRecommender([f"Ad {i}" for i in range(len(ctrs))], r.counts[0], clicks)
    rec.save(ARTIFACTS / "thompson_policy.json")


if __name__ == "__main__":
    CHARTS.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(6, (os.cpu_count() or 2) // 2))  # leave the computer usable
    with ProcessPoolExecutor(workers) as pool:
        best = tune(pool)
        print("Tuned:", best)
        table, curves = evaluate(best, pool)
    charts(table, curves)
    save_policy()
    print(table.round(3).to_string(index=False))
