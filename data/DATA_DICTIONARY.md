# Data dictionary

File: `13_ad_selection_bandit_simulation.csv` (5,000 rows, 6 columns). Supplied in the Big Bucks Innovation dataset pack and used unmodified.

**All records are synthetic.** They are not real advertising records and must not be described as campaign results.

| Column | Type | Range | Meaning | May the agent see it before choosing? |
|---|---|---|---|---|
| `experiment_id` | integer | 0-19 | Independent simulated experiment | Not used |
| `round` | integer | 0-249 | Decision round within the experiment | Yes |
| `selected_ad_id` | integer | 0-4 | Ad shown in this round (the action) | It is the choice |
| `click_reward` | 0 or 1 | 0-1 | Simulated click (1) or no click (0): the reward | No, observed afterwards |
| `estimated_ctr_after_choice` | decimal | 0-1 | Running click rate of the chosen ad in this experiment, *including* this round | No, includes this round's reward |
| `simulated_true_ctr` | decimal | 0.025-0.08 | True click probability of the chosen ad | Never; used only to generate clicks and score regret |

True CTRs: ad 0 = 2.5%, ad 1 = 4.0%, ad 2 = 6.5%, ad 3 = 8.0% (best), ad 4 = 5.5%.

Checks: no missing values, no duplicate experiment/round pairs, and the supplied running estimates match a recalculation.
