# Live demo script (about 5 minutes)

Before starting: run `.venv\Scripts\python -m streamlit run app\dashboard.py` and open http://localhost:8501.

1. **Say what it is (30 s).** Point to the yellow notice: every click is simulated.
2. **Step by step (90 s).** Choose Thompson sampling. Press *Play 1* a few times, then *Play 100*, then *Play 1,000*. Show the estimates (bars) moving towards the hidden true CTRs (diamonds), most closely for ads shown often.
3. **Compare strategies (90 s).** Keep 2,000 rounds and set runs to 200. Show regret, then reward. Random is a straight line because it never learns.
4. **Exploration matters (60 s).** Move UCB's *c* from 0.10 to 1.41. Its regret rises sharply because it keeps testing weak ads. Move it back.
5. **Change the problem (30 s).** Choose *Near tie*. The learning strategies become hard to tell apart, and picking the wrong ad costs little.
6. **Close (30 s).** Simulated CTRs are fixed and known; real ones are neither. A live controlled test would be needed.

Likely questions

- *Why not a classifier?* There are no viewer features to predict from, and the agent only sees the result of the ad it showed.
- *Why not replay the CSV?* It does not say what would have happened if another ad had been shown.
- *Which is best?* Tuned UCB over 2,000 rounds here. Thompson sampling if the setting cannot be tuned in advance.
