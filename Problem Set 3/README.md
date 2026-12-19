# The Rollout That Looked Like It Worked

ECON 5200 · Problem Set 3 · Policy evaluation

This worked example checks an agency’s staggered training rollout against known simulated effects. It also reproduces the original New Jersey–Pennsylvania restaurant comparison from Card and Krueger (1994).

## Findings

The agency’s fixed-effects regression gives 3.585 points, below the smallest planted effect of 4.00. Already-treated controls receive 38.24% of comparison weight. Restricting each comparison to eligible controls gives 5.792 points against a true mean of 5.762. The board-level bootstrap rejects a zero regression coefficient at 5%. The weighting problem remains.

## Reproduce

Open [Econ_5200_PS3.ipynb](Econ_5200_PS3.ipynb) in Colab and run all cells in order. A local Jupyter installation with Python 3.10+, NumPy, pandas, SciPy, statsmodels and Matplotlib also works. The notebook embeds the two necessary files from [David Card’s data archive](https://davidcard.berkeley.edu/data_sets/njmin.zip), sets the simulation seed to 42 and writes [src/did_toolkit.py](src/did_toolkit.py) in Step 3.3. Running the notebook overwrites that module in the current folder. Run `python src/did_toolkit.py` separately to exercise its built-in checks.

The original course materials are the PS3 starter, PS3 warm-up and Lab 11 diagnostic notebook. The [AI appendix](ai-appendix.md) contains the raw exchanges and assistance disclosure. The §3.2 example was AI-assisted. For assessed work, the brief requires the student’s own original paragraph and a review of that version.
