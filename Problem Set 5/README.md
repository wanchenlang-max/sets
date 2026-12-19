# ECON 5200 · Problem Set 5

**Wanchen Lang**  
The Model They Want to Act On

The question is whether the customers most likely to cancel are also the ones a discount will keep. In a simulated randomized cohort of 12,000 accounts, the top risk decile has 1.80 times the average churn rate. At a budget of 300 offers, the risk rule prevents no cancellations in expectation. A single-model uplift rule prevents an expected 36. The observed trial alone is too imprecise to establish that advantage.

## Files

- [Econ_5200_PS5.ipynb](Econ_5200_PS5.ipynb) contains the executed analysis, figures, growth memo and a final audit of every memo number.
- [src/churn_pipeline.py](src/churn_pipeline.py) provides the reusable pipeline, evaluation metrics, scenario valuation and leakage tests.
- [ai-appendix.md](ai-appendix.md) preserves the two original Phase 4 exchanges and records AI assistance and later edits.

## Reproduce

Open the notebook in [Google Colab](https://colab.research.google.com/github/wanchenlang-max/sets/blob/main/Problem%20Set%205/Econ_5200_PS5.ipynb) and run all cells in order. No external dataset is needed. Phase 3 writes the included module in the working directory. To run its independent demonstration from this folder, use `python src/churn_pipeline.py`.

The saved run used Python 3.12, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0, Matplotlib 3.10.8 and IPython 9.19.1. Use these versions to reproduce the reported numbers. Small model and ranking differences are possible across library versions.

All dollar values depend on the stated simulation and unit economics. The trial compares offer assignment with usual service over 90 days.
