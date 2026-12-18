# Econ 5200 PS2 · The Underpowered Portfolio

**AI-generated worked reference.** The course starter prohibits generative AI in Phases 1–3. The [AI appendix](ai-appendix.md) documents the assistance and the two sequential-test exchanges. Personal verification and reflection are still required.

The [notebook](Econ_5200_PS2.ipynb) audits 200 simulated experiments. At a one-sided 5% threshold, 27 of the 34 launches have positive true effects. Winning estimates overstate the annual total by USD 134,438.51 under the stated rollout assumptions.

## Reproduce

1. Open the notebook in Colab or Jupyter with NumPy, pandas, SciPy and Matplotlib. No external dataset is needed.
2. Start a fresh runtime and run the cells in order. Step 3.2 writes [the module](src/experiment_portfolio.py) into the current directory's `src` folder. Run in a working copy to preserve local edits.
3. Run `python src/experiment_portfolio.py` from this directory to repeat the module tests. The final code cell lists the assumptions and the source for each memo number.

The sequential experiment uses fresh null streams. Its error rates are separate from the portfolio's share of ineffective launches.
