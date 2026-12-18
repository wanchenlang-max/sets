# ECON 5200 · Problem Set 1
## The Measurement Audit

[Executed notebook](Econ_5200_PS1.ipynb) · [Python module](src/basket_metrics.py) · [AI appendix](ai-appendix.md)

This worked example uses simulated retail orders. It reproduces an apparent increase in average basket value and measures how much each reporting error contributed.

### 2025 consumer basket fell 0.45% to USD 49.86

**Reported growth was +8.00%.** The dashboard counted business orders and newly logged cancellations. Together they overstated growth by 8.45 percentage points.

**Correction**  
Divide completed consumer sales by completed consumer orders. The average fell from USD 50.09 in 2024 to USD 49.86 in 2025. Keep legitimate large purchases. Trimming 10% from each end would understate implied 2025 sales by USD 70,247.

**Confidence**  
All 24,000 eligible orders match the simulated ledger to the cent. One misclassified business order could reverse the direction.

**Before changing prices**  
Have Finance match both years’ orders to independent account and payment records.

## How the error arises

| Effect on reported growth | Percentage points |
| --- | ---: |
| Business orders entering the consumer metric | +5.96 |
| Cancelled carts entering the log in 2025 | +2.49 |
| Total overstatement | **+8.45** |

Each contribution averages the change from removing that fault first and last. Removing both restores the original consumer transactions. All calculations use unrounded values.

## Reproduce the analysis

1. Open the notebook in Google Colab or Jupyter with Python 3.10 or later, NumPy, pandas, SciPy and Matplotlib.
2. Restart the kernel and run all cells in order. The notebook uses seed 42 and requires no data downloads. The module cell writes `src/basket_metrics.py` in the working directory and replaces any local copy there.
3. Check that the assertions pass, the order reconciliation has zero exceptions and the zero-trim row has zero revenue shortfall.
4. For the separate module demonstration, run `python src/basket_metrics.py` from this directory.

The relative links work when the notebook, appendix, README and source directory stay together. The AI appendix documents the use of ChatGPT across all four phases and the course restriction on Phases 1–3.
