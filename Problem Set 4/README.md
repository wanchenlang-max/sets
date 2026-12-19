# ECON 5200 | Problem Set 4

**Wanchen Lang** · Three Designs, One Question

A simulated job-placement evaluation compares regression adjustment, distance IV and a fuzzy earnings cutoff. The preferred estimate describes workers who enrol when the office is nearer. The sample contains no real worker records.

- [Executed notebook](Econ_5200_PS4.ipynb) contains the simulation, estimates, diagnostics, specification curve, board memo and final numerical audit.
- [Python module](src/identification.py) exposes the three estimators and runs the recovery tests.
- [AI appendix](ai-appendix.md) preserves both prompt versions, replies and the change log.

## Reproduce

Open the notebook in Google Colab and run all cells in order with a fresh runtime. Setup installs the course packages if necessary. No data download is needed. Step 3.3 writes the same module into `src/` under the current directory.

For a local check from this directory, use Python 3.12 and run

```bash
python -m pip install numpy pandas scipy matplotlib statsmodels linearmodels rdrobust==2.0.0 rddensity==3.0
python src/identification.py
```

The simulation seed is 42. The module tests each design against its target on five additional draws and checks that confounded adjustment fails the recovery criterion in the original simulation.
