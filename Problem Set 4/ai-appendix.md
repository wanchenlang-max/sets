# AI appendix | ECON 5200, Problem Set 4

**Wanchen Lang · December 18, 2026 · OpenAI GPT-6 (Codex)**

## Scope and provenance

The two P.R.I.M.E. requests below went to the same independent AI assistant. The first message transcribes the supplied prompt. The primary assistant prepared the second message using the implemented simulation. The prompt texts and complete returned answers are preserved below, including the first answer's unused code. The paths beginning with `work/` refer to temporary files from that exchange. The submitted notebook runs without them.

AI assistance also covered the simulation, Python implementation, checks, interpretation, board memo, warm-up and file preparation. The following exchange specifically documents Task 4.1. All earnings and participation records are simulated.

## Round 1 | Original prompt

```text
[Prep] Act as an applied economist who has been asked to referee an
impact evaluation for a foundation board.

[Request] I have three identification strategies on the same question:
covariate adjustment, IV using distance to office, and RD on an
eligibility cutoff. Write Python that runs a specification curve --
every reasonable combination of covariate set, bandwidth, and sample
restriction -- and plots the resulting estimates ordered by magnitude
with their confidence intervals, annotated by which choices produced
each one.

[Iterate] numpy, pandas, statsmodels, matplotlib. Reuse my data frame
and my estimator functions from src/identification.py.

[Mechanism Check] Explain what a specification curve can establish and
what it cannot -- in particular why a curve that is mostly positive is
not evidence that the effect is positive.

[Evaluate] Looking at my curve, which single analytical choice moves
the estimate most? That is the assumption my report has to defend.
```

### Round 1 | Raw reply

I would compare estimates in dollars by changing one choice at a time. The starter has no fitted curve or implemented estimators yet, so I cannot name the largest shift. The code below assumes `df`, `cutoff`, a baseline bandwidth `h`, and the provisional column names and function signatures shown. I assume the estimators return `estimate` and an office-clustered `se`, with bias correction for fuzzy RD. Use their own confidence limits if available.

```python
from itertools import product, combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src import identification as ident

base = df.dropna(subset=["earnings", "enrolled", "prior", "distance",
                         "age", "education", "office_id"]).copy()
samples = {"All": base, "Nearer 90%": base[base.distance <= base.distance.quantile(.90)]}
controls = {"Core": [], "Extended": ["age", "education"]}
windows = {"Adjustment": [1], "IV": [1], "RD": [.5, 1, 2]}
rows = []
for (s, d), (c, extra), method in product(samples.items(), controls.items(), windows):
    args = (d, "earnings", "enrolled")
    for m in windows[method]:
        if method == "Adjustment":
            fit = ident.adjust_effect(*args, ["prior"] + extra, cluster="office_id")
        elif method == "IV":
            fit = ident.iv_effect(*args, "distance", ["prior"] + extra, cluster="office_id")
        else:
            fit = ident.rd_effect(*args, "prior", cutoff, covariates=extra,
                                  bandwidth=m*h, cluster="office_id")
        b, se = fit["estimate"], fit["se"]
        lo, hi = fit.get("ci", (b - 1.96*se, b + 1.96*se))
        assert np.isfinite([b, se, lo, hi]).all() and se > 0 and lo <= hi
        rows.append([method, s, c, m if method == "RD" else 0, b, lo, hi])

keys = ["Design", "Sample", "Controls", "Bandwidth"]
curve = pd.DataFrame(rows, columns=keys + ["b", "lo", "hi"])
curve = curve.sort_values("b", kind="stable", ignore_index=True)
fig, ax = plt.subplots(figsize=(10, 7), layout="constrained")
for name, group in curve.groupby("Design"):
    dots = ax.scatter(group.b, group.index, label=name, zorder=3)
    ax.hlines(group.index, group.lo, group.hi, color=dots.get_facecolor()[0])
labels = [f"{a} | {s} | {c} | " + (f"{m:g}h" if m else "—")
          for a, s, c, m in curve[keys].itertuples(index=False, name=None)]
ax.set_yticks(curve.index, labels, fontsize=8)
ax.axvline(0, color="0.4", ls="--")
ax.set_xlabel("Change in earnings ($), with pointwise 95% intervals")
ax.invert_yaxis()
plt.show()

changes = []
for choice in keys:
    data = curve.copy()
    if choice == "Design":  # Compare designs at the reference RD window only
        data = data[data.Bandwidth.isin([0, 1])].drop(columns="Bandwidth")
    fixed = [k for k in keys if k in data and k != choice]
    for _, g in data.groupby(fixed):
        for i, j in combinations(g.index, 2):
            a, b = sorted([i, j], key=lambda k: str(curve.at[k, choice]))
            changes.append([choice, curve.at[a, choice], curve.at[b, choice],
                            abs(curve.at[b, "b"] - curve.at[a, "b"])])
moves = pd.DataFrame(changes, columns=["choice", "from", "to", "dollars"])
print(moves.groupby(["choice", "from", "to"]).dollars.agg(["median", "max", "size"])
      .sort_values("median", ascending=False))
```

The first row identifies the specific switch with the largest typical absolute movement. Check how much the maximum differs from the median and whether a weak first stage drives the result. Restricting distance can weaken IV and changes the population. A change of design can also change whose effect is estimated. Adjustment aims at an average under adequate controls, distance IV concerns people whose enrollment responds to travel distance, and fuzzy RD concerns eligibility compliers at the threshold.

The curve shows sensitivity to this menu of choices. Positive signs are correlated because the fits reuse workers, and every fit could share a bias. Adding five near-identical positive specifications would change the positive share without adding a single observation. The intervals cover individual specifications. The sign tally supplies neither a joint test nor a probability that the causal effect is positive. Defend the identification assumption for the population the board cares about, even if another choice moves the plotted estimates more.

## Round 2 | Revised prompt

```text
[Prep] Continue as the foundation board's applied economics referee. Work in English. Save your complete, verbatim answer as work/referee_v2.md and return the same answer.

[Request] Revise your first curve for the actual simulation. There is no age, education, office_id or distance field. The observed df has earnings, enrolled, prior, x, eligible, score, history, km and office. Distance takes only 2 and 12 km, so trimming at its 90th percentile gives a duplicate sample. Use All and Lower history (history < 0). Cross each with Core (no optional proxies), Score (score), History (history), Both (score and history). Compare Adjustment, IV and fuzzy RD. Only RD varies the bandwidth. Use 0.5, 1 and 2 times both h and b. Produce one globally ordered, annotated plot of all 40 estimates and their pointwise 95% intervals. Identify the full-sample, Both IV result.

[Iterate] Use numpy, pandas and matplotlib with the existing ident.estimate(df, design, extra, **kwargs), where extra is a list of optional proxies. For RD only, pass cutoff=cutoff, h=m*h, b=m*b. All methods return estimate, se, n, ci. Use ci as returned. The module already handles office clustering, mandatory controls, below-cutoff eligibility and RD bias correction. For execution here, import identification from Problem Set 4/src/identification.py as ident, set df, _ = ident.simulate(42, ident.P) and cutoff = ident.P['cutoff']. Recover the unrounded widths h and b from rdrobust(y=df.earnings, x=cutoff-df.prior, fuzzy=df.enrolled, p=1, q=2, kernel='tri', cluster=df.office, vce='cr1').bws. The notebook already has df, ident, h, b and cutoff, so omit setup from the code you return. Work only in work/ for temporary files.

[Mechanism Check] Explain why a positive majority cannot establish a causal sign and how changes of population matter. Distinguish between-design and within-design comparisons.

[Evaluate] Run the code. Hold other choices fixed, match designs only at the reference RD bandwidth, and rank specific switches by median absolute dollar difference. Report the largest typical switch, the maximum shift and the IV-only sensitivity. Say whether the Phase 3 choice of distance IV for access-sensitive workers should change. Keep the reply concise and include the runnable curve code.
```

### Round 2 | Raw reply

**Keep distance IV for workers whose enrolment changes with access.** The full-sample IV with both proxies ranks 32nd of 40 at **$2,027** in additional earnings, with a pointwise 95% interval of **$1,190 to $2,865**. Defend why distance is unrelated to other earnings determinants after adjustment and affects earnings only through enrolment.

**The largest switch was adjustment versus reference-width fuzzy RD.** The median absolute shift was $2,224 over eight matched pairs. The maximum was $3,224.35 for All/Core, from $4,649.61 to $1,425.26. Within designs, the largest median shifts were $1,434 for adjustment (Core versus Both), $1,263 for RD (half versus double widths), and $84 for IV (All versus Lower history, maximum $160).

The 36 positive estimates reuse workers and can share bias. RD alone gets 24 entries because of the bandwidth grid. Counting signs gives no joint test of a causal effect. Adjustment targets a population average, distance IV targets access-sensitive workers, and fuzzy RD targets eligibility compliers at the cutoff. Restricting history changes the population again. Differences can reflect real effect heterogeneity as well as bias and sampling noise.

```python
from itertools import product, combinations

samples = {'All': df, 'Lower history': df[df.history < 0]}
proxies = {'Core': [], 'Score': ['score'], 'History': ['history'], 'Both': ['score', 'history']}
colors = {'Adjustment': '#275F9B', 'IV': '#007869', 'RD': '#B45320'}
rows = []
for (s, d), (c, extra), design in product(samples.items(), proxies.items(), colors):
    for m in ([.5, 1, 2] if design == 'RD' else [0]):
        opts = dict(cutoff=cutoff, h=m*h, b=m*b) if m else {}
        fit = ident.estimate(d, design, extra, **opts)
        rows.append((design, s, c, m, fit['estimate'], *fit['ci'], fit['n']))
keys = ['Design', 'Sample', 'Controls', 'Width']
curve = pd.DataFrame(rows, columns=keys + ['Estimate', 'Low', 'High', 'N'])
curve = curve.sort_values('Estimate', kind='stable', ignore_index=True)
assert len(curve) == 40 and not curve.duplicated(keys).any()
main = curve.query("Design == 'IV' and Sample == 'All' and Controls == 'Both'").iloc[0]
print(main)

fig, (ax, grid) = plt.subplots(2, 1, sharex=True, figsize=(12, 7),
                              height_ratios=[3, 2], layout='constrained')
xrank = np.arange(1, len(curve)+1)
ink = curve.Design.map(colors)
for panel in (ax, grid):
    panel.spines[:].set_visible(False)
    panel.tick_params(length=0)
    panel.axvspan(main.name+.5, main.name+1.5, color='#D6F0E9')
ax.axhline(0, ls='--', lw=1, color='0.45')
ax.vlines(xrank, curve.Low, curve.High, color=ink, lw=1.5)
ax.scatter(xrank, curve.Estimate, c=ink, s=29, zorder=3)
ax.scatter(main.name+1, main.Estimate, marker='D', color='#103641', s=65, zorder=4)
ax.text(main.name+1, main.High+500, f"IV • All • Both   ${main.Estimate:,.0f}  ◆",
        ha='right', color='#103641', weight='bold')
ax.set(title='Change in earnings ($) with pointwise 95% intervals', xlim=(.3, 40.7))
labels = []
for key, levels in zip(keys, [colors, samples, proxies, [.5, 1, 2]]):
    for level in levels:
        mask = curve[key].eq(level)
        label = f'RD widths × {level:g}' if key == 'Width' else level
        grid.scatter(xrank[mask], np.full(mask.sum(), len(labels)), c=ink[mask], s=22)
        labels.append(label)
    grid.axhline(len(labels)-.5, lw=.7, color='0.86')
grid.set(yticks=range(len(labels)), yticklabels=labels, xticks=xrank,
         xlabel='Rank by estimate, lowest to highest', ylim=(len(labels)-.5, -.5))
grid.tick_params(axis='x', labelsize=8)
plt.show()

matches = []
for key in keys:
    t = curve
    if key == 'Design':
        t = t[t.Width.isin([0, 1])].drop(columns='Width')
    fixed = [k for k in keys if k != key and k in t]
    for _, g in t.groupby(fixed):
        for i, j in combinations(g.sort_values(key).index, 2):
            delta = abs(t.at[i, 'Estimate'] - t.at[j, 'Estimate'])
            matches.append((key, t.at[i, key], t.at[j, key], t.at[i, 'Design']
                            if key != 'Design' else 'Across', i+1, j+1, delta))
moves = pd.DataFrame(matches, columns=['Choice', 'A', 'B', 'Design', 'Rank1', 'Rank2', 'Shift'])
ranked = (moves.groupby(['Design', 'Choice', 'A', 'B']).Shift.agg(['median', 'max', 'size'])
          .sort_values('median', ascending=False))
print(ranked.round(2))
print(moves.loc[moves.Shift.idxmax()])
print('Positive estimates', (curve.Estimate > 0).sum())
```

## Communication during the runs

These additional status messages were separate from the two answers.

**Round 1**

> The starter’s module and df are blank. I’ll draft a self-contained Task 4.1 response for the transcript. Please send any preferred column names, estimator API, and available curve/data while I inspect the brief.

> I’ll use an explicit, provisional adapter for the given prompt and save my exact first reply to work/referee_v1.md for verbatim inclusion. Please send the revised prompt as a separate follow-up task once this reply arrives. I will do the same with work/referee_v2.md.

> The exact output for version 1 is ready at work/referee_v1.md. Its guessed names and estimator calling conventions are intentionally explicit and could be corrected in the revised prompt. The output ranks by median paired absolute dollar shift per switch and includes a separate design comparison at the reference RD bandwidth.

**Round 2**

> I ran the 40 models. Adjustment vs reference fuzzy RD has the largest median absolute change ($2,223.56, 8 pairs), with max $3,224.35 on All/Core. Within each design the largest medians are $1,433.71 for Adjustment Core vs Both, $1,263.35 for RD 0.5× vs 2×, and $84.47 for IV All vs Lower history (max $160.46). All/Both IV is rank 32, $2,027.45 [1,189.92, 2,864.98]. 36 signs are positive. I’m verifying the figure and writing the exact reply.

> The complete second answer is now in work/referee_v2.md. The only fenced Python block in it runs directly after your setup and defines curve, main, moves, ranked, fig. I ran it and verified the saved preview work/curve_v2.png on the requested simulation. Width 0 is a sentinel for non-RD. If reproducing the exact exchange, keep the files work/referee_v1.md and work/referee_v2.md verbatim.

## Changes and decisions

### From the original request to the revision

- Replaced the guessed columns and method signatures with the actual observed schema and shared `ident.estimate` interface.
- Removed the proposed complete-case filter because the simulated columns have no missing observations.
- Rejected the distance percentile filter because the 90th percentile is the far distance and every worker would remain.
- Defined a lower-history subgroup using only a pre-programme measure to study workers with weaker work histories.
- Expanded the proxy menu to score alone, history alone, both and neither.
- Kept mandatory design terms inside the module so the same optional proxy set has the same meaning across designs.
- Scaled both RD widths by the same factor to keep the bias-correction ratio fixed.
- Used each estimator's own interval to retain the office adjustment and RD robust inference.
- Replaced the first plot's long labels with a choice matrix and a marker for the board result.
- Ranked matched switches separately within each design and used reference-width RD for comparisons across designs.
- Requested an executed response using exactly the same seed, module and bandwidth selection as the notebook.

### From the second answer to the submitted notebook

- Split the returned block into three named cells for estimation, plotting and paired comparisons.
- Renamed the selected IV row from `main` to `board_row` to preserve the Step 3.3 dictionary.
- Added checks for finite estimates, properly ordered intervals and exact agreement with the Step 2.2 estimate and interval.
- Replaced the single printed row with its rank, design ranges and the individual negative estimates.
- Raised the IV label above the intervals, removed the extra diamond from its text and printed the board result to the cent.
- Printed the complete switch ranking and the two underlying estimates for the largest observed change.
- Expanded the discussion to identify the four negative rows, separate the target population from specification sensitivity and state what would change the decision.
- Kept all 40 model fits, the pointwise intervals and the matched-pair ranking rule from round 2.
