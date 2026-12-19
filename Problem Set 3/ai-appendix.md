# ECON 5200 PS3 · AI appendix

**Date** 18 December 2026  
**Model** OpenAI GPT-6 (Codex)  
**Notebook** [The Rollout That Looked Like It Worked](Econ_5200_PS3.ipynb)

## Scope and provenance

This is a worked reference. The student requested assistance with PS3, provided the starter, warm-up, Lab 11 and assignment screenshots, and asked for independent assistants to run both prompt versions. The coordinating assistant prepared the analysis and the memo, adapted Lab 11, ran the code, drafted the initial paragraph at the student's request, revised the prompts and prepared the response table and final interpretation. AI assistance therefore extends to Phases 1–3. The paragraph used in Task 4.3 is an AI example. It cannot serve as the independent original required by the brief.

Two separate assistants handled Task 4.1 and Task 4.3. Each received the first prompt as a text file, delivered its full answer in Markdown and then received a revised prompt in the same exchange. The prompts and full returned Markdown are preserved below, including the first code version and withdrawn objection. The coordination steps for transferring files are separate from the substantive prompts. The revisions and decisions are AI-assisted.

# Task 4.1 · Wild cluster bootstrap

The first prompt transcribes the assignment and inserts the six steps, with mathematical symbols represented in plain text. Its attached input was a CSV export of the unmodified Step 2.1 panel. To reproduce the input for the first answer in a disposable directory, run `panel.to_csv("panel.csv", index=False)` after Step 2.1. The notebook itself uses the existing DataFrame directly.

## Round 1 · Prompt

```text
[Prep] Act as an applied microeconometrician who has implemented
cluster-robust inference for panels with very few clusters.

[Request] Implement the wild cluster bootstrap exactly to the
specification below, for a county-year panel with treatment assigned
at the level of eight regional boards. Impose the null, apply
Rademacher weights at the cluster level, enumerate all 256 weight
vectors rather than resampling, and return the bootstrap p-value for
the treatment coefficient.
1. Fit the restricted model: your DID regression with the treatment coefficient forced to zero. Keep the restricted residuals ũᵢ and fitted values ŷᵢ.
2. Draw one Rademacher weight per board — +1 or −1, each with probability one half. One weight per board, not per observation.
3. Build a synthetic outcome y*ᵢ = ŷᵢ + w_{b(i)} ũᵢ, where b(i) is county i’s board.
4. Re-estimate the unrestricted model on y* and store the cluster-robust t-statistic on the treatment coefficient.
5. The bootstrap p-value is the share of |t*| at least as large as your actual |t|.
6. With 8 boards there are only 2⁸ = 256 distinct weight vectors, so enumerate all 256 rather than resampling. Say in a text cell why that makes the number of replications irrelevant here, and what it implies for the smallest p-value you are able to report.

[Iterate] numpy, pandas and statsmodels only. Reuse my panel's column
names. The function must accept the cluster variable as an argument.

[Mechanism Check] Explain why the weights are applied to residuals at
the CLUSTER level rather than the observation level, why imposing the
null matters, and what changes when the number of clusters drops
below roughly ten.

[Evaluate] Run it on my panel and compare the p-value against the
naive cluster-robust one. Tell me which conclusion changes.
```

## Round 1 · Original model response

The two-sided wild cluster bootstrap gives **p = 2/256 = 0.0078125**. Compared with the conventional board-clustered test using seven degrees of freedom, the decision changes at **1%**. The bootstrap rejects a zero treatment coefficient there. Both tests reject at 5%.

I used the unweighted two-way fixed-effects DID regression \(y_{it}=\alpha_i+\lambda_t+\beta D_{it}+u_{it}\), with county and calendar-year fixed effects. All 480 observations from 40 counties and eight boards enter the regression, including the never-treated board whose event time `e` is missing. I obtained \(\hat\beta=3.584713\), a board-clustered standard error of \(1.077553\), and \(t=3.326716\).

| Two-sided test of \(H_0:\beta=0\) | p-value | At 5% | At 1% |
|---|---:|---|---|
| Conventional cluster-robust, \(t_7\) reference | 0.012648 | Reject | Fail to reject |
| Restricted wild cluster bootstrap | 0.0078125 | Reject | Reject |
| Cluster-robust, normal reference | 0.000879 | Reject | Reject |

The last row covers another common meaning of “naive.” If your original output used a normal reference, the bootstrap gives a larger p-value and the decisions at 5% and 1% stay the same.

### Code cell

I used the same finite-sample corrected cluster covariance (CR1) for the observed regression and every bootstrap regression. The final column of the unrestricted design is `D`. Omitting that column imposes the null.

```python
import numpy as np
import pandas as pd
import statsmodels.api as sm

def wild_did(panel, cluster="board"):
    data = panel.dropna(subset=["y", "D", "county", "t", cluster])
    y = data["y"].to_numpy(float)
    group, labels = pd.factorize(data[cluster], sort=True)
    G = len(labels)
    if G < 2:
        raise ValueError("At least two clusters are needed.")

    fe = pd.get_dummies(data[["county", "t"]], columns=["county", "t"],
                        drop_first=True, dtype=float)
    X0 = sm.add_constant(fe.to_numpy(), has_constant="add")
    X = np.column_stack((X0, data["D"].to_numpy(float)))
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError("The regressors are collinear.")
    null = sm.OLS(y, X0).fit()
    yhat0, u0 = null.fittedvalues, null.resid

    def fit(y_new, use_t=True):
        return sm.OLS(y_new, X).fit(
            cov_type="cluster", use_t=use_t,
            cov_kwds={"groups": group, "use_correction": True,
                      "df_correction": True})

    actual = fit(y)
    t_obs = actual.tvalues[-1]
    t_star = np.empty(2**G)
    for mask in range(2**G):
        w = np.array([1 if mask & (1 << j) else -1 for j in range(G)])
        y_star = yhat0 + w[group] * u0
        t_star[mask] = fit(y_star).tvalues[-1]

    if not (np.isfinite(t_obs) and np.isfinite(t_star).all()):
        raise ValueError("A t-statistic is undefined.")
    np.testing.assert_allclose(t_star, -t_star[::-1], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(t_star[-1], t_obs, rtol=1e-10, atol=1e-10)
    a, b = np.abs(t_star), abs(t_obs)
    tied = np.isclose(a, b, rtol=1e-10, atol=1e-12)
    tail = (a >= b) | tied
    return {"N": len(y), "G": G, "beta_D": actual.params[-1],
            "se": actual.bse[-1], "t": t_obs,
            "p_cluster_t": actual.pvalues[-1],
            "p_cluster_normal": fit(y, use_t=False).pvalues[-1],
            "vectors": len(t_star), "ties": int(tied.sum()),
            "tail": int(tail.sum()), "p_wild": tail.mean(),
            "t_star": t_star}

panel = pd.read_csv("panel.csv")
out = wild_did(panel, cluster="board")
for name, value in out.items():
    if name != "t_star":
        print(f"{name} = {value}")
```

### Text cell — enumeration and the smallest p-value

Each board has two possible signs. All \(2^8=256\) equally probable vectors are included exactly once, so a replication count or seed would have no effect. Each vector has mass \(1/256\), but reversing every sign reverses the treatment coefficient and leaves its standard error unchanged. Thus each absolute t-statistic occurs in pairs. The all-positive vector reproduces the observed outcome, and the all-negative vector gives the opposite t-statistic. Both count under the inclusive tail rule. The smallest possible two-sided p-value is therefore **2/256 = 1/128**, attained here. The other 254 vectors all gave \(|t^*|\le 2.790146\). The numerical tolerance keeps roundoff from discarding a tie.

### Why this procedure matters

- **Board-level signs.** Counties on a board share treatment timing and can experience common shocks across counties and years. A single sign preserves every within-board residual product because \(w_b^2=1\). Independent observation-level signs would make those cross-products average to zero, removing the dependence the standard error needs to capture.
- **Imposing the null.** Generating outcomes from the restricted fit centers the bootstrap experiment on a zero treatment coefficient. Generating them around the unrestricted fitted values would carry the estimated effect into the simulated outcomes and miscenter the requested test against zero.
- **Eight clusters.** The independent units for inference are the boards. Below roughly ten clusters, a rule of thumb rather than a cutoff, conventional cluster standard errors can be biased downward and reference distributions can give poor rejection rates. Here only one board never adopts. Enumeration eliminates Monte Carlo error, but the bootstrap can still be poorly calibrated with very few independent comparisons. The result concerns the static DID coefficient. With staggered adoption and varying treatment effects, that coefficient need not equal the average effect on treated counties.

## Revision log

- Specified the live DataFrame, required columns, function signature, type hints and return fields for the toolkit.
- Replaced silent row removal with validation for required fields, keeping missing event times on never-treated units.
- Limited the enumeration to the eight assignment clusters and requested checks for invalid assignment, rank and statistics.
- Requested one shared design projection for all outcomes to avoid repeating the same matrix factorisation.
- Specified a separate CR1 standard error for each synthetic outcome and a Student reference with seven degrees of freedom for the conventional test.
- Requested the sign matrix, cluster order, extreme count and t statistics for independent checks.
- Asked for an all-pattern numerical comparison, tie handling, sign symmetry and an explicit distinction between the coefficient and the clean ATT.

## Round 2 · Prompt

```text
[Prep] Continue as an applied microeconometrician reviewing the same eight-board rollout.

[Request] Revise wild_did for the existing 480-row DataFrame panel. Use wild_cluster_bootstrap(df: pd.DataFrame, cluster: str = "board") -> dict with a docstring, compatible with the toolkit. Use y ~ D + C(county) + C(t) and keep the original six steps. No CSV reading inside the function. Keep all rows, including the never-treated board with e missing. Reject missing required data instead of silently dropping it and require exactly eight clusters.

[Iterate] Use only NumPy, pandas and statsmodels. Use a common unrestricted OLS design for a matrix of all 256 synthetic outcomes, with fresh residuals and board CR1 standard errors for every column. Compare with the two-sided board CR1 t(7) p-value. Return t, p_cluster, p_wild, n_extreme, signs (256 by 8, all negative first), t_star and labels (in the sign columns' order). Protect inclusive ties against roundoff. Check for a singular design, undefined statistics and incorrect levels of treatment assignment.

[Mechanism Check] Explain how one sign per board, sign symmetry, null imposition and the two all-equal vectors affect the result. Distinguish exhaustive enumeration from exact test size.

[Evaluate] Run this on the same panel.csv. Verify all 256 sorted absolute t statistics against version 1. Report both p-values and the conclusion at 5%. Distinguish a test of the agency's TWFE coefficient from uncertainty about the clean ATT. Give the complete replacement function in one Python block.
```

## Round 2 · Original model response

**Both tests reject a zero TWFE treatment coefficient at 5%.** I ran `wild_cluster_bootstrap(panel)` on all 480 rows of `panel.csv`, including the 60 observations with missing event time on the never-treated board. The observed board-clustered statistic was \(t=3.326716\).

| Two-sided test | p-value | Decision at 5% |
|---|---:|---|
| Board CR1 with \(t_7\) reference | 0.01264791 | Reject |
| Restricted wild cluster bootstrap | 0.00781250 | Reject |

I sorted the 256 absolute bootstrap t-statistics from each version and compared them element by element. The largest absolute difference was \(4.35\times10^{-14}\). Both versions counted exactly two extreme vectors. The new function returns a \(256\times8\) sign matrix with columns ordered by board labels 1 through 8.

### Replacement function

```python
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

def wild_cluster_bootstrap(df: pd.DataFrame, cluster: str = "board") -> dict:
    """Test H0: beta_D = 0 in a county/year FE regression with eight boards.

    All rows are used. D must be binary and common to a board in each year.
    Return two-sided CR1 t(7) and restricted wild p-values, the observed t,
    the inclusive tail count, and all t_star draws with signs and labels.
    """
    cols = list(dict.fromkeys(["y", "D", "county", "t", cluster]))
    if not df.columns.is_unique or not set(cols).issubset(df.columns):
        raise ValueError(f"Expected unambiguous columns {cols}.")
    d = df[cols].copy()
    if d.isna().any().any():
        raise ValueError("Missing outcome, treatment, fixed effect or cluster.")
    for col in ["y", "D"]:
        d[col] = pd.to_numeric(d[col], errors="raise").astype(float)
    if not np.isfinite(d[["y", "D"]].to_numpy()).all():
        raise ValueError("y and D must be finite.")
    g, labels = pd.factorize(d[cluster], sort=True)
    G = len(labels)
    if G != 8:
        raise ValueError("Exactly eight clusters are required.")
    if cluster != "board" and "board" in df:
        pairs = df[["board", cluster]].drop_duplicates()
        if pairs["board"].isna().any() or len(pairs) != G or pairs["board"].nunique() != G:
            raise ValueError("The supplied clusters must match the board partition.")
    if d.duplicated(["county", "t"]).any():
        raise ValueError("Duplicate county-year.")
    if d.groupby("county", observed=True)[cluster].nunique().gt(1).any():
        raise ValueError("Each county must belong to a single board.")
    if not d.D.isin([0, 1]).all() or (
        d.groupby([cluster, "t"], observed=True).D.nunique().gt(1).any()
    ):
        raise ValueError("D must be binary and constant within board-year.")

    model = smf.ols("y ~ D + C(county) + C(t)", data=d, missing="raise")
    X = model.exog
    n, k = X.shape
    if n <= k or np.linalg.matrix_rank(X) < k:
        raise ValueError("Singular design or no residual degrees of freedom.")
    j = model.exog_names.index("D")
    null = smf.ols("y ~ C(county) + C(t)", data=d, missing="raise").fit()
    actual = model.fit(cov_type="cluster", use_t=True, cov_kwds={
        "groups": g, "use_correction": True, "df_correction": True
    })

    # Each row is one distinct vector, each column corresponds to labels[b].
    bits = (np.arange(2**G)[:, None] >> np.arange(G)) & 1
    signs = 2 * bits - 1
    y0 = np.asarray(null.fittedvalues)[:, None]
    u0 = np.asarray(null.resid)[:, None]
    Y = y0 + u0 * signs[:, g].T

    # One OLS projection for all 256 columns. Each has its own residuals.
    P = model.pinv_wexog
    B = P @ Y
    U = Y - X @ B
    # Row j of P is the linear map from outcomes to the D coefficient.
    H = (g[:, None] == np.arange(G)).astype(float)
    scores = H.T @ (P[j, :, None] * U)
    cr1 = (G / (G - 1)) * ((n - 1) / (n - k))
    se = np.sqrt(cr1 * np.sum(scores**2, axis=0))

    # Reject zero standard errors, including numerical noise from perfect fits.
    all_se = np.r_[actual.bse["D"], se]
    scales = np.linalg.norm(np.column_stack((model.endog, Y)), axis=0)
    floor = 100 * np.finfo(float).eps * np.linalg.norm(P[j]) * scales
    if not np.isfinite(all_se).all() or np.any(all_se <= floor):
        raise ValueError("Undefined or numerically zero cluster standard error.")
    t = float(actual.tvalues["D"])
    p_cluster = float(actual.pvalues["D"])
    t_star = B[j] / se
    if not np.isfinite(np.r_[t, p_cluster, t_star]).all():
        raise ValueError("Undefined test statistic or p-value.")
    np.testing.assert_allclose(t_star, -t_star[::-1], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(t_star[[0, -1]], [-t, t], rtol=1e-10, atol=1e-10)
    a = np.abs(t_star)
    ties = np.isclose(a, abs(t), rtol=1e-10, atol=1e-10)
    n_extreme = int(np.count_nonzero((a >= abs(t)) | ties))
    return dict(t=t, p_cluster=p_cluster, p_wild=n_extreme / len(signs),
                n_extreme=n_extreme, signs=signs, t_star=t_star,
                labels=np.asarray(labels))
```

### How the calculation works

The restricted fit removes `D`, so the bootstrap outcomes are centered on the null of a zero treatment coefficient. Each board receives one common sign across all its counties and years. That preserves every within-board residual product and allows for shared shocks and serial dependence. Applying independent signs to observations would erase those cross-products on average.

With the common design \(X\), the OLS map is \(P=(X'X)^{-1}X'\). For each synthetic outcome, the code computes new unrestricted residuals and sums \(P_{ji}u_i^*\) within each board, where \(j\) indexes `D`. Summing the eight squared board contributions and multiplying by \((8/7)(479/428)\) gives that column’s CR1 variance for the treatment coefficient.

Reversing all signs negates the treatment estimate and preserves its standard error. The all-positive vector reproduces the observed data, and the all-negative vector gives the opposite t-statistic. Both qualify as ties. No other vector was as extreme, so **2/256 is also the smallest attainable two-sided p-value**. Enumeration removes Monte Carlo variability. It does not guarantee exact test size with eight boards, particularly with just one never-treated board.

The test addresses the agency’s static two-way fixed-effects coefficient. With staggered adoption and effects that vary over time, TWFE can use already-treated boards as controls. A confidence interval or test for the clean ATT requires estimating that ATT using eligible comparison boards and quantifying uncertainty for that estimator.

## Decisions and changes to the outputs

- Retained the first implementation as an independent benchmark. Its CSV read and results loop do not appear in the notebook.
- Used the revised function body directly in `src/did_toolkit.py`. Its three imports are shared with the rest of the module.
- Kept the notebook’s own inference wrapper for the iid, county and board comparison, and separately displayed the large-sample normal reference.
- Added direct statsmodels refits for mixed signs, checks of both uniform patterns, pair symmetry, label mapping and the observed statistic.
- Kept the two-sided inclusive tail with numerical tolerance. All 256 results agree with the direct version to numerical precision.
- Used 5% as the stated decision rule. The first reply’s 1% sensitivity remains in this transcript.
- Wrote the memo and economic interpretation separately, keeping the bootstrap test apart from the simulation-based interval for the corrected ATT.

# Task 4.3 · Hostile read

The paragraph inserted below is the original AI-assisted example preserved in Steps 3.2 and 4.3. The reviewer saw the same paragraph in both rounds. The second prompt added context before any changes were made to the paragraph.

## Round 1 · Prompt

```text
[Prep] Act as the state agency's lead econometrician. You believe the
programme works and you are reading an external review that says your
TWFE estimate is uninformative.

[Request] Here is the reviewer's paragraph on parallel trends and
identification: The outcome gaps three and two years before adoption changed by 0.178 and 0.011 points relative to the last untreated year. Both estimates are close to zero. The earlier estimates are more negative, and the data leave room for differences in trends. These comparisons cannot show how participating counties would have fared after adoption without training. Interpreting the new estimate as a programme effect requires their outcomes without training to have changed like those of counties still untreated, with no response to the programme before it began. Give the three strongest
objections you would raise in a written response.

[Evaluate] Rank them by how much damage each does to the reviewer's
conclusion.
```

## Round 1 · Original model response

1. **Most damaging — You haven’t shown why our TWFE estimate is uninformative.** You describe the assumptions behind your new estimate. Which comparisons drive our original coefficient? If our regression uses already-treated counties as controls, show how much weight those comparisons carry and how changes in the training effect over time could distort the result. Under parallel trends and no anticipation, a common, constant effect would make those comparisons valid. Your paragraph gives us no basis for judging how much this issue matters here.

2. **Substantial — The missing counterfactual is a reason for caution, but it cannot settle the dispute.** We agree that pre-adoption data cannot prove what would have happened after adoption. That limitation applies equally to your replacement estimate. What evidence suggests that participating counties were already on a different path or that they responded before training began? For example, did the agency prioritise counties facing an impending downturn? That would give us a concrete reason to doubt the comparison.

3. **More limited — Your description of the pre-adoption evidence is hard to check.** Both figures you report are positive. If “more negative” refers to years before year −3, show those estimates and their uncertainty. The two figures you do give imply that the gap fell by 0.167 points from year −3 to year −2. How precisely is that change estimated, and how large is it relative to the effect you’re evaluating? Those answers would help us judge whether the pre-adoption pattern warrants concern.

## Revision log

- Kept the original example verbatim so the second response addresses the same claim.
- Supplied the decomposition and the effect-only coefficient to distinguish the TWFE problem from parallel trends.
- Supplied the corrected estimate, simulation benchmark and dependence on the sole never-treated board.
- Added all leads, contributing county counts, omitted baseline and model-based uncertainty.
- Requested ranked, actionable objections, an explicit reassessment of the first concern, and criticism without rewriting.

## Round 2 · Prompt

```text
[Prep] Remain the agency's lead econometrician. Reassess the same original paragraph in light of the rest of this review.

[Request] Here is the original paragraph again.
The outcome gaps three and two years before adoption changed by 0.178 and 0.011 points relative to the last untreated year. Both estimates are close to zero. The earlier estimates are more negative, and the data leave room for differences in trends. These comparisons cannot show how participating counties would have fared after adoption without training. Interpreting the new estimate as a programme effect requires their outcomes without training to have changed like those of counties still untreated, with no response to the programme before it began.

[Iterate] In Step 2.2, already-treated controls receive 38.24% of comparison weight. The effect-only TWFE is 3.634, below the minimum gain of 4.00. In Step 3.1 the clean average is 5.792 and the true simulation mean is 5.762. After 2018 adoption, the sole never-treated board supplies all controls. In Step 3.2 the leads for years −6 to −2 are −0.712, −0.408, −0.258, 0.178 and 0.011. All pointwise 95% intervals include zero under the simulated shock model. The contributing treated county counts are 15, 20, 25, 35 and 35. The baseline is −1.

[Mechanism Check] Distinguish threats to the clean estimate from criticisms of TWFE weighting. Do not assume a failed pre-trend test, invented rollout history or evidence from an actual programme.

[Evaluate] Give and rank the three strongest remaining objections, each with a concrete diagnostic or record that would address it. Say if your first-round concern about missing decomposition evidence still applies. Critique only. Do not draft a replacement paragraph.
```

## Round 2 · Original model response

**I withdraw my objection about missing decomposition evidence.** Step 2.2 shows that comparisons using already-treated controls account for 38.24% of the weight. The decisive result is that the effect-only TWFE coefficient of 3.634 falls below the smallest simulated gain of 4.00. It cannot be a weighted average of those gains with nonnegative weights summing to one. That establishes a problem with interpreting TWFE as an average gain in this simulation. It tells us little about the validity of the clean comparisons.

My remaining objections, in order of importance, are as follows.

1. **The paragraph obscures how heavily the clean estimate relies on one board.** After the 2018 adoption, a shock specific to the sole never-treated board could look like a training effect across every comparison using that board. The 0.030-point difference between the clean estimate and the simulation mean is reassuring in aggregate, but errors can cancel. I would ask for a table showing each post-adoption comparison’s weight and the difference in simulated *untreated* outcome changes between its treated and control counties. Report the weighted contribution to error from comparisons relying solely on that board.

2. **The apparent change in the leads may reflect which counties contribute.** The estimate at year −6 covers 15 treated counties, compared with 35 at year −2. We cannot read the movement from −0.712 to 0.011 as the path of a fixed group. Recalculate all five leads on the intersection of counties observed at every lead and at year −1, holding cohort weights fixed and using the same eligible controls within each cohort throughout. Compare that series with the original.

3. **The review gives no measure of what the leads can rule out.** Every pointwise 95% interval includes zero. That leaves open whether the estimates are precise enough to exclude a trend difference large enough to change the programme assessment. Specify a consequential bias in points, then use repeated draws from the stated shock model to measure how often a joint test of the leads would detect a differential trend capable of producing that bias over the actual post-adoption windows. Treat the trend as a sensitivity scenario. Its presence has not been established.

## Decisions and changes to the outputs

- Preserved the first-round objection about missing decomposition evidence and its subsequent withdrawal. Step 2.2 already contains the numerical demonstration.
- Kept the caution that both estimators require a counterfactual and identified specific rollout and labour-market records that a real review would need.
- Addressed the first-round question about the nearest two leads by computing their difference and its standard error from their joint weights.
- Accepted the single-control-board concern and added a cell-level breakdown of weights, untreated gaps and their contributions to the aggregate error.
- Accepted the composition concern and repeated all leads on the single cohort observed at every horizon with fixed controls.
- Accepted the power concern. Replaced repeated random draws with the analytic noncentral chi-square power calculation under the planted Gaussian model.
- Added both versions of the paragraph and a three-row table of decisions in Task 4.3. The comments on the sole comparison board and diagnostic power now appear in the final paragraph.
- Retained the original reviewers’ text without rewriting it. The notebook distinguishes the example from independent student work.
