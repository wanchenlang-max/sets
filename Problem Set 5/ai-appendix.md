# ECON 5200 · AI appendix

**Wanchen Lang · Problem Set 5 · 18 December 2026**

## Scope of assistance

The saved Phase 4 exchange below predates the completed cohort. Both original prompts and both responses are reproduced verbatim from the earlier appendix, including the unused first implementation, provisional statements and superseded instructions. The two rounds belong to that earlier exchange. They were not repeated for this integration.

The later request was “帮我完成这个作业” (“Please help me complete this assignment”), accompanied by the starter, the warm-up and the assignment screenshots. ChatGPT (Codex, GPT-6) assisted with the simulation, model comparison, software, tests, causal analysis, uplift evaluation, memo and assembly of the files. The [integration record](#integration-record) identifies how the final notebook differs from the earlier replies. The completed implementation and computed outputs are in [the notebook](Econ_5200_PS5.ipynb).

## Original exchange context

**Model** · OpenAI ChatGPT (Codex, GPT-6)  
**Date** · 18 December 2026  
**Scope** · Phase 4 only. Both replies are preserved below, including superseded code.

The first prompt was supplied as an image of the assignment in the user’s opening message, “帮我完成这个作业”. Its text is transcribed below with the displayed line breaks. The user clarified “还没有，先做可接入数据的第 4 阶段”. The starter contained no completed analysis. The first reply was delivered as a Markdown file. After that reply the user selected the second prompt in the chat. The second reply is provided directly as Markdown below and copied into the starter’s Phase 4 and final reporting cells. No cohort results had been supplied at the time of this exchange.

## Round 1

**User · P.R.I.M.E. prompt from the assignment**

```text
[Prep] Act as a data scientist who has deployed uplift models for
retention targeting and has seen them fail.

[Request] I have a churn model and simulated data where the true
response to a discount is heterogeneous and uncorrelated with churn
risk, and the discount was given at random to half the customers.
Implement a two-model uplift estimator (a T-learner) -- separate
models for treated and control, differenced -- and a single-model
S-learner alternative -- one model with the discount as a feature,
scored with it switched on and off -- then produce a Qini curve
comparing both against targeting by predicted churn risk.

[Iterate] scikit-learn and numpy. Reuse my feature matrix and my
recorded true uplift so I can score the estimators against truth.

[Mechanism Check] Explain what data an uplift model REQUIRES that a
churn model does not, and why fitting one on purely observational
data does not solve the identification problem I described.

[Evaluate] On my data, how much better is uplift targeting than risk
targeting, and do the two estimators recover the true
heterogeneity or just noise?
```

**Assistant · full first reply**

I would rank customers by the predicted **reduction in churn**. If churn is coded as one, subtract the probability with the offer from the probability without it. A positive result favors the offer.

The starter has no fitted model or customer rows yet. This first version expects dense numeric feature matrices prepared from training data, binary churn labels, randomized discount indicators, held-out risk scores and recorded reductions in churn probability. Keep the same row order for every test input. Exclude treatment, outcomes and simulated truth from the feature matrices.

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

def compare_uplift(X_train, X_test, y_train, d_train, y_test, d_test,
                   risk_test, true_uplift_test):
    x, z = np.asarray(X_train, float), np.asarray(X_test, float)
    y, d, yt, dt, risk, truth = [
        np.asarray(v, float).ravel() for v in
        (y_train, d_train, y_test, d_test, risk_test, true_uplift_test)
    ]
    assert len(x) == len(d) == len(y)
    assert len(z) == len(dt) == len(yt) == len(risk) == len(truth)
    assert set(np.unique(d)) == set(np.unique(dt)) == {0, 1}
    assert all(set(np.unique(y[d == a])) == {0, 1} for a in (0, 1))

    def forest():
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=40,
                                      max_features=1.0, random_state=42, n_jobs=-1)

    t = [forest().fit(x[d == a], y[d == a]) for a in (0, 1)]
    s = forest().fit(np.column_stack([x, d]), y)
    def score_s(a):
        return s.predict_proba(np.column_stack([z, np.full(len(z), a)]))[:, 1]

    scores = {"Risk": risk,
              "T": t[0].predict_proba(z)[:, 1] - t[1].predict_proba(z)[:, 1],
              "S": score_s(0) - score_s(1)}
    # The trial assigned each customer to the offer with probability one half.
    observed_gain = 2 * ((1 - dt) * yt - dt * yt)
    share = np.linspace(0, 1, len(z) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    k = max(1, round(0.1 * len(z)))
    saves = {}
    for name, score in scores.items():
        order = np.argsort(-score, kind="stable")
        for ax, gain in zip(axes, (observed_gain, truth)):
            ax.plot(share, np.r_[0, np.cumsum(gain[order])], label=name)
        saves[name] = truth[order[:k]].sum()
        if name != "Risk":
            rmse = np.sqrt(np.mean((score - truth)**2))
            corr = (np.corrcoef(score, truth)[0, 1]
                    if score.std() > 1e-12 and truth.std() > 1e-12 else np.nan)
            print(name, "correlation with truth", corr, "RMSE", rmse)
    for ax, gain, title in zip(axes, (observed_gain, truth),
                               ("Randomized test outcomes", "Recorded truth")):
        ax.plot(share, share * gain.sum(), "--", color="grey", label="Random")
        ax.set(xlabel="Share targeted", ylabel="Cumulative saves", title=title)
        ax.legend()
    fig.tight_layout()
    plt.show()
    print("Constant truth-mean RMSE benchmark", truth.std())
    print("Expected saves in the top tenth", saves)
    print("Extra saves over risk", {m: saves[m] - saves["Risk"] for m in ("T", "S")})
    return scores
```

The left plot uses an inverse-probability-weighted Qini curve. A control churn contributes positively and a treated churn contributes negatively. The right plot sums the known effects in the same order. Its separation from the random line shows how much response the ranking concentrates early. At equal offer counts, compare expected saves directly. Multiply the difference by the value of a saved customer if every offer costs the same.

The trial must record who was offered a discount, including people who declined, and outcomes over a common follow-up period in both arms. Use pre-offer features. Random assignment gives comparable groups in expectation. With discretionary offers, staff may know who has already asked to cancel. If that information is missing, the fitted difference can reflect selection. Learning effects from observational records would require credible conditional exchangeability, overlap, consistent treatment and no interference.

I cannot give a numerical improvement from a blank starter. Check whether the ranking tracks truth, whether it beats random targeting and whether its effect estimates improve on a constant. A ranking can help even when the predicted magnitudes are poor. With weak evidence, report uncertainty and test the policy on a new randomized sample.

## Round 2

**User · revised prompt**

```text
Revise Task 4.1 for X_train, X_test, y_train, y_test, d_train, d_test, risk_test and true_uplift_test. Check alignment and compare Qini, equal-budget saves and uncertainty. Generate the memo and trace its numbers.
```

**Assistant · full second reply**

### Task 4.1: Uplift, properly

**Use the same customers throughout.** Start with the split used to score the churn model. The training inputs are pre-offer features, observed churn and randomized offer assignment. The test inputs add the frozen risk score and the simulation’s true reduction in churn probability. No simulated effect enters fitting or model selection.

| Object | Required content |
| --- | --- |
| `X_train`, `X_test` | The same pre-offer columns, in the same order. Exclude customer identifiers, assignment, outcomes, scores, potential outcomes and simulation truth. |
| `y_train`, `y_test` | Observed churn, coded 1 for cancelled and 0 for retained. |
| `d_train`, `d_test` | Randomized offer assignment, coded 1 for the offer and 0 for control. Use assignment even if a customer ignored the offer. |
| `risk_test` | Held-out predicted churn probabilities from the frozen risk model. |
| `true_uplift_test` | Recorded no-offer churn probability minus offer churn probability for each test customer. Log-odds coefficients and realized outcomes have different meanings. |

**Before running.** Match the names in 4.1A to existing objects. Preserve customer IDs as the index for both feature tables and Series wherever possible. If an array lacks IDs, verify its order against the original split. The name check catches common forbidden columns only. Check any renamed columns yourself.

**Audit trail.** Link the parameters actually planted in your simulation in `p4_sources`. Replace the example seed if you changed Setup. Include the simulation size, assignment rule, feature distributions, coefficients, missingness and any additional seeds in the relevant entries. If a parameter has a different source, update its cell label. The two optional business inputs are a value per additional renewal and the top-decile lift already measured in Step 2.1.

```python
# 4.1A | Connect the original split here. Change only the right-hand names.
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats, sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from matplotlib.ticker import PercentFormatter
from IPython.display import display, Markdown

p4_inputs = {
    "X_train": globals().get("X_train"),
    "X_test": globals().get("X_test"),
    "y_train": globals().get("y_train"),
    "y_test": globals().get("y_test"),
    "d_train": globals().get("d_train"),
    "d_test": globals().get("d_test"),
    "risk_test": globals().get("risk_test"),
    "true_uplift_test": globals().get("true_uplift_test"),
}
# Use objects from your own earlier cells. Edit the labels and sources as needed.
# Add every other planted parameter, including separate seeds, to this dictionary.
p4_sources = {
    "Random generator seed": ("Setup", 42),
    "Segment structure / shares": ("Step 1.1", globals().get("SEGMENT_SHARES")),
    "Base churn rates by segment": ("Step 1.1", globals().get("BASE_RATES")),
    "True responses by segment": ("Step 1.1", globals().get("TRUE_RESPONSES")),
    "Other simulation parameters": ("Step 1.1", globals().get("SIM_PARAMS")),
    "Discount cost per offer": ("Step 2.1", globals().get("DISCOUNT_COST")),
}
# Optional. These affect the dollar table and the wording of the memo only.
p4_customer_value = globals().get("CUSTOMER_VALUE")
p4_risk_lift = globals().get("TOP_DECILE_LIFT")
p4_depths = (0.10, 0.20, 0.30, 0.50)
p4_seed = 42
p4_reset_index = False  # True only if you verified distinct customers after resetting IDs.
p4_missing = [k for k, v in p4_inputs.items() if v is None]
p4_result, p4_trace, p4_evidence = None, {}, ""
print("Waiting for " + ", ".join(p4_missing) if p4_missing else "All eight inputs are present.")
```

**Why the models need a trial.** Both learners estimate the reduction in churn from offering the discount. The T-learner fits separate forests in the two arms. The S-learner fits one forest and scores each test customer twice, toggling only the offer flag. Trees allow the effect to vary with behaviour. A weak offer signal can disappear from the S-learner’s splits, and differencing two noisy fits can make the T-learner unstable.

A churn model can learn from features and cancellation labels. An uplift model also needs an assignment indicator, comparable offered and unoffered customers, and outcomes over the same period. Random assignment gives both arms a chance to occur within each segment and makes their potential outcomes comparable in expectation. Consistent offers, complete follow-up and no spillovers matter. If staff selectively offer discounts after private cancellation requests, an observational comparison can confound urgency with response. Flexible models alone cannot justify the assumption that all such differences were measured.

**Reading the curves.** Rank by predicted reduction, largest first. For each prefix of the held-out list, the trial curve sums the inverse-probability weighted contribution

$$
G(k)=\sum_{i\in\mathrm{top}(k)}
\left[\frac{(1-D_i)Y_i}{1-e}-\frac{D_iY_i}{e}\right],\qquad e=0.5.
$$

A positive value estimates avoided cancellations. The trial curve can be noisy. The simulation curve sums the recorded probability reductions over exactly the same customers. Its oracle ranks by truth solely as an upper bound. Each random line gives the expected gain for a random ordering. The reported Qini area integrates the vertical difference from that line over audience share. Ties retain input order, so keep the original randomized row order.

**Decision criteria.** The first depth is the prespecified comparison. All rules get the same number of offers at each depth. The table assumes a fixed cost per offer and, when supplied, a common value per save. The risk score is a ranking benchmark. Its units differ from an effect, so it has no effect RMSE. The test mean of the true effects is the best constant for squared error and is used only as a diagnostic.

Paired percentile intervals resample test customers and rerank all rules on each shared draw. They describe uncertainty about the ranking on similar customers with the fitted models held fixed. They exclude retraining uncertainty, concern recorded truth rather than field outcomes, and are pointwise. An interval covering zero leaves the evidence inconclusive. A positive average area can coexist with weak performance at a particular budget.

```python
# 4.1B | Validate customer alignment, then fit only on observed training outcomes
def p4_frame(obj):
    if isinstance(obj, pd.DataFrame):
        if not obj.columns.is_unique or not obj.index.is_unique or obj.index.to_frame(index=False).isna().any().any():
            raise ValueError("Use unique, nonmissing customer IDs and unique feature names.")
        return obj.copy()
    if sparse.issparse(obj):
        obj = obj.toarray()
    if np.ndim(obj) != 2:
        raise ValueError("Each feature matrix must be two-dimensional.")
    return pd.DataFrame(obj)

def p4_vector(obj, frame, name, indexed):
    if indexed and isinstance(obj, (pd.Series, pd.DataFrame)):
        ids = obj.index
        if not ids.is_unique or len(ids) != len(frame) or not frame.index.isin(ids).all():
            raise ValueError(f"{name} and its feature rows have different customer IDs.")
        if not ids.equals(frame.index):
            print("Reordered by customer ID:", name)
            obj = obj.reindex(frame.index)
    else:
        print("Position only, verify the original row order:", name)
    a = np.asarray(obj, dtype=float)
    if a.ndim == 2 and a.shape[1] == 1:
        a = a[:, 0]
    if a.shape != (len(frame),) or not np.isfinite(a).all():
        raise ValueError(f"{name} must have one finite number per row.")
    return a

def p4_check(X_train, X_test, y_train, y_test, d_train, d_test, risk_test, true_uplift_test):
    indexed = isinstance(X_train, pd.DataFrame)
    if indexed != isinstance(X_test, pd.DataFrame):
        raise ValueError("Use the same feature format for both splits.")
    x, z = p4_frame(X_train), p4_frame(X_test)
    if not x.columns.equals(z.columns) or x.shape[1] == 0:
        raise ValueError("Use the same features in the same order.")
    if indexed and not x.index.intersection(z.index).empty:
        if not p4_reset_index:
            raise ValueError("Overlapping IDs. Check the original split before allowing reset indices.")
        print("Reset indices allowed. Disjoint customer identities require external verification.")
    if not indexed:
        print("Array inputs have no IDs. Split membership cannot be verified here.")
    forbidden = {"churn", "discount", "treated", "treatment", "true_uplift", "effect",
                 "risk_test", "p0", "p1", "y0", "y1", "customer_id", "true_uplift_test",
                 "p_no_discount", "p_discount", "y_train", "d_train", "d_test", "y_test"}
    bad = {str(c).lower() for c in x.columns} & forbidden
    if bad:
        raise ValueError(f"Remove treatment, outcome, ID or simulation-only columns: {bad}")
    y, d = [p4_vector(a, x, n, indexed) for a, n in
            [(y_train, "y_train"), (d_train, "d_train")]]
    yt, dt, risk, truth = [p4_vector(a, z, n, indexed) for a, n in
                           [(y_test, "y_test"), (d_test, "d_test"),
                            (risk_test, "risk_test"), (true_uplift_test, "true_uplift_test")]]
    if len(z) < 10 or not np.isin(yt, (0, 1)).all():
        raise ValueError("Need at least ten test rows and binary churn labels.")
    if any(set(np.unique(a)) != {0, 1} for a in (dt, d, y[d == 0], y[d == 1])):
        raise ValueError("Need both arms in both splits and both churn outcomes per training arm.")
    if np.any((risk < 0) | (risk > 1)) or np.any(np.abs(truth) > 1):
        raise ValueError("Check churn probabilities and the scale of the recorded effects.")
    print(f"Train / test rows: {len(x):,} / {len(z):,}. Offer shares: {d.mean():.2%} / {dt.mean():.2%}.")
    return x, z, y, d, yt, dt, risk, truth

def p4_encode(x, z):
    # Learn medians and category levels only from the rows used by this learner.
    num = list(x.select_dtypes(include="number").columns)
    cat = [c for c in x if c not in num]
    a, b = [], []
    if num:
        med = x[num].astype(float).median().fillna(0.)
        for dest, frame in ((a, x), (b, z)):
            dest.append(frame[num].astype(float).fillna(med).to_numpy())
    if cat:
        def labels(frame):
            return frame[cat].astype("string").fillna("<missing>").to_numpy(dtype=str)
        enc = OneHotEncoder(handle_unknown="ignore")
        a.append(enc.fit_transform(labels(x)).toarray())
        b.append(enc.transform(labels(z)).toarray())
    return np.column_stack(a), np.column_stack(b)

def p4_fit(x, z, y, d, seed):
    def forest():
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=40,
                                      max_features=1.0, random_state=seed, n_jobs=2)
    t_pred = []
    for arm in (0, 1):
        use = d == arm
        a, b = p4_encode(x.iloc[use], z)
        f = forest().fit(a, y[use])
        t_pred.append(f.predict_proba(b)[:, 1])
    a, b = p4_encode(x, z)
    f = forest().fit(np.column_stack([a, d]), y)
    def under(arm):
        return f.predict_proba(np.column_stack([b, np.full(len(b), arm)]))[:, 1]
    return {"T": t_pred[0] - t_pred[1], "S": under(0) - under(1)}
```

```python
# 4.1C | Qini curves and equal budgets
def p4_order(score):
    return np.argsort(-score, kind="stable")

def p4_curve(score, effect):
    return np.r_[0., np.cumsum(effect[p4_order(score)])]

def p4_area(score, effect):
    g = p4_curve(score, effect)
    # Trapezoidal area over audience share, above the straight random line.
    return (g[:-1] + g[1:]).mean() / 2 - g[-1] / 2

def p4_compare(scores, truth, y, d, depths, cost=None, value=None):
    n = len(y)
    q = np.arange(n + 1) / n
    # Known design probability, independent of the realized test-arm counts.
    ipw = (1 - d) * y / 0.5 - d * y / 0.5
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    fig.suptitle("Qini curves for retention offers", fontsize=15, fontweight="bold")
    colors = {"Risk": "#54627A", "T": "#006E69", "S": "#B44A17"}
    for ax, effect, title in zip(axes, (ipw, truth),
                                 ("Randomized holdout", "Recorded simulation effects")):
        for name, score in scores.items():
            gain = p4_curve(score, effect)
            assert np.isclose(gain[-1], effect.sum(), atol=1e-8)
            ax.plot(q, gain, color=colors[name], lw=1.9, label=name,
                    linestyle="--" if name == "S" else "-")
        ax.plot(q, q * effect.sum(), "--", color="#777777", label="Random")
        if ax is axes[1]:
            ax.plot(q, p4_curve(truth, truth), ":", color="#673978", lw=2,
                    label="Oracle")
        ax.set(title=title, xlabel="Share offered a discount",
               ylabel="Cumulative incremental saves", xlim=(0, 1))
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.grid(axis="y", alpha=.17)
        ax.spines[["right", "top"]].set_visible(False)
        ax.legend(frameon=False, loc="best")
    plt.show()
    plt.close(fig)

    rows, metrics = [], []
    for name, score in scores.items():
        row = {"Rule": name, "Trial area": p4_area(score, ipw),
               "Truth area": p4_area(score, truth)}
        varies = np.ptp(score) > 1e-12 and np.ptp(truth) > 1e-12
        row["Rank corr."] = stats.spearmanr(score, truth)[0] if varies else np.nan
        if name != "Risk":
            row["Effect RMSE"] = np.sqrt(np.mean((score - truth)**2))
        metrics.append(row)
    for depth in depths:
        k = round(n * depth)
        saved = {m: truth[p4_order(s)[:k]].sum() for m, s in scores.items()}
        saved["Random"] = k * truth.mean()
        saved["Oracle"] = truth[p4_order(truth)[:k]].sum()
        assert max(saved.values()) <= saved["Oracle"] + 1e-8
        for m, g in saved.items():
            row = {"Depth": depth, "Offers": k, "Rule": m,
                   "Expected saves": g, "Extra vs risk": g - saved["Risk"]}
            if cost is not None:
                row["Offer cost"] = k * cost
                if value is not None:
                    row["Net value"] = g * value - k * cost
            rows.append(row)
    metrics = pd.DataFrame(metrics).set_index("Rule")
    budgets = pd.DataFrame(rows).set_index(["Depth", "Rule"])
    print("Areas above random in expected saves integrated over audience share")
    with pd.option_context("display.precision", 5):
        display(metrics.round(5).astype(object).where(metrics.notna(), "—"))
    print(f"Constant benchmark RMSE (test truth mean, diagnostic only) = {truth.std():.5f}")
    print("Equal budgets on recorded truth. Random is the mean across random orders.")
    display(budgets.round(3).rename(index=lambda d: f"{d:.0%}", level=0))
    return metrics, budgets
```

```python
# 4.1D | Paired uncertainty and a separate verdict for each learner
p4_confidence = 0.95

def p4_diagnose(scores, truth, metrics, budgets, depth, seed, draws=1000):
    n, k = len(truth), round(depth * len(truth))
    rng4 = np.random.default_rng(seed)
    samples = {m: [] for m in ("T", "S")}
    for _ in range(draws):
        ix = rng4.integers(0, n, n)
        u = truth[ix]
        base = u[p4_order(scores["Risk"][ix])[:k]].sum()
        for m in samples:
            s = scores[m][ix]
            top = u[p4_order(s)[:k]].sum()
            samples[m].append((top - base, p4_area(s, u)))
    summaries, statements = {}, {}
    for m, values in samples.items():
        tail = (1 - p4_confidence) / 2
        (lo, a_lo), (hi, a_hi) = np.quantile(values, [tail, 1 - tail], axis=0)
        gain = budgets.loc[(depth, m), "Extra vs risk"]
        area, rho, err = metrics.loc[m, ["Truth area", "Rank corr.", "Effect RMSE"]]
        if np.ptp(truth) < 1e-12:
            verdict = "The held-out truth is constant. Heterogeneity cannot be tested."
        elif np.ptp(scores[m]) < 1e-12:
            verdict = "The learner gives a flat score and recovers no ranking."
        elif a_lo > 0:
            verdict = "The ranking captures real variation on average across targeting depths."
        elif a_hi < 0:
            verdict = "The ranking is systematically worse than random across depths on average."
        else:
            verdict = "The ranking is consistent with noise. The area interval includes zero."
        magnitude = ("improves on" if err < truth.std() - 1e-12 else "does not beat")
        comparison = ("more saves than risk" if lo > 0 else
                      "fewer saves than risk" if hi < 0 else
                      "no clear difference from risk")
        rank_text = f"{rho:.3f}" if np.isfinite(rho) else "undefined"
        summaries[m] = dict(delta=gain, low=lo, high=hi, area=area,
                            area_low=a_lo, area_high=a_hi, vs_risk=comparison)
        statements[m] = (
            f"**{m}-learner.** {verdict} The area above random is {area:.2f} "
            f"({p4_confidence:.0%} interval {a_lo:.2f} to {a_hi:.2f}). Rank correlation with truth "
            f"is {rank_text}. Its effect RMSE of {err:.4f} {magnitude} the constant "
            f"benchmark of {truth.std():.4f}. At {depth:.0%} coverage, the estimated "
            f"gain over risk is {gain:+.2f} expected saves ({p4_confidence:.0%} interval {lo:+.2f} "
            f"to {hi:+.2f}), indicating {comparison} at this budget."
        )
    return summaries, statements
```

```python
# 4.1E | Run the comparison on the saved holdout
def p4_run():
    x, z, y, d, yt, dt, risk, truth = p4_check(**p4_inputs)
    scores = {"Risk": risk, **p4_fit(x, z, y, d, p4_seed)}
    cost = p4_sources["Discount cost per offer"][1]
    for name, number in [("offer cost", cost), ("saved customer value", p4_customer_value)]:
        if number is not None and (not np.isfinite(float(number)) or float(number) < 0):
            raise ValueError(f"Use a finite nonnegative {name}.")
    metrics, budgets = p4_compare(scores, truth, yt, dt, p4_depths,
                                  float(cost) if cost is not None else None,
                                  float(p4_customer_value) if p4_customer_value is not None else None)
    ci, comments = p4_diagnose(scores, truth, metrics, budgets, p4_depths[0], p4_seed)
    return dict(metrics=metrics, budgets=budgets, intervals=ci, comments=comments)

p4_result = None
if not p4_missing:
    p4_result = p4_run()
else:
    print("Comparison paused. Connect the missing inputs in 4.1A and rerun Phase 4.")
```

*Did the uplift estimator recover real heterogeneity, or fit noise? Scored against your recorded truth:*

**Evidence for each learner.** The comparison separates ranking quality across depths, effect-size accuracy and the change in expected saves at the first budget. Read the generated conclusions below alongside the two curves. A flat score has no ability to rank customers by response.

```python
# 4.1F | Interpret the recorded effects
if p4_result is not None:
    for p4_comment in p4_result["comments"].values():
        display(Markdown(p4_comment))
```

### Task 4.2: The engagement memo

**To the Growth Lead | Next quarter’s retention offers**

**Decision.** Use the churn score to rank customers by cancellation risk and plan outreach. Hold off on automatic discounts for the highest-risk customers. Some customers may leave even with the discount. Others would renew at full price. The score cannot tell us how many additional renewals an offer would buy.

**Next quarter.** Run a limited trial across the risk range. Within each risk band and customer segment, randomly assign eligible accounts to the same discount or to usual service. Record assignment even when customers ignore the offer. Measure renewal and contribution margin over the same follow-up window for both groups.

**When to expand.** Use the trial to learn where the offer changes renewals. Freeze the targeting rule, then compare it with risk targeting at equal spend on fresh randomized accounts. Expand only if the extra retained margin covers offer and delivery costs and the improvement holds up against the alternatives.

```python
# 4.2A | Quantitative paragraph for the growth lead
def p4_memo(result):
    ledger = {}
    def record(label, value, source="4.1E | Run the comparison on the saved holdout"):
        ledger[label] = (value, source)
        return value
    depth = p4_depths[0]
    table = result["budgets"]
    share = record("Coverage", f"{depth:.0%}", "4.1A | Connect the original split")
    count = record("Number of offers", f'{int(table.loc[(depth, "Risk"), "Offers"]):,}')
    risk_saves = record("Expected saves under risk", f'{table.loc[(depth, "Risk"), "Expected saves"]:.2f}')
    confidence = record("Interval level", f"{p4_confidence:.0%}", "4.1D | Paired uncertainty")
    pieces = []
    if p4_risk_lift is not None:
        if not np.isfinite(float(p4_risk_lift)) or float(p4_risk_lift) < 0:
            raise ValueError("Check the saved top-decile lift from Step 2.1.")
        lift = record("Top-decile churn lift", f"{p4_risk_lift:.2f}", "Step 2.1")
        pieces.append(f"The highest-risk decile churned at {lift} times the average rate.")
    pieces.append(f"At {share} coverage ({count} offers), risk targeting yields "
                  f"{risk_saves} expected additional renewals in the simulation.")
    pieces.append(f"The following changes are relative to risk targeting, with {confidence} "
                  "intervals from resampling test customers.")
    for name in ("T", "S"):
        row = result["intervals"][name]
        g, lo, hi = [record(f"{name} {label}", f"{row[key]:+.2f}") for key, label in
                     [("delta", "gain"), ("low", "lower bound"), ("high", "upper bound")]]
        pieces.append(f"The {name}-learner changes expected renewals by {g} ({lo} to {hi}).")
    pieces.append("These are simulation estimates. The trial will measure the business outcome.")
    return "**Evidence at equal spend.** " + " ".join(pieces), ledger

p4_trace, p4_evidence = {}, ""
if p4_result is not None:
    p4_evidence, p4_trace = p4_memo(p4_result)
    display(Markdown(p4_evidence))
else:
    print("The evidence paragraph will appear here after the comparison runs.")
```

## Truth and headline numbers

```python
# Truth and headline numbers
print("Truth and headline numbers")
p4_unresolved = []
for p4_name, (p4_cell, p4_value) in p4_sources.items():
    if p4_value is None:
        p4_unresolved.append(p4_name)
        print(f"{p4_name} | MISSING | {p4_cell}")
    else:
        print(f"{p4_name} | {p4_value} | {p4_cell}")
print("Phase 4 random seed |", p4_seed, "| 4.1A")
print("Discount assignment probability | 0.5 | 4.1C, fixed by the trial design")
if p4_customer_value is not None:
    print("Value of a saved customer |", p4_customer_value, "| Step 2.1")
for p4_label, (p4_text, p4_origin) in p4_trace.items():
    print(f"{p4_label} | {p4_text} | {p4_origin}")
if p4_evidence:
    tokens = re.findall(r"[+-]?\d[\d,]*(?:\.\d+)?%?", p4_evidence)
    assert sorted(tokens) == sorted(t for t, _ in p4_trace.values()), "Untraced memo number"
    print("Checked every numeric token in the generated memo paragraph.")
if p4_unresolved or not p4_evidence:
    print("INCOMPLETE | Connect the missing inputs and source parameters in 4.1A.")
else:
    print("Review your original parameter list and any manual memo edits before submission.")
```

## Changes and verification

### Changes in response to the revised prompt

- Kept the eight object names the user selected and added a single place to connect them.
- Replaced the first reply’s dense numeric input assumption with training-only handling of missing values and categories, plus support for numerical arrays.
- Added ID checks and reindexing for labeled inputs and explicit warnings for positional arrays.
- Added checks for common forbidden features, invalid labels, missing arms and invalid probability ranges.
- Kept the original sign convention, the T-learner, the S-learner and the held-out risk comparator.
- Kept the forest settings and limited each forest to two workers for notebook use.
- Retained the two cumulative gain curves and added area above random and an oracle reference on the truth plot.
- Replaced Pearson correlation with rank correlation for the targeting question and retained the RMSE check for effect magnitudes.
- Expanded the top-tenth comparison to four equal-budget depths with random and oracle references, plus optional cost and value columns.
- Added paired test-customer resampling, conditional on the fitted models, for gains and area above random.
- Added separate evidence-based statements for the learners, including flat-score and constant-truth cases.
- Added the growth-lead memo, its computed paragraph and the source ledger with a check for numeric tokens.
- Left every earlier assignment cell intact. The original headings, notebook transcript link and submission checklist surround the reply.

### What was checked

The AI tested the code on small, separate fixtures with known rankings and a constant-effect case. It also checked missing inputs, shuffled labels, invalid IDs, invalid effect bounds and excluded features. Those fixtures are excluded from the coursework. The original dense-only reply remains in Round 1. The second reply is the version used in the notebook.

## Integration record

**Model and date** · OpenAI ChatGPT (Codex, GPT-6), 18 December 2026.

- Used the newly supplied starter headings and removed the old fill-in instructions.
- Filled the earlier empty simulation cell with a 12,000-account randomized cohort and documented the generating process.
- Used equal population shares and a symmetric baseline-risk design so the population covariance between no-offer risk and response is zero.
- Assigned exactly half of each split to an offer and retained both potential outcomes for simulation checks.
- Restricted the churn predictors to five pre-offer columns and excluded the treatment flag and counterfactuals.
- Added a paired imputation and scaling audit plus a positive control using global supervised feature selection on noise.
- Added nested average-precision tuning for both classifier families, out-of-fold paired bootstrap intervals and a final training-only refit.
- Added held-out metrics, calibration, top-decile lift and hypothetical net revenue at four depths.
- Added a truth audit showing zero-response outlay, equal-budget benchmarks and the effect of retaining a constant save assumption even with exact baseline risks.
- Added a costed randomized experiment with a break-even test and simultaneous confidence limits by segment.
- Replaced the starter module stubs with typed functions, a standalone example and positive and negative leakage controls.
- Reimported the module, checked the outer fits and matched the holdout score before scoring a fresh independent cohort.
- Connected the eight named inputs in the revised prompt directly to the saved split and enforced exact account-index alignment.
- Kept the second reply’s training-only preprocessing, T-learner, S-learner, forest settings and positive-saves sign convention.
- Reused the four decision depths and the seed from the earlier cells instead of duplicating optional inputs and fallback defaults.
- Set all forests to one worker to make prediction summation and tied rankings reproducible.
- Kept the two Qini panels and the oracle reference, moved legends below the panels and printed the comparison tables as text.
- Retained the paired truth bootstrap and displayed each learner’s evidence next to its result.
- Replaced the provisional missing-data branch with an unconditional run and checks against the risk values from Step 2.2.
- Added predicted effect means and within-plan dispersion to distinguish segment recovery from individual noise.
- Added differences in net dollars for the primary budget.
- Added a trial-only contrast with design-based standard errors, separate from the bootstrap conditional on simulation truth.
- Replaced the provisional memo and generated paragraph with a single written decision memo using the executed results.
- Replaced the placeholder parameter map with an explicit ledger of simulation inputs, business assumptions, seeds and every memo number.
- Extracted numerical tokens from the memo when building the notebook and compared them in reading order with the computed ledger.
- Retained the original two exchanges here, linked them from the notebook and replaced the provisional README with reproduction instructions.

### Verification of this version

The completed notebook was run from the first code cell through the final ledger in a fresh local IPython process. The warm-up was checked separately on its own data. The standalone module was also run independently. The simulated effects are evaluation inputs only. Neither the truth comparison nor its conditional bootstrap is evidence from an actual customer campaign.
