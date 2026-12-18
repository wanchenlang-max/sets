# ECON 5200 · Phase 4 AI appendix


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

### Later edits

No subsequent student edits had been provided when this file was created. Record each later change on its own line, including variable mappings, rejected suggestions and any revisions made after running the notebook. Keep the raw replies intact.
