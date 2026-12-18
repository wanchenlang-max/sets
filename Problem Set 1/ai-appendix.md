# ECON 5200 PS1 | AI appendix

## Scope of the record

The Task 4.1 prompt below came from the two assignment screenshots supplied in this ChatGPT conversation. The review was answered directly in the same conversation. The English response below is reproduced in full, including the suggestion about checking actual account and payment records. The student did not send a separate follow-up prompt for this review.

ChatGPT also generated the simulation, code, tests and interpretation for Phases 1–3, the Phase 4 analysis, the board text and the supporting files. This is an AI-generated worked example. That use in Phases 1–3 falls outside the course's Foundations First rule. The review and changes below do not represent independent student work.

## Task 4.1 | P.R.I.M.E. prompt as supplied

```text
[Prep] Act as a partner reviewing an analytics deliverable before it
goes to a client board. You are looking for the objection that would
embarrass us in the room.

[Request] I audited a retailer's "average basket value" metric. I found
the naive mean was inflated by a right-skewed B2B tail and by a change
in what was logged between years. I recommend the dashboard show a
trimmed mean with an explicit B2B exclusion rule. Give me the three
strongest objections to that recommendation, ordered by how likely the
client is to raise them, and for each one tell me what evidence would
settle it.

[Iterate] Be specific to this metric. Do not give me generic data
quality advice.

[Mechanism Check] For each objection, say whether it is a question
about the data, about the statistic, or about the business definition
of the metric -- these need different kinds of answer.

[Evaluate] Which single additional analysis would most reduce our
exposure?
```

## Task 4.1 | Raw ChatGPT response

```text
1. **Business definition. Can Finance recover consumer sales from the headline?** Trimming drops genuine purchases. Multiply each candidate by the full count of completed consumer orders and compare with booked consumer sales in both years. If the board wants revenue per order, a material shortfall rules out the trimmed mean.

2. **Data. Which orders crossed the boundary?** A high-value household purchase can look like a business order. Match order IDs to account type and final payment status, then report missing, extra and mismatched orders by year. Check whether the new log includes cancelled carts at face value.

3. **Statistic. Why trim 10% from each end?** Show the level and growth rate at 0%, 1%, 5%, 10% and 15% on the same eligible orders. Repeat with one large business order misclassified. Identify any sign reversal.

**Priority.** Run the two-year sales reconciliation first. Keep the order count fixed across estimators so a change in the denominator cannot hide the shortfall.
```

## Decisions and changes in the worked example

- Preserved all three objections and their original order in the transcript.
- Selected the sales reconciliation as the deciding test because the client uses the headline to explain revenue.
- Matched eligible order IDs, years and cents to the clean simulation ledger before comparing estimators.
- Deferred independent verification of account type and final payment status because the exercise supplies no external records.
- Counted the 301 newly logged cancellations separately and verified that their USD 31,008.89 in face value is outside consumer sales.
- Used the same 12,000 completed consumer orders per year to translate each candidate mean into implied sales.
- Evaluated all five proposed trim rates on clean orders and repeated the growth calculation with the USD 3,938 business order admitted in 2025.
- Replaced the proposed 10% trimmed headline with the arithmetic mean after eligibility checks because the trim understated implied 2025 sales by USD 70,247.29.
- Kept the single-order stress test as a reason to check classifications before publishing the headline.
- Limited the confidence statement to the simulated population and requested a real order-level reconciliation before pricing action.

The [notebook](Econ_5200_PS1.ipynb) contains the calculations and the board slide. The [README](README.md) repeats the slide for the portfolio.
