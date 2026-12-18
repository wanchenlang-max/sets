# AI appendix | The Underpowered Portfolio

**ECON 5200 · Problem Set 2**  
**Model** OpenAI ChatGPT (Codex, GPT-6)  
**Date** December 18, 2026

## Scope of assistance

**This is an AI-generated worked reference.** The supplied starter prohibits generative AI in Phases 1–3 and requires it in Phase 4. The student supplied the brief, starter and warm-up, selected the second prompt offered in chat, and requested full disclosure. The student did not supply completed Phase 1–3 code or results. Disclosure does not establish permission to submit this reference as independent coursework.

| Part | Work performed by the model |
| --- | --- |
| Phase 1 | Chose the simulation assumptions, generated the 200-row log, ran the client rule and its sensitivity checks, and wrote the interpretation. |
| Phase 2 | Wrote the power and selection analysis, figures, manual and SciPy bootstraps, diagnostics and explanations. |
| Phase 3 | Designed the posterior decision rule, implemented and compared both rules, wrote the Python module and executed its tests. |
| Phase 4 | Produced the two answers below, ran the simulations, added validation on fresh streams, drafted the memo and assembled the final audit cell. All explanations here are model-authored. |
| Packaging | Prepared the notebook, module, transcript and README. |

The second simulation check uses a different seed and a separate calculation. It was run by the model. Student verification, a personal explanation of the stopping lines and a personal judgment about using AI again are not claimed.

## Task 4.1 exchange

The first prompt was supplied in the assignment screenshot in the student's message and was answered in that context. It is transcribed below with its display line breaks. The second prompt is the exact option the student sent back. The answer blocks reproduce the two technical responses, including the rejected first design. This section records the sequential exchange only.

### Prompt 1

```text
[Prep] Act as an experimentation platform engineer who has implemented
sequential testing in production.

[Request] I have a simulated portfolio of 200 A/B tests with known true
effects. Implement an always-valid sequential test -- a mixture
sequential probability ratio test or an alpha-spending boundary -- that
allows continuous monitoring without inflating the Type I error rate.
Give me a function that takes a stream of observations and returns the
stopping decision at each look.

[Iterate] numpy and scipy only. Reuse my log structure. The function
must be testable against a pure-null stream.

[Mechanism Check] Explain why the naive approach of testing at every
look inflates Type I error, and precisely what the always-valid
construction gives up in exchange for continuous monitoring.

[Evaluate] Run it on 1,000 pure-null streams and report the empirical
false positive rate. If it is not close to 5%, tell me what is wrong.
```

### Raw reply 1

**Version 1**

Assume independent normal observations with known unit variance. Test a zero mean against a normal mixture of alternative means with standard deviation `tau`. No observation-level log was supplied, so this version returns one record per look in array form.

```python
import numpy as np

def monitor_v1(x, alpha=0.05, tau=0.1):
    x = np.asarray(x, dtype=float)
    t = np.arange(1, len(x) + 1)
    s = np.cumsum(x)
    v = 1 + t * tau**2
    log_e = 0.5 * (tau**2 * s**2 / v - np.log(v))
    stop = np.maximum.accumulate(log_e >= -np.log(alpha))
    return {"n": t, "log_e": log_e, "stop": stop}

rng1 = np.random.default_rng(5200)
hits1 = sum(int(monitor_v1(rng1.normal(size=1000))["stop"][-1])
            for _ in range(1000))
print(hits1, hits1 / 1000)
```

I measured 22 false positives in 1,000 null streams (2.2%). Repeating a fixed-sample test gives noise many chances to cross. The mixture likelihood ratio starts at one and is a nonnegative martingale under the null, so the probability of ever reaching 20 is at most 5%. A finite run can fall well below that ceiling. Monitoring costs power at a fixed horizon, and this two-sided test can also stop for a decrease.

### Prompt 2

```text
Revise V1 for positive lift only. Use paired treatment and control observations with a known common SD, return n, est, se and the first stopping decision at every look, and compare with naive peeking on 1,000 new seeded null streams. Report the Monte Carlo SE and explain any gap from 5%.
```

### Raw reply 2

**Version 2**

Pair one fresh treatment observation with one independent control observation at each look. Assume independent normal outcomes with the same known SD. The difference has SD `sqrt(2) * sd`. Mix two equally weighted positive shifts, 0.05 and 0.20, in units of that difference SD.

```python
import numpy as np
from scipy.stats import norm

def monitor_v2(treatment, control, sd, alpha=0.05):
    a, b = (np.asarray(x, dtype=float) for x in (treatment, control))
    if a.ndim != 1 or a.shape != b.shape or a.size == 0:
        raise ValueError("Supply two equally long, nonempty vectors.")
    if not (np.isfinite(a).all() and np.isfinite(b).all()
            and np.isfinite(sd) and sd > 0 and 0 < alpha < 1):
        raise ValueError("Check observations, SD and alpha.")
    n = np.arange(1, a.size + 1)
    total = np.cumsum(a - b)
    scale = sd * np.sqrt(2)
    s = total / scale
    log_lr = [d * s - n * d**2 / 2 for d in (0.05, 0.20)]
    log_e = np.logaddexp(*log_lr) - np.log(2)
    stopped = np.maximum.accumulate(log_e >= -np.log(alpha))
    first_stop = stopped & ~np.r_[False, stopped[:-1]]
    return dict(n=n, est=total/n, se=scale/np.sqrt(n), log_e=log_e,
                first_stop=first_stop, stopped=stopped)

def null_check(seed=5201, runs=1000, horizon=1000):
    rng = np.random.default_rng(seed)
    cutoff = norm.isf(0.05)
    counts = np.zeros(3, dtype=int)
    for _ in range(runs):
        a, b = rng.normal(size=(2, horizon))
        out = monitor_v2(a, b, sd=1.0)
        z = out["est"] / out["se"]
        counts += [out["first_stop"].any(), (z >= cutoff).any(), z[-1] >= cutoff]
    for label, count in zip(("Mixture", "Naive", "Final only"), counts):
        p = count / runs
        mcse = np.sqrt(p * (1 - p) / runs)
        print(f"{label}: {count}/{runs} = {p:.2%}, MCSE {mcse:.2%}")
    return counts

v2_counts = null_check()
```

```text
Mixture: 33/1000 = 3.30%, MCSE 0.56%
Naive: 447/1000 = 44.70%, MCSE 1.57%
Final only: 46/1000 = 4.60%, MCSE 0.66%
```

Each likelihood ratio has conditional mean equal to its previous value under zero lift. Their average starts at one, so its probability of ever reaching 20 is at most 5%. The observed 3.30% is 1.70 percentage points below that limit. A finite horizon and overshooting the boundary can make the test conservative. Repeated ordinary tests create extra opportunities to reject. The sequential guarantee can cost power at a fixed sample size. `first_stop` flags the crossing once and `stopped` remembers it. Only the first crossing is actionable.

## Changes and decisions

- Rejected V1 as a launch rule because squaring the running sum lets negative evidence trigger a stop.
- Replaced the generic standardized stream with two independent arms because the log reports sample size per arm.
- Replaced the symmetric prior with an equal mixture over two positive shifts so decreases cannot trigger a win.
- Returned `n`, `est` and `se` at each look to make the observation stream comparable with the terminal log.
- Separated the first crossing from the persistent stop state so a stream can trigger only one action.
- Generated fresh streams for V2, added ordinary peeking and a final-only comparison on the same paths, and reported Monte Carlo uncertainty.
- Kept V2's function and evaluation code verbatim in the notebook. V1 remains above for inspection.
- Added a separate seed and ordinary-scale likelihood calculation to check every first crossing independently of the log-scale implementation.
- Added a negative-path test, a reversal test, prefix checks and a malformed-input check to cover behavior the aggregate error rate cannot reveal.
- Added cumulative error curves and conditional example streams matching the terminal records. These constructed streams cannot establish actual historical stop times.
- Kept the boundary fixed despite an empirical rejection rate below 5%. The theorem gives an upper bound, and tuning to a finite simulation would undermine the check.
